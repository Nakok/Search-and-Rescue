"""Real-flight control loop: MAVSDK <-> real thermal camera -> YOLOv9t ->
RealBeliefTracker -> assemble_observation -> trained PPO policy -> decode
action -> (only under --live) MAVSDK offboard setpoint.

SAFETY: this script directly commands a real, physical drone under --live.
Defaults to --dry-run behavior: connects to the flight controller and reads
real telemetry, captures real camera frames, runs the real detector,
updates the real belief map, runs the trained policy, and PRINTS the
decoded action -- but never arms, never enters offboard mode, and never
sends a setpoint. --live is required, explicitly, to do any of that, and
prints a pre-flight checklist requiring interactive confirmation first
(bypass with --yes only for scripted/automated testing).

PX4's own configured failsafes (RC loss, datalink loss, geofence) are the
REAL vehicle's primary safety layer and must be configured on the flight
controller independently of this script -- this script's own checks
(pre-flight banner, --dry-run default) are a secondary, best-effort layer,
not a replacement.

Two altitude values are tracked deliberately separately each step:
  - ``current_alt_m``: the last COMMANDED altitude level, fed into
    ``assemble_observation`` -- matches training exactly, where
    ``PX4GazeboDetectionEnv._update_pid`` sets ``DroneState.z`` to the
    commanded altitude directly rather than a telemetry readback (see that
    method), so the trained policy expects to see its own last command
    here, not raw telemetry.
  - ``real_alt_m``: the actual measured altitude from MAVSDK telemetry,
    used for the belief tracker's camera-projection geometry -- real-world
    projection must use where the camera actually is, not where it was
    told to be.

Usage:
    # Read-only bring-up check against a real (or SITL) flight controller:
    python -m deploy.fly --connection udp://:14540 \\
        --model-path logs/best_model_seed1.pt

    # Actually fly (props clear, RC override in hand):
    python -m deploy.fly --connection serial:///dev/ttyUSB0:57600 \\
        --model-path logs/best_model_seed1.pt --live
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from deploy.belief_tracker import RealBeliefTracker
from deploy.camera_source import RealThermalCamera
from deploy.lawnmower import LawnmowerPlanner
from deploy.link_quality import RealLinkQualityReader
from deploy.observation import assemble_observation
from deploy.supervisor import LAWNMOWER, PPO, RECHARGE, FallbackSupervisor, SupervisorConfig
from detector.infer import MODEL_PATH as DETECTOR_MODEL_PATH
from detector.infer import detect, load_model
from env.analytical_env import AnalyticalDetectionEnv
from ppo.config import single_drone_px4_experiment
from ppo.train_sar import ActorCritic
from px4.gazebo_env import MavsdkBridge
from px4.launcher import InstanceAddress

# PX4 flight modes that mean "the vehicle is returning home/landing, not
# under this script's search-pattern control" -- used to compute a REAL
# is_rth observation value from telemetry (see MavsdkBridge.get_flight_mode()
# and MavsdkBridge._flight_mode_loop()). Before this, deploy/fly.py always
# passed is_rth=0.0 regardless of the vehicle's actual flight mode -- the
# trained policy's is_rth observation slot never reflected reality.
RTL_FLIGHT_MODES = frozenset({"RETURN_TO_LAUNCH", "LAND"})


def is_rth_from_flight_mode(flight_mode: str) -> float:
    return 1.0 if flight_mode in RTL_FLIGHT_MODES else 0.0


# ── Safety layer (2026-07-06 forensic pass) ─────────────────────────────────
# Found: nothing here validated telemetry/policy-decision sanity before
# acting on it, and the trained action space's own in-bounds guarantee
# (_action_to_xy's modulo) was the ONLY thing standing between a bad
# decision and a bad command -- a single layer, not defense-in-depth.
# Training also enforces a real terrain-safety altitude floor
# (AnalyticalDetectionEnv._terrain_safe_alt_level) that deployment has no
# equivalent for (no real terrain/slope model is available here) -- the
# geofence below is NOT that; it's an independent sanity bound, not a
# terrain-awareness replacement.

STEP_TIMEOUT_S_DEFAULT = 2.0
_watchdog_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="fly-watchdog")


def _call_with_timeout(fn, timeout_s: float, *args, **kwargs):
    """Runs ``fn(*args, **kwargs)`` with a hard wall-clock timeout, raising
    ``concurrent.futures.TimeoutError`` if it doesn't return in time --
    guards against a hung camera driver / detector / model forward pass
    blocking the control loop (and therefore the outgoing setpoint stream)
    forever. Mirrors ``MavsdkBridge.wait_for_sim_time_advance``'s explicit
    ``TimeoutError`` pattern elsewhere in this codebase, applied here to the
    per-step camera/detector/model chain instead of sim-time polling."""
    future = _watchdog_executor.submit(fn, *args, **kwargs)
    return future.result(timeout=timeout_s)


def is_finite_state(state: dict) -> bool:
    """Hard, single-step sanity check on real telemetry -- False if
    position/velocity/battery aren't finite numbers (NaN/Inf from a garbled
    MAVLink message or a sensor fault). Deliberately independent of, and
    faster-reacting than, FallbackSupervisor's telemetry-staleness check
    (which requires several consecutive bad steps before handing off to the
    lawnmower) -- a single non-finite reading here triggers an immediate
    hold-position response in the caller, not a multi-step accumulation."""
    values = (
        state.get("x"), state.get("y"), state.get("z"),
        state.get("vx"), state.get("vy"), state.get("battery_fraction"),
    )
    return all(v is not None and math.isfinite(v) for v in values)


@dataclass
class GeofenceBounds:
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_alt_m: float
    max_alt_m: float


def clamp_to_geofence(x: float, y: float, alt_m: float, bounds: GeofenceBounds) -> Tuple[float, float, float]:
    """Independent, defense-in-depth bound applied to EVERY outgoing target
    regardless of source (PPO policy, lawnmower fallback, or a held-over
    safety target) -- not a replacement for the action space's own in-bounds
    guarantee (``AnalyticalDetectionEnv._action_to_xy``'s modulo already
    makes an out-of-world waypoint impossible by construction), a second,
    independent layer in case of a config mismatch or a future code path
    that doesn't route through that formula. Also lets an operator fly a
    SMALLER region than the full trained world/altitude range for an
    initial real test, via --geofence-* flags."""
    cx = min(max(x, bounds.min_x), bounds.max_x)
    cy = min(max(y, bounds.min_y), bounds.max_y)
    calt = min(max(alt_m, bounds.min_alt_m), bounds.max_alt_m)
    return cx, cy, calt


PRE_FLIGHT_BANNER = """
==================== LIVE FLIGHT -- PRE-FLIGHT CHECKLIST ====================
 [ ] Vehicle armed/launched from the physical point intended as the CENTRE
     of the search grid (matches battery_home_xy, e.g. the middle of a
     100x100m area) -- MAVSDK's local frame origins there, not at a corner
 [ ] Props clear of people/obstacles
 [ ] RC transmitter ON, in hand, override/kill-switch ready
 [ ] PX4 failsafes configured on the flight controller itself:
       - RC loss failsafe
       - Datalink/telemetry loss failsafe
       - Geofence
     (this script does NOT configure or verify any of these)
 [ ] --tp-eff/--fp are UNCALIBRATED placeholders -- belief/discovery
     output has not been field-validated against the real target
 [ ] --camera-hfov-deg matches the ACTUAL mounted camera's datasheet,
     not the simulated sensor's default
 [ ] Multi-sortie recharge (--max-sorties, on by default) is a HUMAN-IN-
     THE-LOOP protocol, NOT an automated dock: on low battery this script
     commands RTL and PROMPTS you to physically swap/recharge the battery
     and confirm before it reconnects and resumes. You must be present and
     visually confirm the vehicle has landed safely before approaching it.
     Pass --no-recharge to instead land and end the mission on first
     low-battery crossing (single-sortie behaviour).
==============================================================================
"""


def build_policy(model_path: Path, cfg: dict) -> Tuple[ActorCritic, AnalyticalDetectionEnv]:
    """Loads the trained checkpoint into a freshly-sized ActorCritic, and
    returns the (never-closed, kept-alive) probe env used to read
    config-derived constants (grid_n, cell_m, alt_levels_m, ...) and to
    reuse ``_action_to_xy`` directly rather than re-deriving that formula
    here -- same pattern ``ppo/eval_sar.py`` already uses to size the model.
    """
    probe_env = AnalyticalDetectionEnv(cfg)
    nvec = list(probe_env.action_space.nvec)
    n_alt_levels = int(nvec[probe_env.n_drones]) if len(nvec) > probe_env.n_drones else 3
    model = ActorCritic(
        obs_dim=probe_env.observation_space.shape[0],
        action_dim=int(probe_env.action_space.nvec[0]),
        n_drones=probe_env.n_drones,
        n_alt_levels=n_alt_levels,
    )
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, probe_env


def _recharge_handoff(
    bridge: MavsdkBridge,
    connection: str,
    home_offset_xy: Tuple[float, float],
    sortie_count: int,
    max_sorties: int,
    live: bool,
    yes: bool,
    no_recharge: bool,
    detailed_logging: bool = False,
) -> Tuple[Optional[MavsdkBridge], int, bool]:
    """Real battery-critical handling: mirrors the training env's single-
    vehicle recharge-and-resume mechanic (AnalyticalDetectionEnv's
    drone_mode==2 RECHARGING state, see ``ppo/config.py``'s ``rth`` block)
    with the one real-world capability this project actually has today: a
    HUMAN physically swapping/recharging the battery, not an automated dock
    (see PRE_FLIGHT_BANNER -- no dock/charging-pad integration exists).

    Proactively commands RTL itself (rather than waiting on PX4's own,
    independently-configured onboard low-battery failsafe -- see
    ``MavsdkBridge.return_to_launch()``'s docstring for why racing that
    failsafe while this bridge keeps streaming OFFBOARD setpoints is
    dangerous), then either ends the mission (sortie budget exhausted or
    --no-recharge) or walks the operator through a swap and reconnects with
    a fresh ``MavsdkBridge`` -- a full reconnect is required (not a soft
    resume on the same connection) because a real battery swap power-cycles
    the flight controller, dropping the MAVSDK link entirely; it also
    mirrors ``MavsdkBridge.teleport_and_rearm``'s documented finding that a
    full reconnect is the only reliably-correct reset in this codebase.

    Returns ``(new_bridge, new_sortie_count, should_stop_mission)``.
    ``new_bridge`` is the OLD bridge's replacement (already connected/armed)
    on a successful resume, or ``None`` when the mission should end -- the
    caller must stop sending setpoints and break its control loop in that
    case. Belief/coverage state (owned by the caller, not this function) is
    deliberately left untouched across the swap, matching training: the
    mission continues, it does not restart.
    """
    print(
        f"[deploy.fly] [{RECHARGE}] BATTERY CRITICAL after sortie {sortie_count}: "
        + ("commanding RTL." if live else "(dry-run: would command RTL here.)"),
        flush=True,
    )
    if live:
        try:
            bridge.return_to_launch()
        except Exception as exc:
            print(f"[deploy.fly] WARN: return_to_launch() failed: {exc}", flush=True)

    if no_recharge or sortie_count >= max_sorties:
        print(
            f"[deploy.fly] mission ending: "
            + ("--no-recharge set" if no_recharge else f"sortie budget ({max_sorties}) exhausted")
            + ". No further setpoints will be sent -- landing/RTL is now entirely PX4's.",
            flush=True,
        )
        return None, sortie_count, True

    if not yes:
        print(
            "\n==================== BATTERY SWAP REQUIRED ====================\n"
            " [ ] Visually confirm the vehicle has landed safely -- do NOT\n"
            "     approach a vehicle that is still armed or descending\n"
            " [ ] Disarm if PX4 has not already done so\n"
            " [ ] Swap/recharge the battery\n"
            " [ ] Re-verify props clear, RC in hand, before proceeding\n"
            "=================================================================\n",
            flush=True,
        )
        confirm = input(
            f"Type 'resume' to relaunch sortie {sortie_count + 1}/{max_sorties}, anything else ends the mission: "
        ).strip()
        if confirm != "resume":
            print("[deploy.fly] mission ending -- resume not confirmed.", flush=True)
            return None, sortie_count, True

    bridge.close()
    new_bridge = MavsdkBridge(
        InstanceAddress(node_id="deploy", slot=0),
        system_address=connection,
        home_offset_xy=home_offset_xy,
        detailed_logging=detailed_logging,
    )
    print(f"[deploy.fly] reconnecting to {connection} for sortie {sortie_count + 1}...", flush=True)
    new_bridge.connect_and_arm(arm=live)
    print(
        f"[deploy.fly] sortie {sortie_count + 1}/{max_sorties}: "
        + ("ARMED, OFFBOARD active." if live else "(dry-run: NOT armed, NOT in offboard mode)"),
        flush=True,
    )
    return new_bridge, sortie_count + 1, False


def decode_action(model: ActorCritic, obs: np.ndarray) -> Optional[Tuple[int, int]]:
    """Returns None -- instead of a possibly-meaningless index -- if the
    observation or the model's own output is non-finite (NaN/Inf). Before
    this, a corrupted checkpoint or a bad observation slipping through would
    silently produce SOME argmax index (undefined-but-not-erroring behavior)
    and the flight would continue on a decision that was never validated.
    Caller must hold the last known-good target on None, not act on this."""
    if not np.all(np.isfinite(obs)):
        return None
    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        wp_logits, alt_logits, _ = model(obs_t)
    if not (torch.isfinite(wp_logits).all() and torch.isfinite(alt_logits).all()):
        return None
    # Low-temperature SAMPLING, not argmax. Coverage/search is a spreading
    # task: the deterministic argmax collapses to one repeated move, while the
    # SAME policy sampled at temp=0.5 covers ~2x more (forensic 2026-07-06:
    # argmax combined 0.36 vs temp-0.5 sample 0.73 at mixed_severe -- the argmax
    # readout, not policy quality, was the ceiling). Matches how the policy is
    # evaluated and selected in training (ppo eval_temperature=0.5).
    from torch.distributions import Categorical
    _t = 0.5
    wp_idx = int(Categorical(logits=wp_logits / _t).sample().squeeze(0).item())
    alt_idx = int(Categorical(logits=alt_logits / _t).sample().squeeze(0).item())
    return wp_idx, alt_idx


def main(argv: Optional[List[str]] = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--connection", required=True,
        help='MAVSDK system address, e.g. "udp://:14540" or "serial:///dev/ttyUSB0:57600"',
    )
    p.add_argument(
        "--model-path", required=True, type=Path,
        help="Trained PPO checkpoint (state_dict .pt, e.g. logs/best_model_seed1.pt)",
    )
    p.add_argument("--detector-model-path", type=Path, default=DETECTOR_MODEL_PATH)
    p.add_argument("--camera-device", type=int, default=0, help="cv2.VideoCapture device index")
    p.add_argument(
        "--camera-hfov-deg", type=float, default=60.0,
        help="Real camera horizontal FOV in degrees -- MUST match the actual mounted "
        "camera's datasheet, not this default (which matches the simulated sensor)",
    )
    p.add_argument("--conf", type=float, default=0.4, help="YOLOv9t confidence threshold")
    p.add_argument(
        "--tp-eff", type=float, default=0.97,
        help="Belief-tracker effective true-positive rate (UNCALIBRATED placeholder)",
    )
    p.add_argument(
        "--fp", type=float, default=0.02,
        help="Belief-tracker false-positive rate (UNCALIBRATED placeholder)",
    )
    p.add_argument("--max-steps", type=int, default=None, help="Default: run until Ctrl-C")
    p.add_argument(
        "--max-sorties", type=int, default=3,
        help="Max recharge cycles per mission (matches single_drone_px4_experiment's "
        "rth.max_sorties=3 the policy was trained under). Ignored if --no-recharge.",
    )
    p.add_argument(
        "--recharge-battery-threshold", type=float, default=0.20,
        help="Battery fraction (0-1) at or below which this script proactively "
        "commands RTL itself (matches training's battery.low_threshold=0.20) rather "
        "than waiting on PX4's independently-configured onboard low-battery failsafe.",
    )
    p.add_argument(
        "--no-recharge", action="store_true",
        help="Disable the human-in-the-loop battery-swap protocol: land and end the "
        "mission on the first low-battery crossing instead (single-sortie behaviour).",
    )
    p.add_argument(
        "--no-fallback", action="store_true",
        help="Disable the automatic lawnmower fallback supervisor (deploy/supervisor.py). "
        "By default the controller continuously monitors telemetry staleness and coverage "
        "progress, hands control to a deterministic lawnmower sweep when the PPO policy "
        "degrades, and returns control after a sustained healthy streak.",
    )
    p.add_argument(
        "--fallback-one-way", action="store_true",
        help="Once the lawnmower fallback engages, never hand control back to the PPO "
        "policy automatically (operator decides). Default: recover after a sustained "
        "healthy streak.",
    )
    p.add_argument(
        "--telemetry-stale-s", type=float, default=SupervisorConfig.telemetry_stale_s,
        help="Seconds without an odometry update before the link is considered degraded",
    )
    p.add_argument(
        "--coverage-rate-floor", type=float, default=SupervisorConfig.coverage_rate_floor,
        help="EWMA of newly-covered cell fraction per step below which the PPO policy "
        "is considered stalled (after the grace period)",
    )
    p.add_argument(
        "--link-quality-modem", default="any",
        help="ModemManager modem selector for the fallback supervisor's optional real "
        "link-quality signal (deploy/link_quality.py), queried via 'mmcli'. Default 'any' "
        "resolves correctly when exactly one cellular modem is attached; pass an explicit "
        "ModemManager index (e.g. '0') if multiple are present. If no modem is found, this "
        "check is silently skipped (one-time warning) -- harmless on airframes with no "
        "cellular modem at all; the telemetry-staleness/coverage-stall checks are unaffected.",
    )
    p.add_argument(
        "--live", action="store_true",
        help="Actually arm and command the vehicle. Without this flag the script only "
        "reads telemetry/camera and prints the decoded action -- it never arms or moves.",
    )
    p.add_argument(
        "--yes", action="store_true",
        help="Skip the interactive --live confirmation prompt (scripted/automated testing only)",
    )
    p.add_argument(
        "--detailed-logging", action="store_true",
        help="Log every inbound MAVLink telemetry message AND every outgoing command "
        "(position setpoints, RTL) this process sends, to <log_dir>/mavlink_telemetry.jsonl "
        "(MavsdkBridge). Off by default (matches training's default); strongly recommended "
        "for any --live flight so there's a durable, replayable record of what was "
        "commanded, not just the console output.",
    )
    p.add_argument(
        "--step-timeout-s", type=float, default=STEP_TIMEOUT_S_DEFAULT,
        help="Hard wall-clock timeout for the camera read / detector / policy forward-pass "
        "chain each step. A hang in any of these (e.g. a stuck camera driver) is treated as "
        "an invalid step -- position is held rather than the control loop blocking forever.",
    )
    p.add_argument(
        "--geofence-min-x", type=float, default=None,
        help="Software geofence min x (world-frame metres). Default: 0.0 (the full trained "
        "world). Independent of, and in addition to, the action space's own in-bounds "
        "guarantee -- lets an operator fly a SMALLER region for an initial real test.",
    )
    p.add_argument("--geofence-max-x", type=float, default=None,
                    help="Software geofence max x (world-frame metres). Default: world_m.")
    p.add_argument("--geofence-min-y", type=float, default=None,
                    help="Software geofence min y (world-frame metres). Default: 0.0.")
    p.add_argument("--geofence-max-y", type=float, default=None,
                    help="Software geofence max y (world-frame metres). Default: world_m.")
    p.add_argument("--geofence-min-alt-m", type=float, default=None,
                    help="Software geofence min altitude (metres). Default: the lowest trained alt level.")
    p.add_argument("--geofence-max-alt-m", type=float, default=None,
                    help="Software geofence max altitude (metres). Default: the highest trained alt level.")
    args = p.parse_args(argv)

    cfg = single_drone_px4_experiment("ideal")
    model, probe_env = build_policy(args.model_path, cfg)
    grid_n = probe_env.grid_n
    cell_m = probe_env.cell_m
    world_m = probe_env.world_m
    coverage_radius_m = probe_env.coverage_radius_m
    discovery_threshold = probe_env.discovery_threshold
    alt_levels_m = probe_env.alt_levels_m
    max_speed_mps = probe_env.max_speed_mps
    episode_steps = probe_env.episode_steps
    dt_s = probe_env.dt_s
    print(
        f"[deploy.fly] policy loaded: grid {grid_n}x{grid_n} (cell_m={cell_m}), "
        f"world_m={world_m}, alt_levels_m={alt_levels_m}",
        flush=True,
    )

    # Geofence bounds default to the full trained world/altitude range (no
    # behaviour change unless an operator narrows them via --geofence-*) --
    # resolved here rather than as argparse defaults since they depend on
    # this experiment's world_m/alt_levels_m, only known after build_policy().
    geofence = GeofenceBounds(
        min_x=args.geofence_min_x if args.geofence_min_x is not None else 0.0,
        max_x=args.geofence_max_x if args.geofence_max_x is not None else float(world_m),
        min_y=args.geofence_min_y if args.geofence_min_y is not None else 0.0,
        max_y=args.geofence_max_y if args.geofence_max_y is not None else float(world_m),
        min_alt_m=args.geofence_min_alt_m if args.geofence_min_alt_m is not None else float(min(alt_levels_m)),
        max_alt_m=args.geofence_max_alt_m if args.geofence_max_alt_m is not None else float(max(alt_levels_m)),
    )
    print(
        f"[deploy.fly] geofence: x=[{geofence.min_x:.1f},{geofence.max_x:.1f}] "
        f"y=[{geofence.min_y:.1f},{geofence.max_y:.1f}] "
        f"alt=[{geofence.min_alt_m:.1f},{geofence.max_alt_m:.1f}]m",
        flush=True,
    )

    belief_tracker = RealBeliefTracker(
        grid_n=grid_n,
        cell_m=cell_m,
        coverage_radius_m=coverage_radius_m,
        discovery_threshold=discovery_threshold,
        tp_eff=args.tp_eff,
        fp=args.fp,
    )

    detector_model = None
    try:
        detector_model = load_model(args.detector_model_path)
    except Exception as exc:
        print(
            f"[deploy.fly] WARN: YOLOv9t model unavailable ({exc}) -- flying with "
            f"belief updates disabled (coverage-only, no positive detections possible).",
            flush=True,
        )

    camera = None
    try:
        camera = RealThermalCamera(device_index=args.camera_device)
    except Exception as exc:
        print(f"[deploy.fly] WARN: camera unavailable ({exc}) -- flying with no detection input.", flush=True)

    if args.live and not args.yes:
        print(PRE_FLIGHT_BANNER, flush=True)
        confirm = input("Type 'fly' to proceed under --live, anything else aborts: ").strip()
        if confirm != "fly":
            print("[deploy.fly] aborted -- confirmation not given.", flush=True)
            probe_env.close()
            return 1

    address = InstanceAddress(node_id="deploy", slot=0)
    # home_offset_xy=probe_env.battery_home_xy: MAVSDK's local-NED origin is
    # wherever the vehicle acquires its home-position lock, NOT this
    # codebase's "world" (0, 0) corner -- see MavsdkBridge.__init__'s
    # docstring for the live-tested confirmation of this. OPERATIONAL
    # IMPLICATION FOR A REAL FLIGHT: arm/launch the real vehicle from the
    # physical point you intend to be the CENTRE of your search area
    # (battery_home_xy, e.g. (50, 50) for a 100x100m grid) -- not a corner
    # or edge -- so this offset correction actually lines up with reality.
    bridge = MavsdkBridge(
        address, system_address=args.connection, home_offset_xy=tuple(probe_env.battery_home_xy),
        detailed_logging=args.detailed_logging,
    )
    print(f"[deploy.fly] connecting to {args.connection} ...", flush=True)
    bridge.connect_and_arm(arm=args.live)
    print(
        "[deploy.fly] connected. "
        + ("ARMED, OFFBOARD active." if args.live else "(dry-run: NOT armed, NOT in offboard mode)"),
        flush=True,
    )
    if args.detailed_logging:
        print(f"[deploy.fly] detailed MAVLink log: {address.log_dir}/mavlink_telemetry.jsonl", flush=True)
    else:
        print("[deploy.fly] WARN: --detailed-logging not set -- no durable record of "
              "commands sent this flight beyond console output.", flush=True)

    # ── Automatic lawnmower fallback (deploy/supervisor.py) ──────────────
    # Continuously monitors controller health each loop step; when network
    # impairment / policy degradation is detected for long enough, control
    # hands over to a deterministic serpentine sweep sized to the camera's
    # coverage swath, and (unless --fallback-one-way) hands back after a
    # sustained recovery. --no-fallback disables the supervisor entirely.
    # Best-effort real link-quality source (deploy/link_quality.py). This is
    # created UNCONDITIONALLY (independent of --no-fallback) because the value
    # feeds the policy's observation as the eta_conf slot -- the training-time
    # network-quality signal the policy learned to condition its search on. On
    # an airframe with no cellular modem, read() always returns None (one-time
    # warning printed) and the observation falls back to the same 0.5 "unknown
    # link" default the training env uses when no LTE sample exists. It ALSO
    # feeds the fallback supervisor's link-quality check when that is enabled.
    link_quality_reader: Optional[RealLinkQualityReader] = RealLinkQualityReader(
        modem=args.link_quality_modem
    )

    supervisor: Optional[FallbackSupervisor] = None
    lawnmower: Optional[LawnmowerPlanner] = None
    if not args.no_fallback:
        supervisor = FallbackSupervisor(SupervisorConfig(
            telemetry_stale_s=args.telemetry_stale_s,
            coverage_rate_floor=args.coverage_rate_floor,
            allow_recovery=not args.fallback_one_way,
        ))
        lawnmower = LawnmowerPlanner(
            world_m=world_m,
            track_spacing_m=max(2.0 * coverage_radius_m, cell_m),
            arrival_radius_m=max(cell_m, 0.5 * coverage_radius_m),
        )
        print(
            f"[deploy.fly] fallback supervisor active: lawnmower grid of "
            f"{len(lawnmower.waypoints)} waypoints at {lawnmower.track_spacing_m:.0f}m "
            f"spacing standing by.",
            flush=True,
        )

    n_cells_total = grid_n * grid_n
    current_alt_m = float(alt_levels_m[0])
    step_idx = 0
    prev_mode = PPO
    sortie_count = 1
    # (x, y, alt) of the last target this process actually computed and
    # sent -- reused verbatim whenever a safety check below fails, so a bad
    # step re-commands a known-safe position instead of either a fresh
    # (unvalidated) decision or nothing at all. None until the first
    # successful step, and reset on every fresh sortie (see recharge branch).
    last_good_target: Optional[Tuple[float, float, float]] = None
    try:
        while args.max_steps is None or step_idx < args.max_steps:
            state = bridge.get_state()

            # ── Hard safety check #1: single-step telemetry sanity ────────
            # A single non-finite reading (NaN/Inf from a garbled MAVLink
            # message or a sensor fault) holds position immediately --
            # deliberately independent of, and faster-reacting than,
            # FallbackSupervisor's staleness check (which needs several
            # consecutive bad steps before handing off to the lawnmower).
            if not is_finite_state(state):
                print(
                    f"[deploy.fly] step {step_idx}: SAFETY HOLD -- non-finite telemetry, "
                    f"holding last known-good target.", flush=True,
                )
                if args.live and last_good_target is not None:
                    bridge.set_position_setpoint(*last_good_target)
                time.sleep(dt_s)
                step_idx += 1
                continue

            drone_x, drone_y = state["x"], state["y"]
            yaw = state["yaw"]
            speed = math.hypot(state["vx"], state["vy"])
            battery_fraction = state["battery_fraction"]
            real_alt_m = state["z"] if state["z"] > 0.0 else current_alt_m
            is_rth = is_rth_from_flight_mode(bridge.get_flight_mode())

            # ── Battery-critical handoff: hard, unconditional, checked before
            # the PPO/lawnmower supervisor dispatch below (see RECHARGE's
            # definition in deploy/supervisor.py for why this lives here
            # rather than inside FallbackSupervisor's state machine). Mirrors
            # training's single-vehicle recharge-and-resume mechanic with a
            # real, human-in-the-loop battery swap -- see _recharge_handoff's
            # docstring. --no-recharge or an exhausted sortie budget ends the
            # mission instead of reconnecting.
            if battery_fraction <= args.recharge_battery_threshold:
                bridge, sortie_count, should_stop = _recharge_handoff(
                    bridge, args.connection, tuple(probe_env.battery_home_xy),
                    sortie_count, args.max_sorties, args.live, args.yes, args.no_recharge,
                    detailed_logging=args.detailed_logging,
                )
                if should_stop:
                    break
                # Matches AnalyticalDetectionEnv's post-recharge reset: climb
                # out at the top/safest altitude level for the new sortie,
                # not wherever the policy's last (pre-RTL) command left it.
                current_alt_m = float(alt_levels_m[-1])
                prev_mode = PPO
                last_good_target = None  # fresh sortie -- pre-RTL hold target is stale
                if supervisor is not None:
                    supervisor.mode = PPO
                    supervisor.coverage_rate_ewma = None
                continue

            covered_before = int((belief_tracker.covered > 0).sum())

            # ── Camera + detector, each under a hard wall-clock timeout ────
            # (Hard safety check #2: a hung camera driver or detector must
            # not block the control loop -- and therefore the outgoing
            # setpoint stream -- forever.)
            detections = []
            frame_h, frame_w = 512, 640  # fallback matching the simulated sensor's resolution
            if camera is not None:
                try:
                    frame = _call_with_timeout(camera.read_frame, args.step_timeout_s)
                except concurrent.futures.TimeoutError:
                    print(
                        f"[deploy.fly] step {step_idx}: WARN camera read timed out "
                        f"(>{args.step_timeout_s}s) -- no frame this step.", flush=True,
                    )
                    frame = None
                if frame is not None:
                    frame_h, frame_w = frame.shape[:2]
                    if detector_model is not None:
                        try:
                            detections = _call_with_timeout(
                                detect, args.step_timeout_s, frame, model=detector_model, conf=args.conf,
                            )
                        except concurrent.futures.TimeoutError:
                            print(
                                f"[deploy.fly] step {step_idx}: WARN detector timed out "
                                f"(>{args.step_timeout_s}s) -- no detections this step.", flush=True,
                            )
                        except Exception as exc:
                            print(f"[deploy.fly] WARN: detector failed this step: {exc}", flush=True)

            newly_discovered = belief_tracker.update(
                drone_x, drone_y, real_alt_m, yaw, detections, frame_h, frame_w, args.camera_hfov_deg,
            )
            if newly_discovered:
                print(f"[deploy.fly] step {step_idx}: DISCOVERY at cells {newly_discovered}", flush=True)

            # Real link-quality (0..1), read every step regardless of the
            # fallback supervisor -- it is the eta_conf observation input the
            # policy was trained on. None when no modem/reader value is
            # available (handled as the 0.5 "unknown link" default below).
            link_quality: Optional[float] = (
                link_quality_reader.read() if link_quality_reader is not None else None
            )

            # ── Supervisor: decide who commands this step ────────────────
            mode = PPO
            if supervisor is not None:
                covered_after = int((belief_tracker.covered > 0).sum())
                newly_covered_fraction = (covered_after - covered_before) / max(n_cells_total, 1)
                # sim_time_s is stamped time.monotonic() on every odometry
                # message (MavsdkBridge._odometry_loop); 0.0 = none yet.
                last_odo = state["sim_time_s"]
                telemetry_age_s = (time.monotonic() - last_odo) if last_odo > 0.0 else 3600.0
                coverage_fraction = covered_after / max(n_cells_total, 1)
                mode = supervisor.update(
                    newly_covered_fraction,
                    telemetry_age_s,
                    link_quality=link_quality,
                    coverage_fraction=coverage_fraction,
                )
                if mode != prev_mode:
                    if mode == LAWNMOWER:
                        lawnmower.resume_from_nearest(drone_x, drone_y)
                        print(
                            f"[deploy.fly] step {step_idx}: FALLBACK ENGAGED -> lawnmower sweep "
                            f"(reason: {supervisor.last_reason})",
                            flush=True,
                        )
                    else:
                        print(
                            f"[deploy.fly] step {step_idx}: RECOVERED -> PPO policy back in "
                            f"control after sustained healthy telemetry.",
                            flush=True,
                        )
                    prev_mode = mode

            if mode == LAWNMOWER:
                target_x, target_y = lawnmower.next_target(drone_x, drone_y)
                # Sweep at the lowest trained altitude level: best detection
                # probability, and independent of the (possibly degraded)
                # policy's last altitude choice.
                current_alt_m = float(alt_levels_m[0])
            else:
                # eta_conf: feed the REAL measured link quality (the training
                # env's eta_conf analogue). Falls back to 0.5 ("unknown link",
                # matching AnalyticalDetectionEnv._observe()) only when no modem
                # value is available -- previously this was ALWAYS 0.5, so the
                # policy never perceived real network state at inference time.
                obs = assemble_observation(
                    belief_tracker, drone_x, drone_y, current_alt_m, yaw, speed, battery_fraction,
                    world_m, max_speed_mps, step_idx, episode_steps,
                    is_rth=is_rth,
                    eta_conf=link_quality if link_quality is not None else 0.5,
                )
                # ── Hard safety check #3: policy decision, under timeout AND
                # NaN/Inf-guarded (decode_action returns None on either). A
                # bad decision holds the last known-good target rather than
                # acting on a forward pass that was never validated.
                decision: Optional[Tuple[int, int]] = None
                try:
                    decision = _call_with_timeout(decode_action, args.step_timeout_s, model, obs)
                except concurrent.futures.TimeoutError:
                    print(
                        f"[deploy.fly] step {step_idx}: WARN policy forward pass timed out "
                        f"(>{args.step_timeout_s}s).", flush=True,
                    )
                if decision is None:
                    print(
                        f"[deploy.fly] step {step_idx}: SAFETY HOLD -- invalid/timed-out "
                        f"policy decision, holding last known-good target.", flush=True,
                    )
                    if last_good_target is not None:
                        target_x, target_y, current_alt_m = last_good_target
                    else:
                        # No known-good target yet (failed on the very first
                        # step) -- hold at the vehicle's own current position
                        # at the default altitude rather than inventing a
                        # destination; still a well-defined, safe command.
                        target_x, target_y = drone_x, drone_y
                else:
                    wp_idx, alt_idx = decision
                    # Reuses AnalyticalDetectionEnv's own action-grid formula
                    # directly (rather than re-deriving it here) so this can
                    # never silently drift from what the policy was trained
                    # against.
                    target_x, target_y = probe_env._action_to_xy(wp_idx)
                    current_alt_m = float(alt_levels_m[alt_idx])

            # ── Independent geofence clamp, applied to EVERY target
            # regardless of source (PPO / lawnmower / safety hold) right
            # before it's sent -- see clamp_to_geofence()'s docstring.
            target_x, target_y, current_alt_m = clamp_to_geofence(target_x, target_y, current_alt_m, geofence)

            link_quality_str = f"{link_quality:.2f}" if link_quality is not None else "n/a"
            print(
                f"[deploy.fly] step {step_idx} [{mode}] sortie={sortie_count}/{args.max_sorties}: "
                f"pos=({drone_x:.1f},{drone_y:.1f}) "
                f"alt={real_alt_m:.1f}m battery={battery_fraction * 100:.0f}% link_q={link_quality_str} "
                f"is_rth={is_rth:.0f} detections={len(detections)} "
                f"belief_mean={belief_tracker.belief.mean():.3f} "
                f"-> target=({target_x:.1f},{target_y:.1f}) alt={current_alt_m:.1f}m",
                flush=True,
            )

            # target_x/y/current_alt_m are always well-defined here: a fresh
            # PPO/lawnmower decision, a held last-known-good target, or (only
            # on a safety hold with no known-good target yet, e.g. the very
            # first step) the vehicle's own current position at the default
            # altitude -- always safe to send, never skipped.
            if args.live:
                bridge.set_position_setpoint(target_x, target_y, current_alt_m)
            last_good_target = (target_x, target_y, current_alt_m)
            time.sleep(dt_s)
            step_idx += 1
    except KeyboardInterrupt:
        print("[deploy.fly] interrupted by user.", flush=True)
    finally:
        if camera is not None:
            camera.close()
        bridge.close()
        probe_env.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
