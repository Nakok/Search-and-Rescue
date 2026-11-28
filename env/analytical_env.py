from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.ndimage import gaussian_filter

from env.detection_core import (
    TARGET_TEMP_MAX_C,
    TARGET_TEMP_MIN_C,
    altitude_profile,
    bayes_update,
    eta_conf_from_link_metrics,
    sensing_footprints,
)
from env.lte_link import LinkStep, make_link
from env.v7_sensing import V7Sensing

from env.terrain import make_elevation_map
from env.victim_mobility import DEFAULT_BEHAVIOR_PROBS, VictimMobilityModel, make_linear_features

# Observation slots a fleet appends (see _observe).
FLEET_OBS_PER_DRONE = 5
FLEET_OBS_GLOBAL = 2
# drone_mode values: 0 ACTIVE, 1 RTH, 2 ON_GROUND (swapping / waiting to
# launch), 3 QUEUED (landed, waiting for the swap station), 4 PARKED (landed,
# no charged pack or sorties left: out for the mission). 3 and 4: fleet only.
GROUND_MODES = (2, 3, 4)
# The in-flight guard's hard separation (deploy/fleet/safety.py SeparationConfig.hard_h_m; tests/test_fleet.py keeps the
# two equal): two airborne drones closer than this are both sent home, and a separation return is a fault return, so
# each is parked on landing. Horizontal only here: every searching drone flies the same pinned level.
HARD_SEPARATION_M = 6.0
# The guard's soft yield, same numbers as deploy/fleet/safety.py SeparationConfig (tests/test_fleet.py keeps them equal):
# a predicted conflict inside GUARD_SOFT_M within GUARD_HORIZON_S makes the higher-index drone hold; the lower one holds
# too while it is itself closing (> GUARD_CLOSING_MPS) with the prediction inside GUARD_PRIORITY_HOLD_M. A drone held
# longer than GUARD_SEPARATION_HOLD_MAX_S is sent home as a fault (SafetyConfig.separation_hold_max_s).
GUARD_SOFT_M = 12.0
GUARD_HORIZON_S = 5.0
GUARD_PRIORITY_HOLD_M = 9.0
GUARD_CLOSING_MPS = 0.3
GUARD_SEPARATION_HOLD_MAX_S = 60.0

# Allowed keys of a config's "episode_randomization" block
# (AnalyticalDetectionEnv._apply_episode_randomization).
EPISODE_DR_KEYS = (
    "footprint_scale", "tp_scale", "fp_scale", "lkp_offset_m", "p_no_prior",
    "battery_drain_scale", "speed_scale", "swap_time_scale", "spare_batteries", "p_nominal",
)


# Canonical ordering of per-step LTE metrics — used by the env to compute
# per-step means in one numpy pass (vs the legacy list-of-dicts double loop)
# and by trainers / loggers to ingest the cached arrays without dict lookups.
_LTE_METRIC_KEYS: Tuple[str, ...] = (
    "rssi", "sinr", "path_loss", "cqi", "pdcch_dci", "bler",
    "pusch_tput", "pdsch_tput", "rb_util", "latency_ms", "eta_conf",
)


@dataclass
class DroneState:
    x: float
    y: float
    z: float
    yaw: float
    speed: float
    battery: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0


class AnalyticalDetectionEnv(gym.Env):
    """Single-drone SAR environment.

    Detection-only Gymnasium env with a vectorised, 3GPP-aligned **analytical**
    LTE link model (TS 36.104 BW, TR 36.873 RMa path loss, TS 36.331 A3
    handover, ITU-R P.525 FSPL constant, TS 36.101 UE NF).  The class name is
    historical: it does **not** call the ns-3 daemon at ``ns3/sar_lte_daemon.cc``
    — that daemon is a standalone LENA/EPC simulator preserved for separate
    high-fidelity studies but is not in the RL hot path.

    Victim (target) model: a single stationary heat source per episode,
    matching the real deployment plan (a chemical hand warmer standing in for
    a body's thermal signature — see ``env.detection_core.TARGET_TEMP_MIN_C``/
    ``TARGET_TEMP_MAX_C``).  The victim's position is drawn once at ``reset()``
    and never moves; there is no motion or behaviour model to configure.

    SAR strategy compliance:
      • IAMSAR Vol II (ICAO/IMO Doc 9731-AN/958, 2016): expanding-square /
        parallel-track patterns are emergent from the action-grid policy; POD
        is modelled via the Koopman half-normal lateral-range curve.
      • NSARC / Koester 2008 ISRID: LKP-centred Gaussian belief prior informs
        the initial search bias toward the victim's last-known position.
      • FAA Part 107 / EASA Open Category: 120 m AGL flight altitude.
      • Low-battery return-to-home with a dynamic safety margin, mirroring a
        real PX4 RTL failsafe (single vehicle -- no battery-swap rotation).
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.detection_cfg = dict(config.get("detection", {}))
        self.reward_cfg = dict(config.get("reward", {}))
        self.training_cfg = dict(config.get("training", {}))
        self.controller_cfg = dict(config.get("controller", {}))
        # Fail fast rather than silently falling back to a legacy 5km world:
        # a missing "world_km" alongside backyard-scale keys (cell_m,
        # sensing_radius_m, alt_levels_m) would otherwise produce a huge,
        # internally-inconsistent operational area instead of an obvious error.
        if "world_km" not in config:
            raise KeyError(
                "config is missing required key 'world_km' -- every registered "
                "experiment sets this explicitly (see BASE_EXPERIMENT in "
                "config.py); a missing key usually means a hand-built "
                "config dict forgot to inherit from BASE_EXPERIMENT."
            )
        self.world_m = int(config["world_km"] * 1000)
        self.cell_m = int(config.get("cell_m", 200))               # 200 m × 200 m grid cells
        self.grid_n = self.world_m // self.cell_m                   # 25 × 25 = 625 cells
        self.n_cells = self.grid_n * self.grid_n
        # The separation guard's distances (module constants; paper 2 has no separation model, so the replica leaves the guard off).
        self._hard_zone_m = HARD_SEPARATION_M
        self._guard_soft_m = GUARD_SOFT_M
        self._guard_priority_m = GUARD_PRIORITY_HOLD_M
        # n_drones > 1 requires a "fleet" block: several drones flown by ONE
        # centralized policy (one joint action per step, shared belief and
        # coverage maps) from one base with a shared battery-swap station --
        # see _fleet_control_step. Without a fleet block the env is the
        # single-drone env it has been since 2026-07-04, numerics unchanged.
        self.n_drones = int(config.get("n_drones", 1))
        fleet_cfg = config.get("fleet")
        self.fleet_enabled = fleet_cfg is not None
        if self.n_drones != 1 and not self.fleet_enabled:
            raise ValueError(
                f"n_drones={self.n_drones} needs a 'fleet' config block (shared base, swap station, "
                f"separation) -- see ppo.config.field_fleet_experiment"
            )
        fleet_cfg = dict(fleet_cfg or {})
        # One base, one person swapping batteries: swaps are serialized
        # through swap_stations; a drone landing while the station is busy
        # waits on the ground (QUEUED) for its turn.
        self.swap_stations = int(fleet_cfg.get("swap_stations", 1))
        self.swap_s = float(fleet_cfg.get("swap_s", 90.0))
        # Charged spare packs for the whole mission (None = unlimited).
        _spares = fleet_cfg.get("spare_batteries")
        self.spare_batteries = None if _spares is None else int(_spares)
        # Drones take off one after another, not all at once.
        self.launch_stagger_s = float(fleet_cfg.get("launch_stagger_s", 15.0))
        # What a sortie costs on top of the search, measured in PX4 SITL (3 X500s, 30 sorties, 2026-11-07):
        # launch command -> searching at height 17 s (arm, climb, OFFBOARD hand-over); within reach of the pad ->
        # on the ground 37 s (RTL descent and landing). takeoff_s: the drone stays ON_GROUND with 1 step left (what
        # the coordinator shows while it launches) and drains the hover rate; landing_s: it hovers over its pad in RTH
        # (still airborne: it can crash, and its camera still looks) before it lands. 0 = the old instant launch/land.
        self.takeoff_s = max(float(fleet_cfg.get("takeoff_s", 0.0)), 0.0)
        self.landing_s = max(float(fleet_cfg.get("landing_s", 0.0)), 0.0)
        # Landing pads in a row at the base, this far apart.
        self.pad_spacing_m = float(fleet_cfg.get("pad_spacing_m", 10.0))
        # Horizontal distance below which two airborne drones count as a
        # near miss: penalized per pair per step, and counted in info.
        self.min_separation_m = float(fleet_cfg.get("min_separation_m", 8.0))
        self.separation_penalty = float(fleet_cfg.get("separation_penalty", 0.5))
        # 0 turns the consequence off (the count is still kept). Not in the experiment config on purpose: it is the
        # guard's number, not a property of the world, and a new key would make every finished run stale.
        self.hard_separation_m = float(fleet_cfg.get("hard_separation_m", HARD_SEPARATION_M))
        # Reward charged once per hard separation (two SEARCHING drones inside HARD_SEPARATION_M: the guard sends both home, parked, a
        # fault: two drones out for the mission). Before this the only signal was the consequence, ~3 % of missions at the gate, too
        # sparse for the policy to learn to avoid the geometry that causes it (converging courses, a launch from a pad a neighbour is
        # hovering beside). 0 = off (every earlier run's reward is unchanged); the gate scores coverage and discovery, never reward.
        self.hard_separation_penalty = float(fleet_cfg.get("hard_separation_penalty", 0.0))
        # The in-flight guard's soft yield (deploy/fleet/safety.py check_separation), modelled so the gate measures
        # what flies: policy + readout + guard. Without it a drone's PID momentum (the integral persists for seconds
        # after a retarget) carried it into a neighbour that no waypoint choice could avoid. Read with a default (not
        # in the experiment config) for the same reason as hard_separation_m. False = the old, unguarded dynamics.
        self.model_guard_holds = bool(fleet_cfg.get("model_guard_holds", True))
        # A fresh PID for each new waypoint. The integrator and the derivative's previous error are tuned to the OLD target; left alone, a retarget (a third of them reverse the heading)
        # keeps the drone going the old way for up to ~20 s (windup: kp 0.7, ki 0.05 against a 3 m/s cap) and the first step's derivative kicks on the jump in error. The env already resets them
        # at every other change of intent (RTH, relaunch, a guard hold: "so the homebound trajectory doesn't waste battery on a long integral-windup-driven turnaround"); a drone under
        # PX4 with the coordinator's slewed setpoint turns within a few seconds. Opt-in (False = the old dynamics, every earlier experiment unchanged); config [fleet] reset_pid_on_retarget.
        self.reset_pid_on_retarget = bool(fleet_cfg.get("reset_pid_on_retarget", False))
        # Paper 2's staggered initial batteries (see _reset_drones); False = every drone starts full, every earlier experiment unchanged.
        self.stagger_battery = bool(fleet_cfg.get("stagger_battery", False))
        # How fast the commanded velocity may change (m/s^2; 0 = unlimited, the old and the instant-turn behaviour). A real X500 under PX4 with the coordinator's slewed setpoint does not reverse
        # instantly: measured on 401 retargets in six-drone PX4 SITL, the flown path swings up to 6.6 m (median 5.2 m) off the straight line to the new target. Calibrated in
        # docs/paper3_v5_plan.md against those flights. Only with ``reset_pid_on_retarget`` (the two together are the realistic turn).
        self.pid_accel_limit_mps2 = float(fleet_cfg.get("pid_accel_limit_mps2", 0.0))
        # vertical rates (m/s); 0 = paper 2's instant altitude change. Paper 3 uses PX4's multicopter defaults, as its Godot airframe does.
        self.climb_mps = float(fleet_cfg.get("climb_mps", 0.0))
        self.descent_mps = float(fleet_cfg.get("descent_mps", 0.0))
        # position law: "pid" = paper 2's analytic PID (dt = 1 s Euler; its integral winds up on a held waypoint and the drone overshoots it), or
        # "approach" = paper 2's Godot airframe law (simulation/godot/scripts/Quadrotor.cs): v = min(|e| Kp, v_max) along the error, acceleration-
        # limited, the same in z with the climb / descent limits, integrated in 0.1 s substeps. Paper 3 uses "approach", the law Godot flies.
        self.position_law = str(fleet_cfg.get("position_law", "pid"))
        if self.position_law not in ("pid", "approach"):
            raise ValueError(f"fleet.position_law must be pid or approach, not {self.position_law!r}")
        # Extra waypoint action per drone = "come back and swap now" (lets the
        # policy stagger swaps instead of having every drone hit the low-
        # battery threshold together); honoured only below this battery.
        self.voluntary_swap = self.fleet_enabled and bool(fleet_cfg.get("voluntary_swap", True))
        self.voluntary_swap_max_battery = float(fleet_cfg.get("voluntary_swap_max_battery", 0.6))
        # A drone whose battery empties before it is home has crashed: lost
        # for the rest of the mission, and penalized.
        self.crash_penalty = float(fleet_cfg.get("crash_penalty", 10.0))
        # Drones that never fly this mission (failed pre-flight, broken prop):
        # start PARKED. Used by the stress suite's "drone_down" condition.
        self.disabled_drones = [int(i) for i in fleet_cfg.get("disabled_drones", [])]
        # Fixed camera, no gimbal: the camera tilts with the airframe, so
        # the ground footprint moves off the point under the drone -- a
        # forward lean in cruise (nose down -> camera looks behind) plus
        # attitude jitter. Shifts where the drone actually senses/covers.
        camera_cfg = dict(config.get("camera") or {})
        self.cam_lean_deg_per_mps = float(camera_cfg.get("lean_deg_per_mps", 0.0))
        self.cam_tilt_std_deg = float(camera_cfg.get("tilt_std_deg", 0.0))
        self.camera_tilt_enabled = self.cam_lean_deg_per_mps > 0.0 or self.cam_tilt_std_deg > 0.0
        # Defaults aligned with experiments.BASE_EXPERIMENT so any code path
        # that instantiates the env without a full config gets the calibrated
        # single-victim / 1-hour wilderness scenario (instead of the legacy
        # 10-victim / 20-min defaults that no longer match any active
        # experiment matrix entry).
        self.n_victims = int(config.get("n_victims", 1))
        self.episode_steps = int(config.get("episode_steps", 3600))
        self.dt_s = 1.0
        self.altitude_m = 120.0                                     # fixed AGL altitude (m)
        self.max_speed_mps = float(config.get("speed_mps", 15.0))  # 15 m/s SAR survey speed
        self.sensing_radius_m = float(self.detection_cfg.get("sensing_radius_m", 500.0))
        # Fix 4: lateral range curve — tp_eff decays with distance (half-normal).
        # σ = sensing_sigma_m (default = sensing_radius_m / 2) so at the hard
        # boundary the distance factor = exp(-0.5×(r/σ)²) = exp(-2) ≈ 0.13.
        self.sensing_sigma_m = float(
            self.detection_cfg.get("sensing_sigma_m", self.sensing_radius_m / 2.0)
        )
        self._inv_2s2_sensor = 1.0 / (2.0 * max(self.sensing_sigma_m, 1.0) ** 2)
        self.fp_rate = float(self.detection_cfg.get("fp_rate", 0.02))              # 2 % false-positive rate
        self.base_tp = float(self.detection_cfg.get("base_tp", 0.97))              # 97 % base true-positive
        # Single fixed sensor: thermal (FLIR/LWIR imager), matching the real
        # hardware plan (one thermal camera mounted on the drone -- see
        # docs/hardware_bom_assumptions.md). Not configurable -- simplified
        # 2026-07-03 from an earlier optical/thermal switchable-mode design
        # once the real payload was fixed to a single sensor. "sensor_mode"
        # is kept as a constant attribute (rather than removed outright)
        # purely so existing info-dict/CSV consumers (ray_env_pool.py,
        # train_sar.py, eval_sar.py) don't need their own schema change.
        # Paper 2's replica (experiment ``p2_*``) restores its sensor: ``detection.sensor_mode = "optical"`` (paper 2's default; identical to thermal at
        # noon, where every paper-2 experiment ran). Absent = "thermal", so every other experiment is unchanged.
        self.sensor_mode = str(self.detection_cfg.get("sensor_mode", "thermal"))
        if self.sensor_mode not in ("thermal", "optical"):
            raise ValueError(f"detection.sensor_mode must be 'thermal' or 'optical', not {self.sensor_mode!r}")
        # Per-episode effective tp/fp after TOD + sensor scaling.
        # Initialised to base values; updated each reset() by _compute_sensor_tod().
        self._effective_tp: float = self.base_tp
        self._effective_fp: float = self.fp_rate
        self.discovery_threshold = float(self.detection_cfg.get("discovery_threshold", 0.50))  # Bayesian > 50 %
        # Fix 1: Gaussian LKP seeding — belief initialised from each victim's
        # last-known position (spawn point) using a Gaussian kernel.
        # σ calibrated to Koester 2008 ISRID 50th-percentile find distance (~750 m).
        # Peak must stay below discovery_threshold=0.50 so the prior alone
        # cannot trigger discovery; sensor confirmation (obs_positive) is required.
        self.lkp_sigma_m = float(self.detection_cfg.get("lkp_sigma_m", 750.0))
        # lkp_peak must be strictly below discovery_threshold (0.50) so the prior
        # alone — or a single weak sensor hit at the sensing boundary — cannot
        # trigger discovery.  Safe upper bound: fp / (tp_edge + fp) where
        # tp_edge = base_tp * exp(-2) ≈ 0.131.  → p_max ≈ 0.132.
        # 0.10 is chosen: 5× above flat prior (0.02) for meaningful search
        # guidance while ensuring no edge-discovery for any realistic channel.
        self.lkp_peak = float(self.detection_cfg.get("lkp_peak", 0.10))
        # lkp_offset_m: distance between the prior's centre and the TRUE
        # victim position (random direction per episode). 0 = the prior is
        # centred exactly on the truth, which no real "last known position"
        # ever is -- deployment has either no prior (flat belief) or an
        # approximate one. Used by ppo/eval_sar.py --stress to measure that
        # gap, and as a randomization knob for retraining against it.
        self.lkp_offset_m = float(self.detection_cfg.get("lkp_offset_m", 0.0))
        # The flat part of the prior every cell starts from (paper 2: 0.02, under the LKP Gaussian's 0.10 peak). v7 (2026-11-27): 0.001, the
        # belief's floor, so the prior is the Gaussian the person is drawn from (victims.placement = "lkp_gaussian").
        self.belief_floor = float(self.detection_cfg.get("belief_floor", 0.02))
        # Periodic belief diffusion: NOT modeling victim movement (the target
        # is static) -- without it, belief spikes to ~1.0 at the first
        # detection and the policy stops sweeping the rest of the map (a
        # measured coverage regression).  Smoothing keeps the info-gain
        # gradient alive elsewhere on the grid, matching the real SAR
        # requirement to keep searching for secondary casualties / hazards
        # after the first confirmed find (IAMSAR Vol II, cited in the class
        # docstring) rather than fixating on the one found cell.
        self.belief_diffuse_sigma = float(self.detection_cfg.get("belief_diffuse_sigma", 0.5))
        self.belief_diffuse_interval = int(self.detection_cfg.get("belief_diffuse_interval", 30))
        self.discovery_bonus = float(self.reward_cfg.get("discovery_bonus", 20.0))
        self.exploration_coef = float(self.reward_cfg.get("exploration_coef", 0.15))
        self.step_cost = float(self.reward_cfg.get("step_cost", 0.01))
        self.terminal_mse_coef = float(self.reward_cfg.get("terminal_mse_coef", 15.0))
        # Near-threshold confirmation bonus (2026-07-06): discovery requires a
        # single-step conjunction (in-range AND a positive sensor draw AND
        # posterior >= discovery_threshold) -- a cell can sit just under
        # threshold for many steps with no reward signal telling the policy
        # "stay here, one more good look confirms this." info_gain_coef
        # rewards ANY belief change anywhere (positive or negative, any
        # cell), which is too diffuse to specifically encourage grinding out
        # a near-confirmed victim. This adds a small dense bonus proportional
        # to the posterior of any currently-sensed, actually-victim-occupied
        # cell that has NOT yet crossed the threshold -- it grows as belief
        # approaches 0.5 and disappears the instant discovery_bonus (20.0,
        # ~5-10x larger) fires instead, so it can only ever nudge the policy
        # toward finishing a near-confirmed find, never substitute for one.
        # Default 0.0 (opt-in per experiment) preserves existing reward
        # numerics for every experiment that doesn't set it explicitly.
        # Re-derived per-episode/per-transition in set_lte_severity() exactly
        # like info_gain_coef below (same reasoning: under harsh/extreme,
        # tp_eff can fall to or below fp_rate, so a "near-threshold" posterior
        # there is more likely a false-positive artifact than a real near-find
        # and should not be encouraged).
        self._base_near_threshold_bonus_coef = float(
            self.reward_cfg.get("near_threshold_bonus_coef", 0.0)
        )
        self.near_threshold_bonus_coef = self._base_near_threshold_bonus_coef
        self.detailed_step_logging = bool(self.training_cfg.get("detailed_step_logging", True))
        # Training-lite mode skips per-step diagnostic accumulation that the
        # PPO loss does not consume: belief_snapshots, lte_step_rows and
        # flight_step_rows.  This gives ~1.4x speedup on the env hot path
        # without changing learning dynamics.  Default False (back-compat).
        self.training_lite = bool(self.training_cfg.get("training_lite", False))
        self.pid_kp = 0.7
        self.pid_ki = 0.05
        self.pid_kd = 0.12
        self.action_hold_steps = int(self.controller_cfg.get("action_hold_steps", 1))
        self.arrival_radius_m = float(self.controller_cfg.get("arrival_radius_m", 60.0))

        # Battery realism: capacity in joules, drain per active step.  When
        # battery hits the low threshold the drone is forced to RTH (return-
        # to-home).  When fully depleted it stops moving and counts as a
        # mission failure for the agent.
        battery_cfg = dict(config.get("battery", {}))
        # Defaults MUST match config.py BASE_EXPERIMENT["battery"]
        # so any code path that instantiates the env without a full config
        # gets the same calibrated battery physics.  Calibration:
        #   max_drain = drain_per_step + drain_speed_coef = 0.0008/step
        #   Dead at:  capacity / max_drain = 1.0 / 0.0008 = 1250 steps (>1200 ep ✓)
        #   RTH at:  (capacity − low_threshold) / max_drain = 1000 steps
        self.battery_capacity_j = float(battery_cfg.get("capacity_j", 1.0))
        self.battery_drain_per_step = float(battery_cfg.get("drain_per_step", 0.0005))
        self.battery_drain_speed_coef = float(battery_cfg.get("drain_speed_coef", 0.0003))
        self.battery_low_threshold = float(battery_cfg.get("low_threshold", 0.20))
        # Home at world centre (0.50 × world_m) so drones can reach ANY corner
        # within the RTB battery budget.  Previous 0.05 corner home left the
        # top-right quadrant unreachable: dist(corner, home)=6364m requires
        # 318 RTB steps × 0.0008 drain = 0.254 > 0.20 low_threshold → crash.
        # Central home: max corner dist = sqrt(2)×2500 = 3536m → 177 RTB steps
        # × 0.0008 = 0.142 < 0.20 → all 4 corners safely reachable. ✓
        self.battery_home_xy = (
            float(battery_cfg.get("home_x_m", 0.50 * self.world_m)),
            float(battery_cfg.get("home_y_m", 0.50 * self.world_m)),
        )
        self.battery_dead_penalty = float(battery_cfg.get("dead_penalty", 8.0))

        # ── Low-battery return-to-home (RTH) + single-vehicle recharge ────
        # The single drone has a finite endurance per battery
        # (`battery_capacity_j` ↔ cruise minutes). When the remaining
        # endurance drops to rth_safety_factor × (time-to-home at v_max) plus
        # a fixed buffer, the env commands a return-to-home: the vehicle flies
        # back to the launch pad and lands (mirrors a real PX4 low-battery
        # RTL failsafe).
        #
        # recharge_enable (2026-07-05): after landing, the SAME vehicle can
        # recharge (battery swap or wall charge) and resume the SAME mission,
        # up to max_sorties times -- this is a real single-vehicle capability
        # (a real SAR operator swaps one drone's battery and re-launches it
        # repeatedly over a multi-hour search), NOT the multi-drone fleet-
        # rotation mechanic removed 2026-07-04 (that was a DIFFERENT drone
        # taking over while this one's still down; here it's the same
        # airframe, one at a time, sequentially). Added because the
        # single-sortie coverage ceiling is geometric, not policy-limited:
        # episode_steps x speed_mps bounds total flight distance, and a
        # single ~180-step sortie caps achievable coverage at ~65% even for
        # a perfect lawnmower sweep (see single_drone_px4_experiment's
        # episode_steps comment for the full derivation) -- multiple
        # sorties directly extend that budget. Off by default (BASE_
        # EXPERIMENT); single_drone_px4_experiment enables it.
        rth_cfg = dict(config.get("rth", {}))
        self.rth_safety_factor = float(rth_cfg.get("safety_factor", 1.3))
        # Absolute time buffer (seconds) added on top of the dynamic
        # safety_factor × t_to_home threshold -- guards against PID
        # transients on short final approach.
        self.rth_buffer_s = float(rth_cfg.get("buffer_s", 5.0))
        self.recharge_enable = bool(rth_cfg.get("recharge_enable", False))
        # Recharge/turnaround time on the pad (seconds) -- 25s matches the
        # DJI Dock 2 autonomous battery-swap cycle used elsewhere in this
        # codebase's swap-latency calibration (see BASE_EXPERIMENT's
        # historical swap block, since removed).
        self.recharge_s = float(rth_cfg.get("recharge_s", 25.0))
        # Cap on total sorties per episode (the first flight counts as
        # sortie 1); effectively unlimited default so recharge_enable alone
        # doesn't silently cap anything.
        self.max_sorties = int(rth_cfg.get("max_sorties", 99))

        # ── Launch pad + initial sector base ─────────────────────────────
        # The drone takes off from and returns to the launch pad at
        # battery_home_xy, and targets an initial sector base on first launch
        # before the policy takes over routing.
        _pad = np.array([[self.battery_home_xy[0], self.battery_home_xy[1]]],
                        dtype=np.float32)
        self.home_xy_per_drone = np.repeat(_pad, self.n_drones, axis=0)
        if self.fleet_enabled:
            # Pads in a row along y (east), centred on the base.
            _off = (np.arange(self.n_drones) - (self.n_drones - 1) / 2.0) * self.pad_spacing_m
            self.home_xy_per_drone[:, 1] = np.clip(_pad[0, 1] + _off, 0.0, self.world_m)
        self.sector_base_xy = self._compute_sector_bases()

        # Victim survival window: victim becomes unreachable once the
        # simulated time exceeds its survival window.  Uses exponential
        # P_alive weighting on detection reward so partial credit is given
        # for late finds.
        victim_cfg = dict(config.get("victims", {}))
        self.victim_survival_min_s = float(victim_cfg.get("survival_min_s", 200.0))
        self.victim_survival_max_s = float(victim_cfg.get("survival_max_s", 800.0))
        # Where the person is. "uniform": anywhere in the world, the belief prior's centre lkp_offset_m from them (paper 3 up to v7).
        # "lkp_gaussian" (v7 search area, 2026-11-27): the world IS the planner's search area, centred on the last known position (LKP); the
        # person is drawn from the SAME Gaussian the prior assumes (sigma lkp_sigma_m per axis, ISRID-style), truncated to the area -- the
        # planner's prior is right on average and wrong in every single mission, and the area contains the person (its planning assumption).
        self.victim_placement = str(victim_cfg.get("placement", "uniform"))
        # True (paper 2): the person is lost for good when the survival window ends (window_end). False (v7, 2026-11-27): a person lost on land
        # survives a one-hour search (ISRID: survival over the first day is the rule), so they stay findable all mission; the window is kept as
        # the time constant of the find reward's urgency weight exp(-elapsed / survival_s).
        self.victim_dies = bool(victim_cfg.get("dies_at_window_end", True))
        self.victim_margin_m = float(victim_cfg.get("margin_m", 25.0))
        # "lkp_gaussian" only: how far the person's likely position has moved from the LKP, [lo, hi] m, in a direction drawn per incident (the way
        # they walked: a trail, a drainage, a phone ping). The planner knows it: the prior is centred there. [0, 0] = centred on the LKP.
        _tr = victim_cfg.get("travel_m", [0.0, 0.0])
        self.victim_travel_m = (float(_tr[0]), float(_tr[1]))
        self.prior_mean_xy = (0.5 * self.world_m, 0.5 * self.world_m)
        # ── Time of day ───────────────────────────────────────────────────
        # The victim is a single stationary heat source (see class docstring)
        # -- there is no mobility model left to configure.  Time-of-day is
        # still a per-episode input because it drives the SENSOR physics:
        # background ambient temperature swings with the diurnal cycle, which
        # changes thermal contrast against the fixed hand-warmer temperature
        # band (see _compute_sensor_tod()).
        #   "random"  -- uniform U[0, 1] per episode (full diurnal coverage
        #                across an evaluation batch).
        #   "fixed"   -- use time_of_day_fixed every episode.
        #   "diurnal" -- episode seed mod 24 / 24 (deterministic sweep).
        self.time_of_day_mode = str(victim_cfg.get("time_of_day_mode", "random"))
        self.time_of_day_fixed = float(victim_cfg.get("time_of_day_fixed", 0.5))
        # ── Victim mobility (restored 2026-11-22 for the paper-2 replica) ───
        # Paper 2's six Koester behaviours (env/victim_mobility.py), sampled per episode from ``behavior_probs``; ``enabled`` False (the default, and every kit
        # experiment) = static victims, bit-identical to before. Paper 2 keeps its time-of-day settings under victims.mobility, so they are read from there too.
        mobility_cfg = dict(victim_cfg.get("mobility", {}))
        self.mobility_enabled = bool(mobility_cfg.get("enabled", False))
        self.mobility_behavior_probs = dict(mobility_cfg.get("behavior_probs", DEFAULT_BEHAVIOR_PROBS))
        self.mobility_speeds_mps = dict(mobility_cfg.get("speeds_mps", {})) or None
        self.mobility_n_linear_features = int(mobility_cfg.get("n_linear_features", 4))
        if "time_of_day_mode" in mobility_cfg:
            self.time_of_day_mode = str(mobility_cfg["time_of_day_mode"])
        if "time_of_day_fixed" in mobility_cfg:
            self.time_of_day_fixed = float(mobility_cfg["time_of_day_fixed"])
        self.victim_lost_penalty = float(self.reward_cfg.get("lost_penalty", 6.0))
        # Base (config) info_gain_coef; self.info_gain_coef itself is
        # re-derived per-episode (and on mid-episode transitions) in
        # set_lte_severity() below -- see that method for why.
        self._base_info_gain_coef = float(self.reward_cfg.get("info_gain_coef", 6.0))
        self.info_gain_coef = self._base_info_gain_coef
        # Terminal coverage bonus: reward proportional to fraction of map covered
        # at episode end.  This creates a direct end-of-episode gradient for
        # systematic coverage rather than victim-cluster loitering.  Default 0
        # preserves backward compat; set in experiment config to enable.
        self.coverage_terminal_coef = float(self.reward_cfg.get("coverage_terminal_coef", 0.0))
        # LTE-quality dense reward: per-step bonus proportional to mean
        # eta_conf across drones.  This makes link quality a first-class
        # reward signal so that ideal channel conditions consistently
        # outperform degraded ones (otherwise ~95% of episode reward comes
        # from LTE-independent coverage/exploration and LTE differences are
        # lost in noise).  At coef=0.4: ideal mean_eta≈0.91 contributes
        # +437/episode; rural_extreme mean_eta≈0.08 contributes +38/episode
        # — a ~400 reward gap that cleanly separates experiments.
        self.lte_quality_coef = float(self.reward_cfg.get("lte_quality_coef", 0.0))
        # Anti-revisit penalty: penalises each drone that steps into an already-
        # visited cell.  Combined with the visited map in obs, this creates a
        # direct per-step gradient for avoiding previously-scanned cells.
        # With gamma=0.997 (eff_horizon=333 steps), this dense per-step signal
        # finally makes systematic coverage learnable.
        self.revisit_penalty_coef = float(self.reward_cfg.get("revisit_penalty_coef", 0.0))
        self.dispersion_coef = float(self.reward_cfg.get("dispersion_coef", 0.0))     # paper 2: 0.08 (restored for the replica); 0 = off
        # v7 dense search reward (2026-11-27): coverage_dense_coef x the fraction of the search area newly imaged this step (the coverage
        # terminal bonus paid as it is earned), and pos_coef x the prior probability searched out this step (search theory's probability of
        # success: the belief mass the Koopman update removed, over the mass at the start). 0 = off (every older experiment).
        self.coverage_dense_coef = float(self.reward_cfg.get("coverage_dense_coef", 0.0))
        self.pos_coef = float(self.reward_cfg.get("pos_coef", 0.0))
        # Potential-based shaping of the v7 search reward (env/v7_sensing.V7Sensing.potential): + gamma * phi(s') - phi(s), with the agent's gamma.
        self.potential_shaping = bool(self.reward_cfg.get("potential_shaping", False))
        self.shaping_gamma = float(dict(config.get("training", {})).get("gamma", 0.997))
        self._phi = 0.0

        # Coverage footprint: the drone marks all cells whose centre lies
        # within `coverage_radius_m` of its position as "visited" each step.
        # Default 0 preserves legacy single-cell behaviour.  V10 (May 2026):
        # set to >=cell_m to make 100% coverage geometrically achievable —
        # without this, a fixed number of steps can only touch a fraction of
        # the obs grid (random-walk birthday ceiling).
        # At 200m radius with 200m cells, footprint = 5 cells per step
        # (centre + 4 NSEW), giving cumulative cell-touches per episode that
        # vastly exceed the 625 unique cells so PPO can converge cleanly
        # toward 100% coverage.
        self.coverage_radius_m = float(self.detection_cfg.get("coverage_radius_m", 300.0))  # 300 m footprint radius
        # False (default, every legacy config): "covered" is altitude-independent
        # -- coverage_radius_m at every level. True: a cell counts as covered
        # when it falls inside the sensing footprint at the drone's CURRENT
        # altitude (env.detection_core.sensing_footprints; never below
        # coverage_radius_m), so the coverage reward and the coverage metric
        # credit the area a drone actually looks at. See _build_sensor_geometry.
        self.coverage_follows_footprint = bool(self.detection_cfg.get("coverage_follows_footprint", False))
        if self.coverage_radius_m > 0.0:
            r_cells = int(math.ceil(self.coverage_radius_m / float(self.cell_m)))
            r2 = self.coverage_radius_m * self.coverage_radius_m
            offsets = []
            for ddx in range(-r_cells, r_cells + 1):
                for ddy in range(-r_cells, r_cells + 1):
                    if (ddx * self.cell_m) ** 2 + (ddy * self.cell_m) ** 2 <= r2:
                        offsets.append((ddx, ddy))
            self._cov_offsets = np.array(offsets, dtype=np.int32) if offsets else np.zeros((1, 2), dtype=np.int32)
        else:
            self._cov_offsets = np.zeros((1, 2), dtype=np.int32)  # single cell only

        # Precompute square-grid cell offsets for the sensing circle.
        # Per-step actual circle is enforced by continuous drone-to-cell-centre
        # distance filtering inside the detection loop (Fix 2, Fix 4).
        _r_sense = int(math.ceil(self.sensing_radius_m / float(self.cell_m)))
        self._sense_offsets = np.array(
            [
                (ddx, ddy)
                for ddx in range(-_r_sense, _r_sense + 1)
                for ddy in range(-_r_sense, _r_sense + 1)
            ],
            dtype=np.int32,
        )

        self.seed_layout = int(config.get("seed_victim_layout", 20260430))
        self.global_rng = np.random.default_rng(self.seed_layout)

        self.forest_density = self._make_forest_density_map(self.seed_layout + 77)
        # Elevation field feeds two things below: forest-treeline correlation
        # and the slope-occlusion map used by the sensor's POD model.
        self.elevation = make_elevation_map(self.grid_n, self.seed_layout + 131)
        # Forest-elevation correlation: reduce canopy density above ~70% normalised
        # elevation (alpine treeline effect).  High-elevation cells are largely
        # open rock/snow; forested terrain concentrates in valleys and mid-slopes.
        # Formula: density *= (1 - 0.65 * clip((elev - 0.70) / 0.30, 0, 1))
        # → no change below 0.70; reduces to 35% of original at elev = 1.0.
        # This matches empirical treeline observations (Körner 2012, Treeline Ecology).
        _above_treeline = np.clip((self.elevation - 0.70) / 0.30, 0.0, 1.0)
        self.forest_density = np.clip(
            self.forest_density * (1.0 - 0.65 * _above_treeline), 0.0, 1.0
        ).astype(np.float32)
        # ── Terrain slope map for POD occlusion ───────────────────────────
        # Slope magnitude per cell from the multi-octave elevation field.
        # Steep terrain creates shadow zones beneath a nadir-pointing thermal
        # sensor at 120 m AGL: a fraction of the cell's area is occluded by
        # the hillside itself (Waharte & Trigoni 2010, ICRA).
        #
        # np.gradient returns per-cell Δelevation; elevation is normalized
        # 0–1 across the grid.  Dividing by 0.5 normalises so that the
        # empirical maximum realistic slope (50% rise over one 200 m cell,
        # ≈27°) maps to occlusion_factor=1.0.  The 40% max attenuation cap
        # reflects that even at 45° the drone sensor still illuminates most
        # of the slope face (Koopman 1980, Search and Screening).
        #
        #   pod_slope_factor = 1 − 0.40 × min(slope / 0.5, 1.0)
        #   Flat terrain (slope=0):     factor = 1.00 (no attenuation)
        #   Moderate slope (slope=0.1): factor = 0.92
        #   Steep slope (slope=0.3):    factor = 0.76
        #   Max slope (slope≥0.5):      factor = 0.60
        _grad_x, _grad_y = np.gradient(self.elevation)
        self.slope_map = np.clip(
            np.sqrt(_grad_x ** 2 + _grad_y ** 2) / 0.5, 0.0, 1.0
        ).astype(np.float32)
        # Site override: the synthetic canopy/slope maps model wilderness
        # terrain. An open field has neither -- left on, they would silently
        # attenuate a measured detector card's recall by ~40 % (mean canopy
        # ~0.55 x 0.7). Multipliers, default 1.0 = unchanged.
        _terrain_cfg = dict(config.get("terrain") or {})
        self.forest_density = (self.forest_density * float(_terrain_cfg.get("canopy_scale", 1.0))).astype(np.float32)
        self.slope_map = (self.slope_map * float(_terrain_cfg.get("slope_scale", 1.0))).astype(np.float32)

        self.victims = self._make_victims(self.seed_layout + 11)
        self.victim_xy = np.array([[v["x"], v["y"]] for v in self.victims], dtype=np.float32)
        self.victim_cell = np.array([self._xy_to_cell(v["x"], v["y"]) for v in self.victims], dtype=np.int32)
        self.victim_heatmap = self._victim_heatmap(self.victims)
        self.sensing_radius2 = self.sensing_radius_m * self.sensing_radius_m
        self.current_time_of_day: float = self.time_of_day_fixed
        # Paper 2's mobility model: built once, the episode's RNG, time of day and behaviour assignment are bound in reset(). Static (enabled False) it moves nothing.
        self.linear_features = make_linear_features(
            self.grid_n, self.mobility_n_linear_features, self.seed_layout + 197, elevation=self.elevation,
        )
        self.mobility = VictimMobilityModel(
            n_victims=self.n_victims,
            world_m=float(self.world_m),
            cell_m=float(self.cell_m),
            forest_density=self.forest_density,
            elevation=self.elevation,
            linear_features=self.linear_features,
            slope_map=self.slope_map,
            behavior_probs=self.mobility_behavior_probs,
            speeds_mps=self.mobility_speeds_mps,
            rng=np.random.default_rng(self.seed_layout + 211),
            time_of_day=self.time_of_day_fixed,
            dt_s=self.dt_s,
            enabled=self.mobility_enabled,
        )

        # Decouple action grid from coverage grid: a small action grid (e.g.,
        # 10x10) gives the policy a tractable number of waypoint choices,
        # while the coverage / belief grid stays fine (cell_m).  Without this
        # decoupling the 40x40 action space had ~1600 logits/drone and PPO
        # could not produce meaningful gradients (entropy stayed at log(1600)
        # and discovery plateaued near random).
        self.action_grid_n = int(config.get("action_grid_n", 10))
        if self.action_grid_n < 2:
            self.action_grid_n = 2
        self.n_action_cells = self.action_grid_n * self.action_grid_n
        self.action_cell_m = self.world_m / float(self.action_grid_n)

        # ── Dynamic altitude ─────────────────────────────────────────────
        # Three discrete AGL levels (metres).  Level 0=low (detail scan),
        # Level 1=mid, Level 2=high (area sweep / RTH safety baseline).
        # Ordered ascending so index == terrain-safety floor index.
        self.n_alt_levels = int(config.get("n_alt_levels", 3))
        raw_levels = config.get("alt_levels_m", [40.0, 80.0, 120.0])
        self.alt_levels_m: List[float] = sorted([float(v) for v in raw_levels])
        # Cache as ndarray so step() can resolve drone-AGL altitudes with a
        # single np.take instead of a Python list-comprehension lookup per
        # step (~6 dict/list reads per env-step removed; ~3-5 % SPS uplift
        # at 256 parallel envs).
        self._alt_levels_m_np: np.ndarray = np.asarray(
            self.alt_levels_m, dtype=np.float32
        )
        self.alt_ref_m: float = float(self.alt_levels_m[-1])  # 120 m reference
        # Terrain safety: minimum AGL = base_margin + slope_bonus * slope_norm.
        # slope_map values in [0,1]; slope=1 corresponds to ~27° local gradient.
        # At slope=0: min_agl = 20 m  → 40 m level always safe on flat ground.
        # At slope=1: min_agl = 60 m  → 80 m level required on steep terrain.
        self.agl_safety_margin_m: float = float(config.get("agl_safety_margin_m", 20.0))
        self.slope_agl_bonus_m: float = float(config.get("slope_agl_bonus_m", 40.0))

        # Per-altitude detector profile: multipliers on base_tp / fp_rate, one
        # per alt_levels_m entry. A camera detector's recall falls and its
        # per-cell false-alarm rate changes with altitude (fewer pixels on
        # target, more ground per frame); detector/card.py measures this and
        # ppo.config.apply_detector_card writes it here. Default 1.0 at every
        # level = the original altitude-independent model.
        self.tp_alt_scale = altitude_profile(
            self.detection_cfg.get("tp_alt_scale"), len(self.alt_levels_m), "detection.tp_alt_scale")
        self.fp_alt_scale = altitude_profile(
            self.detection_cfg.get("fp_alt_scale"), len(self.alt_levels_m), "detection.fp_alt_scale")
        # Nominal values, restored before each episode's domain randomization
        # (see _apply_episode_randomization) so draws never compound.
        self._nominal = {
            "sensing_radius_m": self.sensing_radius_m,
            "coverage_radius_m": self.coverage_radius_m,
            "sensing_sigma_m": self.sensing_sigma_m,
            "lkp_sigma_m": self.lkp_sigma_m,
            "lkp_offset_m": self.lkp_offset_m,
            "max_speed_mps": self.max_speed_mps,
            "drain_per_step": self.battery_drain_per_step,
            "drain_speed_coef": self.battery_drain_speed_coef,
            "swap_s": self.swap_s,
        }
        self._footprint_scale = 1.0
        self._build_sensor_geometry()
        # Per-episode domain randomization over what differs between this
        # model and a real deployment (see _apply_episode_randomization).
        # Empty = off, the default for every experiment that doesn't set it.
        self.episode_dr_cfg: Dict[str, Any] = dict(config.get("episode_randomization") or {})
        _unknown = set(self.episode_dr_cfg) - set(EPISODE_DR_KEYS)
        if _unknown:
            raise ValueError(f"unknown episode_randomization keys {sorted(_unknown)}; allowed: {EPISODE_DR_KEYS}")
        self.episode_dr: Dict[str, float] = {}

        # Per-drone altitude level index (0=low, 1=mid, 2=high).  Initialised
        # to the highest level (terrain-safe default) in reset().
        self.drone_alt: np.ndarray = np.full(self.n_drones, self.n_alt_levels - 1, dtype=np.int32)

        # Observation layout:
        #   [0 : n_cells]            — Bayesian belief map (victim probability per cell)
        #   [n_cells : 2*n_cells]    — visited map (1.0 if cell visited this episode, else 0.0)
        #                              This gives the policy a direct anti-revisit signal,
        #                              enabling systematic lawnmower coverage.  Without it
        #                              the agent must infer visitation from the belief map,
        #                              making systematic coverage very hard to learn.
        #   [2*n_cells : 2*n_cells + n_drones*7]  — per-drone kinematics (x,y,z,yaw,speed,battery,is_rth)
        #                              z now DYNAMIC (40/80/120 m AGL), not constant 0.6.
        #   [+ n_drones]             — per-drone eta_conf (LTE link quality, 0–1)
        #   [last 7]                 — global features (step%, coverage%, disc%, belief_mean,
        #                              lost_frac, min_battery, mean_eta_conf)
        #   [fleet only, appended]   — per drone: target x/y, is_returning,
        #                              on_ground, ground-time-left; then swap-queue
        #                              length and spare packs left (FLEET_OBS_*).
        obs_size = self.n_cells * 2 + self.n_drones * 8 + 7
        if self.fleet_enabled:
            obs_size += self.n_drones * FLEET_OBS_PER_DRONE + FLEET_OBS_GLOBAL
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_size,), dtype=np.float32)
        # Action space: first n_drones indices are waypoint cells; next n_drones
        # are altitude level indices.  Layout: [wp_0..wp_N, alt_0..alt_N].
        # Fleet + voluntary_swap: waypoint index n_action_cells = "come back
        # and swap batteries now" (see _fleet_control_step).
        self.swap_action = self.n_action_cells if self.voluntary_swap else -1
        _wp_n = self.n_action_cells + (1 if self.voluntary_swap else 0)
        self.action_space = spaces.MultiDiscrete(
            [_wp_n] * self.n_drones + [self.n_alt_levels] * self.n_drones
        )

        # LTE eNodeB tower positions, configurable from "lte_towers" in config.
        # Each entry is [x_frac, y_frac] as a fraction of world_m.
        # Default: 2 towers at left/right mid-span — equal 2795 m max corner
        # distance for a 5 km world (see config.py for geometry proof).
        _tower_fracs = config.get("lte_towers", [[0.25, 0.50], [0.75, 0.50]])
        self.towers_xy = np.array(
            [[fx * self.world_m, fy * self.world_m] for fx, fy in _tower_fracs],
            dtype=np.float32,
        )

        self.step_idx = 0
        self.ep_rng = np.random.default_rng(self.seed_layout)
        self.drones: List[DroneState] = []
        self.targets: np.ndarray = np.zeros((self.n_drones, 2), dtype=np.float32)
        self.target_hold_remaining: np.ndarray = np.zeros(self.n_drones, dtype=np.int32)
        self.scripted_targets: Optional[np.ndarray] = None   # (n, 2) xy the SCRIPTED lawnmower commands (see _target_xy); None = every controller picks action-grid cells
        self.pid_int: np.ndarray = np.zeros((self.n_drones, 2), dtype=np.float32)
        self.pid_prev_err: np.ndarray = np.zeros((self.n_drones, 2), dtype=np.float32)
        # Drone mode: 0=ACTIVE (searching), 1=RTH (returning home on low
        # battery), 2=RECHARGING (landed, waiting to resume -- only reached
        # when recharge_enable).
        self.drone_mode: np.ndarray = np.zeros(self.n_drones, dtype=np.int32)
        self.steps_in_rth: np.ndarray = np.zeros(self.n_drones, dtype=np.int32)
        self.recharge_countdown: np.ndarray = np.zeros(self.n_drones, dtype=np.int32)
        self.sortie_count: np.ndarray = np.ones(self.n_drones, dtype=np.int32)
        self._swapping = np.zeros(self.n_drones, dtype=bool)
        self._takeoff_left = np.zeros(self.n_drones, dtype=np.int32)
        self._fault_return = np.zeros(self.n_drones, dtype=bool)
        self._guard_held_steps = np.zeros(self.n_drones, dtype=np.int32)
        self._landing_left = np.zeros(self.n_drones, dtype=np.int32)
        self._swap_queue: List[int] = []
        self._spares_left = self.spare_batteries
        # This episode's charged spares (episode_randomization.spare_batteries
        # draws it; the observation still normalizes by spare_batteries).
        self._episode_spares = self.spare_batteries
        self._crashed = np.zeros(self.n_drones, dtype=bool)
        self._fleet_stats: Dict[str, int] = {}
        self._covered_by = None
        self._tilt_rng = None
        self.visited = np.zeros((self.grid_n, self.grid_n), dtype=np.int32)
        # V10: footprint-coverage map.  Distinct from `visited` (centre cell
        # only) so the dense reward signal stays calibrated to V9, while the
        # coverage metric and obs visited-map reflect sensor footprint.
        self.covered = np.zeros((self.grid_n, self.grid_n), dtype=np.int32)
        self.belief = np.full((self.grid_n, self.grid_n), self.belief_floor, dtype=np.float32)
        self.discovered = np.zeros(self.n_victims, dtype=np.int32)

        self.flight_step_rows: List[Dict[str, Any]] = []
        self.belief_snapshots: List[Dict[str, Any]] = []
        self.lte_step_rows: List[Dict[str, Any]] = []
        # Per-step victim/TOD/sensor trajectory (one row per victim per step),
        # captured only under detailed_step_logging.  Victim position is
        # constant (static target); this is what makes TOD-driven effective_tp/
        # effective_fp drift over the episode visible in the logged CSV.
        self.victim_step_rows: List[Dict[str, Any]] = []
        self.lte_running_sum: Dict[str, float] = {}
        self.lte_running_count: int = 0
        # Per-drone last-step eta_conf (LTE link quality), exposed in obs.
        self.last_eta_per_drone: np.ndarray = np.full(self.n_drones, 0.5, dtype=np.float32)
        # Per-drone previous serving-tower index for handover detection.
        # Initialised to -1 (sentinel = "no prior association") so the first
        # call to _sample_lte_metrics_batch never fires a spurious HO event.
        self._prev_tower_idx: np.ndarray = np.full(self.n_drones, -1, dtype=np.int32)
        # config["link"] (paper 3, env/lte_link.py): the drones' reports and commands as ns-3 LENA packets under one of paper 1's protocols.
        # {"tier": ..., "arm": none|observation|action|both|fec_*, "source": bank|live}. A lost report = no evidence that second and the controller
        # keeps the drone's last received report; a lost command = the drone keeps its previous waypoint. Supersedes the analytic eta path.
        _lk = config.get("link")
        # config["link"]["model"] == "v7" (docs/paper3_v7_plan.md): camera frames, MAVLink and commands over the realistic network, evidence applied
        # when each frame is delivered (env/v7_sensing.py); it replaces this environment's own sensing and the paper 3 report link.
        self._v7 = V7Sensing(self, config) if (_lk and _lk.get("model") == "v7") else None
        self._link = make_link(str(_lk["tier"]), _lk.get("arm"), self.n_drones, str(_lk.get("source", "bank")), str(_lk.get("split", "train"))) if (_lk and self._v7 is None) else None
        self._lstep: "LinkStep | None" = None
        self._rep = np.zeros((self.n_drones, 7), dtype=np.float32)     # the controller's view of each drone: its last received report (obs slots 0-6)
        self._rep_ema = np.ones(self.n_drones, dtype=np.float32)        # report delivery the controller measures (10 s EMA): the policy's link slot
        self._net = np.zeros(10, dtype=np.float64)                      # reports sent / ok / latency sum / packets; commands used / ok / packets; ...
        self._first_find_s = -1.0
        self._cov_at: Dict[int, float] = {}

        # ── Hot-path scratch buffers (SPS optimisation, May 2026) ────────
        # Pre-allocated once and reused on every step() to avoid
        # ~3 numpy allocations per env-step (drones_xy/z arrays + LTE
        # metric Nx11 buffer rebuild from list-of-dicts).  Numerics are
        # identical to the prior allocation-per-step code path.
        self._drones_xy_buf: np.ndarray = np.empty((self.n_drones, 2), dtype=np.float32)
        self._drones_z_buf: np.ndarray = np.empty(self.n_drones, dtype=np.float32)
        # Per-metric arrays populated by _sample_lte_metrics_batch; consumed
        # in step() to compute lte_mean WITHOUT iterating the list-of-dicts.
        # Order matches _LTE_METRIC_KEYS below.
        self._last_lte_means: Dict[str, float] = {
            k: 0.0 for k in _LTE_METRIC_KEYS
        }
        self._last_lte_eta_arr: np.ndarray = np.full(
            self.n_drones, 0.5, dtype=np.float32
        )
        self._last_lte_eta_obs_arr: np.ndarray = np.full(self.n_drones, 0.5, dtype=np.float32)

        # ── Network-aware curriculum: per-episode LTE severity sampling ──
        # When config carries an "lte_curriculum" block (broadcast by
        # CurriculumScheduler.pool_overrides()), reset() samples this
        # episode's LTE severity from the stage's distribution and may
        # schedule a single mid-episode transition to a second sampled tier
        # -- training the policy to react to a link that degrades/recovers
        # in flight. Without that block the env uses the static config["lte"]
        # exactly as before. current_lte_severity is exposed for logging.
        self.current_lte_severity: str = "static"
        self._pending_lte_transition: "tuple[int, str] | None" = None

    # Severities under which the Bayesian belief update is only marginally
    # informative (harsh: tp_eff/fp ratio ~3.6x; extreme: tp_eff < fp_rate,
    # i.e. paradoxical) -- the info-gain-seeking reward term is noise/
    # actively misleading at best under these, not a useful shaping signal.
    _INFO_GAIN_SUPPRESSED_SEVERITIES = ("lte_harsh", "lte_extreme")

    def set_lte_severity(self, severity_name: str) -> None:
        """Apply a named LTE severity tier to this env for subsequent steps.

        Base (analytical) implementation: overwrite the channel knobs in
        config["lte"] from LTE_SEVERITY_OVERRIDES, which _sample_lte_metrics_
        batch() reads fresh each step. The PX4/ns-3 subclass overrides this
        to ALSO reconfigure the real ns-3 daemon. Used both for per-episode
        severity selection (at reset) and mid-episode transitions (in step).

        Also re-derives self.info_gain_coef for the new severity (zeroed
        under harsh/extreme, restored otherwise). This used to be a
        per-EXPERIMENT override (a harsh-only experiment's reward config
        simply had info_gain_coef=0.0 baked in) before severity became a
        per-episode curriculum draw; lost as dead-code collateral in the
        2026-07-04 d3/d6 matrix removal (the override lived in the same
        builder function). Restored here 2026-07-05, now per-episode (and
        per mid-episode transition, since set_lte_severity is called for
        both) instead of per-experiment -- without it, harsh/extreme-drawn
        episodes fed a confounded/actively-misleading info-gain gradient
        into every PPO update alongside ideal/mild episodes' clean one.
        """
        from ppo.config import LTE_SEVERITY_OVERRIDES, deep_merge

        overrides = LTE_SEVERITY_OVERRIDES.get(severity_name)
        if overrides is None:
            raise KeyError(f"unknown LTE severity {severity_name!r}")
        self.config = deep_merge(dict(self.config), {"lte": dict(overrides)})
        self.current_lte_severity = severity_name
        _suppressed = severity_name in self._INFO_GAIN_SUPPRESSED_SEVERITIES
        self.info_gain_coef = 0.0 if _suppressed else self._base_info_gain_coef
        self.near_threshold_bonus_coef = (
            0.0 if _suppressed else self._base_near_threshold_bonus_coef
        )

    def _sample_episode_lte(self) -> None:
        """At reset: if an lte_curriculum distribution is configured, sample
        this episode's starting severity (and an optional mid-episode
        transition) and apply the start tier. No-op when no curriculum block
        is present (the static config["lte"] is used unchanged).
        """
        self._sample_episode_tier()

    def _sample_episode_tier(self) -> "Tuple[List[str], np.ndarray] | None":
        self._pending_lte_transition = None
        curriculum = self.config.get("lte_curriculum")
        if not curriculum:
            self.current_lte_severity = "static"
            return None
        weights = curriculum.get("severity_weights") or {}
        if not weights:
            self.current_lte_severity = "static"
            return None
        names = list(weights.keys())
        probs = np.array([max(float(weights[n]), 0.0) for n in names], dtype=np.float64)
        total = probs.sum()
        if total <= 0.0:
            self.current_lte_severity = "static"
            return None
        probs /= total
        start = str(self.ep_rng.choice(names, p=probs))
        self.set_lte_severity(start)

        # Optionally schedule one mid-episode transition to a second draw.
        transition_prob = float(curriculum.get("within_episode_transition_prob", 0.0))
        if len(names) > 1 and self.ep_rng.random() < transition_prob:
            target = str(self.ep_rng.choice(names, p=probs))
            # Fire somewhere in the middle 40% of the episode so both the
            # pre- and post-transition regimes get meaningful airtime.
            lo = int(0.3 * self.episode_steps)
            hi = max(lo + 1, int(0.7 * self.episode_steps))
            step_at = int(self.ep_rng.integers(lo, hi))
            self._pending_lte_transition = (step_at, target)
        return names, probs

    def _maybe_apply_lte_transition(self) -> None:
        """In step(): apply a scheduled mid-episode severity change once the
        episode reaches its transition step."""
        if self._pending_lte_transition is None:
            return
        step_at, target = self._pending_lte_transition[0], self._pending_lte_transition[1]
        if self.step_idx >= step_at:
            self.set_lte_severity(target)
            self._pending_lte_transition = None

    def _make_forest_density_map(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        coarse = rng.uniform(0.15, 0.95, size=(8, 8)).astype(np.float32)
        reps = max(self.grid_n // 8, 1)
        dense = np.repeat(np.repeat(coarse, reps, axis=0), reps, axis=1)
        # Pad-edge if the 8×reps tiling falls short of grid_n (e.g. 8×3=24<25).
        if dense.shape[0] < self.grid_n:
            pad = self.grid_n - dense.shape[0]
            dense = np.pad(dense, ((0, pad), (0, pad)), mode="edge")
        dense = dense[: self.grid_n, : self.grid_n]
        for _ in range(2):
            dense = (
                0.4 * dense
                + 0.15 * np.roll(dense, 1, axis=0)
                + 0.15 * np.roll(dense, -1, axis=0)
                + 0.15 * np.roll(dense, 1, axis=1)
                + 0.15 * np.roll(dense, -1, axis=1)
            )
        return np.clip(dense, 0.0, 1.0)

    def _make_victims(self, seed: int) -> List[Dict[str, float]]:
        rng = np.random.default_rng(seed)
        victims: List[Dict[str, float]] = []
        for vid in range(self.n_victims):
            if self.victim_placement == "lkp_gaussian":
                c, sig, m = 0.5 * self.world_m, max(float(self.lkp_sigma_m), 1.0), self.victim_margin_m
                _d = float(rng.uniform(*self.victim_travel_m)) if self.victim_travel_m[1] > 0.0 else 0.0
                _th = float(rng.uniform(0.0, 2.0 * math.pi))
                mx, my = c + _d * math.cos(_th), c + _d * math.sin(_th)
                if vid == 0:
                    self.prior_mean_xy = (mx, my)
                for _ in range(1000):
                    x, y = mx + sig * float(rng.standard_normal()), my + sig * float(rng.standard_normal())
                    if m <= x <= self.world_m - m and m <= y <= self.world_m - m:
                        break
                else:
                    x, y = mx, my
            else:
                x = float(rng.uniform(0.0, self.world_m))
                y = float(rng.uniform(0.0, self.world_m))
            survival_s = float(rng.uniform(self.victim_survival_min_s, self.victim_survival_max_s))
            window_start = float(rng.uniform(0.0, 60.0))
            victims.append(
                {
                    "id": float(vid),
                    "x": x,
                    "y": y,
                    "survival_s": survival_s,
                    "window_start": window_start,
                    "window_end": window_start + survival_s,
                }
            )
        return victims

    def _victim_heatmap(self, victims: List[Dict[str, float]]) -> np.ndarray:
        heat = np.zeros((self.grid_n, self.grid_n), dtype=np.float32)
        for victim in victims:
            gx, gy = self._xy_to_cell(victim["x"], victim["y"])
            heat[gx, gy] = 1.0
        return heat

    def _xy_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        # Hot path: avoid np.clip (Python-side overhead is large for scalars).
        gn = self.grid_n - 1
        cm = self.cell_m
        gx = int(x // cm)
        if gx < 0:
            gx = 0
        elif gx > gn:
            gx = gn
        gy = int(y // cm)
        if gy < 0:
            gy = 0
        elif gy > gn:
            gy = gn
        return gx, gy

    def _cell_to_xy(self, idx: int) -> Tuple[float, float]:
        gx = idx // self.grid_n
        gy = idx % self.grid_n
        return (gx + 0.5) * self.cell_m, (gy + 0.5) * self.cell_m

    def _action_to_xy(self, idx: int) -> Tuple[float, float]:
        """Map a discrete action index to a world (x, y) waypoint using the
        coarse action grid.  The action grid is decoupled from the coverage
        grid so the policy has a tractable number of choices."""
        idx = int(idx) % max(self.n_action_cells, 1)
        gx = idx // self.action_grid_n
        gy = idx % self.action_grid_n
        return (gx + 0.5) * self.action_cell_m, (gy + 0.5) * self.action_cell_m

    def _command_arrives(self, i: int) -> bool:
        """Does the waypoint command to drone ``i`` reach it (the action path, paper 1's four protocols)? One packet; with ``command_retx`` the ground
        sends it again when no ACK returns (one RTO, ~0.1-0.3 s: below the 1 s step, so inside it), each attempt lost independently with the tier's
        command_loss. Always True when the path is ideal (the default). Counts the commands, the retries and the commands lost for good."""
        if self._v7 is not None:
            ok = self._v7.command(i)
            self._fleet_stats["commands"] += 1
            if not ok and self._v7.pending_cmd[i] is None:
                self._fleet_stats["commands_lost"] += 1
            return ok
        if self._link is not None:
            st = self._lstep
            self._fleet_stats["commands"] += 1
            self._fleet_stats["command_retries"] += int(max(int(st.cmd_tx[i]) - 1 - int(self._link.protocol.fec if hasattr(self._link, "protocol") else 0), 0))
            self._net[4] += 1.0
            self._net[6] += float(st.cmd_tx[i])
            if bool(st.cmd_ok[i]):
                self._net[5] += 1.0
                self._net[7] += float(st.cmd_lat_ms[i])
                return True
            self._fleet_stats["commands_lost"] += 1
            return False
        return True

    def _target_xy(self, i: int, idx: int) -> Tuple[float, float]:
        """The waypoint drone ``i`` flies to when it takes a new command: the action grid's cell ``idx``, or -- for a SCRIPTED controller only
        (``scripted_targets``, set by ppo.eval_sar.LawnmowerBaseline) -- the controller's own point. The policy's path never sets it (None)."""
        if self.scripted_targets is not None:
            return float(self.scripted_targets[i, 0]), float(self.scripted_targets[i, 1])
        if self._v7 is not None:
            return self._v7.target(i, idx)          # v7: the cell is SEARCHED (its sweep is uploaded and flown onboard), env/v7_sensing.py
        return self._action_to_xy(idx)

    def _compute_sector_bases(self) -> np.ndarray:
        """Initial search-sector centre the drone flies to from the launch pad
        at episode start, before the policy takes over routing. Placed at the
        centre of the operational area."""
        homes = np.zeros((self.n_drones, 2), dtype=np.float32)
        homes[:, 0] = 0.5 * self.world_m
        homes[:, 1] = (np.arange(self.n_drones) + 0.5) / self.n_drones * self.world_m
        return homes

    def _reset_drones(self) -> List[DroneState]:
        # The drone spawns at the launch pad (battery_home_xy) with a full
        # battery and immediately targets sector_base_xy[0] as its first
        # waypoint before beginning systematic coverage under policy control.
        # Paper 2's staggered launch (fleet.stagger_battery, IAMSAR Vol II 3.3 phase-offset model): slot i starts with the battery it would have had i stagger
        # intervals into a steady rotation, so the fleet does not return to the pad all at once at the end of the first sortie. T_field = endurance - the RTH
        # reserve at the worst-case corner; T_cycle = T_field + t_rth_worst + swap; stagger = T_cycle / N; floor 5 %. N=6: 1.00 .. 0.20 in steps of 0.16.
        battery0 = [self.battery_capacity_j] * self.n_drones
        if self.stagger_battery and self.n_drones > 1:
            _max_drain = self.battery_drain_per_step + self.battery_drain_speed_coef
            _endurance_s = (self.battery_capacity_j / max(_max_drain, 1e-9)) * self.dt_s
            _t_rth_worst = math.sqrt(2.0) * self.world_m / 2.0 / max(self.max_speed_mps, 1.0)
            _t_field = max(_endurance_s - self.rth_safety_factor * _t_rth_worst - self.rth_buffer_s, 60.0)
            _stagger_s = (_t_field + _t_rth_worst + self.swap_s) / self.n_drones
            battery0 = [max(self.battery_capacity_j - i * _stagger_s * (_max_drain / max(self.dt_s, 1e-9)), 0.05 * self.battery_capacity_j)
                        for i in range(self.n_drones)]
        drones: List[DroneState] = []
        for i in range(self.n_drones):
            pad_x = float(self.home_xy_per_drone[i, 0])
            pad_y = float(self.home_xy_per_drone[i, 1])
            drones.append(
                DroneState(
                    x=pad_x,
                    y=pad_y,
                    z=self.altitude_m,
                    yaw=0.0,
                    speed=0.0,
                    battery=float(battery0[i]),
                )
            )
        return drones

    def _apply_episode_randomization(self, seed: int) -> None:
        """Samples this episode's ``episode_randomization`` draw and applies
        it, starting from the nominal values each time. Each range key is a
        ``[lo, hi]`` uniform range (multipliers unless the name says metres);
        ``p_no_prior`` is the probability of a flat belief (deployment has no
        last-known position at all). The axes are the ones
        ``ppo/eval_sar.py --stress`` showed the policy is sensitive to, or
        that a field deployment can't pin down before flying:

          footprint_scale      sensing + coverage radius (uncalibrated lens,
                               altitude-hold error)
          tp_scale / fp_scale  detector recall / false-alarm rate vs the
                               measured detector card
          lkp_offset_m         prior centre vs the true target
          battery_drain_scale  real pack vs the drain model (wind, cold, age)
          speed_scale          achieved vs commanded cruise speed
          swap_time_scale      how long the person at the base takes per swap
          spare_batteries      charged spare packs at the base ([lo, hi]
                               integers, inclusive; capped at the config's
                               fleet.spare_batteries, the obs normalizer)
          p_nominal            probability that the episode is the NOMINAL world
                               instead (every axis above at its nominal value, a
                               perfect prior; spare packs as drawn): the release
                               gate's world, shown to the policy this often

        Own RNG stream (seed + 31): every other per-episode draw is identical
        with and without randomization, so episodes stay comparable.
        """
        nom = self._nominal
        dr = self.episode_dr_cfg
        rng = np.random.default_rng(int(seed) + 31)

        def draw(key: str, default: float = 1.0) -> float:
            lo, hi = (float(v) for v in dr.get(key, (default, default)))
            u = float(rng.random())  # always consumed: draw order never depends on which keys are set
            return lo + (hi - lo) * u

        fs = draw("footprint_scale")
        tp_s = draw("tp_scale")
        fp_s = draw("fp_scale")
        lkp_off = draw("lkp_offset_m", nom["lkp_offset_m"])
        no_prior = float(rng.random()) < float(dr.get("p_no_prior", 0.0))
        drain_s = draw("battery_drain_scale")
        speed_s = draw("speed_scale")
        swap_s = draw("swap_time_scale")  # drawn after the others: earlier draws keep their order
        spares_u = float(rng.random())
        nominal_u = float(rng.random())   # the last draw: every earlier one keeps its value with and without ``p_nominal``
        if nominal_u < float(dr.get("p_nominal", 0.0)):
            # This episode is the release gate's own world: the perfect prior, the nominal camera, detector, pack and speed. (Spare packs stay as drawn.)
            # v3's winners read 0.4 % hard separations in the realistic world and 3-5 % in that one (a perfect prior draws all three drones to the same
            # cells), which training had almost never shown them: the nominal world is the corner of every randomised range at once.
            fs = tp_s = fp_s = drain_s = speed_s = swap_s = 1.0
            lkp_off, no_prior = nom["lkp_offset_m"], False

        if fs != self._footprint_scale:
            self.sensing_radius_m = nom["sensing_radius_m"] * fs
            self.coverage_radius_m = nom["coverage_radius_m"] * fs
            self.sensing_sigma_m = nom["sensing_sigma_m"] * fs
            self._footprint_scale = fs
            self._build_sensor_geometry()
        self._dr_tp_scale, self._dr_fp_scale = tp_s, fp_s
        self.lkp_offset_m = lkp_off
        self.lkp_sigma_m = 0.0 if no_prior else nom["lkp_sigma_m"]
        self.battery_drain_per_step = nom["drain_per_step"] * drain_s
        self.battery_drain_speed_coef = nom["drain_speed_coef"] * drain_s
        self.max_speed_mps = nom["max_speed_mps"] * speed_s
        self.swap_s = nom["swap_s"] * swap_s
        self._episode_spares = self.spare_batteries
        if "spare_batteries" in dr and self.spare_batteries is not None:
            lo, hi = (int(v) for v in dr["spare_batteries"])
            lo, hi = max(lo, 0), min(hi, self.spare_batteries)
            self._episode_spares = min(lo + int(spares_u * (hi - lo + 1)), hi)
        self.episode_dr = {
            "footprint_scale": fs, "tp_scale": tp_s, "fp_scale": fp_s, "lkp_offset_m": lkp_off,
            "no_prior": float(no_prior), "battery_drain_scale": drain_s, "speed_scale": speed_s,
            "swap_time_scale": swap_s,
            "spare_batteries": float(-1 if self._episode_spares is None else self._episode_spares),
        }

    def _build_sensor_geometry(self) -> None:
        """Pre-compute per-altitude sensing/coverage offset arrays and radii
        from the current sensing/coverage radii. Cached so the hot-path
        step() lookup is O(1) list access -- no per-step radius or offset
        recomputation. Called at init and again whenever episode domain
        randomization changes the footprint."""
        self._sense_radius_per_alt: List[float] = []
        self._inv_2s2_per_alt: List[float] = []
        self._sense_offsets_per_alt: List[np.ndarray] = []
        self._cov_radius_per_alt: List[float] = []
        self._cov_offsets_per_alt: List[np.ndarray] = []
        _footprints = sensing_footprints(
            self.alt_levels_m, self.sensing_radius_m, self.coverage_radius_m, self.sensing_sigma_m)
        for _alt, (_sr, _sigma) in zip(self.alt_levels_m, _footprints):
            # Radius/sigma from env.detection_core.sensing_footprints (shared
            # with the deployed belief tracker): sensing radius scales
            # linearly with altitude (camera FoV geometry), floored at
            # coverage_radius_m -- coverage marks a cell "visually inspected"
            # (altitude-independent, see the cov_offsets comment below)
            # whenever the drone passes within coverage_radius_m of it, so
            # the sensing circle must never be smaller than that, or a cell
            # gets marked covered without ever having been a real detection
            # opportunity (backyard scale: 12*0.3=3.6m raw vs 6m coverage at
            # the lowest level). Sigma is re-derived from the (possibly
            # floored) radius so the half-normal falloff keeps its
            # sigma/radius ratio whether or not the floor kicked in.
            self._sense_radius_per_alt.append(_sr)
            self._inv_2s2_per_alt.append(1.0 / (2.0 * _sigma * _sigma))
            _r_cells = int(math.ceil(_sr / float(self.cell_m)))
            _sr2 = _sr * _sr
            _so = np.array(
                [(ddx, ddy)
                 for ddx in range(-_r_cells, _r_cells + 1)
                 for ddy in range(-_r_cells, _r_cells + 1)],
                dtype=np.int32,
            )
            self._sense_offsets_per_alt.append(_so)
            # Coverage footprint is ALTITUDE-INDEPENDENT: it tracks "area
            # visually inspected" by the drone's overflight, not its
            # instantaneous FoV resolution.  A drone flying at 40 m still
            # covers the same map cells beneath/around it as at 120 m — the
            # only difference is the per-cell pixel density (which affects
            # *detection* not *coverage*).  Letting cov_radius scale with
            # altitude was a regression: it punished coverage by ~50 % when
            # the (untrained) altitude head picked low altitudes, dropping
            # coverage from 94 %→50 % in the experiment this was found on.
            # Sensing radius stays altitude-scaled.
            #
            # coverage_follows_footprint (field configs, 2026-10-30): the
            # regression above was specific to the old 40-120 m configs, where
            # the LOW level's sensing radius was a fraction of the coverage
            # radius. Here _sr is already floored at coverage_radius_m
            # (sensing_footprints), so following it can only ADD covered area at
            # the higher levels and never shrinks it at the lowest. Without it
            # the coverage reward is blind to altitude: the field_fleet3 seed-42
            # policy flew one drone at 4 m (3.55 m footprint) next to two at 9 m
            # (5.89 m); forcing all three to 9 m lifted ideal-link discovery
            # 0.825 -> 0.900 at unchanged coverage.
            _cr = _sr if self.coverage_follows_footprint else self.coverage_radius_m
            self._cov_radius_per_alt.append(_cr)
            if _cr > 0.0:
                _rc = int(math.ceil(_cr / float(self.cell_m)))
                _cr2 = _cr * _cr
                _co = np.array(
                    [(ddx, ddy)
                     for ddx in range(-_rc, _rc + 1)
                     for ddy in range(-_rc, _rc + 1)
                     if (ddx * self.cell_m) ** 2 + (ddy * self.cell_m) ** 2 <= _cr2],
                    dtype=np.int32,
                )
                self._cov_offsets_per_alt.append(_co if len(_co) else np.zeros((1, 2), dtype=np.int32))
            else:
                self._cov_offsets_per_alt.append(np.zeros((1, 2), dtype=np.int32))


    # ── Fleet (n_drones > 1, one centralized policy) ─────────────────────
    def _fleet_control_step(self, wp_actions: np.ndarray, alt_actions: np.ndarray) -> float:
        """Mode machine for several drones sharing one base and one battery-
        swap station; returns this step's fleet penalty (crashes + near
        misses). Per drone:

          ACTIVE    policy waypoints/altitudes, as in the single-drone env;
                    the extra "swap now" action sends it home if its battery
                    is below voluntary_swap_max_battery. Auto-RTH arms on the
                    same time-to-home rule as the single-drone env.
          RTH       autopilot home to its own pad. Battery empty before it
                    gets there = a crash: lost for the mission, penalized.
          landing   takes the swap station if it is free and a charged pack
                    is left, else waits QUEUED (FIFO); no packs left or
                    max_sorties reached = parked for the rest of the mission.
          ON_GROUND swap_s per swap (one swap per station at a time), or the
                    launch stagger at the start; then relaunch, full pack.
        """
        penalty = 0.0
        max_drain = self.battery_drain_per_step + self.battery_drain_speed_coef
        held = self._guard_holds() if self.model_guard_holds else set()
        for i in range(self.n_drones):
            mode = int(self.drone_mode[i])
            drone = self.drones[i]
            if self._crashed[i] or mode in (3, 4):
                if mode == 3:
                    self._fleet_stats["queued_steps"] += 1
                continue
            home_x = float(self.home_xy_per_drone[i, 0])
            home_y = float(self.home_xy_per_drone[i, 1])

            if mode == 2:
                go = False
                if self._takeoff_left[i] > 0:          # climbing to height: no search yet, burning the hover rate
                    self._takeoff_left[i] -= 1
                    nb = drone.battery - self.battery_drain_per_step
                    drone.battery = 0.0 if nb < 0.0 else nb
                    self.recharge_countdown[i] = 1 if self._takeoff_left[i] > 0 else 0
                    go = self._takeoff_left[i] == 0
                else:
                    self.recharge_countdown[i] -= 1
                    if self.recharge_countdown[i] <= 0:
                        if self._swapping[i]:
                            self._swapping[i] = False
                            drone.battery = self.battery_capacity_j
                            self.sortie_count[i] += 1
                        if self._takeoff_steps() > 0:   # the pack is in (the station is free): now the launch itself
                            self._takeoff_left[i] = self._takeoff_steps()
                            self.recharge_countdown[i] = 1
                        else:
                            go = True
                if go:
                    self.drone_mode[i] = 0
                    self.pid_int[i, :] = 0.0
                    self.pid_prev_err[i, :] = 0.0
                    self.drone_alt[i] = self.n_alt_levels - 1
                    self.target_hold_remaining[i] = 0  # take the policy's next waypoint at once
                continue

            if mode == 1:
                self.steps_in_rth[i] += 1
                if drone.battery <= 0.0:
                    self._crash(i)
                    penalty += self.crash_penalty
                    continue
                if self._landing_left[i] > 0 or math.hypot(drone.x - home_x, drone.y - home_y) <= self.arrival_radius_m:
                    if self._landing_steps() > 0:
                        if self._landing_left[i] == 0:     # over the pad: the descent and landing begin
                            self._landing_left[i] = self._landing_steps() + 1
                        self._landing_left[i] -= 1
                        if self._landing_left[i] > 0:
                            drone.vx = drone.vy = drone.speed = 0.0
                            drone.x, drone.y = home_x, home_y
                            nb = drone.battery - self.battery_drain_per_step
                            drone.battery = 0.0 if nb < 0.0 else nb
                            continue
                    self._land(i, home_x, home_y)
                    continue
                self._fly_home(i, home_x, home_y)
                continue

            if drone.battery <= 0.0:  # emptied in ACTIVE flight (drain outran the RTH rule)
                self._crash(i)
                penalty += self.crash_penalty
                continue
            dist_home = math.hypot(drone.x - home_x, drone.y - home_y)
            t_to_home_s = dist_home / max(self.max_speed_mps, 1e-6)
            t_remaining_s = (drone.battery / max(max_drain, 1e-9)) * self.dt_s
            wants_swap = (int(wp_actions[i]) == self.swap_action
                          and drone.battery <= self.voluntary_swap_max_battery * self.battery_capacity_j)
            if wants_swap or t_remaining_s <= self.rth_safety_factor * t_to_home_s + self.rth_buffer_s + self.landing_s:
                if wants_swap:
                    self._fleet_stats["voluntary_swaps"] += 1
                self.drone_mode[i] = 1
                self.steps_in_rth[i] += 1
                self.pid_int[i, :] = 0.0
                self.pid_prev_err[i, 0] = home_x - drone.x
                self.pid_prev_err[i, 1] = home_y - drone.y
                self._fly_home(i, home_x, home_y)
                continue

            dx = float(self.targets[i, 0] - drone.x)
            dy = float(self.targets[i, 1] - drone.y)
            if self.target_hold_remaining[i] <= 0 or math.hypot(dx, dy) <= self.arrival_radius_m:
                # The command carries the waypoint AND the altitude level: a lost command (sticky control) changes neither. A refused swap
                # (swap_action) is not a command on the radio at all and keeps the old behaviour (target kept, altitude taken).
                delivered = True
                if int(wp_actions[i]) != self.swap_action:
                    delivered = self._command_arrives(i)
                    if delivered:
                        tx, ty = self._target_xy(i, int(wp_actions[i]))
                        self.targets[i, 0] = tx
                        self.targets[i, 1] = ty
                        if self.reset_pid_on_retarget:
                            self.pid_int[i, :] = 0.0
                            self.pid_prev_err[i, 0] = tx - drone.x
                            self.pid_prev_err[i, 1] = ty - drone.y
                self.target_hold_remaining[i] = self.action_hold_steps
                if delivered:
                    _cmd_alt = int(np.clip(alt_actions[i], 0, self.n_alt_levels - 1))
                    self.drone_alt[i] = self._terrain_safe_alt_level(drone.x, drone.y, _cmd_alt)
            else:
                self.target_hold_remaining[i] -= 1
            if i in held:
                # Held by the guard: stops where it is (the guard re-anchors the slewed setpoint, so no momentum is
                # carried into the hold or out of it), hovering. The target rule above still runs: the policy keeps
                # choosing, as deploy.fleet.coordinator does while a guard holds.
                self._guard_held_steps[i] += 1
                self._fleet_stats["guard_hold_steps"] += 1
                drone.vx = drone.vy = drone.speed = 0.0
                self.pid_int[i, :] = 0.0
                self.pid_prev_err[i, 0] = float(self.targets[i, 0]) - drone.x
                self.pid_prev_err[i, 1] = float(self.targets[i, 1]) - drone.y
                nb = drone.battery - self.battery_drain_per_step
                drone.battery = 0.0 if nb < 0.0 else nb
                if self._guard_held_steps[i] * self.dt_s > GUARD_SEPARATION_HOLD_MAX_S:
                    self._fault_return[i] = True       # hold budget: home as a fault, parked on landing
                    self._begin_return(i)
                continue
            self._guard_held_steps[i] = 0
            self._update_pid(i, self.targets[i])

        while self._swap_queue and int(self._swapping.sum()) < self.swap_stations:
            self._start_swap(self._swap_queue.pop(0))

        # Near misses between airborne drones (horizontal distance), in two books. A pair with a drone hovering over
        # its pad through its landing is a PAD YIELD: the guard holds the other (arriving) drone for a few seconds
        # while the neighbour lands, which is the pad geometry (pads pad_spacing_m apart, approach paths clip the
        # neighbour's 12 m circle) and not the policy crowding its search. Every other pair is a NEAR MISS, which is
        # what the release gate holds against the policy. The training penalty is charged for both, as it always was.
        air = [i for i in range(self.n_drones)
               if int(self.drone_mode[i]) in (0, 1) and not self._crashed[i] and self.drones[i].battery > 0.0]
        for a_i in range(len(air)):
            for b_i in range(a_i + 1, len(air)):
                ia, ib = air[a_i], air[b_i]
                da, db = self.drones[ia], self.drones[ib]
                h = math.hypot(da.x - db.x, da.y - db.y)
                if h < self.min_separation_m:
                    landing = self._landing_left[ia] > 0 or self._landing_left[ib] > 0
                    self._fleet_stats["pad_yields" if landing else "near_misses"] += 1
                    penalty += self.separation_penalty
                # Two SEARCHING drones inside the guard's hard zone: the guard sends both home and they are parked on
                # landing (a fault return). Returning drones are excluded: PX4's RTL flies at the staggered return
                # altitudes (20 m and up), well clear of the 9 m search level.
                if (h < self._hard_zone_m and int(self.drone_mode[ia]) == 0 and int(self.drone_mode[ib]) == 0):
                    self._fleet_stats["hard_separations"] += 1
                    penalty += self.hard_separation_penalty
                    if self.hard_separation_m > 0.0:
                        for k in (ia, ib):
                            self._fault_return[k] = True
                            self._begin_return(k)
        return penalty

    def _guard_holds(self) -> set:
        """Which searching drones the guard's soft yield holds this step (deploy/fleet/safety.py check_separation on
        the current positions and velocities). Searching pairs only: a returning drone flies PX4's RTL at the staggered
        return altitudes, above the soft zone's 6 m vertical band."""
        act = [i for i in range(self.n_drones)
               if int(self.drone_mode[i]) == 0 and not self._crashed[i] and self.drones[i].battery > 0.0]
        out = set()
        for a_i in range(len(act)):
            for b_i in range(a_i + 1, len(act)):
                a, b = act[a_i], act[b_i]
                sa, sb = self.drones[a], self.drones[b]
                rx, ry = sb.x - sa.x, sb.y - sa.y
                vx, vy = sb.vx - sa.vx, sb.vy - sa.vy
                v2 = vx * vx + vy * vy
                t = 0.0 if v2 < 1e-9 else min(max(-(rx * vx + ry * vy) / v2, 0.0), GUARD_HORIZON_S)
                d_pred = math.hypot(rx + vx * t, ry + vy * t)
                d_now = math.hypot(rx, ry)
                if d_pred < self._guard_soft_m:
                    out.add(b)
                    if d_now > 1e-6 and (sa.vx * rx + sa.vy * ry) / d_now > GUARD_CLOSING_MPS and d_pred < self._guard_priority_m:
                        out.add(a)
        return out

    def _begin_return(self, i: int) -> None:
        """Into RTH now (the guard's RTL), whatever the battery says."""
        drone = self.drones[i]
        home_x, home_y = float(self.home_xy_per_drone[i, 0]), float(self.home_xy_per_drone[i, 1])
        self.drone_mode[i] = 1
        self.pid_int[i, :] = 0.0
        self.pid_prev_err[i, 0] = home_x - drone.x
        self.pid_prev_err[i, 1] = home_y - drone.y
        self._fly_home(i, home_x, home_y)

    def _fly_home(self, i: int, home_x: float, home_y: float) -> None:
        self.drone_alt[i] = self.n_alt_levels - 1
        self.targets[i, 0] = home_x
        self.targets[i, 1] = home_y
        self.target_hold_remaining[i] = self.action_hold_steps
        self._update_pid(i, self.targets[i])

    def _takeoff_steps(self) -> int:
        return int(round(self.takeoff_s / self.dt_s)) if self.takeoff_s > 0 else 0

    def _landing_steps(self) -> int:
        return int(round(self.landing_s / self.dt_s)) if self.landing_s > 0 else 0

    def _land(self, i: int, home_x: float, home_y: float) -> None:
        drone = self.drones[i]
        drone.vx = drone.vy = drone.speed = 0.0
        drone.x, drone.y = home_x, home_y
        have_pack = self._spares_left is None or self._spares_left > 0
        if self._fault_return[i]:        # a separation return: the coordinator parks it ("inspect it; 'l N' relaunches")
            self._fault_return[i] = False
            self.drone_mode[i] = 4
            return
        if not have_pack or int(self.sortie_count[i]) >= self.max_sorties:
            self.drone_mode[i] = 4  # parked for the rest of the mission
            return
        if int(self._swapping.sum()) < self.swap_stations and not self._swap_queue:
            self._start_swap(i)
        else:
            self.drone_mode[i] = 3
            self._swap_queue.append(i)

    def _start_swap(self, i: int) -> None:
        self.drone_mode[i] = 2
        self._swapping[i] = True
        self.recharge_countdown[i] = max(int(round(self.swap_s / self.dt_s)), 1)
        self.drones[i].battery = 0.0  # pack out while the swap happens
        if self._spares_left is not None:
            self._spares_left -= 1
        self._fleet_stats["swaps"] += 1

    def _crash(self, i: int) -> None:
        drone = self.drones[i]
        drone.vx = drone.vy = drone.speed = 0.0
        drone.battery = 0.0
        self._crashed[i] = True
        self._fleet_stats["crashes"] += 1

    def _camera_ground_point(self, i: int) -> Tuple[float, float]:
        """Ground point on the optical axis of a body-fixed nadir camera.
        Pitch nose-down to fly forward (lean_deg_per_mps x speed) points the
        camera BEHIND the drone; attitude jitter (tilt_std_deg on roll and
        pitch) moves it around. Offset = alt x tan(angle) along the body axes,
        rotated by heading -- the same body-to-world rotation
        deploy.models.camera_projection uses for roll/pitch."""
        drone = self.drones[i]
        alt = float(self.alt_levels_m[int(self.drone_alt[i])])
        rng = self._tilt_rng
        pitch = -math.radians(self.cam_lean_deg_per_mps * drone.speed)
        roll = 0.0
        if self.cam_tilt_std_deg > 0.0 and rng is not None:
            pitch += math.radians(float(rng.normal(0.0, self.cam_tilt_std_deg)))
            roll = math.radians(float(rng.normal(0.0, self.cam_tilt_std_deg)))
        fwd = alt * math.tan(pitch)
        right = -alt * math.tan(roll)
        c, s_ = math.cos(drone.yaw), math.sin(drone.yaw)
        x = drone.x + fwd * c - right * s_
        y = drone.y + fwd * s_ + right * c
        return min(max(x, 0.0), self.world_m - 1e-3), min(max(y, 0.0), self.world_m - 1e-3)

    def _observe(self) -> np.ndarray:
        obs = np.empty(self.observation_space.shape[0], dtype=np.float32)
        nc = self.n_cells
        obs[:nc] = self.belief.reshape(-1)
        # Visited map: direct binary signal of which cells have been scanned. Allows the policy to explicitly avoid revisiting cells and pursue
        # systematic coverage without inferring it from the belief map alone.
        obs[nc : nc * 2] = (self._v7.cell_frac.reshape(-1) if self._v7 is not None else (self.covered > 0).astype(np.float32).reshape(-1))
        base = nc * 2
        _ctrl_view = self._link is not None or self._v7 is not None
        if _ctrl_view:
            obs[base: base + self.n_drones * 7] = self._rep.reshape(-1)
        for i, drone in enumerate(self.drones if not _ctrl_view else ()):
            j = base + i * 7
            obs[j + 0] = drone.x / self.world_m
            obs[j + 1] = drone.y / self.world_m
            obs[j + 2] = drone.z / 200.0
            obs[j + 3] = (drone.yaw + math.pi) / (2.0 * math.pi)
            obs[j + 4] = drone.speed / max(self._nominal["max_speed_mps"], 1e-6)
            # Battery normalised to [0, 1] by capacity so the policy always
            # sees a consistent scale regardless of battery_capacity_j setting.
            obs[j + 5] = float(drone.battery / max(self.battery_capacity_j, 1e-6))
            # is_rth: 1.0 when the drone is in a low-battery return-to-home
            # (not under policy control this step), else 0.0. Lets the policy
            # see when the vehicle is out of service.
            obs[j + 6] = 1.0 if int(self.drone_mode[i]) != 0 else 0.0
        # Per-drone LTE link quality (eta_conf) — last sampled value.  Lets
        # the policy condition movement on local channel state and route
        # toward stronger-signal regions when needed.
        eta_base = base + self.n_drones * 7
        for i in range(self.n_drones):
            obs[eta_base + i] = float(self.last_eta_per_drone[i]) if self.last_eta_per_drone is not None else 0.5
        k = nc * 2 + self.n_drones * 8
        obs[k + 0] = self.step_idx / max(self.episode_steps, 1)
        obs[k + 1] = float((self.covered > 0).sum()) / max(self.n_cells, 1)
        obs[k + 2] = float(self.discovered.sum()) / max(self.n_victims, 1)
        obs[k + 3] = float(self.belief.mean())
        # Fraction of victims whose survival window has expired (urgency signal).
        # Previously this slot held forest_density.mean() which is a constant
        # for the entire episode, providing zero temporal information.
        obs[k + 4] = float(getattr(self, 'victim_lost', np.zeros(self.n_victims)).sum()) / max(self.n_victims, 1)
        # Minimum battery fraction across all drones (planning constraint).
        # Previously this slot held 1.0 (literal constant) — completely useless.
        if _ctrl_view:
            obs[k + 5] = float(self._rep[:, 5].min())       # the lowest battery the controller has been told of
        else:
            obs[k + 5] = float(min(d.battery / max(self.battery_capacity_j, 1e-6) for d in self.drones)) if self.drones else 1.0
        # Global mean LTE quality (last step) — gives the policy a single
        # scalar summarising current channel conditions.
        if self.last_eta_per_drone is not None and len(self.last_eta_per_drone) > 0:
            obs[k + 6] = float(np.mean(self.last_eta_per_drone))
        else:
            obs[k + 6] = 0.5
        if self.fleet_enabled:
            self._observe_fleet(obs, k + 7)
        return obs

    def _observe_fleet(self, obs: np.ndarray, start: int) -> None:
        """What a centralized controller needs to coordinate: where each
        drone is headed (so two are not sent to the same place), who is
        returning or on the ground and for how long (so the others cover the
        gap), and how contended the swap station and spare packs are (so
        swaps can be staggered before they queue)."""
        swap_steps = max(self.swap_s / self.dt_s, 1.0)
        horizon = swap_steps * max(self.n_drones, 1)
        # Seconds until each queued drone gets the station: what the
        # current swaps still need, then one full swap per drone ahead.
        busy_left = sorted(float(self.recharge_countdown[i]) for i in range(self.n_drones)
                           if self.drone_mode[i] == 2 and self._swapping[i])
        free_in = (busy_left[0] if len(busy_left) >= self.swap_stations else 0.0)
        for i in range(self.n_drones):
            j = start + i * FLEET_OBS_PER_DRONE
            mode = int(self.drone_mode[i])
            tx, ty = float(self.targets[i, 0]), float(self.targets[i, 1])
            if self._v7 is not None and mode == 0 and int(self._v7.assigned[i]) >= 0 and (
                    self._v7.queue[i] or math.hypot(tx - self.drones[i].x, ty - self.drones[i].y) > self.arrival_radius_m):
                # v7: where a committed drone is headed is the CELL it searches (its centre), not its sweep's next corner -- the corner sits
                # between cells, so the policy's claim map did not mark the taken cell and it sent four drones to one (2026-11-27)
                tx, ty = self._action_to_xy(int(self._v7.assigned[i]))
            obs[j + 0] = tx / self.world_m
            obs[j + 1] = ty / self.world_m
            obs[j + 2] = 1.0 if mode == 1 else 0.0
            obs[j + 3] = 1.0 if mode in GROUND_MODES else 0.0
            if mode == 2:
                left = float(self.recharge_countdown[i])
            elif mode == 3:
                left = free_in + self._swap_queue.index(i) * swap_steps + swap_steps
            elif mode == 4:
                left = horizon  # never coming back
            else:
                left = 0.0
            obs[j + 4] = min(left / horizon, 1.0)
        g = start + self.n_drones * FLEET_OBS_PER_DRONE
        obs[g + 0] = len(self._swap_queue) / max(self.n_drones, 1)
        obs[g + 1] = (1.0 if self.spare_batteries is None
                      else self._spares_left / max(self.spare_batteries, 1))

    def _sample_lte_metrics(self, drone_xy: np.ndarray) -> Dict[str, float]:
        """Single-drone LTE channel sampler — delegates to the batch version.

        Exists for backward compatibility.  All physics (path loss, handover,
        eta_conf) are identical to _sample_lte_metrics_batch to guarantee
        consistency between scalar and vectorised call sites.
        """
        return self._sample_lte_metrics_batch(drone_xy.reshape(1, -1))[0]

    def _sample_lte_metrics_batch(self, drones_xy: np.ndarray, drones_z: "np.ndarray | None" = None, _skip_dicts: bool = False) -> List[Dict[str, float]]:
        """Vectorised LTE channel sampler — single numpy pass over all drones.

        Physics modelled (3GPP-aligned):
          - Path loss: log-distance model with carrier-frequency correction
            (ITU-R P.525 / 3GPP TR 36.873 Rural Macro).  Default fc = 900 MHz
            (LTE Band 20, common SAR deployment band for rural coverage).
          - Lognormal shadowing: zero-mean Gaussian in dB (σ = rural_shadowing_db).
            Spatially independent per step (drone moves 20 m/step, exceeding
            the LTE-shadowing correlation distance of ~10–50 m).
          - Thermal noise floor + UE noise figure (3GPP TS 36.101 Table 7.3.3-1):
            N₀ = −174 dBm/Hz + 10·log₁₀(BW_Hz) + 7 dB.  Bandwidth-dependent
            so narrow-band (2 MHz) configs see a 17 dB lower noise power than
            wide-band (100 MHz), correctly reflecting reduced thermal integration.
          - LTE handover: when a drone’s serving cell changes the function adds a
            50 ms interruption time (3GPP TS 36.331 §10.3.4.3 intra-freq HO ≤ 50 ms)
            and a 0.05 BLER penalty for packets in flight during the HO procedure.
          - eta_conf: calibrated SINR→reliability mapping.  Linear scale from
            5 dB (fade margin → 0.15) to 39 dB (strong LoS → 1.0), multiplied by
            (1−BLER), (1−latency/260), and the per-drone bandwidth headroom factor
            (5 Mbps/drone threshold, 3GPP TR 36.873 UAV C2 link budget).
        """
        lte_cfg = self.config.get("lte", {})
        n = drones_xy.shape[0]

        # ── Tower association & handover detection ───────────────────────
        diff = drones_xy[:, None, :] - self.towers_xy[None, :, :]   # [N, T, 2]
        d2d_sq = (diff * diff).sum(-1)                                # [N, T]
        if drones_z is not None:
            # Slant-range correction: towers at ground (z=0), drone at AGL altitude.
            # At operational distances (>200 m), correction is <5%; near towers
            # it reduces path loss by up to 3 dB at 40 m AGL / 100 m separation.
            _z2 = (np.asarray(drones_z, dtype=np.float32).reshape(-1, 1) ** 2)  # [N,1]
            dist = np.sqrt(d2d_sq + _z2)                             # [N, T]
        else:
            dist = np.sqrt(d2d_sq)                                   # [N, T]
        best_tower_idx = dist.argmin(axis=1).astype(np.int32)         # [N]
        d_m = np.maximum(dist[np.arange(n), best_tower_idx], 1.0)    # [N]

        # 3GPP TS 36.331 §5.5.4.4 (Event A3): handover fires only when the
        # candidate cell is stronger than the serving cell by an offset
        # (hysteresis margin) sustained for TimeToTrigger.  We approximate
        # with an instantaneous 3 dB margin (the recommended default per
        # TS 36.331).  Since path-loss is monotonic in distance with the
        # same exponent for all towers (homogeneous deployment), the 3 dB
        # margin in RSRP equates to a distance ratio of 10^(3/(10·PLE)).
        # For PLE=2.2: ratio ≈ 1.37 → candidate must be ≥27 % closer than
        # serving to trigger HO.  This eliminates the cell-boundary
        # ping-pong that occurs when drones traverse the equidistant line.
        prev_idx = self._prev_tower_idx[:n]
        # Distance to serving (previous) tower; if no prior association
        # (prev_idx == -1) we initialise to the nearest tower.
        valid_prev = prev_idx >= 0
        serving_idx = np.where(valid_prev, prev_idx, best_tower_idx)
        serving_d = np.maximum(
            dist[np.arange(n), serving_idx], 1.0
        )
        best_d = np.maximum(dist[np.arange(n), best_tower_idx], 1.0)
        path_loss_exp_local = float(lte_cfg.get("path_loss_exp", 2.2))
        ho_threshold_ratio = 10.0 ** (3.0 / (10.0 * max(path_loss_exp_local, 1.0)))
        # HO only when the best non-serving tower is materially stronger
        # (closer by ≥ ratio) than the current serving cell.
        ho_mask = valid_prev & (
            (best_tower_idx != prev_idx) & (best_d * ho_threshold_ratio < serving_d)
        )
        # Updated serving cell: keep prev unless HO fires.
        new_serving = np.where(ho_mask, best_tower_idx, serving_idx).astype(np.int32)
        self._prev_tower_idx[:n] = new_serving
        # Override the "best" index used downstream so eta_conf is computed
        # against the actually-attached cell, not the geometric closest one
        # (this matches real UE behaviour during hysteresis dwell).
        best_tower_idx = new_serving
        d_m = np.maximum(dist[np.arange(n), best_tower_idx], 1.0)

        # ── Path loss with carrier-frequency correction ───────────────────
        # 32.4 dB = free-space loss constant at d=1 m, f=1 GHz, from
        # PL = 32.4 + 20·log₁₀(f[MHz]) + 20·log₁₀(d[km])  (ITU-R P.525).
        # Correction = 20·log₁₀(fc_MHz / 1000): 0 at 1 GHz (backward-
        # compatible reference); −0.9 dB at 900 MHz; +6 dB at 2 GHz; +9.2 dB
        # at 2.6 GHz.  Anchoring at 1 GHz (not 900 MHz) avoids the 0.92 dB
        # systematic overestimation that the 900 MHz reference introduced.
        fc_mhz = float(lte_cfg.get("carrier_freq_mhz", 900.0))
        fc_correction_db = 20.0 * float(np.log10(max(fc_mhz, 1.0) / 1000.0))
        path_loss_exp = float(lte_cfg.get("path_loss_exp", 2.2))
        shadowing_db = float(lte_cfg.get("rural_shadowing_db", 2.0))
        path_loss = (32.4 + fc_correction_db) + 10.0 * path_loss_exp * np.log10(d_m)
        path_loss = path_loss + self.ep_rng.normal(0.0, shadowing_db, size=n)

        tx_power_dbm = 43.0   # 3GPP TS 36.104 Table 7.2-1: macro eNB max EIRP
        rssi_floor = float(lte_cfg.get("rssi_floor_dbm", -120.0))
        rssi = np.maximum(tx_power_dbm - path_loss, rssi_floor)

        # ── Thermal noise floor + UE noise figure ─────────────────────────
        # N₀ = kTB + NF = −174 dBm/Hz + 10·log₁₀(BW_Hz) + NF_dB
        # NF = 7 dB: 3GPP TS 36.101 Table 7.3.3-1 (LTE UE, Category 4+).
        # Values: 100 MHz → −87; 20 MHz → −94; 8 MHz → −98; 4 MHz → −101;
        #         2 MHz → −104 dBm.  Wider bandwidth = higher thermal noise power.
        bw_mbps = float(lte_cfg.get("bandwidth_mbps", 20.0))
        bw_hz = max(bw_mbps * 1e6, 1.0)
        noise_dbm = -174.0 + 10.0 * float(np.log10(bw_hz)) + 7.0

        sinr = rssi - noise_dbm
        # CQI: 3GPP TS 36.213 Table 7.2.3-1 linear approximation.
        # CQI=1 threshold ≈ −6.9 dB; CQI=15 threshold ≈ +22.9 dB.
        # Offset +6.9, divisor 2.0: CQI=1 at −6.9 dB, CQI=15 at 23.1 dB.
        cqi = np.clip(((sinr + 6.9) / 2.0).astype(np.int32), 1, 15)
        rb_util = np.clip(0.18 + 0.04 * self.n_drones + self.ep_rng.uniform(0.0, 0.2, size=n), 0.0, 1.0)
        pdcch_dci = np.clip(np.round(8 + 1.2 * self.n_drones + self.ep_rng.uniform(-2.0, 2.0, size=n)).astype(np.int32), 1, 30)
        bler_base = 0.18 * np.exp(-0.15 * np.maximum(sinr, -5.0))
        bler = np.clip(bler_base + float(lte_cfg.get("loss_rate", 0.0)), 0.0, 0.95)

        phy_eff = np.clip((sinr + 10.0) / 30.0, 0.05, 1.0)
        user_tput = np.maximum(0.01, bw_mbps * (1.0 - rb_util * 0.35) * phy_eff * (1.0 - bler))
        pdsch_tput = 0.68 * user_tput
        pusch_tput = 0.32 * user_tput

        base_latency_ms = float(lte_cfg.get("latency_ms", 20.0))
        if base_latency_ms <= 0.0:
            latency_ms = np.zeros(n, dtype=np.float64)
        else:
            latency_ms = base_latency_ms + self.ep_rng.uniform(0.0, 8.0, size=n)
        _ho_live = base_latency_ms > 0.0

        # ── LTE handover penalty ─────────────────────────────────────────
        # 3GPP TS 36.331 §10.3.4.3: intra-freq HO interruption time ≤ 50 ms
        # (make-before-break).  Packets in flight during HO are lost: +0.05 BLER.
        # Guard: only apply when base_latency_ms > 0.  When latency_ms=0, the
        # config represents ideal/perfect LTE where HO overhead is also assumed
        # zero (infinite-bandwidth, instantaneous switching).  Firing the
        # 50 ms penalty on ideal experiments would degrade eta_conf from the
        # intended ≈0.90 to ≈0.69 on every tower-crossing step, defeating the
        # purpose of the ideal baseline.
        if ho_mask.any() and _ho_live:
            latency_ms = latency_ms + ho_mask.astype(np.float64) * 50.0
            bler = np.clip(bler + ho_mask.astype(np.float64) * 0.05, 0.0, 0.95)

        # ── eta_conf: calibrated SINR→link-reliability mapping ───────────
        # Delegates to the shared, unit-testable formula in detection_core.py
        # so the real-ns-3-daemon-driven PX4/Gazebo env produces eta_conf on
        # the identical scale (same monotonicity guarantees across severity
        # tiers) even though its sinr/bler/latency inputs come from a live
        # LENA simulation rather than this closed-form 3GPP model.
        # Calibration: ideal severity at d=1250 m from tower (BW=100 MHz,
        # NF=7 dB, fc=900 MHz, shadow=0): SINR = 35.7 dB → eta_single =
        # 0.903 > 0.85 ✓. Extreme severity at the same position: SINR ≈
        # −9 dB → eta ≈ 0.0001 ✓.
        #
        # Per-drone bandwidth headroom: bandwidth_mbps in the LTE config is
        # the cell channel bandwidth (3GPP TS 36.104 Table 5.6-1 widths, set
        # per severity tier in LTE_SEVERITY_OVERRIDES). With one drone there is
        # no intra-fleet contention, so the whole channel is available to it
        # (bw_mbps_per_drone = bw_mbps). Calling 5 Mbps the C2 "saturation"
        # threshold (HD video + telemetry, 3GPP TR 36.873), bw_factor =
        # clip(bw_per_drone / 5, 0.1, 1.0) -- so the narrow harsh/extreme
        # channels still throttle eta while ideal/mild saturate.
        bw_mbps_per_drone = bw_mbps / max(self.n_drones, 1)
        eta_conf = eta_conf_from_link_metrics(sinr, bler, latency_ms, bw_mbps_per_drone)

        # ── Hot-path caches (SPS optimisation) ───────────────────────────
        # The trainer hot-path only needs (a) per-drone eta_conf for the
        # observation tick and (b) per-metric means for lte_running_sum.
        # Computing both here in numpy avoids the list-of-dicts → 2-D
        # rebuild that previously ran in step() (66 dict lookups per env
        # step at n_drones=6).  Detailed-logging path still gets the
        # list-of-dicts below — preserving the original API.
        self._last_lte_eta_arr[:n] = eta_conf.astype(np.float32, copy=False)
        # Stack per-metric arrays in canonical _LTE_METRIC_KEYS order so the
        # mean computation is a single contiguous numpy pass.
        _stack = np.stack(
            [rssi, sinr, path_loss, cqi.astype(np.float64),
             pdcch_dci.astype(np.float64), bler,
             pusch_tput, pdsch_tput, rb_util, latency_ms, eta_conf],
            axis=0,
        )
        _means = _stack.mean(axis=1)
        for _j, _k in enumerate(_LTE_METRIC_KEYS):
            self._last_lte_means[_k] = float(_means[_j])

        # Skip list-of-dicts construction on the training hot path
        # (step() passes _skip_dicts=True when training_lite is True AND
        # detailed_step_logging is False).  External callers — eval, tests,
        # smoke probes — invoke the function without _skip_dicts and still
        # receive the full list, preserving the observable API.
        if _skip_dicts:
            return []

        out: List[Dict[str, float]] = []
        for i in range(n):
            out.append(
                {
                    "rssi": float(rssi[i]),
                    "sinr": float(sinr[i]),
                    "path_loss": float(path_loss[i]),
                    "cqi": float(cqi[i]),
                    "pdcch_dci": float(pdcch_dci[i]),
                    "bler": float(bler[i]),
                    "pusch_tput": float(pusch_tput[i]),
                    "pdsch_tput": float(pdsch_tput[i]),
                    "rb_util": float(rb_util[i]),
                    "latency_ms": float(latency_ms[i]),
                    "eta_conf": float(eta_conf[i]),
                }
            )
        return out

    def _bayes_update(self, prior: float, obs_positive: bool, tp_eff: float, fp: float) -> float:
        # Delegates to the shared, unit-testable formula in detection_core.py
        # so the real-hardware deployment path (deploy/belief_tracker.py)
        # applies the identical update rule against real detections.
        return bayes_update(prior, obs_positive, tp_eff, fp)

    def _compute_sensor_tod(self, day_factor: float) -> Tuple[float, float]:
        """Scale base_tp and fp_rate by time-of-day for the thermal (FLIR/LWIR)
        camera hunting a fixed-temperature target (a chemical hand warmer,
        ``TARGET_TEMP_MIN_C``-``TARGET_TEMP_MAX_C`` -- see class docstring).

        The target's own temperature is fixed by its exothermic chemical
        reaction and does not vary with time of day.  What varies is the
        BACKGROUND ambient temperature the target is contrasted against, and
        that drives both terms below:

        tp_scale = 1.30 − 0.30 × day_factor  ∈ [1.00, 1.30]
            Cold night ground (~0-10 °C) maximises contrast against the
            35-70 °C target band; hot midday terrain -- in arid/rocky
            environments, sun-baked surfaces can approach the target band's
            OWN low end (~35 °C) -- compresses that contrast toward zero.
            Ref: Nikulin et al. (2019) Sensors 19(13):2949 — thermal-target
            detection SNR improves ~2.5× at night; modelled conservatively as
            a 30 % tp uplift.  tp_scale intentionally exceeds 1.0: the hard
            clip to 0.99 in the detection loop occurs after terrain × range
            attenuations, so the advantage manifests as extended sensing
            range, not a higher near-field ceiling that is already saturated.
        fp_scale = 1.0 + 0.50 × (1 − day_factor)  ∈ [1.00, 1.50]
            Night-time false positives come from OTHER objects that fall
            inside the same 35-70 °C band against a now-cold background:
            small warm-blooded animals (body temp ~37-39 °C) and rocks/soil
            still radiating retained daytime heat both read as plausible
            targets once ambient drops well below them.
            Ref: Steinberg et al. (2017) — uncooled LWIR false-alarm rate
            ~50 % higher at night from exactly this class of same-band
            clutter.  Capped at fp = 0.20 (20 %) to prevent degenerate
            Bayesian updates.

        Returns (effective_tp, effective_fp) for use in the detection loop
        this episode.  Called once per episode from reset() after TOD is
        resolved.  At noon (day_factor = 1.0) this returns exactly
        (self.base_tp, self.fp_rate) -- the calibrated baseline for every
        experiment.
        """
        if self.sensor_mode == "optical":
            # Paper 2's visible-spectrum camera (Stryjewski et al. 2020: night POD 28-33 % of daytime): both rates fall with illumination.
            tp_scale = 0.30 + 0.70 * day_factor         # [0.30, 1.00] midnight→noon
            return float(self.base_tp * tp_scale), float(self.fp_rate * tp_scale)
        tp_scale = 1.30 - 0.30 * day_factor        # [1.00, 1.30] noon→midnight
        effective_tp = self.base_tp * tp_scale      # may exceed 1.0 intentionally
        fp_scale = 1.0 + 0.50 * (1.0 - day_factor) # [1.00, 1.50] noon→midnight
        effective_fp = min(self.fp_rate * fp_scale, 0.20)
        return float(effective_tp), float(effective_fp)

    def _terrain_safe_alt_level(self, x: float, y: float, requested_level: int) -> int:
        """Return the minimum terrain-safe altitude level for position (x, y).

        The drone must maintain at least:
            min_agl = agl_safety_margin_m + slope_agl_bonus_m × slope_norm
        AGL above the local terrain.  The returned level is the maximum of
        `requested_level` and the terrain-safety floor, ensuring the policy
        can never command the drone below safe terrain clearance.

        Safety calibration (alt_levels_m = [40, 80, 120]):
            slope=0.00 → min_agl=20 m  → level 0 (40 m) always safe  ✓
            slope=0.50 → min_agl=40 m  → level 1 (80 m) required
            slope=1.00 → min_agl=60 m  → level 1 (80 m) required
        """
        gx, gy = self._xy_to_cell(x, y)
        slope = float(self.slope_map[gx, gy])
        min_agl = self.agl_safety_margin_m + self.slope_agl_bonus_m * slope
        safe_lvl = self.n_alt_levels - 1  # fallback: highest level
        for lvl in range(self.n_alt_levels):
            if float(self.alt_levels_m[lvl]) >= min_agl:
                safe_lvl = lvl
                break
        return max(int(requested_level), safe_lvl)

    def _update_pid(self, idx: int, target_xy: np.ndarray) -> None:
        drone = self.drones[idx]
        # Battery-dead drone is grounded (no further motion or drain) after it
        # has landed/parked from a low-battery RTH.
        if drone.battery <= 0.0:
            drone.vx = 0.0
            drone.vy = 0.0
            drone.speed = 0.0
            return

        # `target_xy` is the FINAL target for this step.  Mode-driven RTH
        # (in step()) substitutes home_xy when drone_mode == 1, so we no
        # longer need an internal low-battery override here.
        tx_ref = float(target_xy[0])
        ty_ref = float(target_xy[1])
        if self.position_law == "approach":
            self._approach_step(idx, tx_ref, ty_ref)
            return

        err_x = tx_ref - drone.x
        err_y = ty_ref - drone.y
        self.pid_int[idx, 0] += err_x * self.dt_s
        self.pid_int[idx, 1] += err_y * self.dt_s
        derr_x = (err_x - self.pid_prev_err[idx, 0]) / max(self.dt_s, 1e-6)
        derr_y = (err_y - self.pid_prev_err[idx, 1]) / max(self.dt_s, 1e-6)
        cmd_x = self.pid_kp * err_x + self.pid_ki * float(self.pid_int[idx, 0]) + self.pid_kd * derr_x
        cmd_y = self.pid_kp * err_y + self.pid_ki * float(self.pid_int[idx, 1]) + self.pid_kd * derr_y
        v_norm = math.sqrt(cmd_x * cmd_x + cmd_y * cmd_y)
        if v_norm > self.max_speed_mps:
            scale = self.max_speed_mps / max(v_norm, 1e-6)
            cmd_x *= scale
            cmd_y *= scale
            v_norm = self.max_speed_mps

        if self.pid_accel_limit_mps2 > 0.0:
            dvx, dvy = cmd_x - drone.vx, cmd_y - drone.vy
            dv = math.sqrt(dvx * dvx + dvy * dvy)
            lim = self.pid_accel_limit_mps2 * self.dt_s
            if dv > lim:
                scale = lim / dv
                cmd_x = drone.vx + dvx * scale
                cmd_y = drone.vy + dvy * scale
            v_norm = math.sqrt(cmd_x * cmd_x + cmd_y * cmd_y)

        # Hot-path scalar clamp (avoid np.clip on scalars).
        nx = drone.x + cmd_x * self.dt_s
        ny = drone.y + cmd_y * self.dt_s
        if nx < 0.0:
            nx = 0.0
        elif nx > self.world_m:
            nx = float(self.world_m)
        if ny < 0.0:
            ny = 0.0
        elif ny > self.world_m:
            ny = float(self.world_m)
        drone.vx = cmd_x
        drone.vy = cmd_y
        drone.x = nx
        drone.y = ny
        # Dynamic AGL altitude from the per-slot altitude level index.
        # Terrain safety was already enforced at action-commit time; here
        # we simply track the commanded level so drone.z stays consistent
        # with the obs and LTE distance calculations every step.
        _zt = float(self.alt_levels_m[int(self.drone_alt[idx])])
        if self.climb_mps > 0.0 and self.descent_mps > 0.0:
            _dz = _zt - drone.z
            drone.z += min(_dz, self.climb_mps * self.dt_s) if _dz > 0 else max(_dz, -self.descent_mps * self.dt_s)
        else:
            drone.z = _zt
        # atan2(0, 0) returns 0.0 in Python — a valid default heading when hovering.
        # Previously cmd_y/cmd_x were clamped to 1e-6 when negative, which forced
        # the yaw to always read "forward-right" regardless of actual travel direction,
        # corrupting the directional signal seen by the policy for any south/west move.
        drone.yaw = math.atan2(cmd_y, cmd_x)
        drone.speed = v_norm
        drain = self.battery_drain_per_step + self.battery_drain_speed_coef * (
            v_norm / max(self.max_speed_mps, 1e-6)
        )
        nb = drone.battery - drain
        drone.battery = 0.0 if nb < 0.0 else nb
        self.pid_prev_err[idx, 0] = err_x
        self.pid_prev_err[idx, 1] = err_y

    _APPROACH_KP = 0.7          # 1/s: the Godot airframe's position gain (Quadrotor.cs Kp)
    _APPROACH_SUBSTEPS = 10
    _VERTICAL_ACCEL = 3.0       # m/s^2 (Quadrotor.cs AccelV)

    def _approach_step(self, idx: int, tx: float, ty: float) -> None:
        """One environment second of the Godot airframe's law (position_law = "approach"), in substeps; then the battery drain."""
        d = self.drones[idx]
        tz = float(self.alt_levels_m[int(self.drone_alt[idx])])
        h = self.dt_s / self._APPROACH_SUBSTEPS
        kp, vmax = self._APPROACH_KP, self.max_speed_mps
        a_h = (self.pid_accel_limit_mps2 if self.pid_accel_limit_mps2 > 0.0 else 1e9) * h
        a_v = self._VERTICAL_ACCEL * h
        up = self.climb_mps if self.climb_mps > 0.0 else 1e9
        dn = self.descent_mps if self.descent_mps > 0.0 else 1e9
        vx, vy, vz = float(d.vx), float(d.vy), float(d.vz)
        x, y, z = float(d.x), float(d.y), float(d.z)
        for _ in range(self._APPROACH_SUBSTEPS):
            ex, ey = tx - x, ty - y
            dist = math.hypot(ex, ey)
            sp = min(dist * kp, vmax)
            cx, cy = (ex / dist * sp, ey / dist * sp) if dist > 1e-3 else (0.0, 0.0)
            dvx, dvy = cx - vx, cy - vy
            dv = math.hypot(dvx, dvy)
            if dv > a_h:
                vx, vy = vx + dvx / dv * a_h, vy + dvy / dv * a_h
            else:
                vx, vy = cx, cy
            czv = min(max((tz - z) * kp, -dn), up)
            dz = czv - vz
            vz = vz + (a_v if dz > 0 else -a_v) if abs(dz) > a_v else czv
            x = min(max(x + vx * h, 0.0), float(self.world_m))
            y = min(max(y + vy * h, 0.0), float(self.world_m))
            z = max(z + vz * h, 0.0)
        d.x, d.y, d.z, d.vx, d.vy = x, y, z, vx, vy
        d.vz = vz
        v_norm = math.hypot(vx, vy)
        d.speed = v_norm
        if v_norm > 0.5:
            d.yaw = math.atan2(vy, vx)
        drain = self.battery_drain_per_step + self.battery_drain_speed_coef * (v_norm / max(self.max_speed_mps, 1e-6))
        nb = d.battery - drain
        d.battery = 0.0 if nb < 0.0 else nb

    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is None:
            seed = self.seed_layout
        self.ep_rng = np.random.default_rng(seed)
        # Own stream: camera tilt draws never shift any other per-episode draw.
        self._tilt_rng = np.random.default_rng(int(seed) + 47) if self.camera_tilt_enabled else None
        self.step_idx = 0
        self._dr_tp_scale = self._dr_fp_scale = 1.0
        if self.episode_dr_cfg:
            self._apply_episode_randomization(seed)
        self.drones = self._reset_drones()
        self.targets = np.zeros((self.n_drones, 2), dtype=np.float32)
        self.target_hold_remaining = np.zeros(self.n_drones, dtype=np.int32)
        for i in range(self.n_drones):
            # Initial target = sector base — drone flies from the launch pad
            # to its initial search sector before starting SAR sweeping.
            self.targets[i] = np.array(
                [self.sector_base_xy[i, 0], self.sector_base_xy[i, 1]], dtype=np.float32
            )
        self.pid_int = np.zeros((self.n_drones, 2), dtype=np.float32)
        self.pid_prev_err = np.zeros((self.n_drones, 2), dtype=np.float32)
        self.drone_mode[:] = 0
        self.steps_in_rth[:] = 0
        self.recharge_countdown[:] = 0
        self.sortie_count[:] = 1
        # Fleet: swap station state; drones after the first wait on their
        # pads launch_stagger_s apart (ON_GROUND, not occupying the station).
        self._swapping = np.zeros(self.n_drones, dtype=bool)
        self._swap_queue: List[int] = []
        self._spares_left = self._episode_spares if self.episode_dr_cfg else self.spare_batteries
        self._crashed = np.zeros(self.n_drones, dtype=bool)
        self._fleet_stats = {"near_misses": 0, "pad_yields": 0, "hard_separations": 0, "guard_hold_steps": 0, "swaps": 0,
                             "queued_steps": 0, "voluntary_swaps": 0, "crashes": 0}
        self._covered_by = np.zeros((self.grid_n, self.grid_n), dtype=np.uint8) if self.fleet_enabled else None
        self._takeoff_left = np.zeros(self.n_drones, dtype=np.int32)
        self._fault_return = np.zeros(self.n_drones, dtype=bool)
        self._guard_held_steps = np.zeros(self.n_drones, dtype=np.int32)
        self._landing_left = np.zeros(self.n_drones, dtype=np.int32)
        if self.fleet_enabled:
            for i in range(1, self.n_drones):
                self.drone_mode[i] = 2
                self.recharge_countdown[i] = max(int(round(i * self.launch_stagger_s / self.dt_s)), 1)
            if self._takeoff_steps() > 0 and 0 not in self.disabled_drones:
                # the first drone launches at once, but its climb takes takeoff_s like every other launch
                self.drone_mode[0] = 2
                self.recharge_countdown[0] = 1
                self._takeoff_left[0] = self._takeoff_steps()
            for i in self.disabled_drones:
                self.drone_mode[i] = 4
        self.visited[:] = 0
        self.covered[:] = 0
        self.belief[:] = self.belief_floor
        self.discovered[:] = 0
        # All slots start at the highest altitude level (terrain-safe default).
        # The policy is free to descend to lower levels as it learns the terrain.
        self.drone_alt[:] = self.n_alt_levels - 1
        self.victim_lost = np.zeros(self.n_victims, dtype=np.int32)
        self.sim_time_s = 0.0
        # Re-roll victim positions for this episode so layouts vary by seed.
        self.victims = self._make_victims(seed + 11)
        self.victim_xy = np.array([[v["x"], v["y"]] for v in self.victims], dtype=np.float32)
        self.victim_cell = np.array(
            [self._xy_to_cell(v["x"], v["y"]) for v in self.victims], dtype=np.int32
        )
        self.victim_heatmap = self._victim_heatmap(self.victims)
        # Fix 1: seed belief from each victim's current-episode LKP (spawn cell).
        # ORDERING: must run AFTER victim_cell is updated above so peaks are
        # placed at THIS episode's victim positions, not the previous episode's.
        # lkp_peak=0.10 < discovery_threshold=0.50 so the prior alone (or a
        # single weak edge hit) cannot trigger discovery; multiple or close-range
        # positive observations are still required to cross the threshold.
        if self.lkp_sigma_m > 0.0 and self.n_victims > 0:
            _xs = np.arange(self.grid_n, dtype=np.float32)[:, None]
            _ys = np.arange(self.grid_n, dtype=np.float32)[None, :]
            _sigma_c = max(self.lkp_sigma_m / float(self.cell_m), 0.1)
            _inv2s2 = 0.5 / (_sigma_c ** 2)
            # Own RNG stream so a nonzero offset doesn't shift any other
            # per-episode draw (episodes stay comparable across offsets).
            _off_rng = np.random.default_rng(int(seed) + 23)
            for _vi in range(self.n_victims):
                _gx = float(self.victim_cell[_vi, 0])
                _gy = float(self.victim_cell[_vi, 1])
                if self.victim_placement == "lkp_gaussian":
                    # the planner's prior: centred where the person is likely to be (the LKP moved along their travel), in cell-index units
                    _gx = self.prior_mean_xy[0] / float(self.cell_m) - 0.5
                    _gy = self.prior_mean_xy[1] / float(self.cell_m) - 0.5
                elif self.lkp_offset_m > 0.0:
                    _ang = float(_off_rng.uniform(0.0, 2.0 * math.pi))
                    _gx += self.lkp_offset_m / float(self.cell_m) * math.cos(_ang)
                    _gy += self.lkp_offset_m / float(self.cell_m) * math.sin(_ang)
                _gauss = self.lkp_peak * np.exp(
                    -((_xs - _gx) ** 2 + (_ys - _gy) ** 2) * _inv2s2
                )
                self.belief = np.maximum(self.belief, _gauss.astype(np.float32))
            self.belief = np.clip(self.belief, 0.001, 0.999).astype(np.float32)
        # Resolve time-of-day for the new episode.
        if self.time_of_day_mode == "random":
            self.current_time_of_day = float(self.ep_rng.uniform(0.0, 1.0))
        elif self.time_of_day_mode == "diurnal":
            # Map episode index modulo a 24 h cycle (use seed parity for now).
            self.current_time_of_day = float((seed % 24) / 24.0)
        else:  # "fixed"
            self.current_time_of_day = float(self.time_of_day_fixed)
        # Update per-episode sensor detection capability for this episode's TOD
        # (background-vs-target thermal contrast -- see _compute_sensor_tod()).
        _day_factor = 0.5 * (1.0 - math.cos(2.0 * math.pi * self.current_time_of_day))
        self._effective_tp, self._effective_fp = self._compute_sensor_tod(_day_factor)
        self._effective_tp *= self._dr_tp_scale
        self._effective_fp = min(self._effective_fp * self._dr_fp_scale, 0.20)
        # Bind the mobility model to this episode (reproducible against the seed, as in paper 2) and assign each victim's behaviour. A no-op when disabled.
        self.mobility.rng = np.random.default_rng(int(seed) + 9871)
        self.mobility.time_of_day = self.current_time_of_day
        self.mobility.assign(self.victim_xy)
        self.flight_step_rows = []
        self.belief_snapshots = []
        self.lte_step_rows = []
        self.victim_step_rows = []
        self.lte_running_sum = {
            "rssi": 0.0,
            "sinr": 0.0,
            "path_loss": 0.0,
            "cqi": 0.0,
            "pdcch_dci": 0.0,
            "bler": 0.0,
            "pusch_tput": 0.0,
            "pdsch_tput": 0.0,
            "rb_util": 0.0,
            "latency_ms": 0.0,
            "eta_conf": 0.0,
        }
        self.lte_running_count = 0
        self.last_eta_per_drone = np.full(self.n_drones, 0.5, dtype=np.float32)
        # Reset handover tracker so no spurious penalty fires on the first step.
        self._prev_tower_idx = np.full(self.n_drones, -1, dtype=np.int32)

        # Sample this episode's LTE severity (+ optional mid-episode
        # transition) from the curriculum distribution, if one is configured.
        # Runs AFTER _reset_drones() so the PX4/ns-3 subclass has connected
        # its daemon before set_lte_severity() reconfigures it, and before the
        # first step()'s LTE sample so the starting tier is already applied.
        self._sample_episode_lte()

        if self._link is not None:
            self._link.reset(np.random.default_rng([int(seed), 0x4C54]))     # own stream: every controller and arm of one seed starts from the same draws
            self._net[:] = 0.0
            self._rep_ema[:] = 1.0
            self._fleet_stats.update({"commands": 0, "commands_lost": 0, "command_retries": 0})
        if self._v7 is not None:
            self._v7.reset(int(seed))
            self._fleet_stats.update({"commands": 0, "commands_lost": 0, "command_retries": 0})
        self._phi = 0.0
        for i in range(self.n_drones):
            self._rep[i] = self._true_report(i)
        self._first_find_s = -1.0
        self._cov_at = {}

        obs = self._observe()
        info = {"reset_seed": int(seed), "lte_severity": str(self.current_lte_severity)}
        return obs, info

    def _true_report(self, i: int) -> np.ndarray:
        """Drone ``i``'s state as its report carries it (obs slots 0-6)."""
        d = self.drones[i]
        return np.array([d.x / self.world_m, d.y / self.world_m, d.z / 200.0, (d.yaw + math.pi) / (2.0 * math.pi),
                         d.speed / max(self._nominal["max_speed_mps"], 1e-6), float(d.battery / max(self.battery_capacity_j, 1e-6)),
                         1.0 if int(self.drone_mode[i]) != 0 else 0.0], dtype=np.float32)

    def _airborne(self) -> np.ndarray:
        return np.array([int(self.drone_mode[i]) in (0, 1) and not self._crashed[i] and self.drones[i].battery > 0.0
                         for i in range(self.n_drones)], dtype=bool)

    def step(self, action: np.ndarray):
        self.step_idx += 1
        self.sim_time_s += self.dt_s
        # Apply a scheduled mid-episode LTE severity transition (if any) before
        # this step's channel sample, so the policy sees the new regime.
        self._maybe_apply_lte_transition()
        action = np.asarray(action, dtype=np.int64)
        # Split joint action into waypoint and altitude sub-actions.
        # Layout: [wp_0 .. wp_{N-1}, alt_0 .. alt_{N-1}]
        # Backwards-compat: if action length == n_drones (old format), treat
        # all as waypoint actions and keep current altitude levels unchanged.
        if len(action) >= 2 * self.n_drones:
            wp_actions = action[: self.n_drones]
            alt_actions = np.clip(action[self.n_drones : 2 * self.n_drones], 0, self.n_alt_levels - 1)
        else:
            wp_actions = action[: self.n_drones]
            alt_actions = self.drone_alt.copy()

        # ── Mobile-victim update (paper 2) ────────────────────────────────
        # Undiscovered, not-yet-lost victims move under their assigned behaviour; the cell cache and heatmap follow, so detection and the terminal MSE track the
        # current ground truth. Static experiments (mobility disabled) skip it: their victim is fixed at reset().
        if self.mobility_enabled:
            _alive = (self.discovered == 0) & (self.victim_lost == 0)
            self.victim_xy = self.mobility.step(self.victim_xy, _alive)
            self.victim_heatmap[:] = 0.0
            for _v in range(self.n_victims):
                _gx, _gy = self._xy_to_cell(float(self.victim_xy[_v, 0]), float(self.victim_xy[_v, 1]))
                self.victim_cell[_v, 0] = _gx
                self.victim_cell[_v, 1] = _gy
                self.victim_heatmap[_gx, _gy] = 1.0

        # ── Periodic belief diffusion ─────────────────────────────────────
        # (static victims: see the belief_diffuse_sigma comment in __init__ for why this smoothing runs even when nothing moves -- sustained full-map coverage
        # after the first find; mobile victims: movement uncertainty, paper 2's reading.)
        if self.belief_diffuse_sigma > 0.0 and (self.step_idx % self.belief_diffuse_interval == 0):
            self.belief = np.clip(
                gaussian_filter(self.belief, sigma=self.belief_diffuse_sigma, mode="reflect"),
                0.001, 0.999,
            ).astype(np.float32)

        # ── Drone control: mode transitions + PID step ───────────────────
        # Two modes:
        #   0 = ACTIVE      — under policy control, executes commanded target.
        #   1 = RTH         — low-battery return-to-home; autopilot flies back
        #                     to the launch pad and lands.
        #   2 = RECHARGING  — landed, battery topping up; only reached when
        #                     recharge_enable and sorties remain (see __init__).
        # Transition rule (math-backed):
        #   ACTIVE → RTH  when  t_remaining ≤ rth_safety_factor × t_to_home + rth_buffer_s
        #                 where t_remaining = battery / max_drain (steps × dt_s)
        #                 and   t_to_home   = dist_home / v_max (seconds).
        # The drone still senses + detects during RTH (sensor active in
        # flight); on touch-down (or if the battery dies mid-return) it either
        # recharges and resumes (recharge_enable, sorties remain) or lands and
        # parks for the rest of the episode.
        step_penalty = 0.0
        if self._link is not None:
            # this second's packets: every airborne drone's report and the controller's command to each drone (used if the drone takes one)
            # every drone with its radio on gets this second's draws (a drone on the pad that relaunches during the step sends its first report
            # over LTE too); drones parked for the mission or crashed are off the air
            _xyz = np.array([[d.x, d.y, d.z] for d in self.drones], dtype=np.float64)
            _radio = np.array([int(self.drone_mode[i]) != 4 and not self._crashed[i] for i in range(self.n_drones)], dtype=bool)
            self._lstep = self._link.step(_xyz, _radio)
        if self._v7 is not None:
            self._v7.wp_actions = wp_actions
            self._v7.link_step()                       # this second's frames, telemetry, commands, heartbeat
            self._v7.failsafe()                        # PX4 datalink loss -> RTL
        if self.fleet_enabled:
            step_penalty += self._fleet_control_step(wp_actions, alt_actions)
        else:
            max_drain = self.battery_drain_per_step + self.battery_drain_speed_coef
            for i in range(self.n_drones):
                mode = int(self.drone_mode[i])
                drone = self.drones[i]
                home_x = float(self.home_xy_per_drone[i, 0])
                home_y = float(self.home_xy_per_drone[i, 1])

                if mode == 2:  # RECHARGING — landed, grounded, no sensing/motion.
                    self.recharge_countdown[i] -= 1
                    if self.recharge_countdown[i] <= 0:
                        # Recharge complete: same airframe resumes ACTIVE with a
                        # fresh battery. PID integrator reset -- it was stale
                        # (accumulated against the pre-landing trajectory) and
                        # would otherwise cause an unwanted transient on departure.
                        drone.battery = self.battery_capacity_j
                        self.drone_mode[i] = 0
                        self.sortie_count[i] += 1
                        self.pid_int[i, 0] = 0.0
                        self.pid_int[i, 1] = 0.0
                        self.pid_prev_err[i, 0] = 0.0
                        self.pid_prev_err[i, 1] = 0.0
                        self.drone_alt[i] = self.n_alt_levels - 1
                    continue

                if mode == 1:  # RTH — autopilot toward home, then land
                    self.steps_in_rth[i] += 1
                    dist_home = math.hypot(drone.x - home_x, drone.y - home_y)
                    # Touch-down (reached pad) or forced recovery (battery died in
                    # flight): recharge-and-resume if enabled and sorties remain,
                    # else land and park for the rest of the episode. Without this
                    # branch the drone would hang in mode==1 forever.
                    battery_dead_in_flight = drone.battery <= 0.0
                    if dist_home <= self.arrival_radius_m or battery_dead_in_flight:
                        drone.vx = 0.0; drone.vy = 0.0; drone.speed = 0.0
                        drone.x = home_x; drone.y = home_y
                        if self.recharge_enable and int(self.sortie_count[i]) < self.max_sorties:
                            self.drone_mode[i] = 2
                            self.recharge_countdown[i] = max(int(self.recharge_s / self.dt_s), 1)
                            drone.battery = 0.0  # telemetry placeholder while grounded
                        else:
                            drone.battery = 0.0
                        continue
                    # RTH in transit: force highest altitude for terrain clearance.
                    self.drone_alt[i] = self.n_alt_levels - 1
                    self.targets[i, 0] = home_x
                    self.targets[i, 1] = home_y
                    self.target_hold_remaining[i] = self.action_hold_steps
                    self._update_pid(i, self.targets[i])
                    continue

                # mode == 0: ACTIVE.  Check if RTH must be armed THIS step.
                dist_home = math.hypot(drone.x - home_x, drone.y - home_y)
                t_to_home_s = dist_home / max(self.max_speed_mps, 1e-6)
                # Remaining flight time at the worst-case drain rate (= max speed).
                # battery (joules) / max_drain (J/step) × dt_s gives seconds.
                t_remaining_s = (drone.battery / max(max_drain, 1e-9)) * self.dt_s
                rth_threshold_s = self.rth_safety_factor * t_to_home_s + self.rth_buffer_s
                if t_remaining_s <= rth_threshold_s:
                    self.drone_mode[i] = 1
                    self.steps_in_rth[i] += 1
                    # Climb to highest altitude for terrain-safe RTH transit.
                    self.drone_alt[i] = self.n_alt_levels - 1
                    self.targets[i, 0] = home_x
                    self.targets[i, 1] = home_y
                    self.target_hold_remaining[i] = self.action_hold_steps
                    # PID integrator was tuned to the old (outbound) waypoint;
                    # reset it so the homebound trajectory doesn't waste battery
                    # on a long integral-windup-driven turnaround.
                    self.pid_int[i, 0] = 0.0
                    self.pid_int[i, 1] = 0.0
                    self.pid_prev_err[i, 0] = home_x - drone.x
                    self.pid_prev_err[i, 1] = home_y - drone.y
                    self._update_pid(i, self.targets[i])
                    continue

                # ACTIVE under policy control — use commanded waypoint + altitude.
                dx = float(self.targets[i, 0] - drone.x)
                dy = float(self.targets[i, 1] - drone.y)
                dist_to_target = math.sqrt(dx * dx + dy * dy)
                if self.target_hold_remaining[i] <= 0 or dist_to_target <= self.arrival_radius_m:
                    tx, ty = self._target_xy(i, int(wp_actions[i]))
                    self.targets[i, 0] = tx
                    self.targets[i, 1] = ty
                    self.target_hold_remaining[i] = self.action_hold_steps
                    # Altitude commit: enforce terrain-safety floor before applying.
                    _cmd_alt = int(np.clip(alt_actions[i], 0, self.n_alt_levels - 1))
                    self.drone_alt[i] = self._terrain_safe_alt_level(drone.x, drone.y, _cmd_alt)
                else:
                    self.target_hold_remaining[i] -= 1
                self._update_pid(i, self.targets[i])

        # Update lost-victim status from survival windows.
        newly_lost = 0
        for v_idx, victim in enumerate(self.victims):
            if self.discovered[v_idx] or self.victim_lost[v_idx]:
                continue
            if self.victim_dies and self.sim_time_s >= float(victim["window_end"]):
                self.victim_lost[v_idx] = 1
                newly_lost += 1

        newly_visited = 0
        newly_revisited = 0
        newly_discovered = 0
        info_gain_total = 0.0
        near_threshold_total = 0.0
        p_alive_at_detect: List[float] = []

        # Vectorised batch LTE sampling — pass drone AGL altitudes for 3D
        # path-loss distance correction (higher AGL → shorter 3D distance to
        # tower → slightly better SINR, especially when close to towers).
        # Reuse pre-allocated buffers (SPS optimisation): avoids two
        # np.array() allocations and the per-step Python list comprehension
        # for altitude lookup (now a single np.take into the cached
        # _alt_levels_m_np).  Numerics identical to the previous path.
        _xy_buf = self._drones_xy_buf
        for _i, _d in enumerate(self.drones):
            _xy_buf[_i, 0] = _d.x
            _xy_buf[_i, 1] = _d.y
        drones_xy_arr = _xy_buf
        np.take(self._alt_levels_m_np, self.drone_alt, out=self._drones_z_buf, mode="clip")
        drones_z_arr = self._drones_z_buf
        # Hot-path: skip list-of-dicts construction when we don't need
        # per-drone dicts.  Detailed step-logging path still gets them.
        _skip = (self.training_lite and not self.detailed_step_logging)
        if self._link is None and self._v7 is None:
            lte_metrics_step = self._sample_lte_metrics_batch(drones_xy_arr, drones_z_arr, _skip_dicts=_skip)
        else:
            # the ns-3 link: detection is gated per drone-second by the report's fate below, never scaled by an eta
            lte_metrics_step = []
            self._last_lte_eta_arr[:] = 1.0
        # When _skip=True the batch sampler returns []; per-drone lookups in
        # the loop below read from the cached per-drone arrays instead of
        # the (now-empty) list.
        _eta_arr = self._last_lte_eta_arr
        _detailed_lte = bool(lte_metrics_step)

        dense_search_reward = 0.0
        if self._v7 is not None:
            _f, _nw = self._v7.apply_evidence()      # the frames delivered by now, each from the pose it was captured at
            _dcov, _dpos = self._v7.take_gains()
            dense_search_reward = self.coverage_dense_coef * _dcov + self.pos_coef * _dpos
            newly_discovered += len(_f)
            p_alive_at_detect.extend(_f)             # the discovery reward's survival weight, as the environment's own sensing records it
            newly_visited += _nw
        for d_idx, drone in enumerate(self.drones if self._v7 is None else ()):
            if self.fleet_enabled and (int(self.drone_mode[d_idx]) in GROUND_MODES or self._crashed[d_idx]):
                continue  # on the ground: camera sees the pad, not the search area
            # Where the camera's optical axis meets the ground (== the drone's
            # own position unless the fixed camera's tilt is modelled).
            _cam_x, _cam_y = self._camera_ground_point(d_idx) if self.camera_tilt_enabled else (drone.x, drone.y)
            gx, gy = self._xy_to_cell(_cam_x, _cam_y)
            if self.visited[gx, gy] == 0:
                newly_visited += 1
            else:
                newly_revisited += 1
            self.visited[gx, gy] += 1

            # V10: footprint coverage — altitude-scaled footprint.
            # Lower altitude → narrower footprint (camera FoV geometry);
            # higher altitude → wider footprint.  Per-altitude offset arrays
            # are pre-cached at init so this is a fast indexed lookup.
            # the level the drone is at (with finite climb / descent rates, the commanded level is reached only after the transit)
            _d_alt_lvl = (int(np.argmin(np.abs(self._alt_levels_m_np - drone.z))) if (self.climb_mps > 0.0 or self.position_law == "approach")
                          else int(self.drone_alt[d_idx]))
            _cov_offs = self._cov_offsets_per_alt[_d_alt_lvl]
            xs = _cov_offs[:, 0] + gx
            ys = _cov_offs[:, 1] + gy
            in_bounds = (xs >= 0) & (xs < self.grid_n) & (ys >= 0) & (ys < self.grid_n)
            xs = xs[in_bounds]; ys = ys[in_bounds]
            if self._link is not None:
                _seen = bool(self._lstep.report_ok[d_idx])                     # the report did not reach the controller: this second's look is lost
            else:
                _seen = True
            if xs.size and _seen:
                self.covered[xs, ys] += 1
                if self._covered_by is not None:
                    self._covered_by[xs, ys] |= np.uint8(1 << min(d_idx, 7))

            lte_metrics = lte_metrics_step[d_idx] if _detailed_lte else None

            # Dead drones (battery == 0) are grounded: no sensors, no comms.
            # Skip victim detection for this drone — it can no longer transmit
            # detections back to GCS (consistent with battery death semantics).
            if drone.battery <= 0.0:
                continue
            if not _seen:
                continue       # nothing reached the ground: no detection, no negative evidence either (a lost frame is not an observation)

            # Fix 2 + Fix 4: Bayesian belief update over the full sensing circle.
            # Negative (Koopman) updates on empty cells shift probability mass
            # toward unsearched regions; distance-based tp_eff decay (lateral
            # range curve) replaces the previous hard-cutoff binary model.
            mask_alive = (self.discovered == 0) & (self.victim_lost == 0)
            eta = float(_eta_arr[d_idx])
            drone_gx, drone_gy = gx, gy
            # Select pre-cached sensing parameters for this drone's altitude level.
            # Lower altitude → smaller sensing radius + tighter lateral range
            # curve → sharper but narrower detection footprint.
            _s_alt = _d_alt_lvl  # same index as coverage (set above)
            _sense_offs = self._sense_offsets_per_alt[_s_alt]
            _sense_r = self._sense_radius_per_alt[_s_alt]
            _inv_2s2 = self._inv_2s2_per_alt[_s_alt]
            _raw_cxs = drone_gx + _sense_offs[:, 0]
            _raw_cys = drone_gy + _sense_offs[:, 1]
            _in_bounds = (
                (_raw_cxs >= 0) & (_raw_cxs < self.grid_n)
                & (_raw_cys >= 0) & (_raw_cys < self.grid_n)
            )
            _cxs = np.clip(_raw_cxs, 0, self.grid_n - 1)
            _cys = np.clip(_raw_cys, 0, self.grid_n - 1)
            # Continuous drone-position → cell-centre distance for range curve.
            _cell_cxs = (_cxs + 0.5) * float(self.cell_m)
            _cell_cys = (_cys + 0.5) * float(self.cell_m)
            _dist_ms = np.hypot(_cam_x - _cell_cxs, _cam_y - _cell_cys)
            _in_range = _dist_ms <= _sense_r
            _valid = _in_bounds & _in_range
            if _valid.any():
                # Half-normal lateral range curve (Fix 4) — sigma scales with altitude.
                _dist_factors = np.exp(-_dist_ms * _dist_ms * _inv_2s2)
                _forests = self.forest_density[_cxs, _cys]
                # Altitude-adjusted slope occlusion (Waharte & Trigoni 2010).
                # At lower altitude the sensor is closer to terrain features:
                # slope shadowing increases proportionally.  Scale factor:
                #   alt_ref/alt_m = 1.0 at 120 m, 1.5 at 80 m, 3.0 at 40 m.
                # Capped at 1.6 to prevent excessive penalty at 40 m that
                # would make low-altitude flight always worse (physically the
                # closer geometry also resolves the slope face better).
                _alt_m = float(self.alt_levels_m[_s_alt])
                _slope_scale = min(self.alt_ref_m / max(_alt_m, 1.0), 1.6)
                _slope_occl = np.clip(1.0 - 0.40 * self.slope_map[_cxs, _cys] * _slope_scale, 0.0, 1.0)
                _tp_effs = np.clip(
                    self._effective_tp * self.tp_alt_scale[_s_alt] * eta
                    * (1.0 - 0.7 * _forests) * _slope_occl * _dist_factors,
                    0.01, 0.99,
                )
                # Victim-in-cell lookup for each offset entry.
                _n_sense = len(_sense_offs)
                _victim_at = np.full(_n_sense, -1, dtype=np.int32)
                for _vi in range(self.n_victims):
                    if mask_alive[_vi]:
                        _vcx = int(self.victim_cell[_vi, 0])
                        _vcy = int(self.victim_cell[_vi, 1])
                        _match = _valid & (_cxs == _vcx) & (_cys == _vcy) & (_victim_at < 0)
                        _victim_at[_match] = _vi
                _has_victim = _victim_at >= 0
                # Random draws — one per offset cell.
                _rands = self.ep_rng.random(_n_sense)
                # Positive obs if victim present and sensor fires; else false-positive draw.
                # Same 0.20 cap _compute_sensor_tod applies, after the altitude profile.
                _fp = min(self._effective_fp * self.fp_alt_scale[_s_alt], 0.20)
                _obs_pos = np.where(_has_victim, _rands < _tp_effs, _rands < _fp)
                # Vectorised Bayesian update (Fix 2: includes negative updates
                # on all in-range empty cells — Koopman rule of subtraction).
                _priors = self.belief[_cxs, _cys]
                _num_p = _tp_effs * _priors
                _den_p = np.maximum(_num_p + _fp * (1.0 - _priors), 1e-6)
                _num_n = (1.0 - _tp_effs) * _priors
                _den_n = np.maximum(_num_n + (1.0 - _fp) * (1.0 - _priors), 1e-6)
                _posts = np.where(_obs_pos, _num_p / _den_p, _num_n / _den_n)
                _posts = np.clip(_posts, 0.001, 0.999).astype(np.float32)
                self.belief[_cxs[_valid], _cys[_valid]] = _posts[_valid]
                info_gain_total += float(np.abs(_posts[_valid] - _priors[_valid]).sum())
                # Discovery: sensor must fire a positive observation at the
                # victim's cell AND belief must cross the threshold.
                # obs_positive guard prevents the LKP prior alone triggering discovery.
                _disc_mask = _valid & _has_victim & _obs_pos & (_posts >= self.discovery_threshold)
                for _oi in np.where(_disc_mask)[0]:
                    _v = int(_victim_at[_oi])
                    if self.discovered[_v] == 0:
                        self.discovered[_v] = 1
                        newly_discovered += 1
                        _surv = float(self.victims[_v]["survival_s"])
                        _elapsed = max(
                            self.sim_time_s - float(self.victims[_v]["window_start"]), 0.0
                        )
                        p_alive_at_detect.append(math.exp(-_elapsed / max(_surv, 1e-6)))

                # Near-threshold confirmation bonus (see near_threshold_bonus_coef
                # comment in __init__): dense reward for belief mass sitting on
                # a real, not-yet-discovered victim's cell just under
                # discovery_threshold, while it's actually in range this step --
                # encourages sticking around for the confirming look rather than
                # moving on from a near-miss.
                if self.near_threshold_bonus_coef > 0.0:
                    _undiscovered_by_victim = self.discovered == 0
                    _victim_at_clip = np.clip(_victim_at, 0, self.n_victims - 1)
                    _is_undiscovered = np.where(_has_victim, _undiscovered_by_victim[_victim_at_clip], False)
                    _near_mask = _valid & _is_undiscovered & (_posts < self.discovery_threshold)
                    near_threshold_total += float(_posts[_near_mask].sum())

            if self.detailed_step_logging:
                self.flight_step_rows.append(
                    {
                        "step": self.step_idx,
                        "drone_id": d_idx,
                        "x": drone.x,
                        "y": drone.y,
                        "z": drone.z,
                        "yaw": drone.yaw,
                        "speed": drone.speed,
                        "battery": drone.battery,
                        "target_x": float(self.targets[d_idx, 0]),
                        "target_y": float(self.targets[d_idx, 1]),
                        "visited_cells_total": int((self.covered > 0).sum()),
                        "coverage": float((self.covered > 0).sum() / max(self.n_cells, 1)),
                    }
                )

        # The controller's view: a drone whose report arrived (or that sits on the pad, on the dock's own link) is seen as it is now; the others keep
        # their last received report (paper 2's zero-order hold). Report delivery as the controller measures it is the policy's link slot.
        if self._link is not None:
            st = self._lstep
            air = self._airborne()
            a = 1.0 - math.exp(-self.dt_s / 10.0)
            for i in range(self.n_drones):
                if air[i]:
                    ok = bool(st.report_ok[i])
                    self._net[0] += 1.0
                    self._net[3] += float(st.report_tx[i])
                    if ok:
                        self._net[1] += 1.0
                        self._net[2] += float(st.report_lat_ms[i])
                    self._rep_ema[i] += a * (float(ok) - self._rep_ema[i])
                    if not ok:
                        continue
                self._rep[i] = self._true_report(i)
            self.last_eta_per_drone[:] = self._rep_ema
        if self._v7 is not None:
            self._v7.apply_pending_commands()          # uploads that completed late (protocol retries) take effect now
            self._v7.advance_sweeps()                  # before the next observation: a drone mid-sweep is not choosing a cell
            self._v7.controller_view()
        if newly_discovered and self._first_find_s < 0:
            self._first_find_s = float(self.sim_time_s)
        if self.step_idx in (900, 1800, 3600, 7200):
            self._cov_at[self.step_idx] = self._v7.coverage() if self._v7 is not None else float((self.covered > 0).sum() / max(self.n_cells, 1))

        # Aggregate per-drone LTE metrics into per-step means.  Cached in
        # _sample_lte_metrics_batch (single numpy mean over the stacked
        # metric arrays) — no list-of-dicts re-iteration here on the hot
        # path.  Numerics identical to the prior double-loop rebuild.
        lte_mean = self._last_lte_means
        self.lte_running_count += 1
        for key, value in lte_mean.items():
            self.lte_running_sum[key] += float(value)
        # Cache per-drone eta_conf for the next observation tick — copy from
        # the per-drone cached array (populated by the batch sampler).
        if self._link is None:
            self.last_eta_per_drone[:] = self._last_lte_eta_arr
        if self.detailed_step_logging:
            self.lte_step_rows.append({"step": self.step_idx, **lte_mean})
            # Per-victim trajectory + TOD/sensor state for paper analysis.
            _tod = float(self.current_time_of_day)
            _day_f = 0.5 * (1.0 - math.cos(2.0 * math.pi * _tod))
            for _vi in range(self.n_victims):
                _v_obj = self.victims[_vi]
                _surv = float(_v_obj.get("survival_s", 1.0))
                _elapsed = max(self.sim_time_s - float(_v_obj.get("window_start", 0.0)), 0.0)
                _p_alive = math.exp(-_elapsed / max(_surv, 1e-6))
                self.victim_step_rows.append({
                    "step": int(self.step_idx),
                    "victim_id": _vi,
                    "x": float(self.victim_xy[_vi, 0]),
                    "y": float(self.victim_xy[_vi, 1]),
                    "discovered": int(self.discovered[_vi]),
                    "p_alive": float(_p_alive),
                    "time_of_day": _tod,
                    "day_factor": float(_day_f),
                    "sensor_mode": self.sensor_mode,
                    "effective_tp": float(self._effective_tp),
                    "effective_fp": float(self._effective_fp),
                })

        if (not self.training_lite) and ((self.step_idx % 20 == 0) or (self.step_idx == self.episode_steps)):
            self.belief_snapshots.append(
                {
                    "step": self.step_idx,
                    "belief": self.belief.copy(),
                    "coverage": float((self.covered > 0).sum() / max(self.n_cells, 1)),
                }
            )

        coverage = self._v7.coverage() if self._v7 is not None else float((self.covered > 0).sum() / max(self.n_cells, 1))

        # Discovery reward weighted by P_alive at detection (gives partial
        # credit for late finds and zero for finds after the survival window).
        weighted_discoveries = float(sum(p_alive_at_detect)) if p_alive_at_detect else 0.0

        # Dispersion bonus (paper 2): the swarm is paid for spreading out -- mean pairwise distance over the world side -- so it does not cluster on one find.
        # 0 by default (every kit experiment); paper 2's experiments use 0.08.
        if self.n_drones > 1 and self.dispersion_coef > 0.0:
            _xy = np.array([[d.x, d.y] for d in self.drones], dtype=np.float64)
            _diff = _xy[:, None, :] - _xy[None, :, :]
            _iu = np.triu_indices(self.n_drones, k=1)
            dispersion_reward = self.dispersion_coef * (float(np.sqrt((_diff * _diff).sum(-1)[_iu]).mean()) / max(float(self.world_m), 1.0))
        else:
            dispersion_reward = 0.0

        # LTE-quality dense reward: rewards the agent for maintaining a high
        # link quality.  This makes clean channel conditions consistently
        # outperform degraded ones — without it, ~95% of the per-step reward
        # (exploration + coverage) is identical across channel conditions and
        # LTE differences vanish into training noise. Off by default.
        if self.lte_quality_coef > 0.0:
            lte_quality_reward = self.lte_quality_coef * float(lte_mean.get("eta_conf", 0.0))
        else:
            lte_quality_reward = 0.0

        reward = (
            self.discovery_bonus * weighted_discoveries
            + self.exploration_coef * newly_visited
            + self.info_gain_coef * info_gain_total
            + self.near_threshold_bonus_coef * near_threshold_total
            + lte_quality_reward
            + dispersion_reward
            + dense_search_reward
            - self.revisit_penalty_coef * newly_revisited
            - self.victim_lost_penalty * newly_lost
            - self.step_cost
            - step_penalty
        )

        # Episode termination: time-out, or the drone is out of service
        # (battery dead after landing/parking, with no recharge coming --
        # mode==2 RECHARGING also reads battery<=0 as a telemetry
        # placeholder, but it's NOT dead, it's about to resume, so it's
        # explicitly excluded here).
        all_dead = all(
            bool(self._crashed[i]) or int(self.drone_mode[i]) == 4
            or (d.battery <= 0.0 and int(self.drone_mode[i]) not in (2, 3))
            for i, d in enumerate(self.drones)
        )
        # Track whether every victim is accounted for (info/telemetry only).
        # We do NOT terminate on mission_resolved: in a realistic SAR sweep,
        # the drone continues to cover the remaining area even after the
        # victim is found — confirming no secondary casualties and maximising
        # area coverage (the primary training objective).  Ending the episode
        # at discovery capped coverage at ~50 % regardless of total steps
        # because the agent never had time to sweep post-discovery.
        mission_resolved = (
            int(self.discovered.sum()) + int(self.victim_lost.sum())
        ) >= int(self.n_victims) and int(self.n_victims) > 0
        timed_out = self.step_idx >= self.episode_steps
        terminated = bool(all_dead)          # battery exhausted
        truncated = bool(timed_out and not terminated)
        done = terminated or truncated
        if self._v7 is not None and self.potential_shaping:
            _phi = 0.0 if done else self._v7.potential(self.coverage_dense_coef, self.pos_coef)
            reward += self.shaping_gamma * _phi - self._phi
            self._phi = _phi

        if done:
            mse = float(np.mean((self.belief - self.victim_heatmap) ** 2))
            reward -= self.terminal_mse_coef * mse
            if self.coverage_terminal_coef > 0.0:
                reward += self.coverage_terminal_coef * coverage
            # A fleet whose drones are all parked has simply used its packs
            # (crashes were already penalized one by one): end of mission.
            if all_dead and self.step_idx < self.episode_steps and not self.fleet_enabled:
                reward -= self.battery_dead_penalty
        else:
            mse = float(np.mean((self.belief - self.victim_heatmap) ** 2))

        info = {
            "newly_discovered": int(newly_discovered),
            "discovered_total": int(self.discovered.sum()),
            "lost_total": int(self.victim_lost.sum()),
            "newly_lost": int(newly_lost),
            "coverage": coverage,
            "terminal_mse": mse,
            "info_gain": float(info_gain_total),
            "battery_mean": float(np.mean([d.battery for d in self.drones])),
            "battery_min": float(min(d.battery for d in self.drones)),
            "drones_dead": int(sum(1 for d in self.drones if d.battery <= 0.0)),
            "drones_on_ground": int(sum(1 for m in self.drone_mode if int(m) in GROUND_MODES)),
            "lte": lte_mean,
            "lte_running_mean": {
                key: (self.lte_running_sum[key] / max(self.lte_running_count, 1))
                for key in self.lte_running_sum
            },
            "steps": self.step_idx,
            "victims_total": self.n_victims,
            # ── Flight-state telemetry ────────────────────────────────────
            "drone_in_rth": int((self.drone_mode == 1).sum()),
            "drone_recharging": int((self.drone_mode == 2).sum()),
            "sortie_count": int(self.sortie_count.sum()),
            # Current LTE severity tier this step (the network-aware
            # curriculum's per-episode / within-episode selection); "static"
            # when no curriculum distribution is configured.
            "lte_severity": str(self.current_lte_severity),
            # ── Mission-resolution telemetry ──────────────────────────────
            "mission_resolved": bool(mission_resolved),
            "timed_out": bool(truncated),
            "all_dead": bool(all_dead),
            # ── TOD / sensor telemetry ────────────────────────────────────
            # Episode-constant fields; included on every step so _slim_info()
            # can harvest them at episode end without a separate env query.
            "time_of_day": float(self.current_time_of_day),
            "day_factor": float(0.5 * (1.0 - math.cos(2.0 * math.pi * self.current_time_of_day))),
            "sensor_mode": self.sensor_mode,
            "effective_tp": float(self._effective_tp),
            "effective_fp": float(self._effective_fp),
            # Detection criterion, not a per-episode variable -- included so
            # logged CSVs are self-describing about what "detection" means
            # without cross-referencing env.detection_core separately.
            "target_temp_min_c": TARGET_TEMP_MIN_C,
            "target_temp_max_c": TARGET_TEMP_MAX_C,
        }
        info["first_find_s"] = self._first_find_s
        info["coverage_15min"] = self._cov_at.get(900, coverage)
        info["coverage_30min"] = self._cov_at.get(1800, coverage)
        if self._v7 is not None:
            info["coverage_60min"] = self._cov_at.get(3600, coverage)
            info["coverage_120min"] = self._cov_at.get(7200, coverage)
            info.update(self._v7.info())
        if self._link is not None:
            n = self._net
            info.update({"link_reports": n[0], "link_report_delivery": n[1] / max(n[0], 1.0), "link_report_latency_ms": n[2] / max(n[1], 1.0),
                         "link_packets_per_report": n[3] / max(n[0], 1.0), "link_commands": n[4],
                         "link_command_delivery": n[5] / max(n[4], 1.0) if n[4] else 1.0, "link_command_latency_ms": n[7] / max(n[5], 1.0),
                         "link_packets_per_command": n[6] / max(n[4], 1.0) if n[4] else 0.0})
        if self.fleet_enabled:
            covered_any = int((self.covered > 0).sum())
            overlap = int((np.unpackbits(self._covered_by[..., None], axis=-1).sum(-1) >= 2).sum())
            info.update({f"fleet_{k}": v for k, v in self._fleet_stats.items()})
            info["fleet_coverage_overlap"] = overlap / max(covered_any, 1)
            info["fleet_queue_len"] = len(self._swap_queue)
        return self._observe(), float(reward), terminated, truncated, info

    def close(self) -> None:  # noqa: D102
        """Release any resources held by this environment instance."""
        super().close()
        if self._link is not None:
            self._link.close()          # the live ns-3 link owns a process
        if getattr(self, "_v7", None) is not None:
            self._v7.close()
