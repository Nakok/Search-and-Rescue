"""Single-drone PX4 SITL + Gazebo Harmonic + MAVSDK + real ns-3 LENA Gym env.

Subclasses ``AnalyticalDetectionEnv`` rather than reimplementing it.  That class's
belief-map update / coverage tracking / reward assembly / battery bookkeeping
is tightly-coupled, delicately-calibrated state-machine
code (see its module docstring and the many "forensic" calibration comments
throughout ``analytical_env.py``) — safer to reuse it verbatim via
overriding its few already-separate simulator-facing methods than to
extract it into a parallel composed structure with no test coverage to catch
regressions. Overridden methods:

  - ``_reset_drones()``            -- soft-resets the real vehicle via MAVSDK
                                       (or does a full process-group restart
                                       periodically) instead of analytically
                                       placing a ``DroneState``.
  - ``_update_pid(idx, target_xy)`` -- sends a MAVSDK offboard position
                                       setpoint and advances one ``dt_s`` of
                                       real simulated time, then syncs
                                       ``DroneState`` from telemetry, instead
                                       of locally integrating a PID.
  - ``_sample_lte_metrics_batch``   -- ticks the real ns-3 LENA daemon instead
                                       of the analytical 3GPP formula, but
                                       returns the identical per-drone
                                       dict/array shape (via the same
                                       ``eta_conf_from_link_metrics`` used by
                                       the analytical env) so the rest of
                                       ``step()`` is unmodified.
  - ``_observe()`` / ``reset()``    -- layers domain randomization (sensor
                                       noise, camera latency) on top of the
                                       inherited observation/reset logic.
  - ``close()``                     -- tears down the PX4/Gazebo/ns-3 process
                                       group instead of a no-op.
  - ``step()``                      -- (new) polls the real-time thermal
                                       detector against the vehicle's actual
                                       thermal camera feed, alongside (not
                                       instead of) the inherited closed-form
                                       belief update. Opt-in via
                                       ``detection.realtime_enabled`` --
                                       see ``detector/realtime.py``.

STATUS (validated on real hardware -- spark0, 2026-07-01/02): the underlying
PX4 SITL + Gazebo Harmonic + MAVSDK + real backyard-world pipeline WORKS --
confirmed via multiple manual/raw-script flights (arm, takeoff, navigate to
a commanded waypoint, land) against a real PX4-Autopilot v1.15.0 build and
Gazebo Harmonic 8.14.0, in the actual 100x100m backyard world with trees,
house, and vegetation. Several real bugs were found and fixed along the way:
  - ns-3 daemon launch used space-separated argv ("--sock", path) but ns-3's
    CommandLine parser requires "--sock=path" and silently exits 1 otherwise
    (launcher.py._start_ns3_daemon).
  - Vehicle spawn pose defaulted to Gazebo world origin (0,0), which sits
    inside this world's perimeter fence -- collision at spawn corrupted the
    EKF attitude estimate permanently. Fixed via PX4_GZ_MODEL_POSE at the
    yard centre (50,50).
  - The world SDF was missing <spherical_coordinates> (magnetometer field
    reference) and the gz-sim-user-commands-system plugin (needed for the
    model-spawn service) -- both now in generate_backyard_world.py.
  - GZ_SIM_RESOURCE_PATH must be set explicitly on the Gazebo SERVER
    process's own environment (launcher.py._start_gz_sim), not just the
    client's -- otherwise every spawn request silently can't resolve the
    vehicle model regardless of pre-warming.
  - Setting an explicit GZ_PARTITION (originally intended for multi-
    instance-per-node isolation) broke Gazebo/PX4 sensor topic bridging
    outright (continuous "unable to find or subscribe to selected sensor",
    IMU data never flows, EKF never converges, vehicle never becomes
    armable) -- removed; true multi-instance-per-node isolation needs a
    different mechanism, not yet implemented (today's default is one
    instance per node, unaffected).

RESOLVED (2026-07-04): the long-unexplained intermittent connect/arm
timeout through this class's full construction/reset path was the Gazebo
headless-rendering crash all along -- once the vehicle model gained its
thermal camera (2026-07-03), every spawn initialised Ogre's render path,
which selected the cluster's broken hardware EGL device and killed gz sim
before the EKF could ever converge (standalone scripts "worked" because
they predated the camera). Fixed by the EGL software-device shim + warmup
rework + PX4 attach-retry in px4/launcher.py (see gazebo/
egl_software_filter.c and README's "Headless rendering on this cluster"
section). Re-validated end-to-end on a worker node: construction + reset
(gz + PX4 + EKF + arm + ns-3) in ~23s, live YOLO thermal detection active,
5/5 real steps flying.
"""

from __future__ import annotations

import asyncio
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from detector.realtime import LiveThermalDetector
from env.detection_core import eta_conf_from_link_metrics
from env.domain_randomization import (
    DomainRandomizationConfig,
    DomainRandomizationSample,
    DomainRandomizer,
    ObservationDelayBuffer,
)
from ns3.lte_daemon_client import LteDaemonClient
from env.analytical_env import DroneState, AnalyticalDetectionEnv, _LTE_METRIC_KEYS
from px4.launcher import (
    InstanceAddress,
    PX4ProcessGroup,
    default_gz_world_sdf_path,
    default_px4_autopilot_dir,
    default_sar_lte_daemon_bin,
    make_instance_address,
)


class MavsdkBridge:
    """Synchronous facade over MAVSDK's async API for one PX4 instance.

    MAVSDK-Python is async-generator/subscription based; Gym's ``step()`` is
    synchronous.  This bridge runs its own asyncio event loop on a background
    thread, maintains a lock-protected "latest telemetry" cache updated by
    long-running subscription tasks, and exposes plain blocking methods
    (``connect_and_arm``, ``set_position_setpoint``, ``get_state``, ...) that
    marshal onto that loop via ``asyncio.run_coroutine_threadsafe``.
    """

    def __init__(
        self,
        address: InstanceAddress,
        detailed_logging: bool = False,
        system_address: Optional[str] = None,
        home_offset_xy: Tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.address = address
        # Real (non-simulated) flight controller connection string --
        # e.g. "serial:///dev/ttyUSB0:57600" for a telemetry radio or
        # "udpin://:14540" for a companion-computer link. Defaults to None,
        # which preserves this class's existing behavior everywhere else in
        # the codebase: connect to the local SITL UDP port this
        # InstanceAddress derives (`udp://:{address.mavlink_port}`).
        # MAVSDK/MAVLink make no protocol-level distinction between a
        # simulated and a real flight controller, so no other change is
        # needed to talk to real hardware -- see deploy/fly.py, the only
        # caller that passes this.
        self._system_address = system_address
        # MAVSDK/MAVLink report position in a LOCAL NED frame whose origin
        # (0, 0) is wherever the vehicle acquired its home-position lock --
        # NOT wherever this codebase's "world" frame considers (0, 0) to be.
        # Confirmed empirically (2026-07-04) against a live, externally-
        # launched PX4 SITL instance: after arming at Gazebo world (50, 50)
        # (this project's spawn_pose/battery_home_xy convention -- the yard
        # CENTRE, not a corner) and flying to a commanded local setpoint of
        # (30, 20), Gazebo's own ground-truth pose read back (70, 80) --
        # exactly local + (50, 50), the vehicle's own spawn/home point, in
        # BOTH axes. Every consumer of this bridge (PX4GazeboDetectionEnv's
        # belief/coverage grid, deploy/fly.py's RealBeliefTracker) assumes
        # (0, 0) is a CORNER of the search area and (world_m, world_m) the
        # opposite corner -- left uncorrected, the vehicle could only ever
        # reach one quadrant of the intended search area (confirmed: the
        # backyard world's placed victims at Gazebo (25, 25) and (65, 25)
        # fall in the unreachable three quadrants). ``home_offset_xy`` is
        # added to every telemetry read and subtracted from every outgoing
        # setpoint below so every OTHER caller (get_state()/
        # set_position_setpoint()) can keep working in this codebase's
        # "world" frame without knowing this local-frame quirk exists.
        # Defaults to (0, 0) -- a caller that never sets this gets the
        # previous (buggy) pass-through behavior, so this is opt-in, not
        # automatically applied to every existing use of this class.
        self._home_offset_xy = home_offset_xy
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._system: Optional[Any] = None
        self._lock = threading.Lock()
        self._state: Dict[str, float] = {
            "x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0,
            "vx": 0.0, "vy": 0.0,
            "battery_fraction": 1.0,
            "sim_time_s": 0.0,
        }
        # Flight mode string (e.g. "OFFBOARD", "RETURN_TO_LAUNCH", "LAND") --
        # stored separately from _state (a Dict[str, float]) since it's not
        # numeric. "UNKNOWN" until the first telemetry.flight_mode() message
        # arrives. Used by deploy/fly.py to detect a real is_rth condition
        # (either PX4's own onboard failsafe or this bridge's own
        # return_to_launch() call below having taken effect) -- see
        # deploy/fly.py's module docstring for why this matters: before this,
        # nothing in deploy/ ever detected PX4's actual RTL/Land mode, so the
        # trained policy's is_rth observation slot was hardcoded to 0.0 always.
        self._flight_mode: str = "UNKNOWN"
        self._sub_tasks: List[Any] = []
        # Telemetry-subscription health. Set True once the odometry/battery/
        # flight_mode loops start (see _connect_and_arm); flipped False the
        # instant any of them exits -- normally (stream ended) or via an
        # AioRpcError ("Socket closed") when PX4/gz or the mavsdk_server dies.
        # is_healthy() reads this (plus a staleness check) so the env can
        # restart+reconnect instead of flying on frozen telemetry or waiting
        # out a slow step-timeout; _mark_telemetry_dead() logs the closure
        # ONCE (not once per loop per message) so a flaky teardown can't spam
        # a cross-cluster traceback storm (the 2026-07-06 Stage-3 symptom).
        self._telemetry_alive = False
        self._telemetry_error: Optional[str] = None
        # A telemetry cache older than this (seconds) means a subscription
        # silently wedged (stopped delivering without raising) -- also unhealthy.
        self._telemetry_stale_s = 10.0
        # GPS-noise domain randomization: injected in Python rather than
        # via a PX4 SITL param (SIM_GPS_XY_NOISE_DENSITY is not a real
        # parameter on this build -- see px4_params()'s docstring). Applied
        # at the odometry-subscription level (not just the RL observation)
        # so it propagates the same way real GPS noise would: the policy
        # sees it AND, more realistically, position-hold setpoints are
        # tracked against a noisy self-position estimate exactly like a
        # real vehicle's own noisy GPS would produce. Zero by default
        # (no noise) until apply_domain_randomization() sets it per episode.
        self._gps_noise_std_m = 0.0
        self._noise_rng = np.random.default_rng()
        # MAVLink log split into two tiers (2026-07-06):
        #   * COMMAND / lifecycle events (connect/arm/offboard/
        #     position_setpoint_cmd/return_to_launch/arm_denied/telemetry_closed)
        #     -- ALWAYS logged, no flag required: a permanent, modest-volume
        #     audit trail of what this process actually commanded the vehicle.
        #   * high-frequency inbound telemetry STREAMS (odometry/battery/
        #     flight_mode -- hundreds of Hz, ~0.5M lines / ~75 MB per flight)
        #     -- gated behind detailed_logging so they don't flush-per-message
        #     into every worker's /tmp. See _log_mavlink()'s _FIREHOSE_EVENTS.
        # The log file is therefore opened UNCONDITIONALLY now (best-effort: a
        # failed open just disables logging, it never aborts a flight). Written
        # to address.log_dir (per-instance /tmp dir), same file name as before.
        self._detailed_mavlink = bool(detailed_logging)
        self._mavlink_log: Optional[Any] = None
        try:
            import os as _os

            _os.makedirs(address.log_dir, exist_ok=True)
            self._mavlink_log = open(
                _os.path.join(address.log_dir, "mavlink_telemetry.jsonl"), "a", buffering=1
            )
        except Exception as _log_exc:  # noqa: BLE001
            print(f"[mavsdk] WARN: could not open MAVLink log: {_log_exc}", flush=True)
            self._mavlink_log = None

    # Inbound telemetry streams (hundreds of Hz each) -- only written when
    # detailed_logging is on. Every OTHER event is a command/lifecycle event
    # and is always logged.
    _FIREHOSE_EVENTS = frozenset({"odometry", "battery", "flight_mode"})

    def _log_mavlink(self, event: str, **fields: Any) -> None:
        if self._mavlink_log is None:
            return
        if event in self._FIREHOSE_EVENTS and not self._detailed_mavlink:
            return
        import json as _json

        _json.dump({"t": time.time(), "event": event, **fields}, self._mavlink_log)
        self._mavlink_log.write("\n")

    def _run(self, coro, timeout: float = 30.0):
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    def connect_and_arm(self, arm: bool = True) -> None:
        # ``arm=False`` (deploy/fly.py's --dry-run path only -- every
        # existing call site uses the arm=True default, zero behavior
        # change): connects and starts the telemetry subscriptions exactly
        # as normal, but skips the health-wait/arm()/offboard.start() calls
        # below, so a dry run can read real telemetry from a real flight
        # controller without ever arming it or entering offboard mode.
        #
        # The initial connect+arm+offboard-start sequence runs via
        # run_until_complete() on the SAME thread that owns the loop --
        # i.e. the same low-level mechanism asyncio.run() uses -- rather
        # than being submitted cross-thread via run_coroutine_threadsafe
        # onto an already-running run_forever() loop. Diagnosed empirically
        # against a live PX4 SITL instance: the cross-thread-submission
        # form of this exact same connect/arm/offboard sequence reliably
        # hung forever (is_connected never observed True) even though the
        # identical coroutine logic run via plain asyncio.run() in a
        # throwaway script connected in about a second, every time, against
        # the same running instance. Root cause not fully isolated; this
        # restructuring matches the proven-working pattern instead of
        # continuing to rely on the one that reproducibly failed. The loop
        # transitions to run_forever() (for later set_position_setpoint()
        # calls and the persistent telemetry subscriptions) only after this
        # setup coroutine has already completed on it via run_until_complete.
        loop = asyncio.new_event_loop()
        ready = threading.Event()
        error: List[BaseException] = []

        def _thread_main() -> None:
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self._connect_and_arm(arm=arm))
            except BaseException as exc:  # noqa: BLE001 - propagated to caller below
                error.append(exc)
            finally:
                ready.set()
            loop.run_forever()

        self._loop = loop
        self._thread = threading.Thread(target=_thread_main, daemon=True)
        self._thread.start()
        # A fresh PX4 SITL instance takes meaningfully longer than 30s to
        # reach is_armable (EKF2 origin/variance convergence after spawn) --
        # empirically observed 15-25s even after global/home position OK
        # already read True. 120s gives headroom without masking a genuine
        # hang (a real connection failure raises well before this via
        # mavsdk's own errors, not by running out this clock).
        if not ready.wait(timeout=120.0):
            raise TimeoutError("connect_and_arm() setup did not complete within 120s")
        if error:
            raise error[0]

    async def _connect_and_arm(self, arm: bool = True) -> None:
        from mavsdk import System  # lazy import: optional heavy dependency
        from mavsdk.offboard import PositionNedYaw

        system = System(port=self.address.mavsdk_server_port)
        connect_addr = self._system_address or f"udp://:{self.address.mavlink_port}"
        self._log_mavlink("connect_start", mavlink_port=self.address.mavlink_port, system_address=connect_addr)
        await system.connect(system_address=connect_addr)
        async for state in system.core.connection_state():
            if state.is_connected:
                break
        self._log_mavlink("connected")
        # Disable PX4's own SITL battery simulation entirely: its default
        # SIM_BAT_DRAIN=60 drains from 100% to the SIM_BAT_MIN_PCT=50 floor
        # in just 60 SECONDS -- a developer convenience for quickly
        # exercising low-battery failsafe UI, never intended for multi-
        # minute training episodes, and never overridden anywhere in this
        # project. Confirmed empirically (2026-07-03 detailed-logging
        # investigation): battery_fraction dropped 99%->64% within 3
        # seconds of a real hover, triggering PX4's own low-battery
        # failsafe (RTL/Land) every ~30-60s of flight, which then fights
        # the continuous OFFBOARD position setpoints this bridge sends --
        # "Failsafe activated" / "Matching flight task was not able to
        # run" / secondary health-check warnings (including spurious
        # compass-calibration ones) all cascaded from this, and very
        # likely explain most of the wild, out-of-bounds flight observed
        # during that investigation. The RL env already has its own
        # independent, more relevant battery/RTH model (see
        # AnalyticalDetectionEnv's battery config) -- PX4's SITL battery
        # exists only to interfere here, not to inform anything.
        try:
            await system.param.set_param_int("SIM_BAT_ENABLE", 0)
        except Exception as exc:
            print(f"[mavsdk] WARN: failed to disable SIM_BAT_ENABLE: {exc}", flush=True)
        # Wait for at least position/home lock even when not arming (deploy/
        # fly.py's --dry-run path): without this, odometry() streams a
        # degenerate near-(0,0) estimate from an EKF that never acquired a
        # global origin, which isn't a meaningful "real telemetry" read at
        # all -- confirmed live (2026-07-04) against a standalone SITL
        # instance. is_armable itself is a stricter, separate gate (EKF
        # origin/attitude VARIANCE, not just a position fix) only needed
        # immediately before the actual arm() call below.
        async for health in system.telemetry.health():
            if health.is_global_position_ok and health.is_home_position_ok:
                break
        self._log_mavlink(
            "position_ok",
            is_global_position_ok=health.is_global_position_ok,
            is_home_position_ok=health.is_home_position_ok,
        )
        if arm:
            # is_armable lags is_global_position_ok/is_home_position_ok by
            # many seconds while EKF2's origin/attitude variance settles
            # post-spawn -- calling arm() before is_armable is True gets
            # COMMAND_DENIED (diagnosed empirically against a live SITL
            # instance), not a retriable error.
            async for health in system.telemetry.health():
                if health.is_armable:
                    break
            self._log_mavlink("armable")
            # arm() can still return COMMAND_DENIED transiently even after
            # is_armable reads True (a race between the health snapshot and the
            # command, or a preflight check flipping momentarily) -- observed
            # live in the 2026-07-06 Stage-3 finetune. Retry with a short
            # armable re-check rather than failing the whole connect sequence.
            await self._arm_with_retry(system)
            self._log_mavlink("armed")
            await system.offboard.set_position_ned(PositionNedYaw(0.0, 0.0, 0.0, 0.0))
            await system.offboard.start()
            self._log_mavlink("offboard_started")
        self._system = system
        # Run each subscription under _guarded() so a stream closing (PX4/gz
        # or mavsdk_server dying -> AioRpcError "Socket closed") marks the
        # bridge unhealthy and logs ONCE, instead of dying as an uncaught
        # "Task exception was never retrieved" that spams a traceback storm.
        self._telemetry_alive = True
        self._telemetry_error = None
        self._sub_tasks = [
            self._loop.create_task(self._guarded("odometry", self._odometry_loop)),
            self._loop.create_task(self._guarded("battery", self._battery_loop)),
            self._loop.create_task(self._guarded("flight_mode", self._flight_mode_loop)),
        ]

    async def _odometry_loop(self) -> None:
        async for od in self._system.telemetry.odometry():
            pos = od.position_body
            vel = od.velocity_body
            # GPS-noise domain randomization applied here, not to the raw
            # MAVSDK reading: this is purely an OBSERVATION-level effect
            # (what the RL policy believes its position is), not a control
            # one -- PX4's own EKF/position-hold is untouched by this
            # (real, unaffected sensor fusion still runs onboard); only
            # our own bookkeeping (DroneState.x/y, hence the observation
            # encoding) sees the noisy value. Deliberately NOT fed back
            # into set_position_setpoint()'s target (that comes directly
            # from the RL policy's action, not from a position error), so
            # there is no risk of this noise destabilizing actual flight
            # control the way GPS noise fed into a real autopilot's own
            # control loop could.
            noisy_x = float(pos.x_m)
            noisy_y = float(pos.y_m)
            if self._gps_noise_std_m > 0.0:
                noisy_x += float(self._noise_rng.normal(0.0, self._gps_noise_std_m))
                noisy_y += float(self._noise_rng.normal(0.0, self._gps_noise_std_m))
            with self._lock:
                # See __init__'s home_offset_xy docstring: converts MAVSDK's
                # local-NED (origin at the vehicle's own home position) into
                # this codebase's "world" frame (origin at a fixed corner).
                self._state["x"] = noisy_x + self._home_offset_xy[0]
                self._state["y"] = noisy_y + self._home_offset_xy[1]
                self._state["z"] = -float(pos.z_m)  # NED -> AGL-up
                self._state["vx"] = float(vel.x_m_s)
                self._state["vy"] = float(vel.y_m_s)
                self._state["yaw"] = math.atan2(vel.y_m_s, vel.x_m_s)
                self._state["sim_time_s"] = time.monotonic()
            self._log_mavlink(
                "odometry", x=self._state["x"], y=self._state["y"], z=self._state["z"],
                vx=self._state["vx"], vy=self._state["vy"], yaw=self._state["yaw"],
            )

    async def _battery_loop(self) -> None:
        async for batt in self._system.telemetry.battery():
            # mavsdk.telemetry.Battery.remaining_percent is documented as
            # "range: 0 to 100", NOT 0-1 -- confirmed by reading the
            # installed mavsdk-python package's own docstring after a live
            # test against a real (standalone, externally-launched) PX4
            # SITL instance (deploy/fly.py, 2026-07-04) printed a raw
            # 10000% battery reading. Every consumer of this dict key
            # (_update_pid's `effective_battery_capacity_j * state[...]`,
            # deploy/observation.py's assemble_observation) expects a true
            # 0-1 fraction, so it is normalized here, once, at the source.
            with self._lock:
                self._state["battery_fraction"] = float(batt.remaining_percent) / 100.0
            self._log_mavlink("battery", remaining_fraction=self._state["battery_fraction"])

    async def _flight_mode_loop(self) -> None:
        async for mode in self._system.telemetry.flight_mode():
            with self._lock:
                self._flight_mode = mode.name
            self._log_mavlink("flight_mode", mode=mode.name)

    def get_flight_mode(self) -> str:
        with self._lock:
            return self._flight_mode

    async def _guarded(self, which: str, loop_coro_fn) -> None:
        """Run a telemetry subscription loop so its inevitable end -- a normal
        stream close, or an AioRpcError ("Socket closed") when PX4/gz dies --
        is caught and recorded, never raised as an uncaught task exception.
        This turns the old cross-cluster traceback storm into a single
        'bridge unhealthy' line plus a clean reconnect on the next reset."""
        try:
            await loop_coro_fn()
            # Fell out of the async-for without erroring: the server closed the
            # stream gracefully -- still means telemetry has stopped.
            self._mark_telemetry_dead(which, None)
        except asyncio.CancelledError:
            raise  # deliberate shutdown (close() cancels these) -- propagate
        except BaseException as exc:  # noqa: BLE001 -- AioRpcError et al.
            self._mark_telemetry_dead(which, exc)

    def _mark_telemetry_dead(self, which: str, exc: "BaseException | None") -> None:
        with self._lock:
            was_alive = self._telemetry_alive
            self._telemetry_alive = False
            if self._telemetry_error is None:
                self._telemetry_error = (
                    f"{which}:{type(exc).__name__ if exc else 'stream_closed'}"
                )
        # Log exactly once per bridge death (the FIRST loop to notice), so a
        # flaky teardown produces one line, not 3 loops x N messages x M nodes.
        if was_alive:
            detail = f"{type(exc).__name__}: {exc}" if exc is not None else "stream ended"
            print(
                f"[mavsdk] telemetry closed ({which}: {detail}) -- bridge marked "
                f"unhealthy; env will restart+reconnect on next reset.",
                flush=True,
            )
            self._log_mavlink(
                "telemetry_closed", which=which,
                error=type(exc).__name__ if exc else "stream_closed",
            )

    def is_healthy(self) -> bool:
        """True only while the mavsdk connection + telemetry subscriptions are
        live AND fresh. Goes False the moment any stream closes (PX4/gz or the
        mavsdk_server died) or the telemetry cache goes stale (a silently
        wedged stream). _reset_drones() checks this to trigger a clean process
        restart + reconnect instead of teleport/rearm-ing a dead bridge or
        waiting out a step-timeout."""
        with self._lock:
            if not self._telemetry_alive:
                return False
            last = float(self._state.get("sim_time_s", 0.0))
        if last <= 0.0:
            return True  # connected but no odometry message yet -- not stale
        return (time.monotonic() - last) < self._telemetry_stale_s

    async def _arm_with_retry(self, system, attempts: int = 5, delay_s: float = 2.0) -> None:
        """arm() with retry on a transient COMMAND_DENIED. is_armable reading
        True does not guarantee the very next arm() succeeds (EKF/preflight
        state can flip momentarily), so a single denial must not fail the whole
        connect sequence -- re-wait for armable and retry a few times."""
        last_exc: "BaseException | None" = None
        for i in range(max(1, attempts)):
            try:
                await system.action.arm()
                return
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # noqa: BLE001 -- ActionError (COMMAND_DENIED) et al.
                last_exc = exc
                self._log_mavlink("arm_denied", attempt=i + 1, error=str(exc))
                if i == attempts - 1:
                    break
                await asyncio.sleep(delay_s)
                try:
                    async for health in system.telemetry.health():
                        if health.is_armable:
                            break
                except asyncio.CancelledError:
                    raise
                except BaseException:
                    pass  # health re-check is best-effort; retry arm regardless
        raise last_exc if last_exc is not None else RuntimeError("arm() failed")

    def return_to_launch(self) -> None:
        """Proactively command PX4's own RTL flight mode (climb to
        RTL_RETURN_ALT, fly home, land) via ``system.action.return_to_launch()``.

        Used by deploy/fly.py's own battery-critical check rather than
        waiting for PX4's independently-configured onboard low-battery
        failsafe to fire on its own schedule -- see that module's docstring
        for why relying solely on the uncoordinated onboard failsafe, while
        this bridge keeps streaming OFFBOARD setpoints on top of it, is
        exactly the conflict documented in ``_connect_and_arm``'s
        SIM_BAT_ENABLE comment above (observed to cause wild, out-of-bounds
        flight in SITL testing). The caller must stop calling
        ``set_position_setpoint()`` once this is issued -- PX4 owns the
        vehicle's motion from here until a fresh ``connect_and_arm()``.
        """
        self._log_mavlink("return_to_launch_cmd")
        self._run(self._system.action.return_to_launch())

    def set_position_setpoint(self, north_m: float, east_m: float, alt_m: float, yaw_deg: float = 0.0) -> None:
        """``north_m``/``east_m`` are in this codebase's "world" frame (see
        __init__'s ``home_offset_xy`` docstring) -- converted to MAVSDK's
        home-relative local NED frame here before sending, so every caller
        (PX4GazeboDetectionEnv._update_pid, deploy/fly.py) can keep working
        in world-frame coordinates directly."""
        from mavsdk.offboard import PositionNedYaw

        local_north = north_m - self._home_offset_xy[0]
        local_east = east_m - self._home_offset_xy[1]
        # Logged in BOTH frames: world-frame (what the caller/policy actually
        # decided) and the raw NED values actually transmitted over MAVLink
        # -- previously only inbound telemetry was logged here, so a real
        # flight's log had no record at all of the commands this process
        # sent to the vehicle.
        self._log_mavlink(
            "position_setpoint_cmd",
            world_north_m=north_m, world_east_m=east_m, alt_m=alt_m, yaw_deg=yaw_deg,
            ned_north_m=local_north, ned_east_m=local_east, ned_down_m=-alt_m,
        )
        self._run(
            self._system.offboard.set_position_ned(
                PositionNedYaw(local_north, local_east, -alt_m, yaw_deg)
            )
        )

    def teleport_and_rearm(self, north_m: float, east_m: float, alt_m: float) -> None:
        # Soft-reset for the common case (cheaper than a full process-group
        # restart): re-issue an origin setpoint and let PX4's own position
        # controller fly there.
        #
        # A hard physics-level teleport via `gz service -s /world/<world>/
        # set_pose` was investigated (2026-07-03) as a way to guarantee an
        # exact per-episode reset regardless of how far off-course the
        # vehicle drifted. It does NOT work as hoped: the service call
        # succeeds (`gz.msgs.Boolean{data: true}`) and ground-truth Gazebo
        # pose (confirmed via the world's `dynamic_pose/info` topic) really
        # does move, but PX4's own onboard EKF2-derived position estimate
        # (what `_odometry_loop()` reads, and the only thing this bridge or
        # the RL policy ever sees) does NOT follow it -- verified live: it
        # stayed stuck near its pre-teleport value for 8+ real seconds after
        # a 30m teleport, no sign of re-converging. This matches a known
        # PX4 SITL limitation: EKF2's GPS fusion treats a sudden multi-metre
        # position discontinuity as an implausible outlier and gates it out
        # rather than accepting it, so the estimator silently diverges from
        # ground truth instead of "snapping" to the new location. A soft
        # reset -- just re-issuing a setpoint from wherever PX4 currently
        # (mis)believes it is -- is therefore not obviously worse than a
        # physics teleport PX4's own estimator would ignore anyway.
        #
        # The actually-reliable way to force a clean, ground-truth-accurate
        # reset is the full process-group restart this class already
        # performs periodically (see PX4GazeboDetectionEnv._reset_drones()'s
        # `episodes_per_full_restart`) -- a fresh connect_and_arm() cycle
        # re-initializes EKF2 from scratch at the real spawn pose, which is
        # the one path already confirmed (by every successful arm in this
        # project) to produce a correct position estimate. Lowering
        # episodes_per_full_restart (down to 1, at the cost of a ~15-90s
        # reconnect per episode) is the concrete way to get a reliable
        # per-episode reset with tools already proven to work, rather than
        # this soft reset's accumulating drift across many episodes.
        self.set_position_setpoint(north_m, east_m, alt_m, 0.0)

    def apply_domain_randomization(self, sample: DomainRandomizationSample) -> None:
        # GPS-noise: applied directly to our own state, not a PX4 param
        # (see _odometry_loop()'s docstring comment for why this is safe
        # w.r.t. actual flight control). Wind: handled by the caller via
        # PX4ProcessGroup.set_wind() -- this bridge has no Gazebo Transport
        # access of its own, only MAVSDK. px4_params() is empty on this
        # PX4 build (no SIM_WIND_*/SIM_GPS_*_NOISE_DENSITY param exists,
        # see its docstring) but _apply_params() stays generic/best-effort
        # in case a future PX4 version adds real equivalents.
        self._gps_noise_std_m = sample.gps_noise_xy_std_m
        self._run(self._apply_params(sample.px4_params()))

    async def _apply_params(self, params: Dict[str, float]) -> None:
        # Best-effort: a failed domain-randomization knob must not abort
        # the whole episode reset -- log and continue so whichever knobs
        # DO exist still apply.
        for name, value in params.items():
            try:
                await self._system.param.set_param_float(name, float(value))
            except Exception as exc:
                print(f"[mavsdk] WARN: set_param_float({name}={value}) failed: {exc}", flush=True)

    def get_state(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._state)

    def wait_for_sim_time_advance(self, dt_s: float, poll_interval_s: float = 0.01, timeout_s: float = 30.0) -> None:
        """Block until `dt_s` seconds of simulated time have elapsed.

        Tracks elapsed time via the odometry subscription's update cadence
        rather than a Python ``time.sleep(dt_s)`` -- under PX4's Gazebo
        lockstep mode, simulated time can advance faster (or, under load,
        slower) than wall-clock time, and a fixed sleep would defeat the
        point of lockstep speedup.  This polls the cached telemetry
        timestamp (updated every time a new odometry message arrives, which
        under lockstep is paced by the simulation itself, not a wall clock)
        until enough messages have arrived to conclude ``dt_s`` has passed.
        """
        start = self.get_state()["sim_time_s"]
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            now = self.get_state()["sim_time_s"]
            if now - start >= dt_s:
                return
            time.sleep(poll_interval_s)
        # A stalled simulation (e.g. gz sim died mid-episode, or PX4 lost
        # its lockstep partner) must not look identical to a successful
        # wait: without this, a dead sim silently turns every remaining
        # step into a full timeout_s stall (episode_steps * 30s -- hours,
        # not minutes, at the current episode_steps=720) with no exception
        # ever raised, no error ever logged, and no chance for a caller's
        # retry/restart logic to kick in --
        # confirmed empirically during the 2026-07-02 pipeline smoke test,
        # where gz sim died mid-crossval and the run silently stalled for
        # 30+ minutes instead of failing fast.
        raise TimeoutError(
            f"wait_for_sim_time_advance(): sim time did not advance by "
            f"{dt_s}s within {timeout_s}s (stuck at {start:.3f}s) -- the "
            f"simulation is likely stalled or dead."
        )

    def close(self) -> None:
        if self._mavlink_log is not None:
            self._log_mavlink("closed")
            self._mavlink_log.close()
            self._mavlink_log = None
        # mavsdk.System() spawns its own `mavsdk_server` subprocess
        # internally; stopping our asyncio loop below does not kill it
        # (it's not one of our own subprocess.Popen children, and mavsdk-
        # python does not appear to tie its lifetime to our loop stopping).
        # Confirmed empirically: without an explicit kill here, a failed
        # connect_and_arm() leaves its mavsdk_server bound to this
        # instance's port forever, so every subsequent attempt against the
        # same address -- including a freshly-constructed MavsdkBridge --
        # fails with "bind error: Address in use" and hangs identically.
        #
        # Kill by PORT (fuser), not by matching mavsdk_server's invocation
        # string (pkill -f) -- the 2026-07-02 forensic audit flagged the
        # latter as fragile: if the installed mavsdk-python version invokes
        # the binary with a different flag/argument order, the pkill string
        # match silently finds nothing and this exact "Address in use" hang
        # returns. self.address.mavsdk_server_port is the literal TCP port
        # System(port=...) binds (gazebo_env.py's connect() call above),
        # so fuser -k on that port is invocation-string-independent.
        #
        # Also kill by the mavlink UDP port: confirmed live on the cluster
        # (2026-07-04, node 192.168.1.28) that after a timed-out
        # connect_and_arm(), fuser on mavsdk_server_port/tcp alone can find
        # nothing to kill -- the timeout fires before mavsdk_server's gRPC
        # TCP listener finishes coming up, so the kill silently no-ops while
        # the process still holds its UDP socket to PX4. Three stale
        # mavsdk_server processes were found alive simultaneously on one
        # node this way, all fighting over the same udp://:14540, which is
        # what actually produces "bind error: Address in use" on every
        # retry. Killing by the UDP port too catches the process regardless
        # of how far its startup got.
        import subprocess as _subprocess

        _subprocess.run(
            ["fuser", "-k", "-9", f"{self.address.mavsdk_server_port}/tcp"],
            capture_output=True,
        )
        _subprocess.run(
            ["fuser", "-k", "-9", f"{self.address.mavlink_port}/udp"],
            capture_output=True,
        )
        if self._loop is None:
            return  # connect_and_arm() never ran (e.g. construction-only use)
        for task in self._sub_tasks:
            self._loop.call_soon_threadsafe(task.cancel)
        self._loop.call_soon_threadsafe(self._loop.stop)


class PX4GazeboDetectionEnv(AnalyticalDetectionEnv):
    """Single real-drone variant of AnalyticalDetectionEnv, backed by PX4 SITL +
    Gazebo Harmonic + MAVSDK for flight and the real ns-3 LENA daemon for LTE."""

    def __init__(self, config: Dict[str, Any]):
        config = dict(config)
        config["n_drones"] = 1
        super().__init__(config)
        if self.n_drones != 1:
            raise ValueError("PX4GazeboDetectionEnv supports exactly one drone (phase 1 scope)")

        px4_cfg = dict(config.get("px4", {}))
        node_id = str(px4_cfg.get("node_id", "local"))
        slot = int(px4_cfg.get("slot", 0))
        self.address = make_instance_address(node_id, slot)
        self.process_group = PX4ProcessGroup(
            address=self.address,
            px4_autopilot_dir=str(px4_cfg.get("px4_autopilot_dir", default_px4_autopilot_dir())),
            gz_world_sdf_path=str(px4_cfg.get(
                "gz_world_sdf_path",
                default_gz_world_sdf_path(),
            )),
            sar_lte_daemon_bin=str(px4_cfg.get("sar_lte_daemon_bin", default_sar_lte_daemon_bin())),
            # self.towers_xy was set by AnalyticalDetectionEnv.__init__() above
            # from the same "lte_towers" config the analytical backend uses
            # -- reusing it here keeps both backends' LTE tower geometry
            # identical instead of the real daemon silently using its own
            # disconnected 8000m-world default (see launcher.py's
            # enb_positions_m docstring for the bug this fixes).
            enb_positions_m=[(float(x), float(y)) for x, y in self.towers_xy],
        )
        # Opt-in detailed logging (MAVLink telemetry + raw LTE daemon
        # packets) -- off by default, enabled via cfg["px4"]["detailed_logging"]
        # for debugging/verification runs. See MavsdkBridge/LteDaemonClient
        # docstrings for what each captures and where.
        self._detailed_logging = bool(px4_cfg.get("detailed_logging", False))
        # home_offset_xy=self.battery_home_xy: see MavsdkBridge.__init__'s
        # docstring -- without this, the vehicle's MAVSDK local-NED origin
        # (wherever it arms, i.e. this env's spawn_pose/battery_home_xy
        # point, the yard CENTRE) is silently treated as world (0, 0), a
        # CORNER, making roughly three quarters of the search area
        # (including, confirmed live, both placed victims) physically
        # unreachable by any action the policy can output.
        self.mavsdk = MavsdkBridge(
            self.address, detailed_logging=self._detailed_logging, home_offset_xy=self.battery_home_xy
        )
        _lte_packet_log = (
            os.path.join(self.address.log_dir, "lte_packets.jsonl") if self._detailed_logging else None
        )
        self.lte_client = LteDaemonClient(self.address.ns3_socket_path, packet_log_path=_lte_packet_log)

        dr_cfg_dict = dict(config.get("domain_randomization", {}))
        dr_cfg = (
            DomainRandomizationConfig.full_range()
            if dr_cfg_dict.get("enabled", True)
            else DomainRandomizationConfig()
        )
        self.domain_randomizer = DomainRandomizer(
            config=dr_cfg, rng=np.random.default_rng(self.seed_layout + 4242)
        )
        self._current_dr_sample: Optional[DomainRandomizationSample] = None
        self._effective_battery_capacity_j = self.battery_capacity_j
        self._obs_delay_buffer: Optional[ObservationDelayBuffer] = None
        self.episodes_per_full_restart = int(px4_cfg.get("episodes_per_full_restart", 50))
        self._episodes_since_restart = 0

        # Real-time thermal detection against the vehicle's actual camera
        # feed (see detector/realtime.py) -- default off so existing configs
        # without the thermal sensor in their world SDF are unaffected.
        # Does NOT feed the RL observation (still the belief grid, per the
        # standing design decision the policy never sees pixels); this is a
        # logged, inspectable validation signal -- see LiveThermalDetector's
        # own docstring for why it can never abort a mission on failure.
        self.realtime_detection_enabled = bool(self.detection_cfg.get("realtime_enabled", False))
        self._live_detector: Optional[LiveThermalDetector] = None
        if self.realtime_detection_enabled:
            self._live_detector = LiveThermalDetector(
                log_path=Path(self.address.log_dir) / "real_detections.csv",
            )

    # ── Simulator-facing overrides ────────────────────────────────────────

    def _reset_drones(self) -> List[DroneState]:
        self._episodes_since_restart += 1
        needs_restart = (
            not self.process_group.is_alive()
            # A closed mavsdk socket (telemetry loops exited) can leave the
            # PROCESS technically alive while the connection is dead -- without
            # this check the reset would teleport/rearm a dead bridge and only
            # fail downstream. is_healthy() catches that and forces a clean
            # restart+reconnect via the 3-attempt retry loop below.
            or not self.mavsdk.is_healthy()
            or self._episodes_since_restart > self.episodes_per_full_restart
        )
        if needs_restart:
            # Retry the whole (re)start + connect sequence from scratch on
            # failure: empirically, the connect/arm sequence against a
            # freshly-(re)started PX4/Gazebo process group has shown
            # intermittent one-off timeouts (observed even after fixing the
            # reproducible bugs -- GZ_SIM_RESOURCE_PATH, GZ_PARTITION -- that
            # caused the earlier *consistent* failures) that a fresh attempt
            # against a newly-restarted process group clears. A transient
            # hang in a multi-process simulation handshake is expected
            # occasionally in production and should be retried, not treated
            # as fatal on the first occurrence.
            last_exc: Optional[BaseException] = None
            for attempt in range(3):
                try:
                    self.process_group.restart()
                    # A fresh MavsdkBridge, not a retry on the same one: a
                    # failed connect_and_arm() leaves its own spawned
                    # mavsdk_server subprocess running (mavsdk-python's
                    # internal server, not tracked by PX4ProcessGroup), so
                    # simply calling connect_and_arm() again on the SAME
                    # bridge instance guarantees a port-already-in-use
                    # failure on every subsequent attempt -- confirmed
                    # empirically ("bind error: Address in use" on retries
                    # 2 and 3 every time without this).
                    if attempt > 0:
                        self.mavsdk.close()
                        self.mavsdk = MavsdkBridge(
                            self.address,
                            detailed_logging=self._detailed_logging,
                            home_offset_xy=self.battery_home_xy,
                        )
                    self.mavsdk.connect_and_arm()
                    self.lte_client.connect()
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    print(
                        f"[px4_env] connect_and_arm attempt {attempt + 1}/3 failed: {exc}",
                        flush=True,
                    )
            else:
                raise RuntimeError(
                    "PX4GazeboDetectionEnv: failed to connect/arm after 3 attempts"
                ) from last_exc
            self._episodes_since_restart = 1
        pad_x = float(self.battery_home_xy[0])
        pad_y = float(self.battery_home_xy[1])
        self.mavsdk.teleport_and_rearm(pad_x, pad_y, self.altitude_m)

        dr_sample = self.domain_randomizer.sample()
        self._current_dr_sample = dr_sample
        self.mavsdk.apply_domain_randomization(dr_sample)
        # Wind has no PX4 SITL param on this build (see px4_params()'s
        # docstring) -- driven at the Gazebo level instead, via the world's
        # WindEffects system (gazebo/generate_backyard_world.py).
        # Best-effort: a failed wind publish must not abort the episode
        # reset, matching apply_domain_randomization()'s own per-param
        # failure handling.
        if not self.process_group.set_wind(dr_sample.wind_speed_mps, dr_sample.wind_dir_deg):
            print(
                f"[px4_env] WARN: set_wind({dr_sample.wind_speed_mps:.2f}, "
                f"{dr_sample.wind_dir_deg:.1f}) failed -- episode continues without wind.",
                flush=True,
            )
        self._effective_battery_capacity_j = self.battery_capacity_j * dr_sample.battery_capacity_scale
        self._obs_delay_buffer = ObservationDelayBuffer(
            dt_s=self.dt_s, latency_ms=dr_sample.camera_latency_ms
        )

        state = self.mavsdk.get_state()
        return [
            DroneState(
                x=state["x"] or pad_x,
                y=state["y"] or pad_y,
                z=self.altitude_m,
                yaw=state["yaw"],
                speed=0.0,
                battery=self._effective_battery_capacity_j,
            )
        ]

    def _update_pid(self, idx: int, target_xy: np.ndarray) -> None:
        drone = self.drones[idx]
        if drone.battery <= 0.0:
            drone.vx = 0.0
            drone.vy = 0.0
            drone.speed = 0.0
            return
        alt_m = float(self.alt_levels_m[int(self.drone_alt[idx])])
        self.mavsdk.set_position_setpoint(float(target_xy[0]), float(target_xy[1]), alt_m)
        self.mavsdk.wait_for_sim_time_advance(self.dt_s)
        state = self.mavsdk.get_state()
        drone.x = float(np.clip(state["x"], 0.0, self.world_m))
        drone.y = float(np.clip(state["y"], 0.0, self.world_m))
        drone.z = alt_m
        drone.vx = state["vx"]
        drone.vy = state["vy"]
        drone.yaw = state["yaw"]
        drone.speed = math.hypot(state["vx"], state["vy"])
        drone.battery = self._effective_battery_capacity_j * float(state["battery_fraction"])

    def _sample_lte_metrics_batch(
        self,
        drones_xy: np.ndarray,
        drones_z: "np.ndarray | None" = None,
        _skip_dicts: bool = False,
    ) -> List[Dict[str, float]]:
        x = float(drones_xy[0, 0])
        y = float(drones_xy[0, 1])
        z = float(drones_z[0]) if drones_z is not None else self.altitude_m
        report = self.lte_client.tick(drones=[{"id": 0, "x": x, "y": y, "z": z}])
        link = report["links"][0]

        sinr = np.array([link["sinr_db"]], dtype=np.float64)
        bler = np.array([link["bler"]], dtype=np.float64)
        latency_ms = np.array([link["rtt_ms"]], dtype=np.float64)
        bw_mbps_per_drone = float(self.config.get("lte", {}).get("bandwidth_mbps", 15.0))
        eta_conf = eta_conf_from_link_metrics(sinr, bler, latency_ms, bw_mbps_per_drone)

        self._last_lte_eta_arr[:1] = eta_conf.astype(np.float32, copy=False)
        means: Dict[str, float] = {k: 0.0 for k in _LTE_METRIC_KEYS}
        means["sinr"] = float(sinr[0])
        means["cqi"] = float(link["cqi"])
        means["bler"] = float(bler[0])
        means["latency_ms"] = float(latency_ms[0])
        means["eta_conf"] = float(eta_conf[0])
        means["pdsch_tput"] = float(link["throughput_mbps"]) * 0.68
        means["pusch_tput"] = float(link["throughput_mbps"]) * 0.32
        self._last_lte_means = means

        if _skip_dicts:
            return []
        return [dict(means)]

    def set_lte_severity(self, severity_name: str) -> None:
        """Apply a named LTE severity tier. Reconfigures the REAL ns-3 LENA
        daemon (the source of this backend's SINR/BLER/latency) and updates
        the base env's config/current_lte_severity bookkeeping via super().

        Called both at reset (per-episode curriculum severity) and, when the
        network-aware curriculum schedules a mid-episode transition, during
        step() -- the daemon reconfigure takes effect for the next tick, so
        the policy sees the degraded/recovered link from that step onward
        exactly as it did in analytical-backend training."""
        self.lte_client.reconfigure(severity_name)
        super().set_lte_severity(severity_name)

    def reset(self, *, seed: "int | None" = None, options: "Dict[str, Any] | None" = None):
        obs, info = super().reset(seed=seed, options=options)
        # By this point super().reset() has both (a) called our overridden
        # _reset_drones(), which populated self._current_dr_sample, and (b)
        # computed self._effective_tp/_effective_fp from TOD -- apply the
        # domain-randomized sensor-noise multipliers on top of those.
        dr = self._current_dr_sample
        if dr is not None:
            self._effective_tp = min(self._effective_tp * dr.tp_noise_scale, 0.99)
            self._effective_fp = min(self._effective_fp * dr.fp_noise_scale, 0.20)
        if self._obs_delay_buffer is not None:
            self._obs_delay_buffer.reset()
        return obs, info

    def _observe(self) -> np.ndarray:
        obs = super()._observe()
        if self._obs_delay_buffer is not None:
            sensor_len = self.n_cells * 2  # belief map + visited map slice
            obs[:sensor_len] = self._obs_delay_buffer.push_and_get(obs[:sensor_len])
        return obs

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = super().step(action)
        # Real-time detection is purely observational -- logged to
        # real_detections.csv (see LiveThermalDetector) and surfaced in
        # info for visibility, but never folded into obs/reward. The
        # trained policy's input contract (belief grid) is unchanged.
        if self._live_detector is not None:
            info["real_detections"] = len(
                self._live_detector.poll(self.sim_time_s, altitude_m=float(self.drones[0].z))
            )
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        super().close()
        self.mavsdk.close()
        self.lte_client.close()
        self.process_group.kill()
        if self._live_detector is not None:
            self._live_detector.close()
