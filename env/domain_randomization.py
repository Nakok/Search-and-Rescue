"""Domain randomization for the PX4/Gazebo training env.

Covers the seven axes required for sim-to-real transfer: wind, battery
voltage/capacity, vehicle mass, GPS noise, sensor noise, camera latency, and
LTE fading.  ``DomainRandomizer.sample()`` is called once per episode
(``PX4GazeboDetectionEnv.reset()``); the sampled ``DomainRandomizationSample``
is then applied through each axis's own injection point (PX4 params via
MAVSDK, the ns-3 daemon's fading run-index at launch, the analytical
sensor-noise multiplier, or the observation delay buffer) — this module only
owns the *sampling ranges* and *what to apply where*, not the mechanics of
any one simulator call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np

# Real airframe payload ceiling (see docs/hardware_bom_assumptions.md).
# Vehicle mass randomization must never sample above this.
MAX_PAYLOAD_KG = 1.5


@dataclass
class DomainRandomizationConfig:
    """Per-axis sampling ranges.  All ranges default to "off" (a point mass
    at the value that reproduces old, non-randomized behavior) so existing
    callers that don't ask for domain randomization see no change."""

    wind_speed_mps_range: Tuple[float, float] = (0.0, 0.0)
    wind_dir_deg_range: Tuple[float, float] = (0.0, 360.0)
    battery_capacity_scale_range: Tuple[float, float] = (1.0, 1.0)
    mass_kg_range: Tuple[float, float] = (1.2, 1.2)
    gps_noise_xy_std_m_range: Tuple[float, float] = (0.0, 0.0)
    tp_noise_scale_range: Tuple[float, float] = (1.0, 1.0)
    fp_noise_scale_range: Tuple[float, float] = (1.0, 1.0)
    camera_latency_ms_range: Tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        lo, hi = self.mass_kg_range
        if hi > MAX_PAYLOAD_KG:
            raise ValueError(
                f"mass_kg_range upper bound {hi} exceeds the real airframe's "
                f"{MAX_PAYLOAD_KG} kg payload ceiling"
            )
        if lo > hi:
            raise ValueError(f"mass_kg_range lower bound {lo} exceeds upper bound {hi}")

    @classmethod
    def full_range(cls) -> "DomainRandomizationConfig":
        """The widened ranges used once curriculum reaches the 'mild' stage
        and beyond (see training/curriculum.py) — narrow/near-zero during the
        'ideal' bootstrap stage, widened here for the bulk of training."""
        return cls(
            wind_speed_mps_range=(0.0, 8.0),
            wind_dir_deg_range=(0.0, 360.0),
            battery_capacity_scale_range=(0.85, 1.05),
            mass_kg_range=(1.1, MAX_PAYLOAD_KG),
            gps_noise_xy_std_m_range=(0.0, 3.0),
            tp_noise_scale_range=(0.9, 1.0),
            fp_noise_scale_range=(1.0, 1.3),
            camera_latency_ms_range=(50.0, 250.0),
        )


@dataclass
class DomainRandomizationSample:
    """One episode's sampled values, ready to hand to each injection point."""

    wind_speed_mps: float
    wind_dir_deg: float
    battery_capacity_scale: float
    mass_kg: float
    gps_noise_xy_std_m: float
    tp_noise_scale: float
    fp_noise_scale: float
    camera_latency_ms: float

    def px4_params(self) -> Dict[str, float]:
        """PX4 SITL params to set via MAVSDK before arming this episode.

        Empty for this PX4 v1.15 + Gazebo Harmonic combination: confirmed
        empirically (2026-07-03) that SIM_WIND_SPEED/SIM_WIND_DIR and
        SIM_GPS_XY_NOISE_DENSITY are not real PX4 parameters at all here
        (not a naming/version-compatibility nuance -- a full source search
        of this PX4 checkout found no SIM_*WIND* or SIM_*GPS*NOISE* param
        definition anywhere; SIM_GPS_XY_NOISE_DENSITY is also 24 characters,
        over MAVLink's 16-character PARAM_ID limit, so it could never have
        worked as a MAVLink param regardless). Every attempt logged an
        "unknown param" error and a multi-second retry-timeout warning on
        every single episode reset, for zero effect. Gazebo-backend wind
        needs a Gazebo World/Model wind-effects plugin (not a PX4 param);
        GPS noise would need to be injected via Gazebo's own navsat sensor
        plugin config. Neither is implemented -- wind_speed_mps/wind_dir_deg/
        gps_noise_xy_std_m are sampled but currently unused by anything.
        """
        return {}


@dataclass
class DomainRandomizer:
    config: DomainRandomizationConfig
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    def sample(self) -> DomainRandomizationSample:
        cfg = self.config
        return DomainRandomizationSample(
            wind_speed_mps=float(self.rng.uniform(*cfg.wind_speed_mps_range)),
            wind_dir_deg=float(self.rng.uniform(*cfg.wind_dir_deg_range)),
            battery_capacity_scale=float(self.rng.uniform(*cfg.battery_capacity_scale_range)),
            mass_kg=float(self.rng.uniform(*cfg.mass_kg_range)),
            gps_noise_xy_std_m=float(self.rng.uniform(*cfg.gps_noise_xy_std_m_range)),
            tp_noise_scale=float(self.rng.uniform(*cfg.tp_noise_scale_range)),
            fp_noise_scale=float(self.rng.uniform(*cfg.fp_noise_scale_range)),
            camera_latency_ms=float(self.rng.uniform(*cfg.camera_latency_ms_range)),
        )


class ObservationDelayBuffer:
    """Models camera-pipeline processing latency on the sensor-derived slice
    of the observation (belief map + visited map); the kinematic slice
    (position/velocity/battery, sourced from flight telemetry) is real-time
    and bypasses this buffer entirely.

    The sampled camera_latency_ms range (50-250ms, see
    ``DomainRandomizationConfig.full_range``) is sub-step relative to the
    env's ~1s decision cadence (``dt_s``), so an integer-step ring buffer
    (delay rounded to a whole number of steps) would round every sampled
    latency down to 0 and make this randomization axis a no-op -- verified
    empirically: round(150ms / 1000ms) == 0.  Instead this models latency as
    a continuous linear blend between the current and previous sensor
    reading, weighted by ``latency_ms / (dt_s*1000)`` clamped to [0, 1] --
    physically: "how stale is the frame the policy is acting on," which
    varies smoothly with latency instead of jumping between whole steps.
    Latencies exceeding one full step saturate at a pure-previous-frame
    delay (modeling deeper multi-step pipeline stalls would need a ring
    buffer of depth >1, not needed for this axis's sampled range).
    """

    def __init__(self, dt_s: float, latency_ms: float) -> None:
        self._delay_frac = float(np.clip(latency_ms / (dt_s * 1000.0), 0.0, 1.0))
        self._prev: "np.ndarray | None" = None

    def push_and_get(self, sensor_slice: np.ndarray) -> np.ndarray:
        if self._prev is None:
            self._prev = sensor_slice.copy()
            return sensor_slice
        delayed = (1.0 - self._delay_frac) * sensor_slice + self._delay_frac * self._prev
        self._prev = sensor_slice.copy()
        return delayed.astype(sensor_slice.dtype, copy=False)

    def reset(self) -> None:
        self._prev = None
