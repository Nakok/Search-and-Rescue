"""Simulator-agnostic pieces shared by the analytical env and the PX4/Gazebo env.

The bulk of ``AnalyticalDetectionEnv`` (belief-map update, coverage tracking, reward
assembly, low-battery RTH state machine) is tightly coupled state-machine
code built around per-instance numpy scratch buffers precomputed in
``__init__`` (see the per-altitude sensing/coverage offset caches, the PID
integrator state, etc.).  Rather than force an artificial, high-risk rewrite of
that delicately-calibrated hot path (it has years of "forensic" tuning behind
its constants — see the comments throughout ``analytical_env.py``) into a
composed set of stateless classes, ``PX4GazeboDetectionEnv`` reuses it directly
via **subclassing**: it overrides only the methods that differ per simulator
(``_reset_drones``, ``_update_pid``, ``_sample_lte_metrics_batch``, ``close``)
and inherits everything else (belief/coverage/reward/battery bookkeeping)
unmodified.

This module holds the one piece of logic that genuinely must be identical
across both simulators, extracted so it can be unit-tested without
instantiating either environment: the calibrated SINR/BLER/latency/bandwidth
-> link-reliability (``eta_conf``) mapping.  The analytical env computes its
own SINR/BLER/latency inputs from a closed-form 3GPP model; the PX4/Gazebo env
sources the same inputs from the real ns-3 LENA daemon — both funnel through
this one function so the monotonicity guarantees (ideal >= mild >= medium >=
harsh >= extreme) that the training curriculum relies on hold regardless of
which simulator produced the underlying link metrics.

It also holds the target-temperature band for the real thermal-detection
target (chemical hand warmers standing in for a body's heat signature in
field tests): both the analytical training model
(``AnalyticalDetectionEnv._compute_sensor_tod()``) and the real onboard detectors
in ``detector/`` (``detector/classical_threshold.py`` and the YOLOv9t-based
``detector/train.py``/``detector/infer.py``) import these two constants so
the simulated calibration and the real deployed detector can never silently
drift out of agreement with each other.
"""

from __future__ import annotations

from typing import Union

import numpy as np

from ppo.config import LTE_SEVERITY_OVERRIDES

ArrayOrFloat = Union[np.ndarray, float]

# Chemical hand-warmer surface temperature range (°C), per manufacturer specs
# for air-activated iron-oxide warmers across their active life (fresh ->
# spent).  This is the literal detection criterion for the real hardware --
# not a tunable reward-shaping constant -- so it lives here rather than in
# config.py alongside the calibrated-but-arbitrary reward coefficients.
TARGET_TEMP_MIN_C = 35.0
TARGET_TEMP_MAX_C = 70.0

__all__ = [
    "eta_conf_from_link_metrics",
    "bayes_update",
    "LTE_SEVERITY_OVERRIDES",
    "TARGET_TEMP_MIN_C",
    "TARGET_TEMP_MAX_C",
]


def eta_conf_from_link_metrics(
    sinr_db: ArrayOrFloat,
    bler: ArrayOrFloat,
    latency_ms: ArrayOrFloat,
    bw_mbps_per_drone: ArrayOrFloat,
) -> ArrayOrFloat:
    """Calibrated SINR/BLER/latency/bandwidth -> link-reliability (0-1) mapping.

    Linear SINR scale: 5 dB (fade-margin floor) -> 0.15, 39 dB (strong LoS)
    -> 1.0, then multiplied by (1 - BLER), (1 - latency/260ms), and the
    per-drone bandwidth headroom factor (5 Mbps/drone C2-link saturation
    threshold, 3GPP TR 36.873).  Identical to the formula previously inlined
    in ``AnalyticalDetectionEnv._sample_lte_metrics_batch`` (kept numerically
    unchanged there by routing through this function) so both the analytical
    3GPP-formula path and the real ns-3 LENA daemon path produce eta_conf on
    the same scale.
    """
    eta = np.clip((np.asarray(sinr_db, dtype=np.float64) - 5.0) / 34.0, 0.15, 1.0)
    eta = eta * np.clip(1.0 - np.asarray(bler, dtype=np.float64), 0.0, 1.0)
    eta = eta * np.clip(1.0 - np.asarray(latency_ms, dtype=np.float64) / 260.0, 0.15, 1.0)
    bw_factor = np.clip(np.asarray(bw_mbps_per_drone, dtype=np.float64) / 5.0, 0.1, 1.0)
    eta = eta * bw_factor
    return np.clip(eta, 0.01, 1.0)


def bayes_update(prior: float, obs_positive: bool, tp_eff: float, fp: float) -> float:
    """One Bayesian belief update for a single grid cell given one sensor
    observation (positive or negative) at that cell.

    ``prior``: current P(victim in cell). ``tp_eff``: effective true-positive
    rate (sensor fires given a victim is actually present). ``fp``: false-
    positive rate (sensor fires given no victim is present).

    This is the one piece of belief-map math that must be identical between
    the simulated training path (``AnalyticalDetectionEnv._bayes_update``, which
    now delegates here) and the real-hardware deployment path
    (``deploy.belief_tracker.RealBeliefTracker``, which applies this same
    formula per grid cell against real YOLOv9t detections instead of a
    simulated Bernoulli draw). Kept in this module for the same reason as
    ``eta_conf_from_link_metrics`` and ``TARGET_TEMP_MIN_C``/``MAX_C`` above:
    a shared, unit-testable home for logic both simulators/deployment targets
    must agree on.
    """
    if obs_positive:
        num = tp_eff * prior
        den = num + fp * (1.0 - prior)
        return float(num / max(den, 1e-6))
    num = (1.0 - tp_eff) * prior
    den = num + (1.0 - fp) * (1.0 - prior)
    return float(num / max(den, 1e-6))


def sensing_footprints(
    alt_levels_m, sensing_radius_m: float, coverage_radius_m: float, sensing_sigma_m: float
) -> list:
    """Per-altitude ``(radius_m, sigma_m)`` of the Bayesian detection circle.

    Radius scales linearly with altitude relative to the top level (pinhole
    footprint), floored at ``coverage_radius_m`` so a cell is never marked
    covered without having been a detection opportunity; sigma keeps the
    configured sigma/radius ratio. Shared by ``AnalyticalDetectionEnv`` and
    ``deploy.belief_tracker.RealBeliefTracker`` so the deployed belief update
    senses exactly the cells training did.
    """
    levels = [float(a) for a in alt_levels_m]
    top = max(levels[-1], 1.0)
    ratio = float(sensing_sigma_m) / max(float(sensing_radius_m), 1e-6)
    out = []
    for alt in levels:
        r = max(float(sensing_radius_m) * alt / top, float(coverage_radius_m))
        out.append((r, max(r * ratio, 1.0)))
    return out


def altitude_profile(values, n_levels: int, name: str) -> list:
    """Validates a per-altitude multiplier list (``tp_alt_scale`` /
    ``fp_alt_scale``); ``None`` means 1.0 at every level."""
    if values is None:
        return [1.0] * int(n_levels)
    out = [float(v) for v in values]
    if len(out) != int(n_levels) or min(out) < 0.0:
        raise ValueError(f"{name} needs {n_levels} non-negative entries (one per altitude level), got {values!r}")
    return out


def nearest_alt_level(alt_m: float, alt_levels_m) -> int:
    """Index of the altitude level closest to a measured altitude."""
    return int(np.argmin([abs(float(alt_m) - float(a)) for a in alt_levels_m]))
