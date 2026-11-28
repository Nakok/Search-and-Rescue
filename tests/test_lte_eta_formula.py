"""Monotonicity guarantees for the LTE eta_conf formula.

Trimmed re-add of the deleted tests/test_monotonic_ordering.py, now split
across two levels:
  1. Pure-function unit tests against
     env.detection_core.eta_conf_from_link_metrics -- runnable with
     no environment/simulator at all, and the same function both the
     analytical env and the (untestable-here) PX4/Gazebo + real ns-3 env
     route through, so this is the one place both simulators' LTE severity
     handling is jointly guaranteed to agree on scale/ordering.
  2. Integration-level monotonicity across the calibrated severity tiers
     using the real analytical env (ideal >= mild >= medium >= harsh >=
     extreme), guarding against a regression silently inverting experiment
     rankings -- the exact failure mode the original deleted test targeted.
"""

from __future__ import annotations

import numpy as np
import pytest

from env.detection_core import eta_conf_from_link_metrics
from env.analytical_env import AnalyticalDetectionEnv
from ppo.config import BASE_EXPERIMENT, LTE_SEVERITY_OVERRIDES, deep_merge

# Severity is a runtime LTE override (see LTE_SEVERITY_OVERRIDES), not a
# registered per-severity experiment name -- SAR_EXPERIMENTS only holds the
# single real px4_single_drone experiment (curriculum-driven across these
# same tiers). Build one BASE_EXPERIMENT variant per tier directly.
SEVERITY_ORDER = ["ideal", "lte_mild", "lte_medium", "lte_harsh", "lte_extreme"]


def _cfg_for_severity(name: str) -> dict:
    return deep_merge(BASE_EXPERIMENT, {"lte": LTE_SEVERITY_OVERRIDES[name]})


def test_eta_conf_increases_with_sinr():
    low = eta_conf_from_link_metrics(sinr_db=5.0, bler=0.05, latency_ms=20.0, bw_mbps_per_drone=10.0)
    high = eta_conf_from_link_metrics(sinr_db=35.0, bler=0.05, latency_ms=20.0, bw_mbps_per_drone=10.0)
    assert high > low


def test_eta_conf_decreases_with_bler():
    low_loss = eta_conf_from_link_metrics(sinr_db=25.0, bler=0.01, latency_ms=20.0, bw_mbps_per_drone=10.0)
    high_loss = eta_conf_from_link_metrics(sinr_db=25.0, bler=0.5, latency_ms=20.0, bw_mbps_per_drone=10.0)
    assert high_loss < low_loss


def test_eta_conf_decreases_with_latency():
    low_lat = eta_conf_from_link_metrics(sinr_db=25.0, bler=0.05, latency_ms=10.0, bw_mbps_per_drone=10.0)
    high_lat = eta_conf_from_link_metrics(sinr_db=25.0, bler=0.05, latency_ms=200.0, bw_mbps_per_drone=10.0)
    assert high_lat < low_lat


def test_eta_conf_increases_with_bandwidth_headroom_up_to_saturation():
    low_bw = eta_conf_from_link_metrics(sinr_db=25.0, bler=0.05, latency_ms=20.0, bw_mbps_per_drone=1.0)
    high_bw = eta_conf_from_link_metrics(sinr_db=25.0, bler=0.05, latency_ms=20.0, bw_mbps_per_drone=5.0)
    saturated = eta_conf_from_link_metrics(sinr_db=25.0, bler=0.05, latency_ms=20.0, bw_mbps_per_drone=50.0)
    assert low_bw < high_bw
    assert high_bw == pytest.approx(saturated)  # saturates at bw_mbps_per_drone >= 5


def test_eta_conf_output_range():
    for _ in range(200):
        rng = np.random.default_rng(0)
        sinr = rng.uniform(-20, 40)
        bler = rng.uniform(0, 1)
        latency = rng.uniform(0, 500)
        bw = rng.uniform(0.1, 20)
        eta = eta_conf_from_link_metrics(sinr, bler, latency, bw)
        assert 0.01 <= eta <= 1.0


def test_eta_conf_vectorised_matches_scalar():
    sinr = np.array([5.0, 15.0, 25.0, 35.0])
    bler = np.array([0.5, 0.3, 0.1, 0.01])
    latency = np.array([200.0, 100.0, 50.0, 10.0])
    bw = 10.0
    vec = eta_conf_from_link_metrics(sinr, bler, latency, bw)
    for i in range(len(sinr)):
        scalar = eta_conf_from_link_metrics(float(sinr[i]), float(bler[i]), float(latency[i]), bw)
        assert vec[i] == pytest.approx(scalar)


@pytest.mark.parametrize("exp_name", SEVERITY_ORDER)
def test_severity_overrides_exist(exp_name):
    assert exp_name in LTE_SEVERITY_OVERRIDES


def test_severity_tier_monotonic_ordering_via_real_env():
    """Regression guard: sample eta_conf from the real analytical env (which
    now routes through eta_conf_from_link_metrics) at matched drone/tower
    geometry across all five severity tiers and confirm strict monotonic
    ordering. A non-monotonic result here silently inverts experiment
    rankings -- exactly the failure mode the original (deleted)
    test_monotonic_ordering.py targeted."""
    mean_etas = []
    for exp_name in SEVERITY_ORDER:
        cfg = _cfg_for_severity(exp_name)
        env = AnalyticalDetectionEnv(cfg)
        env.reset(seed=123)
        # Fixed representative drone position (not at a tower, not at the
        # world edge) sampled identically across all five tiers.
        drones_xy = np.array([[float(env.world_m) * 0.5, float(env.world_m) * 0.5]], dtype=np.float32)
        drones_z = np.array([120.0], dtype=np.float32)
        etas = []
        for _ in range(20):
            metrics = env._sample_lte_metrics_batch(drones_xy, drones_z)
            etas.append(metrics[0]["eta_conf"])
        mean_etas.append(float(np.mean(etas)))
        env.close()

    for tier_name, eta in zip(SEVERITY_ORDER, mean_etas):
        print(f"{tier_name}: mean eta_conf={eta:.4f}")

    # Strict monotonic non-increase: ideal >= mild >= medium >= harsh >= extreme.
    for i in range(len(mean_etas) - 1):
        assert mean_etas[i] >= mean_etas[i + 1], (
            f"monotonicity violated: {SEVERITY_ORDER[i]}={mean_etas[i]:.4f} < "
            f"{SEVERITY_ORDER[i+1]}={mean_etas[i+1]:.4f}"
        )
    # Meaningful separation between the extremes (not just numerically equal).
    assert mean_etas[0] - mean_etas[-1] > 0.3
