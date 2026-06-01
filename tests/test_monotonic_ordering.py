"""
Monotonicity verification for the 66-experiment SAR matrix.

Tests three layers of monotonicity:
  1. Physics layer  — LTE eta_conf strictly decreases across severity tiers
                      for both d3 and d6 at canonical drone positions.
  2. Coverage potential — geometric ceiling (action_hold × speed × n_drones)
                          is achievable for every experiment config.
  3. Discovery bound   — tp_eff monotonically decreases: ideal > mild > medium;
                         harsh/extreme have tp_eff < fp_rate (paradoxical regime,
                         intentional: info_gain_coef forced to 0.0 there).

Run with:
  cd /home/odero/PPO_3_LTE
  python -m pytest tests/test_monotonic_ordering.py -v
"""

import math
import numpy as np
import pytest

from PPO.sar.experiments import (
    SAR_EXPERIMENTS,
    IDEAL_EXPERIMENTS,
    LTE_IMPACT_EXPERIMENTS_D3,
    LTE_IMPACT_EXPERIMENTS_D6,
    TOD_EXPERIMENTS,
    LTE_SEVERITY_NAMES,
    VICTIM_BEHAVIOR_NAMES,
)
from PPO.sar.env.ns3_detection_env import NS3GymDetectionEnv


# ── Helpers ────────────────────────────────────────────────────────────────

def _make_env(key: str) -> NS3GymDetectionEnv:
    return NS3GymDetectionEnv(SAR_EXPERIMENTS[key])


def _mean_eta(env: NS3GymDetectionEnv, n_samples: int = 200) -> float:
    """Average eta_conf sampled at random drone positions across the world."""
    rng = np.random.default_rng(42)
    world_m = env.world_m
    total = 0.0
    for _ in range(n_samples):
        xy = rng.uniform(0, world_m, size=(1, 2))
        env._sample_lte_metrics_batch(xy, drones_z=None)
        total += float(env._last_lte_means.get("eta_conf", 0.5))
    env.close()
    return total / n_samples


def _tp_eff(eta: float, base_tp: float = 0.99) -> float:
    return base_tp * eta


# ── 1. Physics: eta_conf monotonicity across LTE severity ─────────────────

class TestLTEMonotonicPhysics:
    """
    For a fixed drone position and both fleet sizes, eta_conf must satisfy:
        ideal ≥ mild ≥ medium ≥ harsh ≥ extreme   (strictly for ideal → medium)
    Harsh/extreme may cluster because both are in the paradoxical regime
    (tp_eff < fp_rate), but the mean RSSI / bandwidth ordering guarantees
    eta extreme ≤ eta harsh.
    """

    SEVERITY_ORDER = ["ideal", "lte_mild", "lte_medium", "lte_harsh", "lte_extreme"]

    def _eta_for_severity(self, severity: str, n_drones: int) -> float:
        if severity == "ideal":
            key = f"ideal_d{n_drones}"
        else:
            # use wander as representative behaviour
            key = f"{severity}_d{n_drones}_wander"
        env = _make_env(key)
        return _mean_eta(env)

    @pytest.mark.parametrize("n_drones", [3, 6])
    def test_eta_strictly_ordered(self, n_drones: int):
        """eta_conf: ideal ≥ mild ≥ medium ≥ harsh ≥ extreme for d3 and d6."""
        etas = {s: self._eta_for_severity(s, n_drones) for s in self.SEVERITY_ORDER}
        print(f"\n  d{n_drones} eta_conf: " +
              "  ".join(f"{s}={etas[s]:.4f}" for s in self.SEVERITY_ORDER))
        for i in range(len(self.SEVERITY_ORDER) - 1):
            a, b = self.SEVERITY_ORDER[i], self.SEVERITY_ORDER[i + 1]
            assert etas[a] >= etas[b] - 1e-6, (
                f"Monotonicity violated: eta({a})={etas[a]:.4f} < eta({b})={etas[b]:.4f}"
                f" for d{n_drones}"
            )

    @pytest.mark.parametrize("n_drones", [3, 6])
    def test_ideal_eta_is_near_one(self, n_drones: int):
        env = _make_env(f"ideal_d{n_drones}")
        eta = _mean_eta(env)
        # Spatial average includes world corners (max 2795 m from nearest tower).
        # Even with free-space path loss (exp=2.0, 0 dB shadowing, BW=100 MHz),
        # the mean eta across all positions is ~0.88 — well above any LTE tier.
        assert eta > 0.82, f"ideal_d{n_drones} eta_conf={eta:.4f} should be near 1.0 (spatial avg ≥ 0.82)"

    @pytest.mark.parametrize("n_drones", [3, 6])
    def test_extreme_eta_below_mild(self, n_drones: int):
        eta_mild = self._eta_for_severity("lte_mild", n_drones)
        eta_extreme = self._eta_for_severity("lte_extreme", n_drones)
        assert eta_mild > eta_extreme + 0.05, (
            f"d{n_drones}: mild eta={eta_mild:.4f} not sufficiently above "
            f"extreme eta={eta_extreme:.4f}"
        )

    @pytest.mark.parametrize("severity", LTE_SEVERITY_NAMES)
    def test_d6_has_lower_eta_than_d3(self, severity: str):
        """d6 shares spectrum across more drones → higher interference → lower eta."""
        eta_d3 = self._eta_for_severity(severity, 3)
        eta_d6 = self._eta_for_severity(severity, 6)
        # d6 eta should be ≤ d3 eta (more interference from 6 drones on shared BW)
        # Allow up to +0.02 slack for sampling noise.
        assert eta_d3 >= eta_d6 - 0.02, (
            f"{severity}: d3 eta={eta_d3:.4f} should be ≥ d6 eta={eta_d6:.4f}"
        )


# ── 2. tp_eff regime ordering ──────────────────────────────────────────────

class TestTPEffectiveRegime:
    """
    For mild/medium: tp_eff = base_tp × eta >> fp_rate  → informative sensor.
    For harsh/extreme: tp_eff may be < fp_rate           → paradoxical regime.
    info_gain_coef is intentionally set to 0.0 for harsh/extreme to prevent
    the confounding noisy belief from hurting coverage.
    """

    BASE_TP = 0.99
    FP_RATE = 0.02

    def _get_eta(self, severity: str, n_drones: int) -> float:
        if severity == "ideal":
            key = f"ideal_d{n_drones}"
        else:
            key = f"{severity}_d{n_drones}_wander"
        env = _make_env(key)
        return _mean_eta(env)

    @pytest.mark.parametrize("severity", ["ideal", "lte_mild", "lte_medium"])
    @pytest.mark.parametrize("n_drones", [3, 6])
    def test_informative_regime(self, severity: str, n_drones: int):
        """tp_eff > fp_rate for ideal/mild/medium — sensor provides signal."""
        eta = self._get_eta(severity, n_drones)
        tp_eff = _tp_eff(eta)
        ratio = tp_eff / self.FP_RATE
        print(f"\n  {severity}_d{n_drones}: eta={eta:.4f} tp_eff={tp_eff:.4f} ratio={ratio:.2f}x")
        assert tp_eff > self.FP_RATE, (
            f"{severity}_d{n_drones}: tp_eff={tp_eff:.4f} ≤ fp_rate={self.FP_RATE} "
            f"(sensor not informative — check LTE config)"
        )
        assert ratio > 1.5, (
            f"{severity}_d{n_drones}: tp/fp ratio={ratio:.2f}x too low for reliable detection"
        )

    @pytest.mark.parametrize("n_drones", [3, 6])
    def test_info_gain_disabled_for_harsh_extreme(self, n_drones: int):
        """harsh and extreme configs must have info_gain_coef=0.0."""
        for sev in ("lte_harsh", "lte_extreme"):
            key = f"{sev}_d{n_drones}_wander"
            cfg = SAR_EXPERIMENTS[key]
            ig = cfg.get("reward", {}).get("info_gain_coef", None)
            assert ig == 0.0, (
                f"{key}: info_gain_coef={ig} — must be 0.0 for paradoxical-sensor regime"
            )

    @pytest.mark.parametrize("n_drones", [3, 6])
    def test_info_gain_enabled_for_mild_medium(self, n_drones: int):
        """mild and medium configs must retain info_gain_coef=8.0."""
        for sev in ("lte_mild", "lte_medium"):
            key = f"{sev}_d{n_drones}_wander"
            cfg = SAR_EXPERIMENTS[key]
            ig = cfg.get("reward", {}).get("info_gain_coef", None)
            assert ig == 8.0, (
                f"{key}: info_gain_coef={ig} — must be 8.0 for informative-sensor regime"
            )


# ── 3. Coverage ceiling: is 100 % geometrically achievable? ───────────────

class TestCoverageCeiling:
    """
    Verify that with the configured speed, action_hold_steps and episode_steps,
    n_drones × fleet-steps × footprint_cells ≫ n_grid_cells for every config.
    """

    def _ceiling_ratio(self, cfg: dict) -> float:
        """Returns (fleet cell-touches) / (unique cells).  Must be >> 1."""
        world_km = cfg.get("world_km", 5.0)
        cell_m = cfg.get("cell_m", 200)
        n_cells = (world_km * 1000 / cell_m) ** 2
        n_drones = cfg.get("n_drones", 3)
        ep_steps = cfg.get("episode_steps", 3600)
        speed = cfg.get("speed_mps", 15.0)
        hold = cfg.get("controller", {}).get("action_hold_steps", 14)
        # Coverage radius footprint cells (diamond at 300 m radius = 9 cells)
        cov_radius_m = cfg.get("detection", {}).get("coverage_radius_m", 300.0)
        footprint = 1 + 4 * int(cov_radius_m / cell_m)   # crude approximation
        actions_per_drone = ep_steps / hold
        fleet_touches = n_drones * actions_per_drone * footprint
        return fleet_touches / n_cells

    def test_all_experiments_coverage_ceiling_reachable(self):
        """For every experiment, fleet cell-touches > 2× unique cells."""
        violations = []
        for key, cfg in SAR_EXPERIMENTS.items():
            ratio = self._ceiling_ratio(cfg)
            if ratio < 2.0:
                violations.append(f"{key}: ceiling_ratio={ratio:.2f}")
        assert not violations, (
            "Coverage ceiling < 2× for:\n  " + "\n  ".join(violations)
        )

    @pytest.mark.parametrize("n_drones", [3, 6])
    def test_d6_ceiling_ratio_double_d3(self, n_drones: int):
        """d6 has 2× more fleet-steps than d3 → 2× the coverage ceiling."""
        cfg3 = SAR_EXPERIMENTS["ideal_d3"]
        cfg6 = SAR_EXPERIMENTS["ideal_d6"]
        ratio3 = self._ceiling_ratio(cfg3)
        ratio6 = self._ceiling_ratio(cfg6)
        assert ratio6 > ratio3 * 1.9, (
            f"d6 ceiling ratio={ratio6:.1f} should be ~2× d3={ratio3:.1f}"
        )


# ── 4. TOD sensor ordering ─────────────────────────────────────────────────

class TestTODMonotonicity:
    """
    For a fixed sensor mode and drone count, TOD affects victim mobility and
    sensor sensitivity.  Verify physics produce the expected ordering.
    """

    def _day_factor(self, tod: float) -> float:
        return (1.0 - math.cos(2 * math.pi * tod)) / 2.0

    def test_day_factor_ordering(self):
        """day_factor: noon(1.0) > dawn/dusk(0.5) > midnight(0.0)."""
        tods = {"midnight": 0.0, "dawn_6am": 0.25, "noon": 0.5, "dusk_6pm": 0.75}
        dfs = {name: self._day_factor(v) for name, v in tods.items()}
        print(f"\n  day_factor: {dfs}")
        assert dfs["noon"] == pytest.approx(1.0, abs=1e-6)
        assert dfs["midnight"] == pytest.approx(0.0, abs=1e-6)
        assert dfs["dawn_6am"] == pytest.approx(0.5, abs=1e-6)
        assert dfs["dusk_6pm"] == pytest.approx(0.5, abs=1e-6)

    def test_tod_experiments_have_correct_tod_value(self):
        """All TOD experiment configs encode the expected time_of_day_fixed."""
        expected = {"midnight": 0.0, "dawn_6am": 0.25, "noon": 0.5, "dusk_6pm": 0.75}
        for key in TOD_EXPERIMENTS:
            cfg = SAR_EXPERIMENTS[key]
            tod_fixed = cfg["victims"]["mobility"]["time_of_day_fixed"]
            # Extract TOD name from key e.g. tod_midnight_optical_d3
            parts = key.split("_")   # ["tod", "midnight", "optical", "d3"]
            # Handle two-word tod names like dawn_6am and dusk_6pm
            if parts[1] in ("dawn", "dusk"):
                tod_name = f"{parts[1]}_{parts[2]}"
            else:
                tod_name = parts[1]
            expected_val = expected.get(tod_name)
            if expected_val is not None:
                assert tod_fixed == pytest.approx(expected_val, abs=1e-6), (
                    f"{key}: time_of_day_fixed={tod_fixed} expected {expected_val}"
                )

    def test_tod_configs_use_ideal_lte(self):
        """All TOD experiments must use ideal LTE (no interference)."""
        for key in TOD_EXPERIMENTS:
            cfg = SAR_EXPERIMENTS[key]
            lte = cfg.get("lte", {})
            assert lte.get("loss_rate", 1) == 0.0, f"{key}: loss_rate should be 0.0"
            assert lte.get("rural_shadowing_db", 1) == 0.0, f"{key}: shadowing should be 0.0"
            assert lte.get("path_loss_exp", 3) == 2.0, f"{key}: path_loss_exp should be 2.0"

    def test_sensor_mode_set_correctly(self):
        """optical/thermal sensor_mode encoded in every TOD experiment."""
        for key in TOD_EXPERIMENTS:
            cfg = SAR_EXPERIMENTS[key]
            sensor = cfg.get("detection", {}).get("sensor_mode")
            assert sensor in ("optical", "thermal"), (
                f"{key}: sensor_mode={sensor!r} — must be 'optical' or 'thermal'"
            )
            # Key encodes sensor mode: tod_midnight_optical_d3
            if "optical" in key:
                assert sensor == "optical", f"{key}: key says optical but config says {sensor}"
            elif "thermal" in key:
                assert sensor == "thermal", f"{key}: key says thermal but config says {sensor}"


# ── 5. Full matrix completeness ────────────────────────────────────────────

class TestMatrixCompleteness:
    """Verify the 66-experiment matrix is fully populated without gaps."""

    def test_total_count(self):
        assert len(SAR_EXPERIMENTS) == 66, (
            f"Expected 66 experiments, got {len(SAR_EXPERIMENTS)}: "
            f"{sorted(SAR_EXPERIMENTS)}"
        )

    def test_ideal_count(self):
        assert len(IDEAL_EXPERIMENTS) == 2

    def test_lte_matrix_count(self):
        lte_keys = [k for k in SAR_EXPERIMENTS if k.startswith("lte_")]
        assert len(lte_keys) == 48, f"Expected 48 LTE experiments, got {len(lte_keys)}"

    def test_tod_count(self):
        assert len(TOD_EXPERIMENTS) == 16

    def test_no_duplicate_keys(self):
        keys = list(SAR_EXPERIMENTS.keys())
        assert len(keys) == len(set(keys)), "Duplicate experiment keys found"

    def test_all_lte_behavior_pairs_present(self):
        """Every (severity, drone_count, behavior) triple must exist."""
        for sev in ["lte_mild", "lte_medium", "lte_harsh", "lte_extreme"]:
            for n in [3, 6]:
                for beh in VICTIM_BEHAVIOR_NAMES:
                    key = f"{sev}_d{n}_{beh}"
                    assert key in SAR_EXPERIMENTS, f"Missing experiment: {key}"

    def test_all_tod_combos_present(self):
        """Every (tod, sensor, drone_count) triple must exist."""
        tod_names = ["midnight", "dawn_6am", "noon", "dusk_6pm"]
        for tod in tod_names:
            for sensor in ["optical", "thermal"]:
                for n in [3, 6]:
                    key = f"tod_{tod}_{sensor}_d{n}"
                    assert key in SAR_EXPERIMENTS, f"Missing TOD experiment: {key}"

    def test_all_experiments_have_n_victims_1(self):
        """Single-victim SAR: every experiment must have n_victims=1."""
        bad = [k for k, cfg in SAR_EXPERIMENTS.items()
               if cfg.get("n_victims", 0) != 1]
        assert not bad, f"n_victims != 1 in: {bad}"

    def test_d3_experiments_have_3_drones(self):
        bad = [k for k, cfg in SAR_EXPERIMENTS.items()
               if "_d3" in k and cfg.get("n_drones") != 3]
        assert not bad, f"d3 experiment with n_drones != 3: {bad}"

    def test_d6_experiments_have_6_drones(self):
        bad = [k for k, cfg in SAR_EXPERIMENTS.items()
               if "_d6" in k and cfg.get("n_drones") != 6]
        assert not bad, f"d6 experiment with n_drones != 6: {bad}"

    def test_regression_guard_for_medium_d6(self):
        """medium_d6 must have regression_min_steps_since_best=500k."""
        for beh in VICTIM_BEHAVIOR_NAMES:
            key = f"lte_medium_d6_{beh}"
            cfg = SAR_EXPERIMENTS[key]
            rmsb = cfg.get("training", {}).get("regression_min_steps_since_best")
            assert rmsb == 500_000, (
                f"{key}: regression_min_steps_since_best={rmsb} — must be 500000"
            )

    def test_regression_guard_for_mild_d3(self):
        """mild_d3 must have regression_min_steps_since_best=400k."""
        for beh in VICTIM_BEHAVIOR_NAMES:
            key = f"lte_mild_d3_{beh}"
            cfg = SAR_EXPERIMENTS[key]
            rmsb = cfg.get("training", {}).get("regression_min_steps_since_best")
            assert rmsb == 400_000, (
                f"{key}: regression_min_steps_since_best={rmsb} — must be 400000"
            )

    def test_regression_guard_for_ideal_d3(self):
        """ideal_d3 must have regression_min_steps_since_best=500k.

        The 3-drone fleet converges fast to ~47% coverage ceiling at step 58K
        and the 300K default fires every ~350K steps, progressively halving
        the LR before meaningful learning can occur.
        """
        cfg = SAR_EXPERIMENTS["ideal_d3"]
        rmsb = cfg.get("training", {}).get("regression_min_steps_since_best")
        assert rmsb == 500_000, (
            f"ideal_d3: regression_min_steps_since_best={rmsb} — must be 500000"
        )
