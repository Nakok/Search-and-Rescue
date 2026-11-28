"""Regression safety net for AnalyticalDetectionEnv, trimmed from a deleted
predecessor test file, re-added to guard the detection_core.py
extraction (see that module's docstring): confirms the analytical env's
observable behavior (construction, reset/step mechanics, coverage
monotonicity, LTE metrics) is unchanged now that its eta_conf computation
routes through env.detection_core.eta_conf_from_link_metrics instead
of an inlined formula. Full severity-tier monotonicity coverage lives in
tests/test_lte_eta_formula.py.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from env.analytical_env import AnalyticalDetectionEnv
from ppo.config import BASE_EXPERIMENT


def make_env(overrides: dict | None = None) -> AnalyticalDetectionEnv:
    cfg = dict(BASE_EXPERIMENT)
    if overrides:
        cfg.update(overrides)
    return AnalyticalDetectionEnv(cfg)


class TestEnvConstruction:
    def test_constructs_with_base_experiment(self):
        env = make_env()
        assert env.observation_space.shape[0] > 0
        assert len(env.action_space.nvec) == env.n_drones * 2

    def test_single_drone_action_space_dimension(self):
        # BASE_EXPERIMENT is single-drone: [1 waypoint idx | 1 altitude idx].
        env = make_env()
        assert len(env.action_space.nvec) == 2

    def test_multi_drone_config_is_rejected(self):
        # The env is single-drone only; any n_drones != 1 must raise.
        with pytest.raises(ValueError):
            make_env({"n_drones": 6})


class TestEpisodeMechanics:
    def test_reset_returns_obs_and_info(self):
        env = make_env()
        obs, info = env.reset(seed=42)
        assert isinstance(obs, np.ndarray)
        assert isinstance(info, dict)

    def test_reset_is_reproducible(self):
        env = make_env()
        obs1, _ = env.reset(seed=7)
        obs2, _ = env.reset(seed=7)
        np.testing.assert_array_equal(obs1, obs2)

    def test_step_produces_valid_outputs(self):
        env = make_env()
        obs, _ = env.reset(seed=0)
        action = env.action_space.sample()
        obs2, reward, terminated, truncated, info = env.step(action)
        assert obs2.shape == obs.shape
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_episode_terminates_at_max_steps(self):
        env = make_env({"episode_steps": 10})
        env.reset(seed=0)
        done = False
        steps = 0
        while not done and steps < 20:
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            done = terminated or truncated
            steps += 1
        assert done, "Episode did not terminate within 20 steps"
        assert steps == 10

    def test_coverage_increases_monotonically_or_stays(self):
        env = make_env()
        env.reset(seed=0)
        prev_cov = 0.0
        for _ in range(30):
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            cov = info.get("coverage", 0.0)
            assert cov >= prev_cov - 1e-9, f"Coverage dropped: {prev_cov} -> {cov}"
            prev_cov = cov
            if terminated or truncated:
                break

    def test_lte_metrics_in_info(self):
        env = make_env()
        env.reset(seed=0)
        _, _, _, _, info = env.step(env.action_space.sample())
        lte = info.get("lte_running_mean", {})
        assert "eta_conf" in lte and "sinr" in lte

    def test_eta_conf_in_valid_range(self):
        env = make_env()
        env.reset(seed=0)
        for _ in range(10):
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            eta = info["lte"]["eta_conf"]
            assert 0.0 <= eta <= 1.0
            if terminated or truncated:
                break

    def test_discovery_count_non_negative(self):
        env = make_env()
        env.reset(seed=0)
        for _ in range(20):
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            assert info.get("discovered_total", 0) >= 0
            if terminated or truncated:
                break

    def test_multiple_resets_clean_state(self):
        env = make_env()
        for seed in range(5):
            env.reset(seed=seed)
            assert (env.covered == 0).all(), f"seed={seed}: covered not cleared"
            assert (env.visited == 0).all(), f"seed={seed}: visited not cleared"

    def test_victim_positions_in_world_bounds(self):
        env = make_env()
        for seed in range(5):
            env.reset(seed=seed)
            for v in env.victims:
                assert 0.0 <= v["x"] <= env.world_m
                assert 0.0 <= v["y"] <= env.world_m


class TestSeverityConditionedReward:
    """2026-07-05: info_gain_coef must be zeroed under harsh/extreme LTE
    (the Bayesian sensor is only marginally informative there, so the
    info-gain-seeking gradient is noise/misleading, not useful shaping) and
    restored otherwise -- lost as dead-code collateral when the old
    per-experiment d3/d6 matrix was removed, restored here per-episode."""

    def test_info_gain_zeroed_under_harsh_and_extreme(self):
        env = make_env()
        env.reset(seed=0)
        base = env._base_info_gain_coef
        assert base > 0.0
        for severity in ("lte_harsh", "lte_extreme"):
            env.set_lte_severity(severity)
            assert env.info_gain_coef == 0.0, severity

    def test_info_gain_restored_for_benign_severities(self):
        env = make_env()
        env.reset(seed=0)
        base = env._base_info_gain_coef
        for severity in ("ideal", "lte_mild", "lte_medium"):
            env.set_lte_severity(severity)
            assert env.info_gain_coef == base, severity

    def test_info_gain_tracks_mid_episode_transitions(self):
        # A transition from ideal -> harsh mid-episode must re-zero
        # info_gain_coef immediately (set_lte_severity fires on transitions
        # too, not just at reset) -- and restore it on a transition back.
        env = make_env()
        env.reset(seed=0)
        base = env._base_info_gain_coef
        env.set_lte_severity("ideal")
        assert env.info_gain_coef == base
        env.set_lte_severity("lte_extreme")
        assert env.info_gain_coef == 0.0
        env.set_lte_severity("lte_mild")
        assert env.info_gain_coef == base


class TestSingleVehicleRecharge:
    """2026-07-05: single-vehicle recharge-and-resume (multiple sequential
    sorties for the SAME drone), added because a single sortie's flight
    distance geometrically caps achievable coverage well below the 80%
    target regardless of policy quality -- see
    single_drone_px4_experiment's episode_steps comment for the derivation.
    Distinct from the multi-drone fleet-swap mechanic removed 2026-07-04."""

    def _recharge_env(self, max_sorties: int = 3, episode_steps: int = 700):
        # Fast, backyard-scale drain (BASE_EXPERIMENT's own default battery
        # is wilderness-scale and barely drains at all over a few hundred
        # steps) so each sortie reliably exhausts well within episode_steps,
        # independent of whatever base config make_env() builds on.
        return make_env({
            "episode_steps": episode_steps,
            "battery": {"capacity_j": 1.0, "drain_per_step": 0.0022, "drain_speed_coef": 0.0022,
                       "low_threshold": 0.20, "dead_penalty": 8.0},
            "rth": {"recharge_enable": True, "recharge_s": 25.0, "max_sorties": max_sorties},
        })

    def test_disabled_by_default_drone_parks_permanently(self):
        # BASE_EXPERIMENT's own "rth" block has recharge_enable unset
        # (defaults False) -- low battery must still permanently park, not
        # recharge, matching pre-2026-07-05 behaviour.
        env = make_env({"episode_steps": 300})
        env.reset(seed=1)
        env.drones[0].battery = 0.02 * env.battery_capacity_j
        modes_seen = set()
        for _ in range(300):
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            modes_seen.add(int(env.drone_mode[0]))
            if terminated or truncated:
                break
        assert 2 not in modes_seen  # never enters RECHARGING
        assert info["sortie_count"] == 1

    def test_recharge_enabled_completes_multiple_sorties(self):
        env = self._recharge_env(max_sorties=3, episode_steps=700)
        env.reset(seed=2)
        env.drones[0].battery = 0.02 * env.battery_capacity_j  # force early RTH
        modes_seen = set()
        sortie_counts = []
        done = False
        for _ in range(700):
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            modes_seen.add(int(env.drone_mode[0]))
            sortie_counts.append(info["sortie_count"])
            done = terminated or truncated
            if done:
                break
        assert 2 in modes_seen  # RECHARGING was reached
        assert max(sortie_counts) >= 2  # at least one recharge cycle completed

    def test_recharging_drone_is_not_counted_as_dead(self):
        # A drone mid-recharge reads battery<=0 as a telemetry placeholder
        # but must not trigger episode termination (it's about to resume).
        env = self._recharge_env(max_sorties=3, episode_steps=700)
        env.reset(seed=3)
        env.drones[0].battery = 0.02 * env.battery_capacity_j
        for _ in range(700):
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            if int(env.drone_mode[0]) == 2:
                assert not terminated, "episode must not terminate while recharging"
                break
        else:
            pytest.fail("drone never reached RECHARGING mode within 700 steps")

    def test_max_sorties_exhausted_then_parks_permanently(self):
        env = self._recharge_env(max_sorties=2, episode_steps=700)
        env.reset(seed=4)
        env.drones[0].battery = 0.02 * env.battery_capacity_j
        terminated = truncated = False
        info = {}
        for _ in range(700):
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            if terminated:
                break
        assert terminated  # ran out of sorties before episode_steps elapsed
        assert info["sortie_count"] == 2


class TestSensingCoverageRadiusConsistency:
    """2026-07-06: sensing radius (the real Bayesian-detection footprint)
    must never be smaller than coverage_radius_m (the altitude-independent
    "visually inspected" footprint) at any altitude level -- otherwise a
    cell gets marked covered without ever having been a real detection
    opportunity. Fixed by flooring the per-altitude scaled sensing radius at
    coverage_radius_m rather than by scaling coverage down with altitude
    (that was tried previously and reverted as a measured coverage
    regression, see the _cov_offsets_per_alt comment in __init__)."""

    def test_backyard_scale_lowest_altitude_is_floored(self):
        # single_drone_px4_experiment: sensing_radius_m=12, alt_levels_m=
        # [3,6,10], coverage_radius_m=6 -- the raw scaled radius at the
        # lowest level (12*3/10=3.6) is under coverage_radius_m (6) without
        # the floor.
        from ppo.config import SAR_EXPERIMENTS

        env = AnalyticalDetectionEnv(__import__("copy").deepcopy(SAR_EXPERIMENTS["px4_single_drone"]))
        try:
            assert env._sense_radius_per_alt[0] == pytest.approx(env.coverage_radius_m)
            # Higher levels already cleared the floor unscaled -- unaffected.
            assert env._sense_radius_per_alt[1] == pytest.approx(12.0 * 6.0 / 10.0)
            assert env._sense_radius_per_alt[2] == pytest.approx(12.0)
            assert all(sr >= env.coverage_radius_m - 1e-9 for sr in env._sense_radius_per_alt)
        finally:
            env.close()

    def test_wilderness_scale_lowest_level_also_needed_the_floor(self):
        # BASE_EXPERIMENT: sensing_radius_m=500, coverage_radius_m=300,
        # alt_levels_m=[40,80,120] -- the SAME latent gap exists here too:
        # raw scaled radius at 40m is 500*40/120=166.67, under
        # coverage_radius_m=300. Only the two higher levels (80m: 333.3,
        # 120m: 500) already cleared it unscaled. Confirms this fix isn't
        # backyard-experiment-specific -- every altitude ladder in this
        # codebase had a low-altitude gap between what coverage claims and
        # what sensing can actually detect.
        env = make_env()
        try:
            assert env.alt_levels_m == [40.0, 80.0, 120.0]
            assert env._sense_radius_per_alt[0] == pytest.approx(env.coverage_radius_m)
            assert env._sense_radius_per_alt[1] == pytest.approx(500.0 * 80.0 / 120.0)
            assert env._sense_radius_per_alt[2] == pytest.approx(500.0)
            assert all(sr >= env.coverage_radius_m - 1e-9 for sr in env._sense_radius_per_alt)
        finally:
            env.close()

    def test_sigma_radius_ratio_preserved_after_flooring(self):
        from ppo.config import SAR_EXPERIMENTS

        env = AnalyticalDetectionEnv(__import__("copy").deepcopy(SAR_EXPERIMENTS["px4_single_drone"]))
        try:
            ratio = env.sensing_sigma_m / env.sensing_radius_m
            for sr, inv_2s2 in zip(env._sense_radius_per_alt, env._inv_2s2_per_alt):
                sigma = math.sqrt(1.0 / (2.0 * inv_2s2))
                assert sigma == pytest.approx(max(sr * ratio, 1.0), rel=1e-4)
        finally:
            env.close()


class TestNearThresholdBonus:
    """2026-07-06: near_threshold_bonus_coef rewards belief mass sitting on
    a real, not-yet-discovered victim's cell just under discovery_threshold
    while it's actually in sensing range -- targets the coverage-vs-
    discovery gap (a cell can sit near-confirmed for many steps with no
    reward signal specifically encouraging the confirming look)."""

    def _make(self, coef: float) -> AnalyticalDetectionEnv:
        cfg = dict(BASE_EXPERIMENT)
        cfg = {**cfg, "reward": {**cfg.get("reward", {}), "near_threshold_bonus_coef": coef}}
        return AnalyticalDetectionEnv(cfg)

    def test_default_is_off(self):
        env = make_env()
        try:
            assert env.near_threshold_bonus_coef == 0.0
        finally:
            env.close()

    def test_suppressed_under_harsh_and_extreme_like_info_gain(self):
        env = self._make(8.0)
        try:
            env.reset(seed=0)
            base = env._base_near_threshold_bonus_coef
            assert base == 8.0
            for severity in ("lte_harsh", "lte_extreme"):
                env.set_lte_severity(severity)
                assert env.near_threshold_bonus_coef == 0.0, severity
            for severity in ("ideal", "lte_mild", "lte_medium"):
                env.set_lte_severity(severity)
                assert env.near_threshold_bonus_coef == base, severity
        finally:
            env.close()

    def test_adds_non_negative_reward_and_sometimes_fires(self):
        # Same seed + same action sequence + the drone forced onto the
        # victim's own cell (with its belief reset to the flat baseline) for
        # both envs -- the ONLY difference between the two runs is
        # near_threshold_bonus_coef, which only ever ADDS a non-negative
        # term to reward (near_threshold_total is a sum of belief
        # posteriors, always >= 0), so reward1 must be >= reward0 at every
        # step, and strictly greater at least once given a real detection
        # opportunity right at the victim's cell.
        env0 = self._make(0.0)
        env1 = self._make(8.0)
        try:
            env0.reset(seed=0)
            env1.reset(seed=0)
            for e in (env0, env1):
                vx, vy = e.victims[0]["x"], e.victims[0]["y"]
                e.drones[0].x, e.drones[0].y = vx, vy
                gx, gy = e._xy_to_cell(vx, vy)
                e.belief[gx, gy] = 0.02
            env0.action_space.seed(123)
            actions = [env0.action_space.sample() for _ in range(40)]
            diffs = []
            for action in actions:
                _, r0, t0, tr0, _ = env0.step(action)
                _, r1, t1, tr1, _ = env1.step(action)
                diffs.append(r1 - r0)
                if t0 or tr0:
                    break
            assert all(d >= -1e-9 for d in diffs)
            assert any(d > 1e-9 for d in diffs)
        finally:
            env0.close()
            env1.close()
