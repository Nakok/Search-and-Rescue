"""Unit tests for the eval-stratification helpers added 2026-07-05 to fix
the eval blind spot: evaluate_policy_parallel()/evaluate_policy() used to
always test under whatever static config["lte"] the experiment was built
with (permanently "ideal" for px4_single_drone) regardless of what the
curriculum was actually training on -- these pure-function helpers are what
make eval sample from the CURRENT curriculum stage's severity distribution
instead. No live env/Ray/model needed -- these are plain dict/list logic.
"""

from __future__ import annotations

from collections import Counter

import pytest

from ppo.config import BASE_EXPERIMENT
from ppo.train_sar import (
    _aggregate_eval_results,
    _current_severity_weights,
    _stratified_severity_episode_configs,
)


class TestStratifiedSeverityEpisodeConfigs:
    def test_allocation_matches_weights_proportionally(self):
        weights = {"ideal": 0.15, "lte_mild": 0.20, "lte_medium": 0.25,
                   "lte_harsh": 0.25, "lte_extreme": 0.15}
        configs = _stratified_severity_episode_configs(BASE_EXPERIMENT, weights, 30)
        counts = Counter(name for name, _ in configs)
        # 15/20/25/25/15% of 30 = [4.5, 6.0, 7.5, 7.5, 4.5]; truncating gives
        # [4,6,7,7,4]=28, so the 2 largest-remainder tiers (a tie at 0.5,
        # broken by dict order: "ideal" then "lte_medium") each get +1.
        assert counts == {"ideal": 5, "lte_mild": 6, "lte_medium": 8,
                          "lte_harsh": 7, "lte_extreme": 4}
        assert sum(counts.values()) == 30

    def test_total_always_equals_requested_episodes(self):
        weights = {"ideal": 0.35, "lte_mild": 0.35, "lte_medium": 0.30}
        for n in (1, 2, 3, 10, 20, 29, 30, 47):
            configs = _stratified_severity_episode_configs(BASE_EXPERIMENT, weights, n)
            assert len(configs) == n, f"n={n}"

    def test_every_tier_gets_at_least_one_episode(self):
        # A 5-tier stage with only 6 episodes: naive proportional rounding
        # would zero out the smallest tier(s) -- must not happen.
        weights = {"ideal": 0.05, "lte_mild": 0.05, "lte_medium": 0.05,
                   "lte_harsh": 0.05, "lte_extreme": 0.80}
        configs = _stratified_severity_episode_configs(BASE_EXPERIMENT, weights, 6)
        counts = Counter(name for name, _ in configs)
        assert all(counts[name] >= 1 for name in weights)
        assert sum(counts.values()) == 6

    def test_single_tier_gets_all_episodes(self):
        configs = _stratified_severity_episode_configs(BASE_EXPERIMENT, {"ideal": 1.0}, 10)
        assert all(name == "ideal" for name, _ in configs)
        assert len(configs) == 10

    def test_each_episode_cfg_has_the_assigned_severity_deterministically(self):
        # No lte_curriculum randomness leaking through: each episode's cfg
        # must have "lte" set directly to its assigned tier's overrides, and
        # no lte_curriculum key (which would let the env re-sample randomly).
        from ppo.config import LTE_SEVERITY_OVERRIDES

        weights = {"ideal": 0.5, "lte_extreme": 0.5}
        configs = _stratified_severity_episode_configs(
            {**BASE_EXPERIMENT, "lte_curriculum": {"severity_weights": {"ideal": 1.0}}},
            weights, 4,
        )
        for name, cfg in configs:
            assert "lte_curriculum" not in cfg
            # cfg["lte"] is deep_merge(base_lte, severity_overrides) -- the
            # assigned tier's keys must match; base keys the tier doesn't
            # touch (e.g. carrier_freq_mhz) are preserved, not asserted here.
            for key, value in LTE_SEVERITY_OVERRIDES[name].items():
                assert cfg["lte"][key] == value, f"{name}.{key}"


class TestAggregateEvalResults:
    def test_basic_stats_and_per_severity_breakdown(self):
        results = [
            {"return": 10.0, "coverage": 0.5, "discovery_rate": 1.0, "severity": "ideal"},
            {"return": 20.0, "coverage": 0.7, "discovery_rate": 0.0, "severity": "ideal"},
            {"return": 5.0, "coverage": 0.1, "discovery_rate": 0.0, "severity": "lte_extreme"},
        ]
        out = _aggregate_eval_results(results)
        assert out["eval_episodes"] == 3
        assert out["eval_coverage"] == pytest.approx((0.5 + 0.7 + 0.1) / 3)
        assert out["eval_per_severity"]["ideal"]["episodes"] == 2
        assert out["eval_per_severity"]["ideal"]["coverage"] == pytest.approx(0.6)
        assert out["eval_per_severity"]["lte_extreme"]["episodes"] == 1

    def test_optional_tod_fields_default_when_absent(self):
        results = [{"return": 1.0, "coverage": 0.5, "discovery_rate": 0.5, "severity": "static"}]
        out = _aggregate_eval_results(results)
        assert out["eval_time_of_day"] == 0.5
        assert out["eval_effective_tp"] == 0.99

    def test_optional_tod_fields_averaged_when_present(self):
        results = [
            {"return": 1.0, "coverage": 0.5, "discovery_rate": 0.5, "severity": "static",
             "time_of_day": 0.2, "day_factor": 0.4, "effective_tp": 0.9, "effective_fp": 0.1},
            {"return": 1.0, "coverage": 0.5, "discovery_rate": 0.5, "severity": "static",
             "time_of_day": 0.4, "day_factor": 0.6, "effective_tp": 0.8, "effective_fp": 0.2},
        ]
        out = _aggregate_eval_results(results)
        assert out["eval_time_of_day"] == pytest.approx(0.3)
        assert out["eval_effective_tp"] == pytest.approx(0.85)

    def test_empty_results_do_not_raise(self):
        out = _aggregate_eval_results([])
        assert out["eval_episodes"] == 0
        assert out["eval_coverage"] == 0.0
        assert out["eval_per_severity"] == {}


class TestCurrentSeverityWeights:
    def test_prefers_live_curriculum_over_static_config(self):
        from ppo.curriculum import CurriculumScheduler

        sched = CurriculumScheduler()
        sched.stage_idx = 1  # mixed_moderate
        weights = _current_severity_weights({"lte_curriculum": {"severity_weights": {"ideal": 1.0}}}, sched)
        assert weights == sched.stage.severity_weights

    def test_falls_back_to_exp_cfg_lte_curriculum_when_no_live_scheduler(self):
        # Mirrors stage 3's fine-tune: curriculum_enabled=False (no live
        # CurriculumScheduler object) but exp_cfg carries the inherited
        # lte_curriculum block from stage 1.
        weights = _current_severity_weights(
            {"lte_curriculum": {"severity_weights": {"lte_mild": 0.5, "lte_harsh": 0.5}}},
            None,
        )
        assert weights == {"lte_mild": 0.5, "lte_harsh": 0.5}

    def test_returns_none_when_neither_present(self):
        assert _current_severity_weights({}, None) is None
        assert _current_severity_weights({"lte": {}}, None) is None
