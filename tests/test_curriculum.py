"""Unit tests for ppo.curriculum.CurriculumScheduler.

No live simulator needed: CurriculumScheduler is driven purely by
combined_score values fed via observe(), mirroring how train_sar.py's eval
block calls it. The 2026-07-05 redesign replaced the four blocked
single-severity stages with three stages carrying weighted severity
DISTRIBUTIONS + a within-episode transition probability (see that module's
docstring); these tests target the new shape.
"""

from __future__ import annotations

import numpy as np
import pytest

from ppo.curriculum import CurriculumScheduler, CurriculumStage, default_stages
from env.domain_randomization import DomainRandomizationConfig


# ppo.train_sar.evaluate_policy, 30 episodes, the stage's own mix, sampled readout at 0.5 THROUGH the layer, realistic world: an untrained network, and a trained policy
# (v3 seed 49 best_model, trained without the layer in the loop): docs/paper3_v4_plan.md sect. 3, docs/paper3_v5_plan.md sect. 4.
# As flown through the layer. FLOOR = an untrained network, re-measured 2026-11-19 under the realistic turn (`python -m ppo.calibrate_bars`; was .832 / .737 / .641 with the old windup dynamics).
# TRAINED = a trained v3 policy under the OLD dynamics: no policy trained under the new ones exists yet, and every score is lower there, so these are a loose upper bound until a run
# finishes (then replace them with the measured trained scores).
AS_FLOWN_FLOOR = {"ideal_bootstrap": 0.676, "mixed_moderate": 0.569, "mixed_severe": 0.502}
AS_FLOWN_TRAINED = {"ideal_bootstrap": 0.917, "mixed_moderate": 0.802, "mixed_severe": 0.698}


def make_scheduler(seed: int = 0, **kwargs) -> CurriculumScheduler:
    return CurriculumScheduler(rng=np.random.default_rng(seed), **kwargs)


def _advance_past(sched: CurriculumScheduler, score: float) -> None:
    """Feed enough high-score observe() calls to clear the current stage's
    min_episodes_before_advance and advance_threshold in one shot."""
    n = sched.stage.min_episodes_before_advance
    for i in range(n):
        sched.observe(score, total_steps=i)


def test_starts_at_bootstrap():
    sched = make_scheduler()
    assert sched.stage_name == "ideal_bootstrap"
    assert not sched.at_final_stage
    # The bootstrap stage is clean-channel only, no mid-episode transitions.
    assert sched.stage.severity_weights == {"ideal": 1.0}
    assert sched.stage.within_episode_transition_prob == 0.0


def test_sequential_progression_through_all_stages():
    sched = make_scheduler()
    names = [sched.stage_name]
    while not sched.at_final_stage:
        _advance_past(sched, 0.95)
        names.append(sched.stage_name)
    assert names == ["ideal_bootstrap", "mixed_moderate", "mixed_severe"]
    # Final stage: no further advance regardless of score.
    _advance_past(sched, 0.99)
    assert sched.stage_name == "mixed_severe"


def test_later_stages_widen_and_harden_the_distribution():
    stages = default_stages()
    # Each post-bootstrap stage must sample more severity tiers than the last
    # and carry a higher within-episode transition probability.
    assert len(stages[0].severities) == 1
    assert len(stages[1].severities) < len(stages[2].severities)
    assert (
        stages[0].within_episode_transition_prob
        < stages[1].within_episode_transition_prob
        < stages[2].within_episode_transition_prob
    )
    # The hardest tiers only appear in the final stage.
    assert "lte_harsh" not in stages[1].severity_weights
    assert "lte_harsh" in stages[2].severity_weights
    assert "lte_extreme" in stages[2].severity_weights


def test_advances_after_threshold_and_min_evals():
    sched = make_scheduler()
    n = sched.stage.min_episodes_before_advance
    for _ in range(n - 1):
        sched.observe(0.95, total_steps=0)
    assert sched.stage_name == "ideal_bootstrap"        # a score over the bar is not enough before the minimum number of evals
    sched.observe(0.95, total_steps=0)
    assert sched.stage_name == "mixed_moderate"


def test_does_not_advance_below_threshold():
    sched = make_scheduler()
    below_threshold = sched.stage.advance_threshold - 0.05
    for i in range(sched.stage.max_evals_before_advance - 1):       # (the stall guard advances the stage at its last eval: tested below)
        sched.observe(below_threshold, total_steps=i)
    assert sched.stage_name == "ideal_bootstrap"


def test_each_stage_threshold_cleared_independently():
    """A score that cleared an earlier (easier) stage must not carry over to
    silently satisfy a later stage's own, separate threshold. Derives test
    scores from the actual configured thresholds."""
    sched = make_scheduler()
    stage0 = sched.stage
    for i in range(stage0.min_episodes_before_advance):
        sched.observe(stage0.advance_threshold + 0.05, total_steps=i)
    assert sched.stage_name == "mixed_moderate"

    stage1 = sched.stage
    below = max(stage1.advance_threshold - 0.05, 0.0)
    for i in range(stage1.min_episodes_before_advance):
        sched.observe(below, total_steps=i)
    assert sched.stage_name == "mixed_moderate"

    for i in range(stage1.min_episodes_before_advance):
        sched.observe(stage1.advance_threshold + 0.05, total_steps=i)
    assert sched.stage_name == "mixed_severe"


def test_regression_demotes_one_stage():
    sched = make_scheduler(regression_min_episodes=5)       # (the shipped 20 evals outlast a stage's stall guard: a demotion is only reachable from the last stage)
    _advance_past(sched, 0.90)
    assert sched.stage_name == "mixed_moderate"
    for i in range(3):                                      # a best for the new stage, below its minimum eval count
        sched.observe(0.90, total_steps=i)
    for i in range(8):
        sched.observe(0.10, total_steps=i)
    assert sched.stage_name == "ideal_bootstrap"


def test_regression_does_not_fire_before_min_episodes():
    sched = make_scheduler(regression_min_episodes=100)
    _advance_past(sched, 0.90)
    assert sched.stage_name == "mixed_moderate"
    for i in range(3):
        sched.observe(0.90, total_steps=i)
    for i in range(5):
        sched.observe(0.10, total_steps=i)
    assert sched.stage_name == "mixed_moderate"


def test_state_dict_round_trip():
    sched = make_scheduler()
    for i in range(30):
        sched.observe(0.85, total_steps=i)
    state = sched.state_dict()

    restored = make_scheduler()
    restored.load_state_dict(state)
    assert restored.stage_name == sched.stage_name
    assert restored.evals_at_stage == sched.evals_at_stage
    assert restored.best_score_at_stage == sched.best_score_at_stage


def test_load_state_dict_clamps_out_of_range_stage_idx():
    # A checkpoint from the old four-stage curriculum could carry stage_idx=3.
    sched = make_scheduler()
    sched.load_state_dict({
        "stage_idx": 3, "evals_at_stage": 0,
        "best_score_at_stage": float("-inf"), "evals_since_best": 0,
    })
    assert sched.stage_idx == len(sched.stages) - 1


def test_pool_overrides_shape():
    sched = make_scheduler()
    overrides = sched.pool_overrides()
    for key in ("lte_curriculum", "_lte_severity_name", "_domain_randomization_config"):
        assert key in overrides
    lc = overrides["lte_curriculum"]
    assert lc["severity_weights"] == {"ideal": 1.0}
    assert lc["within_episode_transition_prob"] == 0.0
    assert overrides["_lte_severity_name"] == "ideal"  # dominant tier
    assert isinstance(overrides["_domain_randomization_config"], DomainRandomizationConfig)


def test_custom_stage_list():
    stages = [
        CurriculumStage(
            name="only_stage", severity_weights={"ideal": 1.0},
            domain_rand=DomainRandomizationConfig(), advance_threshold=1.1,
        )
    ]
    sched = CurriculumScheduler(stages=stages)
    assert sched.at_final_stage
    for i in range(50):
        sched.observe(0.99, total_steps=i)
    # advance_threshold=1.1 is unreachable -> stays at the only stage.
    assert sched.stage_name == "only_stage"


def test_requires_at_least_one_stage():
    with pytest.raises(ValueError):
        CurriculumScheduler(stages=[])




def test_every_stage_severity_has_channel_overrides():
    # Same guard for the analytical backend: every sampleable severity must
    # resolve through LTE_SEVERITY_OVERRIDES (used by env.set_lte_severity).
    from ppo.config import LTE_SEVERITY_OVERRIDES

    for stage in default_stages():
        for severity in stage.severities:
            assert severity in LTE_SEVERITY_OVERRIDES


# ── Adaptive severity reweighting (2026-07-05) ───────────────────────────


def test_reweight_waits_for_data_on_every_tier():
    sched = make_scheduler()
    sched.stage_idx = 1  # mixed_moderate: ideal, lte_mild, lte_medium
    original = dict(sched.stage.severity_weights)
    # Only two of three tiers reported -- must not reweight yet (an unseen
    # tier would otherwise read as "0 score" and grab most of the weight
    # before ever being observed).
    sched.update_severity_performance({
        "ideal": {"coverage": 0.9, "discovery_rate": 0.9},
        "lte_mild": {"coverage": 0.5, "discovery_rate": 0.5},
    })
    assert sched.stage.severity_weights == original


def test_reweight_boosts_underperforming_tier():
    sched = make_scheduler()
    sched.stage_idx = 1
    original = dict(sched.stage.severity_weights)
    for _ in range(5):
        sched.update_severity_performance({
            "ideal": {"coverage": 0.9, "discovery_rate": 0.9},
            "lte_mild": {"coverage": 0.9, "discovery_rate": 0.9},
            "lte_medium": {"coverage": 0.1, "discovery_rate": 0.1},
        })
    w = sched.stage.severity_weights
    # The consistently-weak tier gets boosted relative to its own original
    # weight; the strongest tier(s) are unchanged (relative=1.0 -> no boost).
    assert w["lte_medium"] > original["lte_medium"]
    assert w["ideal"] == pytest.approx(original["ideal"])
    assert w["lte_mild"] == pytest.approx(original["lte_mild"])


def test_reweight_ignores_tiers_outside_the_stage():
    sched = make_scheduler()
    sched.stage_idx = 0  # ideal_bootstrap: only "ideal"
    original = dict(sched.stage.severity_weights)
    sched.update_severity_performance({
        "ideal": {"coverage": 0.9, "discovery_rate": 0.9},
        "lte_extreme": {"coverage": 0.0, "discovery_rate": 0.0},  # not in this stage
    })
    # "ideal" is the only (and therefore strongest) tier -- relative=1.0,
    # unchanged. The out-of-stage "lte_extreme" entry must be ignored, not
    # raise or get added to severity_weights.
    assert sched.stage.severity_weights == original
    assert "lte_extreme" not in sched.stage.severity_weights


def test_reweight_resets_on_stage_transition():
    sched = make_scheduler()
    sched.stage_idx = 1
    for _ in range(5):
        sched.update_severity_performance({
            "ideal": {"coverage": 0.9, "discovery_rate": 0.9},
            "lte_mild": {"coverage": 0.9, "discovery_rate": 0.9},
            "lte_medium": {"coverage": 0.1, "discovery_rate": 0.1},
        })
    assert sched._severity_score_ema  # populated before the transition
    _advance_past(sched, 0.95)  # mixed_moderate -> mixed_severe
    assert sched.stage_name == "mixed_severe"
    assert sched._severity_score_ema == {}  # reset for the new stage


def test_observe_threads_per_severity_into_reweighting():
    # End-to-end: observe()'s per_severity kwarg reaches
    # update_severity_performance() without the caller calling it directly.
    sched = make_scheduler()
    sched.stage_idx = 1
    original = dict(sched.stage.severity_weights)
    for i in range(5):
        sched.observe(0.5, total_steps=i, per_severity={
            "ideal": {"coverage": 0.9, "discovery_rate": 0.9},
            "lte_mild": {"coverage": 0.9, "discovery_rate": 0.9},
            "lte_medium": {"coverage": 0.1, "discovery_rate": 0.1},
        })
    assert sched.stage.severity_weights["lte_medium"] > original["lte_medium"]


# ── 2026-10-30 forensic fixes (field_fleet3 seed 42) ─────────────────────
# The reweighting compounded on its own output, so the configured mixed_severe
# mix 15/20/25/25/15 (ideal..extreme) drifted to ~0/0/0/33/67 and ~73 % of
# training ran on the two tiers the release gate declares out of bounds. The
# stage gates were also stale (0.30/0.26/0.20 vs real scores of 0.55-0.69) and
# a single noisy eval could demote a stage.

_SEVERE_PER_SEVERITY = {
    # What the real run measured (per-tier eval, late in training): the
    # physics-limited tiers always score worst, so they are always "weakest".
    "ideal": {"coverage": 0.61, "discovery_rate": 0.76},
    "lte_mild": {"coverage": 0.63, "discovery_rate": 0.86},
    "lte_medium": {"coverage": 0.60, "discovery_rate": 0.52},
    "lte_harsh": {"coverage": 0.62, "discovery_rate": 0.07},
    "lte_extreme": {"coverage": 0.62, "discovery_rate": 0.00},
}


def _share(weights):
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def test_reweight_does_not_compound():
    sched = make_scheduler()
    sched.stage_idx = 2
    sched.update_severity_performance(_SEVERE_PER_SEVERITY)
    after_one = dict(sched.stage.severity_weights)
    for _ in range(300):
        sched.update_severity_performance(_SEVERE_PER_SEVERITY)
    after_many = sched.stage.severity_weights
    # The EMA settles, but the weights are always base * (1 + boost*(1-rel)):
    # 300 more evals move them by a hair, not geometrically.
    for k in after_one:
        assert after_many[k] == pytest.approx(after_one[k], rel=0.25)


def test_reweight_bounded_by_boost():
    sched = make_scheduler()
    sched.stage_idx = 2
    base = dict(sched.stage.base_severity_weights)
    for _ in range(500):
        sched.update_severity_performance(_SEVERE_PER_SEVERITY)
    cap = 1.0 + sched.severity_reweight_boost
    for k, w in sched.stage.severity_weights.items():
        assert base[k] - 1e-12 <= w <= base[k] * cap + 1e-12


def test_severe_stage_keeps_tail_tiers_small_over_a_whole_run():
    """Replays ~180 evals of the real per-tier scores: harsh+extreme must stay
    a thin tail (the old code took them to ~100 %)."""
    sched = make_scheduler()
    sched.stage_idx = 2
    for _ in range(180):
        sched.update_severity_performance(_SEVERE_PER_SEVERITY)
    share = _share(sched.stage.severity_weights)
    assert share["lte_harsh"] + share["lte_extreme"] < 0.20
    assert share["ideal"] + share["lte_mild"] + share["lte_medium"] > 0.80
    assert min(share.values()) > 0.04  # nothing starved to ~0 %


def test_default_severe_mix_is_field_envelope_weighted():
    w = default_stages()[2].base_severity_weights
    share = _share(w)
    # ideal..medium is what the link survey accepts and the release gate scores;
    # harsh/extreme are report-only there.
    assert share["lte_harsh"] + share["lte_extreme"] <= 0.15
    assert share["ideal"] + share["lte_mild"] + share["lte_medium"] >= 0.85


def test_weights_reset_to_configured_on_stage_transition():
    sched = make_scheduler()
    sched.stage_idx = 1
    base = dict(sched.stage.base_severity_weights)
    for _ in range(5):
        sched.update_severity_performance({
            "ideal": {"coverage": 0.9, "discovery_rate": 0.9},
            "lte_mild": {"coverage": 0.9, "discovery_rate": 0.9},
            "lte_medium": {"coverage": 0.1, "discovery_rate": 0.1},
        })
    assert sched.stage.severity_weights != base
    left = sched.stage
    _advance_past(sched, 0.95)
    assert sched.stage_name == "mixed_severe"
    assert left.severity_weights == base  # the stage we left is clean if we return


def test_one_lucky_eval_does_not_advance():
    # Eval noise is ~+-0.02 (30 episodes); a spike of that size over a score
    # 0.05 under the bar must not carry a 3-eval mean across it.
    sched = make_scheduler()
    stage = sched.stage
    for i in range(stage.min_episodes_before_advance + 2):
        sched.observe(stage.advance_threshold - 0.05, total_steps=i)
    assert sched.stage_name == "ideal_bootstrap"
    sched.observe(stage.advance_threshold + 0.05, total_steps=0)
    assert sched.stage_name == "ideal_bootstrap"


def _hold_in_moderate(sched, n=11):
    """Advance to mixed_moderate, then sit just under its bar (so it neither
    advances nor times out) for ``n`` evals, setting a stage best. (The tests that use it build their scheduler with
    ``regression_min_episodes=6``: the shipped 20 evals outlast the stage's 14-eval stall guard.)"""
    _advance_past(sched, 0.95)
    assert sched.stage_name == "mixed_moderate"
    assert n < sched.stage.max_evals_before_advance
    hold = sched.stage.advance_threshold - 0.02
    for i in range(n):
        sched.observe(hold, total_steps=i)
    assert sched.stage_name == "mixed_moderate"
    return hold


def test_one_unlucky_eval_does_not_demote():
    sched = make_scheduler(regression_min_episodes=6)
    hold = _hold_in_moderate(sched)
    sched.observe(hold - 0.13, total_steps=0)  # a bad draw, long after the best
    assert sched.stage_name == "mixed_moderate"


def test_sustained_regression_still_demotes():
    sched = make_scheduler(regression_min_episodes=6)
    _hold_in_moderate(sched, n=6)
    for i in range(7):
        sched.observe(0.20, total_steps=i)
    assert sched.stage_name == "ideal_bootstrap"
    assert sched.last_transition_reason == "regression"


def test_stall_guard_advances_a_stage_that_never_clears_its_bar():
    sched = make_scheduler()
    stage = sched.stage
    assert stage.max_evals_before_advance > stage.min_episodes_before_advance
    below = stage.advance_threshold - 0.20
    for i in range(stage.max_evals_before_advance - 1):
        sched.observe(below, total_steps=i)
    assert sched.stage_name == "ideal_bootstrap"
    sched.observe(below, total_steps=0)
    assert sched.stage_name == "mixed_moderate"
    assert sched.last_transition_reason == "timeout"


def test_threshold_advance_reports_its_reason():
    sched = make_scheduler()
    _advance_past(sched, 0.95)
    assert sched.last_transition_reason == "threshold"


def test_advance_bars_are_skill_gates_not_timers():
    """A bar at or below an UNTRAINED network's score is a timer: it is met on
    the first eval and the advance fires at the minimum eval count (the old
    0.30/0.26/0.20 did exactly that). Floors measured 2026-10-30 on the
    coverage_follows_footprint scale (untrained net, 30 episodes, the stage's
    own mix, sampled readout); the previous run's trained policy scored
    0.783 / 0.747 / 0.707 on the same recipe, so the bars must also be
    reachable by a trained policy."""
    floors = {"ideal_bootstrap": 0.671, "mixed_moderate": 0.641, "mixed_severe": 0.618}
    trained = {"ideal_bootstrap": 0.783, "mixed_moderate": 0.747, "mixed_severe": 0.707}
    # v4: the training evaluation reads the policy out THROUGH the deconfliction layer (training.deconflict), the system that flies, which scores higher
    # than the policy alone at every stage. These are the policy-alone numbers above PLUS the measured lift (docs/paper3_v4_plan.md sect. 3 has the
    # as-flown floors and trained scores per stage); the bars must still sit between an untrained net and a trained policy on that scale.
    from settings import central

    if central().ppo.deconflict:
        floors = {k: AS_FLOWN_FLOOR[k] for k in floors}
        trained = {k: AS_FLOWN_TRAINED[k] for k in trained}
    for st in default_stages():
        assert floors[st.name] + 0.02 < st.advance_threshold < trained[st.name], st.name


def test_state_dict_round_trips_the_smoothing_window():
    sched = make_scheduler()
    for s in (0.5, 0.6, 0.7):
        sched.observe(s, total_steps=0)
    restored = make_scheduler()
    restored.load_state_dict(sched.state_dict())
    assert list(restored._recent) == list(sched._recent)
    # A pre-smoothing checkpoint (no recent_scores) still loads.
    legacy = make_scheduler()
    legacy.load_state_dict({"stage_idx": 1, "evals_at_stage": 3,
                            "best_score_at_stage": 0.6, "evals_since_best": 1})
    assert list(legacy._recent) == []
