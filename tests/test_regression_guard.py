"""Unit tests for ppo.train_sar.regression_guard_transition.

This is the pure decision extracted from train_sar.py's eval block. It was
reworked on 2026-07-06 after a forensic finding that seeds 42, 43 AND 44 all
plateaued at the same ~0.52 combined-score ceiling: the guardrail compared a
GLOBAL high-water baseline against a curriculum-stratified (non-stationary)
eval, so every stage advance read as a "regression", and a single-eval,
one-way LR ratchet then drove the learning rate to lr_final within the first
quarter of training and froze the policy.

These tests lock in the fixed behaviour:
  * patience  -- a single below-threshold eval must NOT fire;
  * recovery  -- a healthy eval restores the LR multiplier toward 1.0;
  * floor     -- sustained regression floors the multiplier (never ~0), so the
                 policy can always climb back out (the anti-freeze invariant);
  * cooldown  -- no fire until min_steps_since_best has elapsed;
  * lock      -- target_locked suppresses the guard entirely;
  * re-baseline -- a freshly reset (stage-advance) baseline absorbs the
                 legitimately-lower score of a harder stage without firing.
"""

from __future__ import annotations

import pytest

from ppo.train_sar import regression_guard_transition

# Production defaults (PPOConfig).
GUARD = dict(
    threshold=0.65,
    lr_factor=0.75,
    min_steps_since_best=500_000,
    patience=3,
    lr_min_multiplier=0.25,
)


def _run(
    combined_seq,
    *,
    start_best=0.0,
    start_mult=1.0,
    target_locked=False,
    step_size=600_000,
    guard=None,
):
    """Thread the pure transition through a sequence of eval scores, returning
    the list of decisions (each decision is also the next call's state)."""
    g = dict(GUARD if guard is None else guard)
    best = bcov = bdisc = start_best
    bat = 0
    mult = start_mult
    cons = 0
    t = 0
    out = []
    for c in combined_seq:
        t += step_size
        d = regression_guard_transition(
            combined=c, ecov=c, edisc=c, total_steps=t, target_locked=target_locked,
            best_combined_score=best, best_eval_coverage=bcov, best_eval_discovery=bdisc,
            best_at_steps=bat, regression_lr_multiplier=mult,
            consecutive_regression_evals=cons, **g,
        )
        best, bcov, bdisc = d.best_combined_score, d.best_eval_coverage, d.best_eval_discovery
        bat, mult, cons = d.best_at_steps, d.regression_lr_multiplier, d.consecutive_regression_evals
        out.append(d)
    return out


def test_first_eval_improves_from_zero_baseline():
    (d,) = _run([0.30])
    assert d.action == "improved"
    assert d.best_combined_score == pytest.approx(0.30)
    assert d.consecutive_regression_evals == 0
    assert d.regression_lr_multiplier == pytest.approx(1.0)


def test_single_below_threshold_does_not_fire():
    # Establish best=0.50, then one deep dip. patience=3 -> must only count.
    out = _run([0.50, 0.20])
    assert out[0].action == "improved"
    assert out[1].action == "hold"
    assert out[1].consecutive_regression_evals == 1
    assert out[1].regression_lr_multiplier == pytest.approx(1.0)  # untouched


def test_three_consecutive_below_threshold_fires_once():
    out = _run([0.50, 0.20, 0.20, 0.20])
    actions = [d.action for d in out]
    assert actions == ["improved", "hold", "hold", "fire"]
    fired = out[-1]
    assert fired.regression_lr_multiplier == pytest.approx(0.75)  # one cut
    assert fired.consecutive_regression_evals == 0  # reset after firing


def test_healthy_eval_recovers_the_multiplier():
    # Drive one fire (mult -> 0.75), then a healthy eval must recover it.
    out = _run([0.50, 0.20, 0.20, 0.20, 0.50])
    assert out[3].action == "fire"
    assert out[3].regression_lr_multiplier == pytest.approx(0.75)
    # 0.50 >= 0.65*best: healthy -> recover /0.75 -> back to 1.0 (capped).
    assert out[4].regression_lr_multiplier == pytest.approx(1.0)
    assert out[4].consecutive_regression_evals == 0


def test_sustained_regression_floors_multiplier_never_zero():
    """THE anti-freeze invariant: even a long unbroken run of deep regressions
    can never drive the LR multiplier below regression_lr_min_multiplier, so
    the policy is never frozen at lr_final the way seeds 42/44 were."""
    out = _run([0.60] + [0.10] * 60)
    mults = [d.regression_lr_multiplier for d in out]
    assert min(mults) >= GUARD["lr_min_multiplier"] - 1e-12
    # Enough fires must have occurred to actually reach the floor (proves the
    # cut path is exercised, not just that nothing happened).
    assert out[-1].regression_lr_multiplier == pytest.approx(GUARD["lr_min_multiplier"])
    assert sum(1 for d in out if d.action == "fire") >= 5


def test_noisy_but_mostly_healthy_never_collapses():
    """Cross-severity eval noise (the real seed-44 signature: combined bounces
    but is not a genuine sustained regression) must keep the LR near full."""
    best = 0.45
    # Alternating dips and recoveries: never 3 consecutive below-threshold.
    seq = [best] + [0.20, 0.50, 0.20, 0.50, 0.20, 0.50] * 6
    out = _run(seq)
    assert all(d.action != "fire" for d in out[1:])
    assert out[-1].regression_lr_multiplier == pytest.approx(1.0)


def test_cooldown_blocks_fire_even_at_patience():
    # min_steps_since_best not yet elapsed -> patience can be met but no fire.
    out = _run([0.50, 0.20, 0.20, 0.20], step_size=100_000)  # 4*100k < 500k
    assert [d.action for d in out] == ["improved", "hold", "hold", "hold"]
    assert out[-1].consecutive_regression_evals == 3  # counted, but gated off
    assert out[-1].regression_lr_multiplier == pytest.approx(1.0)


def test_target_locked_suppresses_guard():
    out = _run([0.10] * 5, start_best=0.60, target_locked=True)
    assert all(d.action == "hold" for d in out)
    assert all(d.consecutive_regression_evals == 0 for d in out)
    assert all(d.regression_lr_multiplier == pytest.approx(1.0) for d in out)


def test_fresh_stage_baseline_absorbs_harder_stage_drop():
    """After a stage advance the caller resets best_* to 0. A harder stage that
    legitimately scores lower than the previous stage's best must then look
    like a normal (improving) start, NOT a regression -- this is the core of
    the non-stationary-objective fix."""
    # Simulate: previous stage peaked ~0.55; advance resets baseline to 0.0;
    # harder stage now scores a steady 0.35.
    out = _run([0.35, 0.35, 0.35, 0.35, 0.35], start_best=0.0)
    assert out[0].action == "improved"          # 0.35 > 0.0
    assert all(d.action != "fire" for d in out)  # steady 0.35 never regresses
    assert out[-1].regression_lr_multiplier == pytest.approx(1.0)


def test_improvement_updates_all_best_fields():
    (d,) = _run([0.42])
    assert d.best_combined_score == pytest.approx(0.42)
    assert d.best_eval_coverage == pytest.approx(0.42)
    assert d.best_eval_discovery == pytest.approx(0.42)
    assert d.best_at_steps == 600_000  # == total_steps at that eval


def test_disabled_when_threshold_zero():
    out = _run([0.10] * 5, start_best=0.60, guard={**GUARD, "threshold": 0.0})
    assert all(d.action != "fire" for d in out)
    assert all(d.regression_lr_multiplier == pytest.approx(1.0) for d in out)
