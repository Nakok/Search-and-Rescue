"""Unit tests for the dynamic cluster-topology sizing helpers in
ppo.train_sar: _target_worker_count() and _scale_up_amount().

These back both the startup auto-sizing path (_resolve_pool_topology) and
the mid-run dynamic scale-up check added in the 2026-07-02 forensic-audit
pass -- extracted into pure functions specifically so this arithmetic is
testable without spinning up Ray or a full training loop.
"""

from __future__ import annotations

from ppo.train_sar import (
    _scale_up_amount,
    _target_worker_count,
)


def test_target_worker_count_uses_85_percent_of_cluster():
    assert _target_worker_count(268) == int(268 * 0.85)


def test_target_worker_count_capped_at_240():
    assert _target_worker_count(10_000) == 240


def test_target_worker_count_never_below_one():
    assert _target_worker_count(0) == 1
    assert _target_worker_count(1) == 1


def test_target_worker_count_custom_cap_and_fraction():
    assert _target_worker_count(100, cap=20, fraction=0.5) == 20
    assert _target_worker_count(10, cap=20, fraction=0.5) == 5


def test_scale_up_amount_zero_when_at_target():
    assert _scale_up_amount(current_workers=20, target_workers=20) == 0


def test_scale_up_amount_zero_for_small_absolute_gap():
    # Gap of 3 is below the absolute floor of 4, even though it's >10% of 20.
    assert _scale_up_amount(current_workers=20, target_workers=23) == 0


def test_scale_up_amount_zero_for_small_relative_gap_on_large_pool():
    # Gap of 5 on a 200-worker pool is only 2.5% -- below the 10% relative
    # floor, even though 5 clears the absolute floor of 4.
    assert _scale_up_amount(current_workers=200, target_workers=205) == 0


def test_scale_up_amount_positive_once_both_floors_cleared():
    # Gap of 10 on a pool of 20 is 50% -- clears both floors.
    assert _scale_up_amount(current_workers=20, target_workers=30) == 10


def test_scale_up_amount_never_negative_on_shrinkage():
    # A shrinking cluster must not request a "negative grow" -- shrinking is
    # handled separately by the circuit-breaker, not this function.
    assert _scale_up_amount(current_workers=20, target_workers=5) == 0
