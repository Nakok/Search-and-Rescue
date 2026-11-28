"""The v7 study driver (ppo/study_v7.py): what it plans, how it pairs and averages, how the bank-vs-live gate decides."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from ppo import study_v7 as S
from ppo.config import V7_ARMS, V7_CELLS, V7_MISSION_S, v7_experiment


def test_the_cells_and_arms():
    assert len(V7_CELLS) == 10 and S.parse_v7_cell("v7_lte_harsh_d6") == (6, "lte_harsh")
    assert S.STUDY_ARMS[0] == "adaptive" and set(S.STUDY_ARMS) == set(V7_ARMS) and len(S.STUDY_ARMS) == 9
    cfg = v7_experiment(3, "lte_medium", "fec_both")
    assert cfg["episode_steps"] == V7_MISSION_S == 4800 and cfg["link"]["model"] == "v7" and cfg["controller"]["action_hold_steps"] == 900


def test_the_study_plan_runs_every_arm_per_seed_and_the_untrained_control_once_per_seed():
    runs = {(c, s): Path("x") for c in V7_CELLS for s in (42, 43, 44)}
    tasks = S.plan_study(runs, episodes=30, chunk=5)
    eps = lambda ctl: sum(t[5] for t in tasks if t[2] == ctl)
    assert eps("cppo") == 3 * 30 * (2 + 8 * 9)            # ideal cells: adaptive only
    assert eps("lawnmower") == 30 * (2 + 8 * 9)
    assert eps("untrained") == 3 * 30 * 10
    assert all(t[6] == "bank" for t in tasks)


def test_the_gate_flies_both_sources_for_every_degraded_cell():
    tasks = S.plan_gate(episodes=6)
    assert len(tasks) == 2 * 4 * 2 * 2 * 6 * 3
    assert {t[6] for t in tasks} == {"bank", "bank_all", "live"} and not any("ideal" in t[0] for t in tasks)


def _row(seed, ep, **kw):
    base = dict(train_seed=seed, episode=ep, seconds=3600, discovery_rate=0.0, first_find_s=-1.0, coverage=0.5, coverage_15min=0.2, coverage_30min=0.3,
                link_frame_decoded=0.8, link_frame_latency_s=0.5, link_command_delivery=float("nan"), link_pos_report_delivery=0.99, fleet_failsafe_rtl=0)
    base.update(kw)
    return base


def test_paired_estimates_skip_metrics_that_do_not_apply():
    a = [_row(42, e, link_command_delivery=0.9) for e in range(5)]
    b = [_row(-1, e) for e in range(5)]                    # the lawnmower: no uploads (n/a)
    assert S.estimate(a, None, "upload_delivery")[0] == pytest.approx(0.9)
    assert math.isnan(S.estimate(b, None, "upload_delivery")[0])
    assert S.estimate([_row(42, e, first_find_s=100.0, discovery_rate=1.0) for e in range(5)], b, "time_to_find_s")[0] == pytest.approx(100.0 - 3600.0)


def test_the_gate_verdicts():
    def rows(shift, spread):
        out = []
        for src, d in (("bank", 0.0), ("live", shift)):
            for e in range(8):
                out.append(dict(_row(-1, e, link_frame_decoded=0.5 + d + spread * ((e % 2) - 0.5)), cell="v7_lte_harsh_d3", arm="none",
                                controller="lawnmower", link_source=src))
        return out
    assert "FAIL" in [l.split("|")[-2].strip() for l in S.render_live(rows(0.08, 0.0), "t").splitlines() if "frames_decoded" in l]
    assert "PASS" in [l.split("|")[-2].strip() for l in S.render_live(rows(0.01, 0.0), "t").splitlines() if "frames_decoded" in l]
