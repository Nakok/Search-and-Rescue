"""ops/progress.py reads a run's console log and curriculum state and says where training is, without touching anything."""
from __future__ import annotations

import json
import time

from ops import progress as P


def _run(tmp_path, seed, lines, stage=1, age=0.0):
    run = tmp_path / f"seed_{seed}" / "run_20260101_000000"
    run.mkdir(parents=True)
    log = run / f"training_driver_seed{seed}.log"
    log.write_text("\n".join(lines) + "\n")
    (run / f"curriculum_state_seed{seed}.json").write_text(json.dumps({"stage_idx": stage, "evals_at_stage": 7, "best_score_at_stage": 0.61}))
    if age:
        import os

        t = time.time() - age
        os.utime(log, (t, t))
    return run


def test_a_running_seed_reports_steps_speed_eta_stage_and_best(tmp_path):
    _run(tmp_path, 45, ["[iter]    1 steps=54784 sps=900 sps_win=900 rollout=1s update=1s eval=1s mode=x",
                        "[train] best model saved: cov=0.6000 disc=0.5000 combined=0.5800 (smoothed over 3 evals) @ 54784 steps",
                        "[iter]   10 steps=6000000 sps=1900 sps_win=1800 rollout=1s update=1s eval=0s mode=x"])
    r = P.seed_report(45, tmp_path, 60_000_000)
    assert r["state"] == "running" and r["iteration"] == 10 and r["steps"] == 6_000_000 and abs(r["pct"] - 10.0) < 1e-9
    assert abs(r["hours_left"] - 54_000_000 / 1800 / 3600) < 1e-9
    assert r["stage"].startswith("2/3 mixed_moderate") and "0.5800" in r["best"] and not r["errors"]


def test_a_silent_log_is_flagged_as_a_stall_and_errors_are_shown(tmp_path):
    _run(tmp_path, 46, ["[iter]    3 steps=164352 sps=1606 sps_win=1606 rollout=1s update=1s eval=0s mode=x", "Traceback (most recent call last):"], age=3600)
    r = P.seed_report(46, tmp_path, 60_000_000)
    assert r["state"].startswith("STALLED") and r["errors"] == ["Traceback (most recent call last):"]


def test_a_finished_seed_and_a_missing_one(tmp_path):
    _run(tmp_path, 47, ["[iter] 1096 steps=60000464 sps=1954 sps_win=1804 rollout=1s update=1s eval=0s mode=x"], stage=2)
    assert P.seed_report(47, tmp_path, 60_000_000)["state"] == "finished"
    assert P.seed_report(48, tmp_path, 60_000_000)["state"] == "not started"


def test_a_normal_line_that_contains_nan_inside_a_word_is_not_an_error(tmp_path):
    _run(tmp_path, 45, ["[provenance] wrote logs/field/seed_45/run_x/provenance.json", "[iter]    3 steps=164352 sps=1606 sps_win=1606 rollout=1s update=1s eval=0s mode=x",
                        "loss=nan", "ERROR: worker died"])
    r = P.seed_report(45, tmp_path, 60_000_000)
    assert r["errors"] == ["loss=nan", "ERROR: worker died"]


# ---------------------------------------------------------------------------------------------------------------- ops/convergence.py




