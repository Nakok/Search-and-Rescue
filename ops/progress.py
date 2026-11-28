"""``python -m ops progress``: where is the training (and the pipeline around it)? Standard library only; reads logs, changes nothing.

    python -m ops progress                 every configured seed's newest run, the pipeline step, the end estimate
    watch -n 60 python -m ops progress     a live view (tmux window)

Per seed: iteration, steps of the budget, speed, time left, curriculum stage, the latest evaluation (on the VALIDATION link realisations) and the best so far,
errors in the console, and how old the last log line is (a number that keeps growing means a stall). Then the pipeline's last START/END lines
(cluster/run_paper3_v2.sh) and a rough end-to-end estimate: training for the seeds still to run + the gate, the SITL check and the experiments.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
STAGES = ("ideal_bootstrap", "mixed_moderate", "mixed_severe")
ITER = re.compile(r"\[iter\]\s+(\d+)\s+steps=(\d+)\s+sps=(\d+)\s+sps_win=(\d+)")
BEST = re.compile(r"best model saved: cov=([\d.]+) disc=([\d.]+) combined=([\d.]+).*@ (\d+) steps")
BAD = re.compile(r"Traceback|\bERROR\b|\bnan\b|CUDA error|\bKilled\b|\bOOM\b", re.I)
GATE_H, SITL_H, EXPERIMENTS_H = 6.6, 2.0, 1.5          # measured in v1 (gate 23:32 -> 06:06, SITL 06:08 -> 07:40) and the v2 experiments' estimate


def _newest_run(seed: int, root: Path) -> Optional[Path]:
    runs = sorted(root.glob(f"seed_{seed}/run_*"))
    return runs[-1] if runs else None


def _fmt_h(h: float) -> str:
    return f"{h:.1f} h" if h >= 1 else f"{h * 60:.0f} min"


def seed_report(seed: int, root: Path, total_steps: int, now: Optional[float] = None) -> Dict[str, Any]:
    now = time.time() if now is None else now
    run = _newest_run(seed, root)
    out: Dict[str, Any] = {"seed": seed, "run": None if run is None else str(run)}
    if run is None:
        return {**out, "state": "not started"}
    log = run / f"training_driver_seed{seed}.log"
    if not log.is_file():
        return {**out, "state": "starting (no console log yet)"}
    text = log.read_text(errors="replace").splitlines()
    its = [ITER.search(l) for l in text if l.startswith("[iter]")]
    its = [m for m in its if m]
    best = [BEST.search(l) for l in text if "best model saved" in l]
    best = [m for m in best if m]
    out["age_s"] = now - log.stat().st_mtime
    out["errors"] = [l.strip()[:160] for l in text if BAD.search(l)][:3]
    summ = next(iter(sorted(run.glob(f"sar_*_seed{seed}_summary.json"))), run / f"sar_field_fleet3_seed{seed}_summary.json")
    if its:
        n, steps, _sps, win = (int(x) for x in its[-1].groups())
        out.update(iteration=n, steps=steps, sps=win, pct=100.0 * steps / total_steps, hours_left=max(total_steps - steps, 0) / max(win, 1) / 3600.0)
    out["finished"] = bool(its) and int(its[-1].group(2)) >= total_steps
    out["state"] = "finished" if out["finished"] else ("running" if out.get("age_s", 1e9) < 300 else f"STALLED? last log line {out.get('age_s', 0) / 60:.0f} min ago")
    cur = run / f"curriculum_state_seed{seed}.json"
    if cur.is_file():
        try:
            d = json.loads(cur.read_text())
            out["stage"] = f"{d['stage_idx'] + 1}/3 {STAGES[min(d['stage_idx'], 2)]} ({d.get('evals_at_stage', 0)} evals in it, best score here {d.get('best_score_at_stage', 0):.3f})"
        except (ValueError, KeyError):
            pass
    ev = sorted(glob.glob(str(run / f"sar_*_seed{seed}_eval_metrics.csv")))
    if ev:
        try:
            rows = list(csv.DictReader(open(ev[0])))
            if rows:
                r = rows[-1]
                pick = {k: r[k] for k in r if k in ("steps", "eval_coverage", "eval_discovery_rate", "eval_combined_score", "eval_return") and r[k] != ""}
                out["last_eval"] = pick
                out["n_evals"] = len(rows)
        except (OSError, ValueError):
            pass
    if best:
        m = best[-1]
        out["best"] = f"coverage {m.group(1)}, discovery {m.group(2)}, combined {m.group(3)} at {int(m.group(4)):,} steps ({len(best)} new bests so far)"
    if summ.is_file():
        out["summary"] = "summary written"
    return out


def pipeline_lines(n: int = 4) -> List[str]:
    logs = sorted(glob.glob(str(REPO / "logs" / "v2_pipeline_2026*.log")))
    logs = [p for p in logs if not p.endswith("launch.log")] or logs
    if not logs:
        return []
    lines = [l.rstrip() for l in open(logs[-1], errors="replace") if l.startswith("[v2 ")]
    return [f"{os.path.basename(logs[-1])}:"] + lines[-n:]


def main(argv: Optional[Sequence[str]] = None) -> int:
    sys.path.insert(0, str(REPO))
    from settings import loader

    cfg = loader.load()
    seeds, total = list(cfg.run.seeds), int(cfg.run.timesteps)
    root = REPO / cfg.run.log_root
    reps = [seed_report(s, root, total) for s in seeds]
    print(f"progress {time.strftime('%Y-%m-%d %H:%M:%S')}   seeds {seeds}, {total:,} steps each\n")
    todo_h = 0.0
    for r in reps:
        head = f"seed {r['seed']}: {r['state']}"
        if "steps" in r:
            head += f"   iteration {r['iteration']}, {r['steps']:,} steps ({r['pct']:.1f} %), {r['sps']:,} steps/s"
            if not r["finished"]:
                head += f", ~{_fmt_h(r['hours_left'])} left"
        print(head)
        for k, label in (("stage", "stage"), ("best", "best eval"), ("last_eval", "last eval")):
            if k in r:
                print(f"    {label}: {r[k]}")
        if r.get("errors"):
            print("    ERRORS in the console log:", *[f"\n      {e}" for e in r["errors"]])
        if r["state"] == "not started":
            todo_h += total / 1850.0 / 3600.0
        elif not r.get("finished") and "hours_left" in r:
            todo_h += r["hours_left"]
        elif not r.get("finished"):
            todo_h += total / 1850.0 / 3600.0
    print()
    for l in pipeline_lines():
        print(l)
    if todo_h > 0:
        print(f"\nrough end-to-end: training ~{_fmt_h(todo_h)} more, then the gate (~{GATE_H} h in v1), the SITL check (~{SITL_H} h) and the experiments (~{EXPERIMENTS_H} h): "
              f"~{_fmt_h(todo_h + GATE_H + SITL_H + EXPERIMENTS_H)} from now")
    return 0


if __name__ == "__main__":
    sys.exit(main())
