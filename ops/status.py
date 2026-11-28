"""Progress of the training run in flight (or the latest one): where it is, how fast, how long is left.

    python -m ops status

Reads the run's own logs (ray_iters.csv, eval_metrics.csv, curriculum_state, run_manifest.json); starts nothing.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[1]
STAGES = ("ideal_bootstrap", "mixed_moderate", "mixed_severe")


def run_root() -> Path:
    """Where the configured experiment's runs live (config ``run.log_root``, logs/p2 by default)."""
    try:
        sys.path.insert(0, str(REPO))
        from settings import loader

        base = loader.central().run.log_root
    except Exception:                                    # an invalid configuration must not hide a run's status
        base = "logs/p2"
    return REPO / base


def latest_run() -> Optional[Path]:
    """The newest run: by its metric CSVs (written when training ENDS) or, while it is in flight, by the live driver log."""
    root = run_root()
    runs = {p.parent for pat in ("*_ray_iters.csv", "training_driver_seed*.log") for p in root.glob(f"seed_*/run_*/{pat}")}
    return max(runs, key=lambda p: max(f.stat().st_mtime for pat in ("*_ray_iters.csv", "training_driver_seed*.log") for f in p.glob(pat))) if runs else None


_ITER = re.compile(r"^\[iter\]\s+(\d+) steps=(\d+) sps=(\d+) sps_win=(\d+)", re.M)
_TRAIN = re.compile(r"^\[train\] iter=\s*\d+ .*?cov=([\d.]+)\s+disc=([\d.]+)\s+ev=([+-][\d.]+)\s+ent=([\d.]+)", re.M)
_EVAL = re.compile(r"^\[eval\] @(\d+): coverage ([\d.]+) discovery ([\d.]+) hard separations ([\d.]+)% of missions, near-miss ([\d.]+) s", re.M)
_STAGE = re.compile(r"^\[curriculum\] (\w+) -> (\w+) @ (\d+) steps", re.M)


def _status_from_driver_log(run: Path, log: Path, target: Optional[int], alive: bool) -> str:
    """Progress from the live driver log: the metric CSVs only exist once training has ended, so a run in flight has the log and nothing else."""
    text = log.read_text(errors="replace")
    its = _ITER.findall(text)
    if not its:
        return f"[status] {run}: started, no update finished yet"
    _, steps_s, sps_s, _ = its[-1]
    steps, sps = int(steps_s), float(sps_s)                  # `sps` is the run's average so far, evaluations included
    age = time.time() - log.stat().st_mtime
    L: List[str] = [f"[status] {run}  ({'RUNNING' if alive and age < 900 else 'NOT running'}; last log line {age / 60:.0f} min ago; from the driver log: the CSVs are written when training ends)"]
    pct = f"{100 * steps / target:.1f}% of {target:,}" if target else "target unknown"
    L.append(f"  iteration {its[-1][0]}   steps {steps:,}   ({pct})   {sps:,.0f} steps/s average")
    if target and sps > 0:
        L.append(f"  ETA to the end of training: {max(target - steps, 0) / sps / 3600:.1f} h" if target > steps else "  training finished")
    tr = _TRAIN.findall(text)
    if tr:
        c, d, ev, ent = tr[-1]
        L.append(f"  training (latest 100-iteration print): coverage {c}  discovery {d}  EV {ev}  entropy {ent}")
    evs = _EVAL.findall(text)
    if evs:
        L.append("  last evaluations (30 episodes each; coverage / discovery / hard separations / near-miss s):")
        for s, c, d, hs, nm in evs[-4:]:
            L.append(f"    @{int(s):>10,}  {c} / {d} / {hs}% / {nm}")
    stages = _STAGE.findall(text)
    cs = next(iter(run.glob("curriculum_state_seed*.json")), None)
    if cs is not None and cs.exists():
        st = json.loads(cs.read_text())
        L.append(f"  curriculum: stage {st['stage_idx'] + 1}/3 {STAGES[min(st['stage_idx'], 2)]}, {st['evals_at_stage']} evals in it, best score here {st['best_score_at_stage']:.3f}"
                 + ("; advanced: " + ", ".join(f"{a}->{b} @ {int(s) / 1e6:.2f} M" for a, b, s in stages) if stages else ""))
    return "\n".join(L)


def _last_row(path: Path) -> Optional[dict]:
    last = None
    with open(path, newline="") as fh:
        for last in csv.DictReader(fh):
            pass
    return last


def status(target_steps: Optional[int] = None) -> str:
    run = latest_run()
    if run is None:
        return f"[status] no run found under {run_root().relative_to(REPO)}"
    iters = next(run.glob("*_ray_iters.csv"), None)
    target = target_steps
    manifest = run / "run_manifest.json"
    if target is None and manifest.exists():
        try:
            m = json.loads(manifest.read_text())
            target = int((m.get("args") or {}).get("timesteps") or m["runs"][0].get("timesteps") or 0) or None
        except (KeyError, IndexError, ValueError, TypeError, AttributeError):
            target = None
    if iters is None:                                        # in flight: the CSVs are only written when training ends
        driver_log = next(run.glob("training_driver_seed*.log"))
        alive = bool(subprocess.run(["pgrep", "-f", r"ppo\.train_sar"], capture_output=True).stdout.strip())
        return _status_from_driver_log(run, driver_log, target, alive)
    row = _last_row(iters)
    if row is None:
        return f"[status] {run}: started, no update finished yet"
    steps = int(float(row["timesteps_total"]))
    sps = float(row.get("sps_window") or row.get("sps") or 0.0)
    wall = float(row.get("wall_time_s") or 0.0)
    alive = bool(subprocess.run(["pgrep", "-f", r"ppo\.train_sar"], capture_output=True).stdout.strip())
    age = time.time() - iters.stat().st_mtime
    L: List[str] = [f"[status] {run}  ({'RUNNING' if alive and age < 900 else 'NOT running'}; last update {age / 60:.0f} min ago)"]
    pct = f"{100 * steps / target:.1f}% of {target:,}" if target else "target unknown"
    L.append(f"  iteration {row['iter']}   steps {steps:,}   ({pct})   {sps:,.0f} steps/s   wall {wall / 3600:.2f} h")
    if target and sps > 0:
        eta = max(target - steps, 0) / sps
        L.append(f"  ETA to the end of training: {eta / 3600:.1f} h" if target > steps else "  training finished")
    L.append(f"  training: coverage {float(row['coverage_mean']):.3f}  discovery {float(row['discovery_rate_mean']):.3f}  return {float(row['episode_reward_mean']):.0f}"
             f"  entropy {float(row['entropy']):.2f}  KL {float(row['kl_divergence']):.5f}  lr {float(row['learning_rate']):.1e}  EV {float(row['explained_variance']):.2f}")
    ev = next(run.glob("*_eval_metrics.csv"), None)
    er = _last_row(ev) if ev else None
    if er:
        L.append(f"  last eval (@{int(float(er['timesteps_total'])):,}): coverage {float(er['eval_coverage']):.3f}  discovery {float(er['eval_discovery_rate']):.3f}  "
                 f"over {er['eval_episodes']} episodes"
                 + (f"  hard separations {float(er['eval_hard_separation_missions']):.1%} of missions" if er.get("eval_hard_separation_missions") not in (None, "") else ""))
    cs = run / next((f.name for f in run.glob("curriculum_state_seed*.json")), "none")
    if cs.exists():
        st = json.loads(cs.read_text())
        L.append(f"  curriculum: stage {st['stage_idx'] + 1}/3 {STAGES[min(st['stage_idx'], 2)]}, {st['evals_at_stage']} evals in it, best score here {st['best_score_at_stage']:.3f}")
    return "\n".join(L)
