"""Paper 3's study: the trained cells, the lawnmower and the protocol arms, flown in Godot 4 over the ns-3 LENA link (docs/paper3.md).

    python -m ppo.study --root logs/paper3 [--episodes 30] [--ray] [--physics godot] [--out logs/paper3/study]
    python -m ppo.study --root logs/paper3 --validate-live [--episodes 4] [--ray]      # the ns-3 bank against ns-3 in lockstep

One matrix, three questions, every comparison paired (the same held-out episode seeds, STUDY_SEED + e, for every controller and arm):
  A. tiers (paper 2's experiment): each cell's CPPO policy against the lawnmower at its own tier, no protocol ("none").
  B. retransmission (paper 1's protocols): observation / action / both against none, per degraded tier, for CPPO and the lawnmower.
  C. FEC: each protocol with the redundant copy against the same protocol without it.
The ideal tier has nothing to retransmit (every message arrives), so it runs "none" only. CPPO is evaluated per training seed; the lawnmower does
not learn, so it runs once per cell. Mission metrics: discovery (one victim: found or not), time to the find (a miss counts as the full 3,600 s),
coverage at 15 min and at the end. Link metrics show the mechanism: report and command delivery before their deadline, delay, packets per message.
Intervals are 95 % bootstraps: over training seeds and then episodes for CPPO, over episodes for the lawnmower.

``--validate-live`` re-flies a subset (N = 6 medium and harsh, N = 3 harsh; none and both; both controllers) with ns-3 itself in lockstep instead of the bank
and reports the two side by side: the check that the bank's position-binned packet replay stands for the simulator.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ppo.config import ARMS, CELLS, PROTOCOLS, TIERS, paper3_experiment, parse_cell

STUDY_SEED = 900_000                 # held-out episode seeds (training and its evaluations use other seeds)
# CPPO is read out as paper 2 reads it (the argmax of each head). "untrained" is the same network of each training seed before any update, read out the same
# way: what training bought is the difference between the two.
CONTROLLERS = ("cppo", "lawnmower", "untrained")


def needs_model(controller: str) -> bool:
    """The controllers that fly a trained model; the untrained control builds its own network and the lawnmower has none."""
    return controller == "cppo"


# --validate-live: where the bank is checked against ns-3 in lockstep. N = 3 harsh is in it because the ns-3 LTE uplink scheduler gives a lone user the
# whole band, so how harsh a tier is depends on how many drones transmit at once (docs/paper3.md, Limits): the bank's N = 3 traces and the protocol
# traffic must agree where that matters most.
VALIDATE_CELLS = ((6, "lte_medium"), (6, "lte_harsh"), (3, "lte_harsh"))
MISSION_S = 3600.0
KEYS = ["cell", "n_drones", "tier", "arm", "controller", "train_seed", "physics", "link_source", "seed", "episode",
        "discovery_rate", "first_find_s", "coverage", "coverage_15min", "coverage_30min", "return",
        "link_reports", "link_report_delivery", "link_report_latency_ms", "link_packets_per_report",
        "link_commands", "link_command_delivery", "link_command_latency_ms", "link_packets_per_command",
        "fleet_commands", "fleet_commands_lost", "fleet_command_retries", "fleet_swaps", "fleet_crashes"]


def find_runs(root: Path, seeds: Sequence[int]) -> Dict[Tuple[str, int], Path]:
    """(cell, training seed) -> the newest completed run's model (<root>/<cell>/seed_<s>/run_*/best_model_seed<s>.pt)."""
    found = {}
    for cell in CELLS:
        for s in seeds:
            models = sorted((root / cell / f"seed_{s}").glob(f"run_*/best_model_seed{s}.pt"))
            if models:
                found[(cell, s)] = models[-1]
    return found


def arms_of(tier: str) -> Tuple[str, ...]:
    return ("none",) if tier == "ideal" else ARMS


def _task(cell: str, arm: str, controller: str, train_seed: Optional[int], first: int, count: int, model: Optional[bytes],
          physics: str, link_source: str) -> List[Dict[str, Any]]:
    """``count`` episodes of one controller in one setting (runs in-process or as a Ray task; the model travels as bytes)."""
    from ppo.eval_sar import evaluate_one

    n, tier = parse_cell(cell)
    cfg = paper3_experiment(n, tier, arm, link_source, split="test")          # held-out ns-3 runs: channel realisations no policy trained on
    if needs_model(controller):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.pt"
            path.write_bytes(model)
            rows = evaluate_one(cell, cfg, STUDY_SEED + first, count, "argmax", model_path=path, physics=physics)
    elif controller == "untrained":
        # the network of that training seed before any update, read out the same way: what the architecture alone flies (docs/paper3.md)
        rows = evaluate_one(cell, cfg, STUDY_SEED + first, count, "argmax", physics=physics, init_seed=train_seed)
    else:
        rows = evaluate_one(cell, cfg, STUDY_SEED + first, count, "lawnmower", physics=physics)
    for k, r in enumerate(rows):
        r.update(cell=cell, n_drones=n, tier=tier, arm=arm, controller=controller, train_seed=-1 if train_seed is None else train_seed,
                 physics=physics, link_source=link_source if tier != "ideal" else "ideal", episode=first + k, seed=STUDY_SEED + first + k)
    return rows


def plan(runs: Dict[Tuple[str, int], Path], episodes: int, chunk: int, validate_live: bool) -> List[tuple]:
    """The task list: (cell, arm, controller, train seed, first episode, count)."""
    cells = sorted({c for c, _ in runs}, key=lambda c: (parse_cell(c)[0], TIERS.index(parse_cell(c)[1])))
    if validate_live:
        cells = [c for c in cells if parse_cell(c) in VALIDATE_CELLS]
    tasks = []
    for cell in cells:
        arms = ("none", "both") if validate_live else arms_of(parse_cell(cell)[1])
        seeds = sorted(s for c, s in runs if c == cell)[:1] if validate_live else sorted(s for c, s in runs if c == cell)
        for arm in arms:
            for first in range(0, episodes, chunk):
                cnt = min(chunk, episodes - first)
                for s in seeds:
                    tasks.append((cell, arm, "cppo", s, first, cnt))
                    if arm == "none" and not validate_live:
                        tasks.append((cell, arm, "untrained", s, first, cnt))        # the control for question A: the same network before training
                tasks.append((cell, arm, "lawnmower", None, first, cnt))
    return tasks


def _node_ready(physics: str, fingerprint: str = "") -> bool:
    """On a worker: does it run the DRIVER's code (``fingerprint``: ppo.ray_env_pool.code_fingerprint, which covers the world, the evaluator, the study and the configuration:
    a node one edit behind would build another world, and a network of another shape, and fail or report on that), and can it fly this study (the ns-3 bank, the ns-3
    binary for --validate-live, Godot for physics "godot")?"""
    try:
        from env.godot_flight import godot_available
        from env.lte_link import bank_dir
        from env.ns3_live import BINARY
        from ppo.ray_env_pool import code_fingerprint
    except Exception:           # a node on old code has no such modules
        return False
    if fingerprint and code_fingerprint() != fingerprint:
        return False
    ok = all((bank_dir(n) / "meta.json").exists() for n in (3, 6)) and BINARY.exists()
    return ok and (physics != "godot" or godot_available())


def capable_nodes(physics: str) -> List[Tuple[str, float]]:
    """(node id, CPUs) of the live Ray nodes that can run the study's tasks."""
    import ray

    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("CPU", 0) >= 1]
    from ppo.ray_env_pool import code_fingerprint

    probe = ray.remote(num_cpus=0)(_node_ready)
    mine = code_fingerprint()
    refs = [probe.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=n["NodeID"], soft=False)).remote(physics, mine) for n in nodes]
    oks = []
    for ref in refs:            # a node that cannot even run the probe (old code: no ppo.study._node_ready) is not capable, whatever the reason
        try:
            oks.append(bool(ray.get(ref, timeout=120)))
        except Exception:
            oks.append(False)
    bad = [n["NodeManagerAddress"] for n, ok in zip(nodes, oks) if not ok]
    if bad:
        print(f"[study] skipping nodes on other code, or without the bank / ns-3 binary{' / Godot' if physics == 'godot' else ''}: {bad}", flush=True)
    good = [(n["NodeID"], n["Resources"]["CPU"]) for n, ok in zip(nodes, oks) if ok]
    if not good:
        raise RuntimeError("no Ray node can run the study (sync the repo: cluster/sync_repo.sh)")
    return good


def run(runs: Dict[Tuple[str, int], Path], episodes: int, use_ray: bool, physics: str, validate_live: bool, chunk: int = 5,
        partial: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], List[str]]:
    """-> (episode rows, descriptions of the tasks that failed for good). ``partial``: every finished task's rows are appended there as JSON lines the
    moment they arrive, so a study that dies after hours leaves its finished episodes behind."""
    tasks = plan(runs, episodes, 1 if validate_live else chunk, validate_live)     # live: one ~30 min episode per task
    sources = ("bank", "live") if validate_live else ("bank",)
    jobs = [(t, src) for t in tasks for src in sources if not (src == "live" and parse_cell(t[0])[1] == "ideal")]
    print(f"[study] {len(jobs)} tasks ({sum(j[0][5] for j in jobs)} episodes), physics {physics}, link {'/'.join(sources)}", flush=True)
    rows: List[Dict[str, Any]] = []
    failed: List[str] = []
    t0 = time.time()

    def keep(new: List[Dict[str, Any]]) -> None:
        rows.extend(new)
        if partial is not None:
            with open(partial, "a") as f:
                for r in new:
                    f.write(json.dumps(r) + "\n")
    if use_ray:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        ray.init(address="auto", ignore_reinit_error=True, logging_level="ERROR")
        try:
            refs_model = {k: ray.put(p.read_bytes()) for k, p in runs.items()}
            remote = ray.remote(num_cpus=1, max_retries=2, retry_exceptions=True)(_task)
            nodes = capable_nodes(physics)
            slots = [nid for nid, cpus in nodes for _ in range(int(cpus))]          # round-robin weighted by CPUs
            print(f"[study] {len(nodes)} capable nodes, {len(slots)} CPUs", flush=True)
            refs = [remote.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=slots[k % len(slots)], soft=False))
                    .remote(*t, refs_model[(t[0], t[3])] if needs_model(t[2]) else None, physics, src) for k, (t, src) in enumerate(jobs)]
            pending = list(refs)
            where = {r: j for r, j in zip(refs, jobs)}
            while pending:
                ready, pending = ray.wait(pending, num_returns=1)
                try:
                    keep(ray.get(ready[0]))
                except Exception as exc:          # after Ray's own retries: keep going, report it at the end
                    t, src = where[ready[0]]
                    failed.append(f"{t[0]} {t[1]} {t[2]} seed {t[3]} episodes {t[4]}..{t[4] + t[5] - 1} ({src}): {type(exc).__name__}: {str(exc)[:200]}")
                    print(f"[study] TASK FAILED: {failed[-1]}", flush=True)
                done = len(refs) - len(pending)
                if done % 25 == 0 or not pending:
                    print(f"[study] {done}/{len(refs)} tasks, {time.time() - t0:.0f} s", flush=True)
        finally:
            ray.shutdown()
    else:
        for k, (t, src) in enumerate(jobs):
            keep(_task(*t, runs[(t[0], t[3])].read_bytes() if needs_model(t[2]) else None, physics, src))
            print(f"[study] {k + 1}/{len(jobs)} tasks, {time.time() - t0:.0f} s", flush=True)
    return rows, failed


# ------------------------------------------------------------------------------------------------ statistics
def _ttf(r: Dict[str, Any]) -> float:
    return float(r["first_find_s"]) if float(r["first_find_s"]) >= 0 else MISSION_S


def _delivery(v: Any) -> float:
    """A link delivery value; only a MISSING one (the ideal tier has no link: None, "" or NaN) counts as 1.0. A measured 0.0 stays 0.0 (until
    2026-11-26 ``v or 1.0`` turned the 114 extreme-tier missions that delivered no report at all into perfect ones: CPPO N = 6 extreme read 0.162
    instead of 0.006)."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return 1.0
    f = float(v)
    return 1.0 if math.isnan(f) else f


METRICS = {"discovery": lambda r: float(r["discovery_rate"]), "time_to_find_s": _ttf, "coverage_15min": lambda r: float(r["coverage_15min"]),
           "coverage": lambda r: float(r["coverage"]), "report_delivery": lambda r: _delivery(r["link_report_delivery"]),
           "command_delivery": lambda r: _delivery(r["link_command_delivery"])}


def _sel(rows: List[Dict[str, Any]], **kw) -> List[Dict[str, Any]]:
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]


def _groups(rows: List[Dict[str, Any]]) -> Dict[int, Dict[int, Dict[str, Any]]]:
    """train seed -> episode -> row."""
    g: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for r in rows:
        g.setdefault(int(r["train_seed"]), {})[int(r["episode"])] = r
    return g


def estimate(a: List[Dict[str, Any]], b: Optional[List[Dict[str, Any]]], metric: str, boots: int = 2000) -> Tuple[float, float, float]:
    """Mean of ``metric`` over ``a`` (or of a - b paired by training seed and episode), with a 95 % bootstrap over seeds then episodes."""
    f = METRICS[metric]
    ga = _groups(a)
    gb = _groups(b) if b is not None else None
    per_seed: List[np.ndarray] = []
    for s, eps in sorted(ga.items()):
        if gb is not None:
            other = gb.get(s) if s in gb else gb.get(-1)          # CPPO vs the lawnmower: the lawnmower's one run pairs with every seed
            keys = sorted(set(eps) & set(other or {}))
            vals = np.array([f(eps[e]) - f(other[e]) for e in keys])
        else:
            vals = np.array([f(eps[e]) for e in sorted(eps)])
        if len(vals):
            per_seed.append(vals)
    if not per_seed:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean([v.mean() for v in per_seed]))
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(boots):
        pick = rng.integers(0, len(per_seed), len(per_seed))
        bs.append(np.mean([per_seed[i][rng.integers(0, len(per_seed[i]), len(per_seed[i]))].mean() for i in pick]))
    return mean, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _fmt(est: Tuple[float, float, float], digits: int = 3, signed: bool = False) -> str:
    m, lo, hi = est
    if math.isnan(m):
        return "n/a"
    sg = "+" if signed else ""
    return f"{m:{sg}.{digits}f} [{lo:{sg}.{digits}f}, {hi:{sg}.{digits}f}]"


def render(rows: List[Dict[str, Any]], bank_stats: str = "") -> str:
    cells = sorted({r["cell"] for r in rows}, key=lambda c: (parse_cell(c)[0], TIERS.index(parse_cell(c)[1])))
    seeds = sorted({int(r["train_seed"]) for r in rows if r["controller"] == "cppo"})
    n_ep = max((int(r["episode"]) for r in rows), default=-1) + 1
    phys = sorted({r["physics"] for r in rows})
    L = ["# Paper 3: retransmission and FEC for a CPPO drone swarm over rural LTE", "",
         f"Flight physics: {', '.join(phys)}. Link: ns-3 LENA (paper 2's network, its tiers calibrated in ns-3). {n_ep} held-out episodes per setting; "
         f"CPPO training seeds {seeds}. Values are means with 95 % bootstrap intervals (CPPO: over training seeds, then episodes; lawnmower: episodes). "
         "Time to find counts a miss as the full 3,600 s. \"untrained\" is the same network of each training seed before any update, read out the same way (argmax): "
         "what the architecture alone flies. \"CPPO - untrained\" is what training bought.", ""]
    if bank_stats:
        L += ["## The link (ns-3 bank, no protocol)", "", bank_stats, ""]
    L += ["## A. Tiers: CPPO against the lawnmower (no protocol)", "",
          "| cell | controller | discovery | time to find (s) | coverage @15 min | coverage | report delivery | command delivery |", "|---|---|---|---|---|---|---|---|"]
    for c in cells:
        for ctl in CONTROLLERS:
            sel = _sel(rows, cell=c, arm="none", controller=ctl)
            if not sel:
                continue
            L.append(f"| {c} | {ctl} | " + " | ".join(_fmt(estimate(sel, None, m), 0 if m == "time_to_find_s" else 3) for m in METRICS) + " |")
        for other, label in (("lawnmower", "CPPO - lawnmower"), ("untrained", "CPPO - untrained (what training bought)")):
            ref = _sel(rows, cell=c, arm="none", controller=other)
            if not ref:
                continue
            d = [_fmt(estimate(_sel(rows, cell=c, arm="none", controller="cppo"), ref, m), 0 if m == "time_to_find_s" else 3, True) for m in list(METRICS)[:4]]
            L.append(f"| {c} | **{label}** | " + " | ".join(d) + " | | |")
    for title, pairs in (("B. Retransmission: each protocol minus none", [(p, "none") for p in PROTOCOLS[1:]]),
                         ("C. FEC: each arm with the redundant copy minus the same arm without", [("fec_" + p, p) for p in PROTOCOLS])):
        L += ["", f"## {title}", "", "Negative time to find is faster. Delivery differences show what the protocol bought on the link.", "",
              "| cell | controller | arm | discovery | time to find (s) | coverage @15 min | coverage | report delivery | command delivery | packets / report | packets / command |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in cells:
            if parse_cell(c)[1] == "ideal":
                continue
            for ctl in CONTROLLERS:
                for arm, ref in pairs:
                    a, b = _sel(rows, cell=c, arm=arm, controller=ctl), _sel(rows, cell=c, arm=ref, controller=ctl)
                    if not a or not b:
                        continue
                    ppr = np.mean([float(r["link_packets_per_report"]) for r in a])
                    ppc = np.mean([float(r["link_packets_per_command"]) for r in a])
                    L.append(f"| {c} | {ctl} | {arm} vs {ref} | " + " | ".join(_fmt(estimate(a, b, m), 0 if m == "time_to_find_s" else 3, True) for m in METRICS)
                             + f" | {ppr:.2f} | {ppc:.2f} |")
    return "\n".join(L) + "\n"


def render_live(rows: List[Dict[str, Any]]) -> str:
    L = ["# The ns-3 bank against ns-3 in lockstep", "", "Same cells, arms, controllers and episode seeds; only the link source differs. Intervals: episodes.", "",
         "| cell | arm | controller | metric | bank | live | live - bank |", "|---|---|---|---|---|---|---|"]
    for c in sorted({r["cell"] for r in rows}):
        for arm in ("none", "both"):
            for ctl in CONTROLLERS:
                b = _sel(rows, cell=c, arm=arm, controller=ctl, link_source="bank")
                v = _sel(rows, cell=c, arm=arm, controller=ctl, link_source="live")
                if not b or not v:
                    continue
                for m in ("report_delivery", "command_delivery", "discovery", "coverage_15min", "coverage"):
                    L.append(f"| {c} | {arm} | {ctl} | {m} | {_fmt(estimate(b, None, m))} | {_fmt(estimate(v, None, m))} | {_fmt(estimate(v, b, m), signed=True)} |")
    return "\n".join(L) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="logs/paper3", help="training log root: <root>/<cell>/seed_<s>/run_*/best_model_seed<s>.pt")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--physics", choices=("godot", "analytic"), default="godot")
    ap.add_argument("--ray", action="store_true")
    ap.add_argument("--validate-live", action="store_true", help="the bank against ns-3 in lockstep on a subset")
    ap.add_argument("--allow-missing", action="store_true", help="evaluate whatever cells have models (default: all ten cells x seeds required)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    runs = find_runs(root, a.seeds)
    missing = [(c, s) for c in CELLS for s in a.seeds if (c, s) not in runs]
    if missing and not a.allow_missing:
        ap.error(f"{len(missing)} trained models missing under {root}, e.g. {missing[:3]} (--allow-missing evaluates the rest)")
    out = Path(a.out or root / ("study_live" if a.validate_live else "study"))
    out.mkdir(parents=True, exist_ok=True)
    partial = out / "episodes_partial.jsonl"
    partial.write_text("")
    rows, failed = run(runs, a.episodes, a.ray, a.physics, a.validate_live, partial=partial)
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEYS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    if a.validate_live:
        report = render_live(rows)
    else:
        from simulation.ns3.bank import stats as bank_stats
        report = render(rows, bank_stats())
    (out / "results.md").write_text(report)
    (out / "manifest.json").write_text(json.dumps({"runs": {f"{c}:{s}": str(p) for (c, s), p in runs.items()}, "episodes": a.episodes,
                                                   "physics": a.physics, "validate_live": a.validate_live, "made": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    print(report)
    print(f"[study] {len(rows)} episodes -> {out}", flush=True)
    if failed:
        (out / "failed_tasks.txt").write_text("\n".join(failed) + "\n")
        print(f"[study] {len(failed)} task(s) FAILED, their episodes are missing from the tables above (see {out}/failed_tasks.txt)", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
