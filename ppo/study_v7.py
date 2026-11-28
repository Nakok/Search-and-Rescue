"""Paper 3 v7 study (docs/paper3_v7_plan.md): CPPO against the lawnmower over the realistic network, every transport arm, flown in Godot 4 over the
v7 ns-3 banks -- and the checks that the banks stand for ns-3.

    python -m ppo.study_v7 --gate [--episodes 6] [--seconds 1200] [--ray]          # BEFORE training: bank vs ns-3 in lockstep (lawnmower + random cells)
    python -m ppo.study_v7 --root logs/v7 [--episodes 30] [--ray] [--physics godot]  # the study
    python -m ppo.study_v7 --root logs/v7 --validate-live [--episodes 6] [--ray]     # AFTER training: bank vs ns-3 for the trained policies

Arms (env/v7_link.arm_transport): "adaptive" = the transport the policy trained with and a fielded system would ship (adaptive parity + NACK repair
for the frames, the mission protocol's retries for the uploads); paper 1's four -- none / observation (frames repaired) / action (uploads retried) /
both -- each with and without fixed 25 % FEC on the frames. Every comparison is paired: the same held-out episode seeds (STUDY_SEED + e) and the
same channel stream for every controller and arm. Tables: A = CPPO vs the lawnmower vs the untrained network on the adaptive transport;
B = observation / action / both minus none; C = each fec_ arm minus the same arm without; D = adaptive minus none and minus fec_both.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ppo.config import ARMS, TIERS, V7_CELLS, v7_experiment

STUDY_SEED = 900_000
from ppo.config import V7_MISSION_S
MISSION_S = float(V7_MISSION_S)
STUDY_ARMS = ("adaptive",) + ARMS
GATE_ARMS = ("adaptive", "none")
VALIDATE_CELLS = ((6, "lte_medium"), (6, "lte_harsh"), (3, "lte_harsh"), (3, "lte_extreme"))
KEYS = ["cell", "n_drones", "tier", "arm", "controller", "train_seed", "physics", "link_source", "seed", "episode", "seconds",
        "discovery_rate", "first_find_s", "coverage", "coverage_15min", "coverage_30min", "return",
        "link_frames_captured", "link_frame_decoded", "link_frame_lost", "link_frame_skipped", "link_frame_latency_s", "link_frame_kbytes",
        "link_commands", "link_command_delivery", "link_commands_late", "link_commands_deferred", "link_packets_per_command",
        "link_pos_report_delivery", "fleet_failsafe_rtl", "fleet_swaps", "fleet_crashes"]


def parse_v7_cell(name: str) -> Tuple[int, str]:
    if not name.startswith("v7_") or "_d" not in name:
        raise ValueError(f"not a v7 cell: {name!r}")
    tier, _, n = name[3:].rpartition("_d")
    if tier not in TIERS or n not in ("3", "6"):
        raise ValueError(f"not a v7 cell: {name!r}")
    return int(n), tier


def find_runs(root: Path, seeds: Sequence[int]) -> Dict[Tuple[str, int], Path]:
    found = {}
    for cell in V7_CELLS:
        for s in seeds:
            models = sorted((root / cell / f"seed_{s}").glob(f"run_*/best_model_seed{s}.pt"))
            if models:
                found[(cell, s)] = models[-1]
    return found


# ------------------------------------------------------------------------------------------------ one task
def _task(cell: str, arm: str, controller: str, train_seed: Optional[int], first: int, count: int, model: Optional[bytes], physics: str,
          link_source: str, seconds: int) -> List[Dict[str, Any]]:
    from ppo.eval_sar import evaluate_one

    n, tier = parse_v7_cell(cell)
    # "bank" = the held-out ns-3 runs (channel realisations no policy trained on: what the study flies); "bank_all" = every run (the gate's
    # comparison of the bank's world generator with ns-3's, free of which worlds happened to be held out)
    source, split = ("bank", "all") if link_source == "bank_all" else (link_source, "test")
    cfg = v7_experiment(n, tier, arm, source, split=split)
    cfg["episode_steps"] = int(seconds)
    seed0 = STUDY_SEED + first
    if controller == "cppo":
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.pt"
            path.write_bytes(model)
            rows = evaluate_one(cell, cfg, seed0, count, "argmax", model_path=path, physics=physics)
    elif controller == "untrained":
        rows = evaluate_one(cell, cfg, seed0, count, "argmax", physics=physics, init_seed=train_seed)
    elif controller == "random":
        # the untrained network SAMPLED: its zero-initialised cell head is uniform, so every assignment is a random cell (the gate's
        # stand-in for a policy's transits and sweeps before any policy exists)
        rows = evaluate_one(cell, cfg, seed0, count, "sample", physics=physics, init_seed=0)
    else:
        rows = evaluate_one(cell, cfg, seed0, count, "lawnmower", physics=physics)
    for k, r in enumerate(rows):
        r.update(cell=cell, n_drones=n, tier=tier, arm=arm, controller=controller, train_seed=-1 if train_seed is None else train_seed, physics=physics,
                 link_source=link_source if tier != "ideal" else "ideal", episode=first + k, seed=seed0 + k, seconds=int(seconds))
    return rows


# ------------------------------------------------------------------------------------------------ plans
def plan_study(runs: Dict[Tuple[str, int], Path], episodes: int, chunk: int) -> List[tuple]:
    cells = sorted({c for c, _ in runs}, key=lambda c: (parse_v7_cell(c)[0], TIERS.index(parse_v7_cell(c)[1])))
    tasks = []
    for cell in cells:
        arms = ("adaptive",) if parse_v7_cell(cell)[1] == "ideal" else STUDY_ARMS
        seeds = sorted(s for c, s in runs if c == cell)
        for arm in arms:
            for first in range(0, episodes, chunk):
                cnt = min(chunk, episodes - first)
                for s in seeds:
                    tasks.append((cell, arm, "cppo", s, first, cnt, "bank"))
                    if arm == "adaptive":
                        tasks.append((cell, arm, "untrained", s, first, cnt, "bank"))
                tasks.append((cell, arm, "lawnmower", None, first, cnt, "bank"))
    return tasks


def plan_gate(episodes: int, tiers: Sequence[str] = TIERS[1:]) -> List[tuple]:
    """Before training: every degraded cell, the trained transport and none, the lawnmower and random cells, bank and ns-3 in lockstep."""
    tasks = []
    for n in (3, 6):
        for tier in tiers:
            cell = f"v7_{tier}_d{n}"
            for arm in GATE_ARMS:
                for ctl in ("lawnmower", "random"):
                    for e in range(episodes):
                        for src in ("bank", "bank_all", "live"):
                            tasks.append((cell, arm, ctl, None, e, 1, src))
    return tasks


def plan_validate(runs: Dict[Tuple[str, int], Path], episodes: int) -> List[tuple]:
    tasks = []
    for n, tier in VALIDATE_CELLS:
        cell = f"v7_{tier}_d{n}"
        seeds = sorted(s for c, s in runs if c == cell)[:1]
        for arm in GATE_ARMS:
            for e in range(episodes):
                for src in ("bank", "live"):
                    for s in seeds:
                        tasks.append((cell, arm, "cppo", s, e, 1, src))
                    tasks.append((cell, arm, "lawnmower", None, e, 1, src))
    return tasks


# ------------------------------------------------------------------------------------------------ running
def _node_ready(physics: str, fingerprint: str, live: bool) -> bool:
    try:
        from env.godot_flight import godot_available
        from env.v7_link import BANK, V7LiveLink
        from ppo.ray_env_pool import code_fingerprint
    except Exception:
        return False
    if fingerprint and code_fingerprint() != fingerprint:
        return False
    ok = (BANK / "MANIFEST.json").exists() and (not live or V7LiveLink.BINARY.exists())
    return ok and (physics != "godot" or godot_available())


def capable_capacity(physics: str, live: bool) -> Dict[str, int]:
    """Ray node id -> tasks it may run at once (its FREE real cores, simulation.ns3.v7_bank.node_capacity), for the nodes that run this code and can
    fly the tasks (the v7 banks, the ns-3 program for live tasks, Godot for the study)."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    from ppo.ray_env_pool import code_fingerprint
    from simulation.ns3.v7_bank import node_capacity

    nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("CPU", 0) >= 1]
    mine = code_fingerprint()
    ready = ray.remote(num_cpus=0)(_node_ready)
    refs = [ready.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=n["NodeID"], soft=False)).remote(physics, mine, live) for n in nodes]
    good, bad = [], []
    for n, ref in zip(nodes, refs):
        try:
            ok = bool(ray.get(ref, timeout=120))
        except Exception:
            ok = False
        (good if ok else bad).append(n)
    if bad:
        print(f"[study_v7] skipping nodes on other code, without the v7 banks / ns-3 program{' / Godot' if physics == 'godot' else ''}: "
              f"{[n['NodeManagerAddress'] for n in bad]}", flush=True)
    cap = node_capacity(nodes=good)
    if not cap:
        raise RuntimeError("no Ray node can run the v7 tasks (sync the repo: cluster/sync_repo.sh)")
    return cap


def run(tasks: List[tuple], runs: Dict[Tuple[str, int], Path], use_ray: bool, physics: str, seconds: int,
        partial: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], List[str]]:
    print(f"[study_v7] {len(tasks)} tasks ({sum(t[5] for t in tasks)} episodes of {seconds} s), physics {physics}", flush=True)
    rows: List[Dict[str, Any]] = []
    failed: List[str] = []
    t0 = time.time()

    def keep(new: List[Dict[str, Any]]) -> None:
        rows.extend(new)
        if partial is not None:
            with open(partial, "a") as f:
                for r in new:
                    f.write(json.dumps(r, default=float) + "\n")

    def args(t):
        cell, arm, ctl, seed, first, cnt, src = t
        return (cell, arm, ctl, seed, first, cnt, None, physics, src, seconds)

    if use_ray:
        import ray

        from simulation.ns3.v7_bank import dispatch

        ray.init(address="auto", ignore_reinit_error=True, logging_level="ERROR")
        try:
            refs_model = {k: ray.put(p.read_bytes()) for k, p in runs.items()}
            remote = ray.remote(num_cpus=1, max_retries=1)(_task)
            cap = capable_capacity(physics, any(t[6] == "live" for t in tasks))
            print(f"[study_v7] {len(cap)} capable nodes, {sum(cap.values())} free cores", flush=True)
            # the long tasks (live, six drones) first, so they do not form the tail
            order = sorted(range(len(tasks)), key=lambda k: (tasks[k][6] != "live", -parse_v7_cell(tasks[k][0])[0]))
            arglist = []
            for k in order:
                t = tasks[k]
                a = list(args(t))
                a[6] = refs_model[(t[0], t[3])] if t[2] == "cppo" else None
                arglist.append(tuple(a))
            bad = dispatch(remote, arglist, cap, lambda j, ref: keep(ray.get(ref)), "study_v7")
            failed += [f"{tasks[order[j]]}" for j in bad]
        finally:
            ray.shutdown()
    else:
        for k, t in enumerate(tasks):
            a = list(args(t))
            a[6] = runs[(t[0], t[3])].read_bytes() if t[2] == "cppo" else None
            keep(_task(*a))
            print(f"[study_v7] {k + 1}/{len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)
    return rows, failed


# ------------------------------------------------------------------------------------------------ statistics
def _num(v: Any, missing: float = float("nan")) -> float:
    if v is None or (isinstance(v, str) and not v.strip()):
        return missing
    return float(v)


def _ttf(r: Dict[str, Any]) -> float:
    f = _num(r["first_find_s"], -1.0)
    return f if f >= 0 else float(r.get("seconds") or MISSION_S)


METRICS: Dict[str, Callable[[Dict[str, Any]], float]] = {
    "discovery": lambda r: _num(r["discovery_rate"]),
    "time_to_find_s": _ttf,
    "coverage_15min": lambda r: _num(r["coverage_15min"]),
    "coverage_30min": lambda r: _num(r["coverage_30min"]),
    "coverage_60min": lambda r: _num(r.get("coverage_60min")),      # comparable with the 1-hour evidence (JUSTIFY.md); the mission is 80 min
    "coverage": lambda r: _num(r["coverage"]),
    "frames_decoded": lambda r: _num(r.get("link_frame_decoded")),
    "frame_latency_s": lambda r: _num(r.get("link_frame_latency_s")),
    "upload_delivery": lambda r: _num(r.get("link_command_delivery")),
    "pos_report_delivery": lambda r: _num(r.get("link_pos_report_delivery")),
    "failsafe_rtl": lambda r: _num(r.get("fleet_failsafe_rtl"), 0.0),
}
MISSION = ("discovery", "time_to_find_s", "coverage_15min", "coverage_30min", "coverage_60min", "coverage")
LINK = ("frames_decoded", "frame_latency_s", "upload_delivery", "failsafe_rtl")


def _sel(rows: List[Dict[str, Any]], **kw) -> List[Dict[str, Any]]:
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]


def estimate(a: List[Dict[str, Any]], b: Optional[List[Dict[str, Any]]], metric: str, boots: int = 2000) -> Tuple[float, float, float]:
    """Mean of ``metric`` over ``a`` (or of a - b paired by training seed and episode), with a 95 % bootstrap over seeds then episodes; NaN values
    (a metric that does not apply to a row) are left out."""
    f = METRICS[metric]
    ga: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for r in a:
        ga.setdefault(int(r["train_seed"]), {})[int(r["episode"])] = r
    gb: Optional[Dict[int, Dict[int, Dict[str, Any]]]] = None
    if b is not None:
        gb = {}
        for r in b:
            gb.setdefault(int(r["train_seed"]), {})[int(r["episode"])] = r
    per_seed: List[np.ndarray] = []
    for s, eps in sorted(ga.items()):
        if gb is not None:
            other = gb.get(s) if s in gb else gb.get(-1)
            keys = sorted(set(eps) & set(other or {}))
            vals = np.array([f(eps[e]) - f(other[e]) for e in keys])
        else:
            vals = np.array([f(eps[e]) for e in sorted(eps)])
        vals = vals[np.isfinite(vals)]
        if len(vals):
            per_seed.append(vals)
    if not per_seed:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean([v.mean() for v in per_seed]))
    rng = np.random.default_rng(0)
    bs = [np.mean([per_seed[i][rng.integers(0, len(per_seed[i]), len(per_seed[i]))].mean() for i in rng.integers(0, len(per_seed), len(per_seed))])
          for _ in range(boots)]
    return mean, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _fmt(est: Tuple[float, float, float], digits: int = 3, signed: bool = False) -> str:
    m, lo, hi = est
    if math.isnan(m):
        return "n/a"
    sg = "+" if signed else ""
    return f"{m:{sg}.{digits}f} [{lo:{sg}.{digits}f}, {hi:{sg}.{digits}f}]"


def _digits(m: str) -> int:
    return 0 if m == "time_to_find_s" else (2 if m in ("frame_latency_s", "failsafe_rtl") else 3)


def _cells(rows: List[Dict[str, Any]]) -> List[str]:
    return sorted({r["cell"] for r in rows}, key=lambda c: (parse_v7_cell(c)[0], TIERS.index(parse_v7_cell(c)[1])))


def render(rows: List[Dict[str, Any]], link_table: str = "") -> str:
    seeds = sorted({int(r["train_seed"]) for r in rows if r["controller"] == "cppo"})
    n_ep = max((int(r["episode"]) for r in rows), default=-1) + 1
    cols = MISSION + LINK
    head = "| cell | controller | " + " | ".join(cols) + " |"
    sep = "|" + "---|" * (len(cols) + 2)
    L = ["# Paper 3 v7: CPPO and the lawnmower over a realistic LTE network (camera frames, MAVLink, mission uploads)", "",
         f"Flight physics: {', '.join(sorted({r['physics'] for r in rows}))}. Link: the v7 ns-3 network's banks (held-out runs). {n_ep} episodes of "
         f"{int(rows[0]['seconds']) if rows else int(MISSION_S)} s per setting; CPPO training seeds {seeds}. Means with 95 % bootstrap intervals (CPPO: seeds, then "
         "episodes; the lawnmower: episodes). A miss counts as the whole mission in time to find.", ""]
    if link_table:
        L += ["## The link (v7 banks, every transport)", "", link_table, ""]
    L += ["## A. CPPO, the lawnmower and the untrained network on the transport a fielded system ships (adaptive)", "", head, sep]
    for c in _cells(rows):
        for ctl in ("cppo", "lawnmower", "untrained"):
            sel = _sel(rows, cell=c, arm="adaptive", controller=ctl)
            if sel:
                L.append(f"| {c} | {ctl} | " + " | ".join(_fmt(estimate(sel, None, m), _digits(m)) for m in cols) + " |")
        cp = _sel(rows, cell=c, arm="adaptive", controller="cppo")
        for other, label in (("lawnmower", "CPPO - lawnmower"), ("untrained", "CPPO - untrained")):
            ref = _sel(rows, cell=c, arm="adaptive", controller=other)
            if cp and ref:
                L.append(f"| {c} | **{label}** | " + " | ".join(_fmt(estimate(cp, ref, m), _digits(m), True) for m in MISSION) + " |" + " |" * len(LINK))
    for title, pairs in (("B. Paper 1's retransmission arms, each minus none", [(p, "none") for p in ("observation", "action", "both")]),
                         ("C. FEC (fixed 25 % parity on the frames): each arm minus the same arm without", [("fec_" + p, p) for p in ("none", "observation", "action", "both")]),
                         ("D. The trained transport (adaptive parity + repair + upload retries) against none and against fec_both",
                          [("adaptive", "none"), ("adaptive", "fec_both")])):
        L += ["", f"## {title}", "", "| cell | controller | arm | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 3)]
        for c in _cells(rows):
            if parse_v7_cell(c)[1] == "ideal":
                continue
            for ctl in ("cppo", "lawnmower"):
                for arm, ref in pairs:
                    a, b = _sel(rows, cell=c, arm=arm, controller=ctl), _sel(rows, cell=c, arm=ref, controller=ctl)
                    if a and b:
                        L.append(f"| {c} | {ctl} | {arm} - {ref} | " + " | ".join(_fmt(estimate(a, b, m), _digits(m), True) for m in cols) + " |")
    return "\n".join(L) + "\n"


GATE_TOL = {"frames_decoded": ("abs", 0.03), "frame_latency_s": ("rel", 0.10), "pos_report_delivery": ("abs", 0.03),
            "upload_delivery": ("abs", 0.05), "coverage_15min": ("rel", 0.10)}


def render_live(rows: List[Dict[str, Any]], title: str, ref: str = "bank") -> str:
    """Bank against ns-3 in lockstep, paired by episode. PASS: the 95 % interval of live - bank lies inside the tolerance; MARGINAL: the mean
    does but the interval does not (too few episodes to tell); FAIL: the mean is outside. ``ref``: "bank" (the held-out runs the study flies) or
    "bank_all" (every run)."""
    what = "the bank's held-out runs (what the study flies)" if ref == "bank" else "the bank's runs, all of them (its world generator)"
    L = [f"# {title}", "", f"The same cells, arms, controllers and episode seeds; only the link source differs: {what} vs ns-3 itself "
         "in lockstep (a fresh world per episode). Tolerances: frames decoded and position reports +-0.03, uploads +-0.05, frame latency and coverage at 15 min +-10 % of the "
         "bank's. PASS = the 95 % interval of live - bank inside the tolerance; MARGINAL = the mean inside, the interval not; FAIL = the mean outside.", "",
         "| cell | arm | controller | metric | bank | live | live - bank | verdict |", "|---|---|---|---|---|---|---|---|"]
    verdicts: Dict[str, int] = {"PASS": 0, "MARGINAL": 0, "FAIL": 0}
    for c in _cells(rows):
        for arm in sorted({r["arm"] for r in rows if r["cell"] == c}):
            for ctl in sorted({r["controller"] for r in rows if r["cell"] == c}):
                b = _sel(rows, cell=c, arm=arm, controller=ctl, link_source=ref)
                v = _sel(rows, cell=c, arm=arm, controller=ctl, link_source="live")
                if not b or not v:
                    continue
                for m, (kind, tol) in GATE_TOL.items():
                    eb, ev, d = estimate(b, None, m), estimate(v, None, m), estimate(v, b, m)
                    if math.isnan(d[0]):
                        continue
                    t = tol * abs(eb[0]) if kind == "rel" else tol
                    verdict = "PASS" if (abs(d[1]) <= t and abs(d[2]) <= t) else ("MARGINAL" if abs(d[0]) <= t else "FAIL")
                    verdicts[verdict] += 1
                    L.append(f"| {c} | {arm} | {ctl} | {m} | {_fmt(eb, _digits(m))} | {_fmt(ev, _digits(m))} | {_fmt(d, _digits(m), True)} | {verdict} |")
    L += ["", f"Verdicts: {verdicts['PASS']} PASS, {verdicts['MARGINAL']} MARGINAL, {verdicts['FAIL']} FAIL."]
    return "\n".join(L) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="logs/v7")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--episodes", type=int, default=None, help="per setting (study 30, gate / validate 6)")
    ap.add_argument("--seconds", type=int, default=None, help="mission length (study / validate: ppo.config.V7_MISSION_S, gate 1200)")
    ap.add_argument("--physics", choices=("godot", "analytic"), default=None, help="study: godot; gate / validate: analytic (link statistics)")
    ap.add_argument("--ray", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--gate", action="store_true", help="before training: bank vs ns-3 in lockstep, lawnmower + random cells")
    mode.add_argument("--validate-live", action="store_true", help="after training: bank vs ns-3 in lockstep for the trained policies")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--tiers", nargs="+", default=list(TIERS[1:]), help="gate: the degraded tiers to check")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    live = a.gate or a.validate_live
    episodes = a.episodes or (6 if live else 30)
    seconds = a.seconds or (1200 if a.gate else int(MISSION_S))
    physics = a.physics or ("analytic" if live else "godot")
    runs = {} if a.gate else find_runs(root, a.seeds)
    if not a.gate:
        missing = [(c, s) for c in V7_CELLS for s in a.seeds if (c, s) not in runs]
        if missing and not a.allow_missing:
            ap.error(f"{len(missing)} trained models missing under {root}, e.g. {missing[:3]} (--allow-missing evaluates the rest)")
    if a.gate:
        tasks, name = plan_gate(episodes, a.tiers), "gate"
    elif a.validate_live:
        tasks, name = plan_validate(runs, episodes), "study_live"
    else:
        tasks, name = plan_study(runs, episodes, 5), "study"
    out = Path(a.out or root / name)
    out.mkdir(parents=True, exist_ok=True)
    partial = out / "episodes_partial.jsonl"
    partial.write_text("")
    rows, failed = run(tasks, runs, a.ray, physics, seconds, partial=partial)
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEYS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    if a.gate:
        report = (render_live(rows, "v7 gate (1): the banks' WORLD GENERATOR against ns-3 in lockstep, before training (lawnmower and random-cell flights)",
                              ref="bank_all")
                  + "\n" + render_live(rows, "v7 gate (2): the banks' HELD-OUT runs (what the study flies) against ns-3 in lockstep", ref="bank"))
    elif a.validate_live:
        report = render_live(rows, "v7 validation: the banks against ns-3 in lockstep, the trained policies")
    else:
        from simulation.ns3.v7_bank import bank_table
        report = render(rows, bank_table())
    if failed:
        report += f"\n**{len(failed)} task(s) FAILED** (their episodes are missing above): see failed_tasks.txt\n"
        (out / "failed_tasks.txt").write_text("\n".join(failed) + "\n")
    (out / "results.md").write_text(report)
    (out / "manifest.json").write_text(json.dumps({"runs": {f"{c}:{s}": str(p) for (c, s), p in runs.items()}, "episodes": episodes, "seconds": seconds,
                                                   "physics": physics, "mode": name, "made": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    print(report)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
