"""Calibrate paper 2's LTE tiers in ns-3 LENA and build the per-tier packet banks the environment reads (env/lte_link.py).

    python -m simulation.ns3.bank calibrate [--ray]     # N = 6: excess loss per tier (-> paper 2's SINR) and controller-link delay (-> its RTT)
    python -m simulation.ns3.bank calibrate-fleet 3 [--ray]   # N = 3: the same excess loss, the controller-link delay re-measured (-> the same RTT)
    python -m simulation.ns3.bank build [--ray]         # the banks: data/ns3/n{3,6}/<tier>_{ul,dl,sec}.npy + meta.json
    python -m simulation.ns3.bank stats                 # per-tier link statistics of the built banks (docs/paper3.md table)

Calibration targets are paper 2's published tier table (env.lte_link.PAPER2_TIERS): its configured loss and bandwidth go onto the controller link
as written; the excess path loss is the one value that sets the radio, chosen so the mean uplink SINR equals the tier's SINR; the controller
link's one-way delay is chosen so the median round trip (uplink + downlink one-way delay) equals the tier's RTT. The radio is calibrated with six drones
(paper 2: three client nodes per cell, two cells) and its excess loss is used for three drones too. The radio's own delay is NOT the same with three drones
(ns-3's uplink scheduler gives a lone user the whole band and its delay grows as fewer users transmit at once: harsh, median RTT 138 ms at N = 6 and
181 ms at N = 3 with the same controller link), so the controller-link delay is calibrated per fleet size: every (N, tier) then meets paper 2's RTT.
The ns-3 program is simulation/ns3/p2_lte.cc; build it with `make -C simulation/ns3`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from env.lte_link import DEGRADED, PAPER2_TIERS, PROBE_S, WARMUP_S, tier_params

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "simulation" / "ns3" / "build" / "p2_lte"
FADING = ROOT / "simulation" / "ns3" / "fading" / "fading_trace_EVA_60kmph.fad"
DATA = ROOT / "data" / "ns3"
CALIBRATION = DATA / "calibration.json"
EXCESS_GRID = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0)
CAL_SECONDS = 600
CAL_RUNS = 3
CAL_RUNS_FLEET = 8                 # the median round trip of a HARQ-quantised delay moves +-15-20 ms between 3-run means: the per-fleet delay is measured on 8
BANK_SECONDS = 1800
# ns-3 runs per (fleet size, tier): 86,400 drone-seconds each. Every fourth run is held out for the study (env/lte_link.py), so the held-out set is 12 drone
# flights of 30 minutes per tier and fleet size (2 runs of six drones, 4 of three); the first bank had 6 (one run of six), too few channel realisations.
BANK_RUNS = {6: 8, 3: 16}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_trace(binary: bytes, fading: bytes, args: Dict[str, Any]) -> Dict[str, Any]:
    """One ns-3 trace run (anywhere: the binary and the fading trace travel as bytes; the node needs ns-3.41's shared libraries)."""
    tag = hashlib.sha256(binary).hexdigest()[:12]
    cache = Path(tempfile.gettempdir()) / f"p2_lte_{tag}"
    cache.mkdir(exist_ok=True)
    exe, fad = cache / "p2_lte", cache / "fading.fad"
    for path, blob, mode in ((exe, binary, 0o755), (fad, fading, 0o644)):
        if not path.exists() or path.stat().st_size != len(blob):
            tmp = path.with_suffix(f".{os.getpid()}")
            tmp.write_bytes(blob)
            tmp.chmod(mode)
            tmp.replace(path)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "t"
        cmd = [str(exe), "--mode=trace", f"--out={out}", f"--fading={fad}"] + [f"--{k}={v}" for k, v in args.items()]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"p2_lte failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-2000:]}")
        meta = json.loads(Path(f"{out}.json").read_text())
        n, k = int(meta["n_ues"]), int(meta["slots"])
        ul = np.fromfile(f"{out}.ul.f32", dtype=np.float32).reshape(n, k)
        dl = np.fromfile(f"{out}.dl.f32", dtype=np.float32).reshape(n, k)
        sec = np.genfromtxt(f"{out}.sec.csv", delimiter=",", skip_header=1)     # ue, sec, x, y, z, cell, ul_sinr, dl_sinr
    s = int(round(k * float(meta["probe_s"])))
    sec_arr = np.full((n, s, 6), np.nan, dtype=np.float32)
    for row in sec:
        u, t = int(row[0]), int(row[1])
        if t < s:
            sec_arr[u, t] = row[2:8]
    meta.update(args=args, wall_s=time.time() - t0, host=os.uname().nodename)
    return {"ul": ul, "dl": dl, "sec": sec_arr, "meta": meta}


def link_stats(ul: np.ndarray, dl: np.ndarray, sec: np.ndarray, probe_s: float = PROBE_S) -> Dict[str, float]:
    """Per-run statistics after the warm-up: mean UL / DL SINR (dB), packet delivery each way, median and p95 one-way delay, median RTT,
    seconds with no uplink packet delivered, and how correlated losses are (P(lost | the packet ~150 ms earlier was lost))."""
    k = int(round(1.0 / probe_s))
    w = WARMUP_S * k
    u, d = ul[..., w:], dl[..., w:]
    ok_u, ok_d = u >= 0, d >= 0
    lag = max(1, int(round(0.15 / probe_s)))
    lu = ~ok_u
    p_ll = float((lu[..., lag:] & lu[..., :-lag]).sum() / max(lu[..., :-lag].sum(), 1))
    secs = ok_u[..., : (ok_u.shape[-1] // k) * k].reshape(*ok_u.shape[:-1], -1, k)
    return {
        "ul_sinr_db": float(np.nanmean(sec[..., WARMUP_S:, 4])),
        "dl_sinr_db": float(np.nanmean(sec[..., WARMUP_S:, 5])),
        "ul_delivery": float(ok_u.mean()),
        "dl_delivery": float(ok_d.mean()),
        "ul_owd_med_ms": float(np.median(u[ok_u])) if ok_u.any() else float("nan"),
        "dl_owd_med_ms": float(np.median(d[ok_d])) if ok_d.any() else float("nan"),
        "ul_owd_p95_ms": float(np.percentile(u[ok_u], 95)) if ok_u.any() else float("nan"),
        "rtt_med_ms": float(np.median(u[ok_u]) + np.median(d[ok_d])) if ok_u.any() and ok_d.any() else float("nan"),
        "ul_dead_seconds": float((~secs.any(-1)).mean()),
        "p_loss_given_loss_150ms": p_ll,
        "p_loss": float(lu.mean()),
    }


def _pool(use_ray: bool):
    """map(fn, list of arg tuples) on the Ray cluster (one CPU each) or in this process."""
    if not use_ray:
        return lambda fn, items: [fn(*it) for it in items], (lambda: None)
    import sys

    import ray
    import ray.cloudpickle as cloudpickle

    ray.init(address="auto", ignore_reinit_error=True, logging_level="ERROR")
    # the function travels by value: a worker needs numpy and the ns-3 libraries, not a synced copy of this repository
    if __name__ != "__main__":
        cloudpickle.register_pickle_by_value(sys.modules[__name__])
    remote = ray.remote(num_cpus=1, max_retries=2)(run_trace)
    blob_refs: Dict[int, Any] = {}

    def m(fn, items):
        assert fn is run_trace
        refs = []
        for b, f, a in items:
            key = id(b)
            if key not in blob_refs:
                blob_refs[key] = (ray.put(b), ray.put(f))
            refs.append(remote.remote(*blob_refs[key], a))
        return ray.get(refs)

    return m, ray.shutdown


def _blobs() -> tuple:
    if not BINARY.exists():
        raise FileNotFoundError(f"{BINARY} missing: make -C simulation/ns3")
    return BINARY.read_bytes(), FADING.read_bytes()


def calibrate(use_ray: bool) -> Dict[str, Any]:
    """Three passes, CAL_RUNS x CAL_SECONDS ns-3 runs per point: (1) mean UL SINR against the excess loss -> each tier's excess; (2) the radio's own
    median RTT at that excess with the tier's loss and rate on the controller link -> its one-way delay; (3) a check at the final values."""
    binary, fading = _blobs()
    pmap, done = _pool(use_ray)

    def runs(args: Dict[str, Any], base: int) -> List[tuple]:
        return [(binary, fading, {**args, "duration": CAL_SECONDS, "run": base + r, "seed": 7}) for r in range(CAL_RUNS)]

    def mean_stats(res: List[Dict[str, Any]]) -> Dict[str, float]:
        sts = [link_stats(r["ul"], r["dl"], r["sec"]) for r in res]
        return {k: float(np.mean([s[k] for s in sts])) for k in sts[0]}

    try:
        sweep = [j for e in EXCESS_GRID for j in runs({"n-ues": 6, "excess-db": e}, 1)]
        print(f"[calibrate] pass 1, SINR sweep: {len(sweep)} ns-3 runs of {CAL_SECONDS} s", flush=True)
        res = pmap(run_trace, sweep)
        rows = []
        for k, e in enumerate(EXCESS_GRID):
            st = mean_stats(res[k * CAL_RUNS:(k + 1) * CAL_RUNS])
            rows.append({"excess_db": e, **st})
            print(f"[calibrate] excess {e:5.1f} dB: UL SINR {st['ul_sinr_db']:6.2f} dB, UL delivery {st['ul_delivery']:.3f}, RTT {st['rtt_med_ms']:.1f} ms", flush=True)
        ex = np.array([r["excess_db"] for r in rows])
        sinr = np.array([r["ul_sinr_db"] for r in rows])
        sinr_mono = np.minimum.accumulate(sinr)                    # the mean SINR cannot rise with more loss: drop the sampling wiggles
        tiers: Dict[str, Dict[str, float]] = {}
        for t in DEGRADED:
            target = PAPER2_TIERS[t]["sinr_db"]
            if not (sinr_mono.min() <= target <= sinr_mono.max()):
                raise RuntimeError(f"{t}: target SINR {target} dB outside the swept range {sinr_mono.min():.1f}..{sinr_mono.max():.1f}; widen EXCESS_GRID")
            e = float(np.interp(-target, -sinr_mono, ex))
            tiers[t] = {"excess_db": round(e, 2), "loss": PAPER2_TIERS[t]["loss"], "bw_mbps": PAPER2_TIERS[t]["bw_mbps"], "owd_ms": 0.5,
                        "target_sinr_db": target, "target_rtt_ms": PAPER2_TIERS[t]["rtt_ms"]}
        rtt_jobs = [j for t in DEGRADED for j in runs(_args(tiers[t], 6), 100 + 10 * DEGRADED.index(t))]
        print(f"[calibrate] pass 2, radio RTT at each tier: {len(rtt_jobs)} runs", flush=True)
        res = pmap(run_trace, rtt_jobs)
        for k, t in enumerate(DEGRADED):
            st = mean_stats(res[k * CAL_RUNS:(k + 1) * CAL_RUNS])
            tiers[t]["radio_rtt_ms"] = round(st["rtt_med_ms"], 2)
            tiers[t]["owd_ms"] = round(max((tiers[t]["target_rtt_ms"] - st["rtt_med_ms"]) / 2.0, 0.5), 2)
        check = [j for t in DEGRADED for j in runs(_args(tiers[t], 6), 200 + 10 * DEGRADED.index(t))]
        print(f"[calibrate] pass 3, check: {len(check)} runs at the calibrated tiers", flush=True)
        res = pmap(run_trace, check)
        for k, t in enumerate(DEGRADED):
            tiers[t]["achieved"] = mean_stats(res[k * CAL_RUNS:(k + 1) * CAL_RUNS])
    finally:
        done()
    out = {"tiers": tiers, "sweep": rows, "ns3_source_sha256": _sha(ROOT / "simulation" / "ns3" / "p2_lte.cc"),
           "binary_sha256": hashlib.sha256(binary).hexdigest(), "fading": FADING.name, "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    DATA.mkdir(parents=True, exist_ok=True)
    CALIBRATION.write_text(json.dumps(out, indent=1))
    print(json.dumps(tiers, indent=1))
    return out


def _args(tier: Dict[str, float], n: int) -> Dict[str, Any]:
    return {"n-ues": n, "excess-db": tier["excess_db"], "owd-ms": tier["owd_ms"], "loss": tier["loss"], "bw-mbps": tier["bw_mbps"]}


def calibrate_fleet(use_ray: bool, fleet: int) -> Dict[str, Any]:
    """``fleet`` drones (N = 3): the radio keeps the six-drone excess loss (paper 2's SINR was measured with three clients per cell and two cells), and the
    controller-link delay is re-measured with this fleet size so the median RTT meets paper 2's table again (two passes of CAL_RUNS x CAL_SECONDS ns-3
    runs per tier: the radio's own round trip at that excess, then a check at the final delay). Merged into calibration.json under ``fleets``."""
    cal = json.loads(CALIBRATION.read_text())
    binary, fading = _blobs()
    if cal["binary_sha256"] != hashlib.sha256(binary).hexdigest():
        raise RuntimeError("the ns-3 binary changed since the six-drone calibration: re-run `calibrate`")
    pmap, done = _pool(use_ray)

    K = CAL_RUNS_FLEET

    def runs(args: Dict[str, Any], base: int) -> List[tuple]:
        return [(binary, fading, {**args, "duration": CAL_SECONDS, "run": base + r, "seed": 7}) for r in range(K)]

    def mean_stats(res: List[Dict[str, Any]]) -> Dict[str, float]:
        sts = [link_stats(r["ul"], r["dl"], r["sec"]) for r in res]
        return {k: float(np.mean([s[k] for s in sts])) for k in sts[0]}

    tiers: Dict[str, Dict[str, float]] = {t: dict(cal["tiers"][t], owd_ms=0.5) for t in DEGRADED}
    for t in DEGRADED:
        for k in ("achieved", "radio_rtt_ms"):
            tiers[t].pop(k, None)
    try:
        jobs = [j for t in DEGRADED for j in runs(_args(tiers[t], fleet), 300 + 20 * DEGRADED.index(t))]
        print(f"[calibrate N={fleet}] radio RTT at each tier: {len(jobs)} runs of {CAL_SECONDS} s", flush=True)
        res = pmap(run_trace, jobs)
        for k, t in enumerate(DEGRADED):
            st = mean_stats(res[k * K:(k + 1) * K])
            tiers[t]["radio_rtt_ms"] = round(st["rtt_med_ms"], 2)
            tiers[t]["owd_ms"] = round(max((tiers[t]["target_rtt_ms"] - st["rtt_med_ms"]) / 2.0, 0.5), 2)
        check = [j for t in DEGRADED for j in runs(_args(tiers[t], fleet), 500 + 20 * DEGRADED.index(t))]
        print(f"[calibrate N={fleet}] check at the calibrated tiers: {len(check)} runs", flush=True)
        res = pmap(run_trace, check)
        for k, t in enumerate(DEGRADED):
            tiers[t]["achieved"] = mean_stats(res[k * K:(k + 1) * K])
    finally:
        done()
    cal.setdefault("fleets", {})[str(fleet)] = {"tiers": tiers, "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    CALIBRATION.write_text(json.dumps(cal, indent=1))
    print(json.dumps({t: {k: v for k, v in tiers[t].items() if k != "achieved"} | {"rtt_med_ms": round(tiers[t]["achieved"]["rtt_med_ms"], 1),
                                                                                     "ul_sinr_db": round(tiers[t]["achieved"]["ul_sinr_db"], 2)} for t in DEGRADED}, indent=1))
    return cal


def _save_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def build(use_ray: bool, fleets: Sequence[int] = (3, 6), seconds: int = BANK_SECONDS) -> None:
    cal = json.loads(CALIBRATION.read_text())
    binary, fading = _blobs()
    if cal["binary_sha256"] != hashlib.sha256(binary).hexdigest():
        raise RuntimeError("the ns-3 binary changed since calibration: re-run `calibrate`")
    jobs = []
    for n in fleets:
        for t in DEGRADED:
            for r in range(BANK_RUNS[n]):
                jobs.append((n, t, r, (binary, fading, {**_args(tier_params(cal, n, t), n), "duration": seconds, "run": 10000 * n + 100 * DEGRADED.index(t) + r, "seed": 11})))
    pmap, done = _pool(use_ray)
    print(f"[build] {len(jobs)} ns-3 runs of {seconds} s", flush=True)
    try:
        res = pmap(run_trace, [j[3] for j in jobs])
    finally:
        done()
    for n in fleets:
        d = DATA / f"n{n}"
        d.mkdir(parents=True, exist_ok=True)
        meta: Dict[str, Any] = {"n_drones": n, "probe_s": PROBE_S, "seconds": seconds, "warmup_s": WARMUP_S, "calibration": {t: tier_params(cal, n, t) for t in DEGRADED},
                                "binary_sha256": cal["binary_sha256"], "ns3_source_sha256": cal["ns3_source_sha256"], "fading": cal["fading"],
                                "runs": {}, "stats": {}, "made": time.strftime("%Y-%m-%d %H:%M:%S")}
        for t in DEGRADED:
            rs = [r for (jn, jt, _, _), r in zip(jobs, res) if jn == n and jt == t]
            ul = np.stack([r["ul"] for r in rs]).astype(np.float16)
            dl = np.stack([r["dl"] for r in rs]).astype(np.float16)
            sec = np.stack([r["sec"] for r in rs]).astype(np.float32)
            for name, arr in (("ul", ul), ("dl", dl), ("sec", sec)):
                _save_atomic(d / f"{t}_{name}.npy", arr)         # a process that has the old bank memory-mapped keeps a whole file
            meta["runs"][t] = [r["meta"] for r in rs]
            meta["stats"][t] = link_stats(ul.astype(np.float32), dl.astype(np.float32), sec)
            print(f"[build] n{n} {t}: {ul.shape} {json.dumps({k: round(v, 3) for k, v in meta['stats'][t].items()})}", flush=True)
        tmp = d / ".meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, d / "meta.json")


def stats() -> str:
    lines = ["| fleet | tier | UL SINR dB (target) | report delivery | command delivery | median RTT ms (target) | UL p95 delay ms | dead seconds | P(loss / loss 150 ms earlier) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n in (3, 6):
        mp = DATA / f"n{n}" / "meta.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        for t in DEGRADED:
            s, tg = m["stats"][t], PAPER2_TIERS[t]
            lines.append(f"| {n} | {t} | {s['ul_sinr_db']:.1f} ({tg['sinr_db']}) | {s['ul_delivery']:.3f} | {s['dl_delivery']:.3f} | {s['rtt_med_ms']:.0f} ({tg['rtt_ms']:.0f}) | "
                         f"{s['ul_owd_p95_ms']:.0f} | {s['ul_dead_seconds']:.3f} | {s['p_loss_given_loss_150ms']:.2f} (indep. {s['p_loss']:.2f}) |")
    return "\n".join(lines)


def verify() -> List[str]:
    """What is inconsistent between the ns-3 source, the calibration and the banks (empty = consistent): a bank built from other parameters than the
    calibration holds, from another ns-3 program, or with another number of runs than this code expects would train and evaluate on a link nobody calibrated."""
    if not CALIBRATION.exists():
        return [f"{CALIBRATION} missing: run `calibrate`"]
    cal = json.loads(CALIBRATION.read_text())
    problems: List[str] = []
    if cal["ns3_source_sha256"] != _sha(ROOT / "simulation" / "ns3" / "p2_lte.cc"):
        problems.append("simulation/ns3/p2_lte.cc changed since the calibration: re-run `calibrate` and `build`")
    for n in (3, 6):
        mp = DATA / f"n{n}" / "meta.json"
        if not mp.exists():
            problems.append(f"no bank for N = {n}: run `build`")
            continue
        m = json.loads(mp.read_text())
        if m.get("ns3_source_sha256") != cal["ns3_source_sha256"] or m.get("binary_sha256") != cal["binary_sha256"]:
            problems.append(f"N = {n}: the bank was built by another ns-3 program than the calibration's")
        for t in DEGRADED:
            want, got = tier_params(cal, n, t), m["calibration"].get(t, {})
            for k in ("excess_db", "owd_ms", "loss", "bw_mbps"):
                if k not in got or abs(float(want[k]) - float(got[k])) > 1e-9:
                    problems.append(f"N = {n} {t}: bank built with {k} = {got.get(k)}, the calibration says {want[k]}")
            if len(m["runs"].get(t, [])) != BANK_RUNS[n]:
                problems.append(f"N = {n} {t}: {len(m['runs'].get(t, []))} ns-3 runs in the bank, this code expects {BANK_RUNS[n]}: run `build`")
    return problems


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("calibrate", "calibrate-fleet", "build", "stats", "verify"))
    ap.add_argument("fleet", nargs="?", type=int, default=3, help="calibrate-fleet: the fleet size (3)")
    ap.add_argument("--ray", action="store_true", help="run the ns-3 jobs on the Ray cluster")
    ap.add_argument("--seconds", type=int, default=BANK_SECONDS)
    a = ap.parse_args(argv)
    if a.what == "calibrate":
        calibrate(a.ray)
    elif a.what == "calibrate-fleet":
        calibrate_fleet(a.ray, a.fleet)
    elif a.what == "build":
        build(a.ray, seconds=a.seconds)
    elif a.what == "verify":
        problems = verify()
        for line in problems:
            print(f"[bank] INCONSISTENT: {line}")
        print("[bank] calibration and banks are consistent" if not problems else f"[bank] {len(problems)} problem(s)")
        return 1 if problems else 0
    else:
        print(stats())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
