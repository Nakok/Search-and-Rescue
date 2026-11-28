"""v7: calibrate the realistic network's tiers and build its frame-level banks (simulation/ns3/v7_lte.cc, docs/paper3_v7_plan.md).

    python -m simulation.ns3.v7_bank calibrate [--runs 3] [--seconds 600]     # excess loss per tier -> paper 2's mean uplink SINR (six drones)
    python -m simulation.ns3.v7_bank build [--fleets 3 6] [--transports ...]  # per (fleet, tier, transport): data/v7/bank/n<N>/<tier>_<transport>.npz
    python -m simulation.ns3.v7_bank stats                                    # the banks' link table

Calibration (decision D3): the network is the realistic one (12 sites, background load 40 %, full-compensation power control, one bearer, the
relay's delay-based pacing, adaptive FEC + NACK repair); the ONLY fitted value per tier is the drones' excess path loss (terrain, foliage, airframe),
chosen so the mean uplink SINR of six drones meets paper 2's per-tier SINR. Everything else -- delay, loss, throughput, frame delivery -- is what ns-3
then does, reported beside paper 2's table, not fitted to it. A grid of excess values brackets each target; the excess is interpolated on the
monotone fit of mean SINR against excess, then checked with fresh runs at N = 6 and N = 3.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "simulation" / "ns3" / "build" / "v7_lte"
SOURCE = ROOT / "simulation" / "ns3" / "v7_lte.cc"
FADING = ROOT / "simulation" / "ns3" / "fading" / "fading_trace_RMaLOS_K7_42Hz.fad"
DATA = ROOT / "data" / "v7"
CALIBRATION = DATA / "calibration.json"
TIERS = ("lte_mild", "lte_medium", "lte_harsh", "lte_extreme")
TARGET_SINR_DB = {"lte_mild": 23.0, "lte_medium": 14.7, "lte_harsh": 7.1, "lte_extreme": -6.6}      # paper 2's table (ppo.config.PAPER2_TIERS)
PAPER2_RTT_MS = {"lte_mild": 64.0, "lte_medium": 94.0, "lte_harsh": 134.0, "lte_extreme": 184.0}
GRID = {"lte_mild": (0, 2, 4, 6, 8), "lte_medium": (8, 10, 12, 14, 16), "lte_harsh": (16, 19, 22, 25, 28), "lte_extreme": (32, 35, 38, 41, 44)}
TRANSPORTS = ("none", "fec", "repair", "fecrepair", "adaptive")       # adaptive = adaptive parity + repair: the transport the policy trains with
BANK = DATA / "bank"
# 30-minute runs per (fleet, tier, transport); every 4th run is held out (split "test"). 2026-11-26: 6 / 12 runs held out ONE N = 6 run -- the
# worst harsh realisation (0.18 frames decoded vs 0.18-0.56 across runs, 4.5 dB vs 4.5-8.3 dB) -- so the study would have judged every N = 6
# policy on one unlucky world, and the bank-vs-live gate failed at harsh N = 6. Runs differ that much (shadowing map, ground users' and
# interferers' places, flights): 12 / 16 runs hold out 3 / 4.
BANK_RUNS = {6: 12, 3: 16}
BANK_SECONDS = 1800


def mission_items() -> int:
    """Waypoints per mission upload: the v7 block sweep's (ppo.config.V7_MISSION_ITEMS). Every bank run measures uploads of this size."""
    from ppo.config import V7_MISSION_ITEMS
    return int(V7_MISSION_ITEMS)
WARMUP_S = 10                       # mission seconds dropped from every statistic (attach, first reports, the pacer's first probes)
FRAME_DT = np.dtype([("frame", "<u4"), ("capture_s", "<f4"), ("done_s", "<f4"), ("bytes", "<u4"), ("pkts", "<u2"), ("status", "<i1")])


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_trace(binary: bytes, fading: bytes, args: Dict[str, Any]) -> Dict[str, Any]:
    """One v7_lte trace run, anywhere (the binary and the fading trace travel as bytes; a node needs ns-3.41's shared libraries)."""
    tag = hashlib.sha256(binary).hexdigest()[:12]
    cache = Path(tempfile.gettempdir()) / f"v7_lte_{tag}"
    cache.mkdir(exist_ok=True)
    exe, fad = cache / "v7_lte", cache / "fading.fad"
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
            raise RuntimeError(f"v7_lte failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-2000:]}")
        meta = json.loads(Path(f"{out}.json").read_text())
        n, d = int(meta["n_ues"]), int(meta["duration_s"])
        fr = np.genfromtxt(f"{out}.frames.csv", delimiter=",", skip_header=1, ndmin=2)
        frames = [np.zeros(0, dtype=FRAME_DT) for _ in range(n)]
        for u in range(n):
            rows = fr[fr[:, 0] == u] if fr.size else np.zeros((0, 7))
            a = np.zeros(len(rows), dtype=FRAME_DT)
            for k, name in enumerate(FRAME_DT.names):
                a[name] = rows[:, k + 1]
            frames[u] = a
        sec = np.genfromtxt(f"{out}.sec.csv", delimiter=",", skip_header=1, ndmin=2)     # ue, sec, x, y, z, cell, ul, dl, pkts, bytes_rx, pace
        sec_arr = np.full((n, d, 9), np.nan, dtype=np.float32)
        for row in sec:
            u, t = int(row[0]), int(row[1])
            if t < d:
                sec_arr[u, t] = row[2:11]
        arrays = {name: np.fromfile(f"{out}.{name}.f32", dtype=np.float32).reshape(n, k * d)
                  for name, k in (("telem", 5), ("mission_arq", 1), ("mission_none", 1), ("mission_rtx", 1), ("hb", 1))}
    meta.update(args=args, wall_s=time.time() - t0, host=os.uname().nodename)
    return {"frames": frames, "sec": sec_arr, **arrays, "meta": meta}


def summary(results: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """The link a set of runs describes (after the warm-up): what a drone would see."""
    sinr, dl, good, lat, ok, lost, skip, tel, telok, ma, mn, mlat, hb, ho, rlf, secs = [], [], [], [], [], [], [], [], [], [], [], [], [], 0, 0, 0
    for r in results:
        s = r["sec"][:, WARMUP_S:]
        n, d = s.shape[0], s.shape[1]
        sinr.append(np.nanmean(s[..., 4]))        # sec columns: x, y, z, cell, UL SINR, DL SINR, packets up, bytes received, pace
        dl.append(np.nanmean(s[..., 5]))
        good.append(np.nanmean(s[..., 7]) * 8 / 1000)
        for f in r["frames"]:
            f = f[f["capture_s"] >= WARMUP_S]
            dec = f[f["status"] == 1]
            lat.extend((dec["done_s"] - dec["capture_s"]).tolist())
            ok.append(len(dec)), lost.append(int((f["status"] == 0).sum())), skip.append(int((f["status"] == -1).sum()))
        t = r["telem"][:, WARMUP_S * 5:]
        t = t[t > -2]
        tel.extend(t[t >= 0].tolist())
        telok.append(float((t >= 0).mean()) if t.size else np.nan)
        a = r["mission_arq"][:, WARMUP_S:-10]          # the last seconds' uploads may be unresolved when the run ends
        b = r["mission_none"][:, WARMUP_S:-10]
        a, b = a[a > -2], b[b > -2]
        ma.append(float((a >= 0).mean()) if a.size else np.nan)
        mn.append(float((b >= 0).mean()) if b.size else np.nan)
        mlat.extend(a[a >= 0].tolist())
        h = r["hb"][:, WARMUP_S:]
        h = h[h > -2]
        hb.append(float(((h >= 0) & (h <= 1000)).mean()) if h.size else np.nan)
        ho += r["meta"]["handovers"]
        rlf += r["meta"]["rlf"]
        secs += n * (d)
    tot = sum(ok) + sum(lost) + sum(skip)
    return {"ul_sinr_db": float(np.mean(sinr)), "dl_sinr_db": float(np.mean(dl)), "goodput_kbps": float(np.mean(good)),
            "frames_per_s": float(sum(ok) / max(secs, 1)), "frame_decoded": sum(ok) / max(tot, 1), "frame_lost": sum(lost) / max(tot, 1),
            "frame_skipped": sum(skip) / max(tot, 1), "frame_latency_med_s": float(np.median(lat)) if lat else float("nan"),
            "frame_latency_p90_s": float(np.percentile(lat, 90)) if lat else float("nan"),
            "telem_delivery": float(np.nanmean(telok)), "telem_delay_med_ms": float(np.median(tel)) if tel else float("nan"),
            "telem_delay_p90_ms": float(np.percentile(tel, 90)) if tel else float("nan"), "mission_ok_retries": float(np.nanmean(ma)),
            "mission_ok_no_retries": float(np.nanmean(mn)), "mission_upload_med_s": float(np.median(mlat)) / 1000.0 if mlat else float("nan"),
            "mission_upload_p90_s": float(np.percentile(mlat, 90)) / 1000.0 if mlat else float("nan"), "heartbeat_delivery": float(np.nanmean(hb)),
            "handovers_per_drone_min": ho / max(secs, 1) * 60, "rlf_per_drone_hour": rlf / max(secs, 1) * 3600}


def _key(args: Dict[str, Any]) -> str:
    return "_".join(f"{k}={args[k]}" for k in sorted(args))


def _save_run(path: Path, res: Dict[str, Any]) -> None:
    arrs = {f"frames{u}": f for u, f in enumerate(res["frames"])}
    tmp = path.with_name(f".{path.name}.tmp.npz")
    np.savez_compressed(tmp, meta=np.array(json.dumps(res["meta"])), sec=res["sec"], telem=res["telem"], mission_arq=res["mission_arq"],
                        mission_none=res["mission_none"], mission_rtx=res["mission_rtx"], hb=res["hb"], **arrs)
    os.replace(tmp, path)


def _load_run(path: Path) -> Dict[str, Any]:
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    return {"frames": [z[f"frames{u}"] for u in range(int(meta["n_ues"]))], "meta": meta,
            **{k: z[k] for k in ("sec", "telem", "mission_arq", "mission_none", "mission_rtx", "hb")}}


def _probe_free() -> Dict[str, float]:
    import os as _os
    return {"cpus": float(_os.cpu_count() or 1), "load": float(_os.getloadavg()[0])}


_LIMIT: Dict[str, int] = {}          # node id -> its CPUs (the smaller of Ray's count and the OS's): the ceiling a node's cap may grow to


def node_capacity(min_free: float = 1.0, nodes: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, int]:
    """Ray node id -> how many tasks it may run at once: its FREE real cores (the smaller of Ray's CPU count and the OS's, minus the 1-minute load,
    other users' processes included). The cluster is shared, some nodes carry other users' load, and some advertise more Ray CPUs than they have
    cores (192.168.1.23: Ray accepted 6 runs on 1 core): Ray's own placement packed runs there and they ran 6x slower (2026-11-26)."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    nodes = list(nodes) if nodes is not None else [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("CPU", 0) >= 1]
    probe = ray.remote(num_cpus=0)(_probe_free)
    refs = [probe.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=n["NodeID"], soft=False)).remote() for n in nodes]
    cap: Dict[str, int] = {}
    for n, ref in zip(nodes, refs):
        try:
            p = ray.get(ref, timeout=60)
        except Exception:
            continue
        _LIMIT[n["NodeID"]] = int(min(n["Resources"]["CPU"], p["cpus"]))
        free = min(n["Resources"]["CPU"], p["cpus"]) - p["load"]
        if free >= min_free:
            cap[n["NodeID"]] = int(free)
    return cap


def dispatch(remote_fn: Any, arglist: Sequence[tuple], cap: Dict[str, int], on_done: Any, label: str, tries: int = 2) -> List[int]:
    """Run ``remote_fn(*args)`` for every args with at most ``cap[node]`` in flight per node (hard node affinity), the next task going to the node
    that just finished one -- a slow node takes fewer tasks, no node is oversubscribed. ``on_done(i, ref)`` gets each finished task (it may raise:
    that task is moved to another node, ``tries`` times in all). -> the indices that failed for good."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    if not cap:
        raise RuntimeError("no Ray node has a free core")
    queue = list(range(len(arglist)))
    attempts = {i: 0 for i in queue}
    load = {n: 0 for n in cap}
    inflight: Dict[Any, Tuple[int, str]] = {}
    failed: List[int] = []
    t0, done = time.time(), 0

    def submit(node: str) -> None:
        i = queue.pop(0)
        attempts[i] += 1
        ref = remote_fn.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node, soft=False)).remote(*arglist[i])
        inflight[ref] = (i, node)
        load[node] += 1

    nodes = sorted(cap, key=lambda n: -cap[n])
    while queue and any(load[n] < cap[n] for n in nodes):
        for n in nodes:                                    # round-robin over nodes, so a short list still spreads
            if queue and load[n] < cap[n]:
                submit(n)
    while inflight:
        ready, _ = ray.wait(list(inflight), num_returns=1)
        i, node = inflight.pop(ready[0])
        load[node] -= 1
        try:
            on_done(i, ready[0])
            done += 1
        except Exception as exc:
            print(f"[{label}] task {i} failed on {node[:8]} (attempt {attempts[i]}): {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            if attempts[i] < tries:
                queue.append(i)
            else:
                failed.append(i)
            cap[node] = max(cap[node] - 1, 0)              # a node that fails a task gets one slot less
        if queue and done % 10 == 0:
            # re-measure: a load average lags by a minute (a cancelled job still "loads" a node at start), other users come and go -- caps grow
            # to what a node can take now (never shrink below what it runs)
            try:
                now = node_capacity(nodes=[n for n in ray.nodes() if n["Alive"] and n["NodeID"] in cap])
                for n, c in now.items():
                    # a load average lags by a minute: just after a burst of submissions a node still looks free -- never past its CPUs
                    cap[n] = max(cap[n], min(_LIMIT.get(n, cap[n]), load[n] + c))
            except Exception:
                pass
        while queue:
            free = [n for n in nodes if load[n] < cap[n]]
            if not free:
                break
            submit(node if node in free else free[0])
        if done % 10 == 0 or not inflight:
            print(f"[{label}] {done}/{len(arglist)} done, {len(inflight)} running, {time.time() - t0:.0f} s", flush=True)
    return failed


SUBSTITUTE_RUN = 50000


def run_all(items: Sequence[tuple], cache: Path, use_ray: bool, label: str, substitute: bool = False) -> List[Dict[str, Any]]:
    """Every (binary, fading, args) run, each saved to ``cache`` as it finishes and reused by a re-run (a crash loses nothing). The cache is keyed
    by the binary's hash and the run's arguments. ``substitute``: a run whose ns-3 process aborts twice (LENA aborted 1 of the first bank's runs,
    2026-11-26) is replaced by a fresh channel realisation (its run number + SUBSTITUTE_RUN), the substitution recorded in its meta."""
    cache.mkdir(parents=True, exist_ok=True)
    paths = [cache / f"{hashlib.sha256(b).hexdigest()[:12]}_{hashlib.sha256(_key(a).encode()).hexdigest()[:16]}.npz" for b, _, a in items]
    todo = [i for i, p in enumerate(paths) if not p.exists()]
    print(f"[{label}] {len(items)} runs, {len(items) - len(todo)} already done", flush=True)
    if todo and not use_ray:
        for k, i in enumerate(todo):
            _save_run(paths[i], run_trace(*items[i]))
            print(f"[{label}] {k + 1}/{len(todo)}", flush=True)
    elif todo:
        import ray
        import ray.cloudpickle as cloudpickle

        ray.init(address="auto", ignore_reinit_error=True, logging_level="ERROR")
        if __name__ != "__main__":
            cloudpickle.register_pickle_by_value(sys.modules[__name__])
        remote = ray.remote(num_cpus=1, max_retries=1)(run_trace)
        cap = node_capacity()
        print(f"[{label}] {len(cap)} nodes with {sum(cap.values())} free cores", flush=True)
        blobs: Dict[int, Any] = {}
        arglist = []
        for i in todo:
            b, f, a = items[i]
            if id(b) not in blobs:
                blobs[id(b)] = (ray.put(b), ray.put(f))
            arglist.append((*blobs[id(b)], a))
        try:
            failed = dispatch(remote, arglist, cap, lambda j, ref: _save_run(paths[todo[j]], ray.get(ref)), label)
        finally:
            ray.shutdown()
        if failed and not substitute:
            raise RuntimeError(f"{len(failed)} ns-3 runs failed twice: {[items[todo[j]][2] for j in failed][:3]}")
        if failed:
            subs = []
            for j in failed:
                b, f, a = items[todo[j]]
                a2 = {**a, "run": int(a["run"]) + SUBSTITUTE_RUN}
                print(f"[{label}] substituting run {a['run']} -> {a2['run']} (ns-3 aborted it twice)", flush=True)
                subs.append((todo[j], (b, f, a2)))
            res2 = run_all([x for _, x in subs], cache, use_ray, label + " substitutes", substitute=False)
            out = [_load_run(p) if p.exists() else None for p in paths]
            for (i, (b, f, a2)), r in zip(subs, res2):
                r["meta"]["substituted_for_run"] = int(items[i][2]["run"])
                out[i] = r
            return out
    out = []
    for i, p in enumerate(paths):
        if p.exists():
            out.append(_load_run(p))
        else:          # an earlier invocation substituted it
            b, f, a = items[i]
            p2 = cache / f"{hashlib.sha256(b).hexdigest()[:12]}_{hashlib.sha256(_key({**a, 'run': int(a['run']) + SUBSTITUTE_RUN}).encode()).hexdigest()[:16]}.npz"
            if not p2.exists():
                raise RuntimeError(f"run {a} has neither a result nor a substitute")
            r = _load_run(p2)
            r["meta"]["substituted_for_run"] = int(a["run"])
            out.append(r)
    return out


def _blobs():
    if not BINARY.exists():
        raise FileNotFoundError(f"{BINARY} missing: make -C simulation/ns3 build/v7_lte")
    return BINARY.read_bytes(), FADING.read_bytes()


def _provenance() -> Dict[str, str]:
    return {"binary_sha256": _sha(BINARY), "source_sha256": _sha(SOURCE), "fading_sha256": _sha(FADING), "ns3": "3.41"}


def calibrate(use_ray: bool, runs: int = 3, seconds: int = 600, fleet: int = 6, pass1: Optional[Path] = None) -> Dict[str, Any]:
    """Pass 1: mean uplink SINR of six drones on a grid of excess losses per tier (or ``pass1``: a saved grid, ``data/v7/calibration_pass1.json``);
    the excess that meets paper 2's SINR from a straight-line fit; pass 2 ("check"): fresh runs at the chosen excess with THIS binary, N = 6 and 3."""
    binary, fading = _blobs()
    grid: Dict[str, List[List[float]]] = {t: [] for t in TIERS}
    if pass1 is not None:
        rows = json.loads(Path(pass1).read_text())
        for t in TIERS:
            for x in GRID[t]:
                v = [r["ul_sinr_db"] for r in rows if r["tier"] == t and r["excess_db"] == x]
                if v:
                    grid[t].append([x, float(np.mean(v))])
        grid_source = {"file": str(pass1), "sha256": _sha(Path(pass1))}
    else:
        jobs, keys = [], []
        for t in TIERS:
            for x in GRID[t]:
                for r in range(runs):
                    jobs.append((binary, fading, {"n-ues": fleet, "excess-db": x, "duration": seconds, "run": 50000 + 100 * TIERS.index(t) + 10 * GRID[t].index(x) + r, "seed": 3}))
                    keys.append((t, x))
        res = run_all(jobs, DATA / "runs" / "calibration", use_ray, "v7 calibrate pass 1")
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / "calibration_pass1.json").write_text(json.dumps([{"tier": k[0], "excess_db": k[1], **summary([r])} for k, r in zip(keys, res)], indent=1))
        for t in TIERS:
            for x in GRID[t]:
                grid[t].append([x, summary([r for k, r in zip(keys, res) if k == (t, x)])["ul_sinr_db"]])
        grid_source = {"binary_sha256": _sha(BINARY)}
    for t in TIERS:
        for x, y in grid[t]:
            print(f"[v7 calibrate] {t} excess {x:5.1f} dB: UL SINR {y:6.2f} dB", flush=True)
    chosen = {}
    for t in TIERS:
        xs, ys = np.array(grid[t]).T
        fit = np.polyfit(xs, ys, 1)                         # SINR falls ~linearly with excess once the drones are power-limited
        chosen[t] = float(np.clip((TARGET_SINR_DB[t] - fit[1]) / fit[0], 0.0, 60.0))
    print(f"[v7 calibrate] chosen excess: {json.dumps({t: round(v, 2) for t, v in chosen.items()})}", flush=True)
    check, ckeys = [], []
    for n in (6, 3):
        for t in TIERS:
            for r in range(runs):
                check.append((binary, fading, {"n-ues": n, "excess-db": round(chosen[t], 2), "duration": seconds, "run": 60000 + 1000 * n + 100 * TIERS.index(t) + r, "seed": 3}))
                ckeys.append((n, t))
    cres = run_all(check, DATA / "runs" / "calibration", use_ray, "v7 calibrate pass 2 (check)")
    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), **_provenance(), "fleet": fleet, "runs": runs, "seconds": seconds, "grid_source": grid_source,
           "defaults": {k: v for k, v in cres[0]["meta"].items() if k not in ("args", "run", "excess_db", "wall_s", "host", "handovers", "rlf",
                                                                              "handover_failures", "ul_rlc_bytes_by_lcid")},
           "grid": grid, "tiers": {}}
    for t in TIERS:
        out["tiers"][t] = {"excess_db": round(chosen[t], 2), "target_sinr_db": TARGET_SINR_DB[t], "paper2_rtt_ms": PAPER2_RTT_MS[t],
                           "achieved": {str(n): summary([r for k, r in zip(ckeys, cres) if k == (n, t)]) for n in (6, 3)}}
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = CALIBRATION.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    os.replace(tmp, CALIBRATION)
    print(stats_table(out), flush=True)
    return out


def dense(res: Dict[str, Any], seconds: int) -> Dict[str, np.ndarray]:
    """One run as per-second arrays [ues, seconds]: the frame captured in that second (status 1 decoded / 0 lost / -1 skipped by the relay / -2
    none; its latency capture -> decoded; bytes; packets sent), plus the raw telemetry / command-probe / heartbeat delays and the radio rows."""
    n = len(res["frames"])
    st = np.full((n, seconds), -2, dtype=np.int8)
    lat = np.full((n, seconds), np.nan, dtype=np.float32)
    nb = np.zeros((n, seconds), dtype=np.uint32)
    pk = np.zeros((n, seconds), dtype=np.uint16)
    for u, f in enumerate(res["frames"]):
        k = np.floor(f["capture_s"]).astype(np.int64)
        m = (k >= 0) & (k < seconds)
        st[u, k[m]] = f["status"][m]
        lat[u, k[m]] = np.where(f["status"][m] == 1, f["done_s"][m] - f["capture_s"][m], np.nan)
        nb[u, k[m]] = f["bytes"][m]
        pk[u, k[m]] = f["pkts"][m]
    return {"frame_status": st, "frame_lat_s": lat, "frame_bytes": nb, "frame_pkts": pk, "sec": res["sec"][:, :seconds],
            "telem": res["telem"][:, : 5 * seconds], "mission_arq": res["mission_arq"][:, :seconds], "mission_none": res["mission_none"][:, :seconds],
            "mission_rtx": res["mission_rtx"][:, :seconds], "hb": res["hb"][:, :seconds]}


def refit(use_ray: bool, tier: str, grid: Sequence[float], runs: int = 3, seconds: int = 600, fleet: int = 6) -> Dict[str, Any]:
    """Re-fit one tier's excess loss with THIS binary (2026-11-26: medium's check missed its SINR by 2.2 dB -- the pass-1 grid came from an earlier
    binary, and the pacer fix doubled the drones' real uplink load, raising the interference between the two serving cells): a grid of excess
    values (+ the check's own points), the line through them, then the check at the chosen excess (N = 6 and 3). Updates calibration.json."""
    binary, fading = _blobs()
    cal = json.loads(CALIBRATION.read_text())
    if cal["binary_sha256"] != _sha(BINARY):
        raise RuntimeError("calibration.json was made by another binary: run `calibrate` first")
    jobs = [(binary, fading, {"n-ues": fleet, "excess-db": x, "duration": seconds, "run": 80000 + 100 * TIERS.index(tier) + 10 * k + r, "seed": 3})
            for k, x in enumerate(grid) for r in range(runs)]
    res = run_all(jobs, DATA / "runs" / "calibration", use_ray, f"v7 refit {tier}")
    pts = [[x, summary([r for j, r in zip(jobs, res) if j[2]["excess-db"] == x])["ul_sinr_db"]] for x in grid]
    pts.append([cal["tiers"][tier]["excess_db"], cal["tiers"][tier]["achieved"][str(fleet)]["ul_sinr_db"]])
    for x, y in pts:
        print(f"[v7 refit] {tier} excess {x:5.2f} dB: UL SINR {y:6.2f} dB", flush=True)
    xs, ys = np.array(pts).T
    fit = np.polyfit(xs, ys, 1)
    x_new = round(float(np.clip((TARGET_SINR_DB[tier] - fit[1]) / fit[0], 0.0, 60.0)), 2)
    print(f"[v7 refit] {tier}: excess {cal['tiers'][tier]['excess_db']} -> {x_new} dB", flush=True)
    check = [(binary, fading, {"n-ues": n, "excess-db": x_new, "duration": seconds, "run": 61000 + 1000 * n + 100 * TIERS.index(tier) + r, "seed": 3})
             for n in (6, 3) for r in range(runs)]
    cres = run_all(check, DATA / "runs" / "calibration", use_ray, f"v7 refit {tier} check")
    cal["tiers"][tier].update({"excess_db": x_new, "achieved": {str(n): summary([r for j, r in zip(check, cres) if j[2]["n-ues"] == n]) for n in (6, 3)},
                               "refit": {"grid": pts, "fit": fit.tolist(), "made": time.strftime("%Y-%m-%d %H:%M:%S")}})
    tmp = CALIBRATION.with_suffix(".tmp")
    tmp.write_text(json.dumps(cal, indent=1))
    os.replace(tmp, CALIBRATION)
    print(stats_table(cal), flush=True)
    return cal


def build(use_ray: bool, fleets: Sequence[int] = (3, 6), transports: Sequence[str] = TRANSPORTS, seconds: int = BANK_SECONDS,
          runs: Optional[Dict[int, int]] = None, tiers: Sequence[str] = TIERS) -> None:
    """The banks the environment replays: per (fleet, tier, transport), BANK_RUNS[fleet] ns-3 runs at the calibrated tier."""
    cal = json.loads(CALIBRATION.read_text())
    binary, fading = _blobs()
    runs = runs or BANK_RUNS
    jobs, keys = [], []
    for n in fleets:
        for t in tiers:
            for tr in transports:
                for r in range(runs[n]):
                    # the same run numbers for every transport: the same flights and channel realisations, only the traffic differs
                    jobs.append((binary, fading, {"n-ues": n, "excess-db": cal["tiers"][t]["excess_db"], "transport": tr, "duration": seconds,
                                                  "run": 70000 + 1000 * n + 100 * TIERS.index(t) + r, "seed": 5, "mission-items": mission_items()}))
                    keys.append((n, t, tr, r))
    # longest first (six drones run ~5x slower than real time, three ~3.5x): the long runs must not form the tail
    order = sorted(range(len(jobs)), key=lambda k: -keys[k][0])
    res_sorted = run_all([jobs[k] for k in order], DATA / "runs" / "bank", use_ray, "v7 build", substitute=True)
    res = [None] * len(jobs)
    for j, k in enumerate(order):
        res[k] = res_sorted[j]
    if cal.get("binary_sha256") != _sha(BINARY):
        raise RuntimeError("the ns-3 binary changed since calibration: re-run `calibrate` (or `calibrate --pass1 data/v7/calibration_pass1.json`)")
    for n in fleets:
        d = BANK / f"n{n}"
        d.mkdir(parents=True, exist_ok=True)
        for t in tiers:
            for tr in transports:
                rs = [r for k, r in zip(keys, res) if k[:3] == (n, t, tr)]
                arrs = [dense(r, seconds) for r in rs]
                out = {k: np.stack([a[k] for a in arrs]) for k in arrs[0]}
                meta = {"fleet": n, "tier": t, "transport": tr, "seconds": seconds, "runs": len(rs), "test_runs": [i for i in range(len(rs)) if i % 4 == 3],
                        "substituted": [r["meta"].get("substituted_for_run") for r in rs if r["meta"].get("substituted_for_run")],
                        **_provenance(), "excess_db": cal["tiers"][t]["excess_db"], "summary": summary(rs),
                        "summary_test": summary([r for i, r in enumerate(rs) if i % 4 == 3]), "run_meta": [r["meta"] for r in rs],
                        "made": time.strftime("%Y-%m-%d %H:%M:%S")}
                path = d / f"{t}_{tr}.npz"
                tmp = path.with_name(f".{path.name}.tmp.npz")
                np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **out)
                os.replace(tmp, path)
                s = meta["summary"]
                print(f"[v7 build] n{n} {t} {tr}: UL SINR {s['ul_sinr_db']:.1f} dB, goodput {s['goodput_kbps']:.0f} kb/s, frames/s {s['frames_per_s']:.2f}, "
                      f"latency {s['frame_latency_med_s']:.2f} s, telemetry {s['telem_delay_med_ms']:.0f} ms, uploads {s['mission_ok_retries']:.3f} / {s['mission_ok_no_retries']:.3f}", flush=True)
    write_manifest()


def write_manifest() -> None:
    """data/v7/bank/MANIFEST.json: every bank file's sha256 (the workers' code fingerprint hashes it: a node with another bank refuses to run)."""
    files = sorted(BANK.glob("n*/*.npz"))
    man = {str(p.relative_to(BANK)): _sha(p) for p in files}
    (BANK / "MANIFEST.json").write_text(json.dumps({"files": man, "calibration_sha256": _sha(CALIBRATION), "mission_items": mission_items(),
                                                    "made": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))


def bank_table() -> str:
    L = ["| fleet | tier | transport | UL SINR dB | goodput kb/s | frames/s decoded | decoded / lost / skipped | latency med / p90 s | telemetry med / p90 ms | mission upload ok (retries / none) |",
         "|" + "---|" * 10]
    for n in (3, 6):
        for t in TIERS:
            for tr in TRANSPORTS:
                p = BANK / f"n{n}" / f"{t}_{tr}.npz"
                if not p.exists():
                    continue
                s = json.loads(str(np.load(p)["meta"]))["summary"]
                L.append(f"| {n} | {t} | {tr} | {s['ul_sinr_db']:.1f} | {s['goodput_kbps']:.0f} | {s['frames_per_s']:.2f} | {s['frame_decoded']:.2f} / {s['frame_lost']:.2f} / "
                         f"{s['frame_skipped']:.2f} | {s['frame_latency_med_s']:.2f} / {s['frame_latency_p90_s']:.2f} | {s['telem_delay_med_ms']:.0f} / "
                         f"{s['telem_delay_p90_ms']:.0f} | {s['mission_ok_retries']:.3f} / {s['mission_ok_no_retries']:.3f} |")
    return "\n".join(L)


def stats_table(cal: Dict[str, Any]) -> str:
    L = ["| fleet | tier | excess dB | UL SINR dB (paper 2) | DL SINR dB | goodput kb/s per drone | frames/s decoded | frame latency med / p90 s | "
         "frames lost / skipped | telemetry delay med / p90 ms | mission upload ok (retries / none) | handovers / drone-min | RLF / drone-h |", "|" + "---|" * 13]
    for n in ("6", "3"):
        for t in TIERS:
            c = cal["tiers"][t]
            a = c["achieved"][n]
            L.append(f"| {n} | {t} | {c['excess_db']:.1f} | {a['ul_sinr_db']:.1f} ({c['target_sinr_db']}) | {a['dl_sinr_db']:.1f} | {a['goodput_kbps']:.0f} | "
                     f"{a['frames_per_s']:.2f} | {a['frame_latency_med_s']:.2f} / {a['frame_latency_p90_s']:.2f} | {a['frame_lost']:.2f} / {a['frame_skipped']:.2f} | "
                     f"{a['telem_delay_med_ms']:.0f} / {a['telem_delay_p90_ms']:.0f} | {a['mission_ok_retries']:.3f} / {a['mission_ok_no_retries']:.3f} | {a['handovers_per_drone_min']:.2f} | {a['rlf_per_drone_hour']:.2f} |")
    return "\n".join(L)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--runs", type=int, default=3)
    c.add_argument("--seconds", type=int, default=600)
    c.add_argument("--no-ray", action="store_true")
    c.add_argument("--pass1", default=None, help="reuse a saved pass-1 grid (data/v7/calibration_pass1.json) and run only the check")
    b = sub.add_parser("build")
    b.add_argument("--fleets", type=int, nargs="+", default=[3, 6])
    b.add_argument("--transports", nargs="+", default=list(TRANSPORTS))
    b.add_argument("--seconds", type=int, default=BANK_SECONDS)
    b.add_argument("--no-ray", action="store_true")
    b.add_argument("--tiers", nargs="+", default=list(TIERS))
    rf = sub.add_parser("refit")
    rf.add_argument("tier", choices=TIERS)
    rf.add_argument("--grid", type=float, nargs="+", required=True)
    rf.add_argument("--no-ray", action="store_true")
    sub.add_parser("stats")
    a = ap.parse_args(argv)
    if a.cmd == "calibrate":
        calibrate(not a.no_ray, a.runs, a.seconds, pass1=Path(a.pass1) if a.pass1 else None)
    elif a.cmd == "build":
        build(not a.no_ray, a.fleets, a.transports, a.seconds, tiers=a.tiers)
    elif a.cmd == "refit":
        refit(not a.no_ray, a.tier, a.grid)
    elif a.cmd == "stats":
        print(stats_table(json.loads(CALIBRATION.read_text())))
        print()
        print(bank_table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
