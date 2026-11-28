"""Check the existing Ray cluster and what each worker can run, without stopping or syncing anything.

For every live node: (1) its code fingerprint against the driver's (a node that missed cluster/sync_repo.sh trains on other code: the training pool
drops it, the study skips it), and (2) for the nodes whose code matches, a short self-test of what paper 3 needs there: the ns-3 program starts, the
link banks load, Godot starts and steps one second.

Two different failures, two different limits:
  * STALE: the code is out of date (a node that missed the sync). It can neither train nor fly the study. At most ``MAX_STALE_NODES`` (default 3).
  * STUDY GAP: the code is current but the node cannot fly the study (no Godot 4.3 mono, ns-3 program or banks missing). Training does not use Godot,
    so it still trains; only the study skips it. At most ``MAX_STUDY_GAP_NODES`` (default 4; spark1a-1c have no Godot).
Exit status: 0 when enough study-capable nodes remain (cluster.min_nodes / min_cpus from the configuration) and neither limit is exceeded; 1 otherwise.
Every node that is out is listed by address either way: the full cluster is what the time estimates in docs/paper3.md assume.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from ppo.ray_env_pool import code_fingerprint
from settings.loader import load


@ray.remote(num_cpus=0)
def worker_fingerprint() -> str:
    from ppo.ray_env_pool import code_fingerprint

    return code_fingerprint()


@ray.remote(num_cpus=0)
def worker_selftest() -> str:
    """"" when this node can fly paper 3's study, else what is wrong."""
    import subprocess

    try:
        from env.godot_flight import GodotFleet, godot_available
        from env.lte_link import Ns3Bank, bank_dir
        from env.ns3_live import BINARY
    except Exception as exc:                                                       # noqa: BLE001
        return f"cannot import the code ({type(exc).__name__}: {exc})"
    if not BINARY.exists():
        return f"no ns-3 program at {BINARY}"
    try:
        r = subprocess.run([str(BINARY), "--PrintHelp"], capture_output=True, text=True, timeout=60)
    except Exception as exc:                                                       # noqa: BLE001
        return f"the ns-3 program does not run ({exc})"
    if r.returncode != 0:
        return f"the ns-3 program fails (exit {r.returncode}): {r.stderr[-200:]}"
    try:
        for n in (3, 6):
            Ns3Bank(bank_dir(n), "lte_harsh", "test")
    except Exception as exc:                                                       # noqa: BLE001
        return f"the link banks do not load ({type(exc).__name__}: {exc})"
    if not godot_available():
        return "no Godot 4.3 (mono) or no built simulation/godot project"
    try:
        g = GodotFleet(1, timeout_s=60.0)
        try:
            g.reset([[2500.0, 2500.0, 120.0]])
            out = g.step([[2600.0, 2500.0, 120.0]], [None])
        finally:
            g.close()
        if not (out["pos"][0, 0] > 2500.0):
            return f"Godot did not move the airframe ({out['pos'].tolist()})"
    except Exception as exc:                                                       # noqa: BLE001
        return f"Godot does not fly ({type(exc).__name__}: {exc})"
    return ""


def main() -> None:
    cfg = load()
    max_stale = int(os.environ.get("MAX_STALE_NODES", "3"))
    max_gap = int(os.environ.get("MAX_STUDY_GAP_NODES", "4"))
    ray.init(address="auto", logging_level="ERROR")
    try:
        nodes = [node for node in ray.nodes() if node["Alive"]]
        total = int(ray.cluster_resources().get("CPU", 0))
        print(f"[check] nodes={len(nodes)} total_cpus={total} available_cpus={int(ray.available_resources().get('CPU', 0))}", flush=True)
        expected = code_fingerprint()

        def on(node, fn):
            return fn.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node["NodeID"], soft=False)).remote()

        bad = {}                 # code out of date: cannot train, cannot fly the study
        gap = {}                 # code current, cannot fly the study: still trains
        fps = [on(n, worker_fingerprint) for n in nodes]
        current = []
        for node, ref in zip(nodes, fps):
            addr = node["NodeManagerAddress"]
            try:
                got = ray.get(ref, timeout=60)
            except Exception as exc:                                               # noqa: BLE001  (old code: no such module / function)
                bad[addr] = f"code out of date ({type(exc).__name__})"
                continue
            if got != expected:
                bad[addr] = "code out of date (fingerprint differs)"
            else:
                current.append(node)
        tests = [(node, on(node, worker_selftest)) for node in current]
        for node, ref in tests:
            addr = node["NodeManagerAddress"]
            try:
                why = ray.get(ref, timeout=180)
            except Exception as exc:                                               # noqa: BLE001
                why = f"self-test did not finish ({type(exc).__name__})"
            if why:
                gap[addr] = why
        good = [n for n in nodes if n["NodeManagerAddress"] not in bad and n["NodeManagerAddress"] not in gap]
        good_cpus = int(sum(n["Resources"].get("CPU", 0) for n in good))
        train_cpus = int(sum(n["Resources"].get("CPU", 0) for n in nodes if n["NodeManagerAddress"] not in bad))
        print(f"[check] code fingerprint {expected}: {len(nodes) - len(bad)} of {len(nodes)} nodes train ({train_cpus} CPUs), "
              f"{len(good)} fly the study ({good_cpus} CPUs)", flush=True)
        for addr, why in sorted(bad.items()):
            print(f"[check]   STALE      {addr}: {why}  (trains nothing, skipped by the study)", flush=True)
        for addr, why in sorted(gap.items()):
            print(f"[check]   STUDY GAP  {addr}: {why}  (still trains, skipped by the study)", flush=True)
        if len(good) < cfg.cluster.min_nodes or good_cpus < cfg.cluster.min_cpus:
            raise RuntimeError(f"only {len(good)} study-capable nodes / {good_cpus} CPUs; the configuration needs at least {cfg.cluster.min_nodes} / {cfg.cluster.min_cpus}")
        if len(bad) > max_stale:
            raise RuntimeError(f"{len(bad)} nodes run out-of-date code (more than MAX_STALE_NODES={max_stale}): sync them (cluster/sync_repo.sh) or stop Ray on them")
        if len(gap) > max_gap:
            raise RuntimeError(f"{len(gap)} nodes cannot fly the study (more than MAX_STUDY_GAP_NODES={max_gap}): install Godot 4.3 mono there or stop Ray on them")
        if bad or gap:
            print(f"[check] continuing: {len(bad)} stale node(s) are dropped by training (their actors refuse to start) and the study; "
                  f"{len(gap)} study-gap node(s) still train and are skipped by the study", flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
