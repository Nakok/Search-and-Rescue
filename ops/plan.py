"""``python -m ops plan``: what a run will do and how long it takes, from the configuration and the live Ray cluster (or ``--workers``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import re
import subprocess

from settings.schema import Config, fleet_size

EPISODE_STEPS = 3600                      # paper 2's mission: 3,600 steps of 1 s


@dataclass(frozen=True)
class Cluster:
    up: bool
    cpus: int = 0
    nodes: int = 0
    note: str = ""


def ask_cluster() -> Cluster:
    """The live Ray cluster's size from ``ray status``, or a note why there is none."""
    try:
        out = subprocess.run(["ray", "status"], capture_output=True, text=True, timeout=30).stdout
        cpus = re.search(r"/(\d+(?:\.\d+)?) CPU", out)
        nodes = len(re.findall(r"^\s*1 node_", out, re.M))
        if not cpus:
            return Cluster(False, note="no Ray cluster")
        return Cluster(True, int(float(cpus.group(1))), nodes)
    except Exception as exc:  # no cluster is a normal answer here
        return Cluster(False, note=f"no Ray cluster ({type(exc).__name__})")


def make_plan(cfg: Config, cluster: Optional[Cluster] = None, workers: Optional[int] = None) -> List[str]:
    r, p, c = cfg.run, cfg.ppo, cfg.cluster
    cluster = cluster or ask_cluster()
    if workers is None:
        workers = c.ray_workers or int(cluster.cpus * 0.85)
    envs = max(workers * c.envs_per_worker, 1) if c.use_ray else c.num_envs
    per_update = envs * p.rollout_steps
    updates = r.timesteps / per_update
    episodes = r.timesteps / EPISODE_STEPS
    hours = r.timesteps / r.expected_sps / 3600.0
    L = [f"experiment {r.experiment}: {fleet_size(r.experiment)} drones, {EPISODE_STEPS} s missions, seeds {list(r.seeds)}",
         f"  cluster: {'%d CPUs on %d nodes' % (cluster.cpus, cluster.nodes) if cluster.up else cluster.note}; {workers} workers x {c.envs_per_worker} envs = {envs} environments",
         f"  {r.timesteps:,} joint steps per seed (one step = every drone acts once = 1 s) = {updates:,.0f} updates of {per_update:,} transitions, ~{episodes:,.0f} episodes",
         f"  ~{hours:.1f} h per seed at {r.expected_sps:,.0f} steps/s, ~{hours * len(r.seeds):.1f} h for {len(r.seeds)} seeds"]
    return L


def render(lines: List[str]) -> str:
    return "\n".join(lines)
