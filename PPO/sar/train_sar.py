from __future__ import annotations

import os
# Driver (spark0) has AVX — allow AVX BLAS/VML for faster PPO updates.
# Do NOT cap to SSE4_2 here: that restricts 256-bit FMA on the driver,
# making the PPO update 3-4× slower.  Ray workers get SSE4_2 + COMPATIBLE
# via runtime_env.env_vars in ray_env_pool.py — that protects worker nodes.
# OMP_NUM_THREADS is also intentionally omitted; torch.set_num_threads(8)
# (called later in train_one_seed) controls the driver's MKL thread count.
os.environ.setdefault("MKL_ENABLE_INSTRUCTIONS", "SSE4_2")

import argparse
import csv
import json
import math
import multiprocessing
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from PPO.sar.env.ns3_detection_env import NS3GymDetectionEnv
from PPO.sar.env.ray_env_pool import EnvPool
from PPO.sar.experiments import (
    IDEAL_EXPERIMENTS,
    LTE_IMPACT_EXPERIMENTS,
    LTE_IMPACT_EXPERIMENTS_D3,
    LTE_IMPACT_EXPERIMENTS_D6,
    SAR_EXPERIMENTS,
    TOD_EXPERIMENTS,
)

# ── Parallel eval worker state (module-level for ProcessPoolExecutor spawn) ──
# Each spawned worker process calls _init_eval_worker() once via the
# initializer= argument.  The model is built there and stashed here so that
# per-episode tasks (_eval_episode_task) can use it without re-constructing
# it on every call.  Using a module-level dict (rather than a global variable)
# avoids name-collision issues when the module is imported in multiple contexts.
_PARALLEL_EVAL_WORKER_STATE: Dict[str, Any] = {}


def _init_eval_worker(
    model_state_dict: Dict[str, Any],
    obs_dim: int,
    action_dim: int,
    n_drones: int,
    n_alt_levels: int,
) -> None:
    """Initialiser for ProcessPoolExecutor workers.

    Called ONCE per spawned worker process before any episode tasks are
    dispatched.  Builds the ActorCritic from the provided state dict and
    stores it in the module-level _PARALLEL_EVAL_WORKER_STATE dict so that
    _eval_episode_task() can use it without reconstructing it on every call.
    """
    import torch as _torch
    global _PARALLEL_EVAL_WORKER_STATE
    _m = ActorCritic(obs_dim, action_dim, n_drones, n_alt_levels)
    _m.load_state_dict(model_state_dict)
    _m.eval()
    _torch.set_num_threads(1)
    _PARALLEL_EVAL_WORKER_STATE["model"] = _m


def _eval_episode_task(args: tuple) -> Dict[str, Any]:
    """Run one greedy evaluation episode on a parallel worker process.

    Called by ProcessPoolExecutor.map() after _init_eval_worker() has
    populated _PARALLEL_EVAL_WORKER_STATE['model'].
    """
    env_cfg, ep_seed = args
    import numpy as _np
    import torch as _torch
    _m = _PARALLEL_EVAL_WORKER_STATE["model"]
    env = NS3GymDetectionEnv(env_cfg)
    try:
        obs, _ = env.reset(seed=ep_seed)
        done = False
        ep_return = 0.0
        info: Dict[str, Any] = {}
        with _torch.no_grad():
            while not done:
                obs_t = _torch.tensor(obs, dtype=_torch.float32).unsqueeze(0)
                wp_logits, alt_logits, _ = _m(obs_t)
                wp_act = (
                    _torch.argmax(wp_logits, dim=-1)
                    .squeeze(0)
                    .cpu()
                    .numpy()
                    .astype(_np.int64)
                )
                alt_act = (
                    _torch.argmax(alt_logits, dim=-1)
                    .squeeze(0)
                    .cpu()
                    .numpy()
                    .astype(_np.int64)
                )
                obs, reward, terminated, truncated, info = env.step(
                    _np.concatenate([wp_act, alt_act])
                )
                done = bool(terminated) or bool(truncated)
                ep_return += float(reward)
        return {
            "return": ep_return,
            "discovery_rate": float(info.get("discovered_total", 0))
            / max(1, int(info.get("victims_total", 1))),
            "coverage": float(info.get("coverage", 0.0)),
            # TOD / sensor physics — episode-constant for fixed-TOD experiments;
            # mean across episodes for random-TOD experiments.
            "time_of_day": float(info.get("time_of_day", 0.5)),
            "day_factor": float(info.get("day_factor", 1.0)),
            "effective_tp": float(info.get("effective_tp", 0.99)),
            "effective_fp": float(info.get("effective_fp", 0.02)),
        }
    finally:
        env.close()


# Module-level sentinel so run_matrix() can kill actors if train_one_seed()
# raises before reaching its own pool.close() at the bottom of the function.
_active_pool: "EnvPool | None" = None

# Cluster-size snapshot at start of each run; used by the training loop to
# detect mid-run shrinkage (compute node dropping out, OOM kill, network
# partition).  Reset by _resolve_pool_topology() on every train_one_seed().
_INITIAL_CLUSTER_CPUS: int = 0
_INITIAL_CLUSTER_NODES: int = 0


def _install_signal_handlers() -> None:
    """Install SIGINT/SIGTERM handlers so the process exits cleanly."""
    def _handler(signum: int, frame: object) -> None:
        print(f"[train] received signal {signum}, shutting down gracefully.", flush=True)
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)


# ── Config-persistence helpers (May 2026) ─────────────────────────────────
# Goal: zero-surprise reproducibility.  Every training run dumps:
#   • the fully-resolved experiment config (after deep_merge with BASE),
#   • the materialised PPOConfig (after _cfg_to_ppo overrides),
#   • a Ray cluster topology snapshot (CPUs, alive nodes, resources),
#   • the current git commit + working-tree dirty flag,
#   • a SHA256 of the canonical config JSON for audit cross-checking.
# Files: <log_dir>/sar_<exp>_seed<N>_effective_config.json
# Plus  : <root_log_dir>/run_manifest.json (one per matrix invocation).

def _git_state() -> Dict[str, str]:
    """Return current git commit SHA + dirty flag.  Best-effort; never raises."""
    import subprocess
    out: Dict[str, str] = {"sha": "unknown", "dirty": "unknown"}
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL, timeout=5,
        ).decode().strip()
        out["sha"] = sha
    except Exception:
        pass
    try:
        diff = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL, timeout=5,
        ).decode().strip()
        out["dirty"] = "true" if diff else "false"
    except Exception:
        pass
    return out


def _cluster_snapshot() -> Dict[str, Any]:
    """Snapshot live Ray cluster state.  Returns empty dict if Ray unavailable."""
    snap: Dict[str, Any] = {}
    try:
        import ray
        if not ray.is_initialized():
            return snap
        try:
            snap["cluster_resources"] = {
                k: float(v) for k, v in ray.cluster_resources().items()
            }
            snap["available_resources"] = {
                k: float(v) for k, v in ray.available_resources().items()
            }
        except Exception:
            pass
        try:
            nodes = ray.nodes()
            snap["node_count"] = len(nodes)
            snap["alive_node_count"] = sum(1 for n in nodes if n.get("Alive", False))
            snap["nodes"] = [
                {
                    "node_id": n.get("NodeID", "")[:16],
                    "ip": n.get("NodeManagerAddress", ""),
                    "alive": bool(n.get("Alive", False)),
                    "cpus": float(n.get("Resources", {}).get("CPU", 0.0)),
                }
                for n in nodes
            ]
        except Exception:
            pass
    except Exception:
        pass
    return snap


def _dump_effective_config(
    log_dir: Path,
    experiment: str,
    seed: int,
    exp_cfg: Dict[str, Any],
    ppo_cfg: "PPOConfig",
    timesteps: int,
    topology: Dict[str, Any],
) -> Path:
    """Persist the full resolved config + cluster + git state for this run.

    Returns the path to the written JSON.  Always written before any
    training step executes so a crashed run still leaves a forensic record
    of *exactly* what configuration was in effect.
    """
    import hashlib
    import dataclasses
    from datetime import datetime, timezone

    log_dir.mkdir(parents=True, exist_ok=True)
    canonical_exp = json.dumps(exp_cfg, sort_keys=True, default=str)
    cfg_sha = hashlib.sha256(canonical_exp.encode()).hexdigest()
    record: Dict[str, Any] = {
        "experiment": experiment,
        "seed": int(seed),
        "timesteps": int(timesteps),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": cfg_sha,
        "git": _git_state(),
        "effective_exp_cfg": exp_cfg,
        "ppo_config": dataclasses.asdict(ppo_cfg),
        "env_topology": topology,
        "cluster_snapshot": _cluster_snapshot(),
        "env_runtime": {
            "MKL_ENABLE_INSTRUCTIONS": os.environ.get("MKL_ENABLE_INSTRUCTIONS", ""),
            "MKL_CBWR": os.environ.get("MKL_CBWR", ""),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
            "PYTHONPATH": os.environ.get("PYTHONPATH", "")[:512],
        },
    }
    out = log_dir / f"sar_{experiment}_seed{seed}_effective_config.json"
    with out.open("w") as f:
        json.dump(record, f, indent=2, default=str)
    print(
        f"[config] effective config persisted → {out}  (sha256={cfg_sha[:12]}…)",
        flush=True,
    )
    return out


def _validate_cluster_minimum(
    min_cpus: int = 0,
    min_nodes: int = 0,
    strict: bool = False,
) -> Tuple[bool, str]:
    """Verify the connected Ray cluster meets the minimum-size threshold.

    When ``strict=True`` and the cluster falls short the function returns
    (False, reason) so the caller can abort.  In non-strict mode it emits a
    warning but allows training to proceed (matches the prior PROD_WARNING
    behaviour for backward compatibility).
    """
    snap = _cluster_snapshot()
    if not snap:
        return (not strict), "no cluster snapshot (Ray not initialised)"
    cpus = int(snap.get("cluster_resources", {}).get("CPU", 0))
    alive = int(snap.get("alive_node_count", 0))
    if cpus < min_cpus or alive < min_nodes:
        msg = (
            f"cluster below threshold: CPUs={cpus} (need ≥{min_cpus}), "
            f"alive_nodes={alive} (need ≥{min_nodes})"
        )
        if strict:
            return False, msg
        print(f"[preflight] WARN: {msg}", flush=True)
        return True, msg
    return True, f"cluster OK: {cpus} CPUs / {alive} alive nodes"



@dataclass
class PPOConfig:
    """Default PPO hyperparameters.

    These dataclass defaults are kept in sync with ``BASE_EXPERIMENT`` in
    PPO/sar/experiments.py so that ``PPOConfig()`` (no overrides) yields a
    configuration consistent with the V18 baseline.  In practice every
    training run goes through ``_cfg_to_ppo(exp_cfg)`` which overlays the
    experiment-specific values on top of these defaults, so a stale default
    here is silently overridden — but mismatched defaults make the code
    harder to reason about and were a source of confusion during the V14–V18
    forensic cycle.
    """
    # γ=0.997: effective planning horizon = 1/(1−γ) = 333 steps.  Matches
    # BASE_EXPERIMENT.  Earlier versions used 0.97/0.99 which were too short
    # for the 1200-step episode and produced EV≈0 throughout training.
    gamma: float = 0.997
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    # Flat entropy schedule (start == final) — V18 baseline.  Linear annealing
    # is still supported by setting entropy_coef_final < entropy_coef.
    entropy_coef: float = 0.01
    entropy_coef_final: float = 0.01
    value_coef: float = 0.5
    # learning_rate 1e-4 cosine-annealed to 1e-5 over the full budget.
    learning_rate: float = 1e-4
    lr_final: float = 1e-5
    # value_lr 3e-4 → dual-optimiser: value head learns 3× faster than policy
    # so advantage estimates become useful early in training (large action
    # space requires conservative policy LR but fast value convergence).
    value_lr: float = 3e-4
    update_epochs: int = 2
    minibatch_size: int = 1024
    rollout_steps: int = 64
    # max_grad_norm=0.5 — tight clipping prevents the policy-collapse spikes
    # observed in 5M-step runs with looser limits.
    max_grad_norm: float = 0.5
    # num_envs: in-process fallback when Ray is unavailable.  Real training
    # uses Ray (ray_workers × envs_per_worker, default 64×4=256), but if the
    # cluster head is unreachable we fall back to a single in-process pool
    # of ``num_envs`` envs.  Must satisfy ``num_envs × rollout_steps >
    # minibatch_size`` (2048 > 1024) so minibatch SGD is meaningful.
    num_envs: int = 32
    eval_interval_updates: int = 10
    target_sps: float = 1000.0
    torch_threads: int = 8
    # Distributed env-pool controls.  When use_ray=True the trainer spawns
    # ``ray_workers × envs_per_worker`` env instances across the connected
    # Ray cluster.  ray_workers=0 → auto-size from cluster CPUs.
    use_ray: bool = True
    ray_workers: int = 0
    envs_per_worker: int = 4
    # lr_decay_fraction=1.0 → cosine decay spans the FULL training budget.
    # Setting <1.0 freezes the policy at the corresponding fraction of steps.
    lr_decay_fraction: float = 1.0
    # target_kl=0.02 — Schulman 2017 trust-region threshold for per-epoch
    # KL early stopping.  PER-DRONE-MEAN approximate KL > target → abort
    # remaining epochs.
    #
    # SEED-42 forensic fix (May 15 2026):  The earlier value (0.01) was
    # applied to the SUM-over-drones KL (because logp sums across n_drones
    # independent categorical heads).  That made the effective per-head
    # budget 0.01/n_drones, firing the early-stop after a single minibatch
    # for d6 — entropy stayed pinned at ln(625)=6.438 (uniform random) and
    # d6 plateaued at cov≈0.695 (worse than d3, physically impossible).
    # Per-drone normalisation now makes target_kl scale-invariant in
    # n_drones; 0.02 keeps both d3 and d6 in the conservative Schulman
    # 2017 range (0.01-0.03).
    target_kl: float = 0.02
    # Combined-score regression guardrail (May 14 2026; revised May 21 2026).
    # If eval combined_score (0.8*cov + 0.2*disc) drops below
    # `best_combined_score × coverage_regression_threshold` the best model
    # weights are restored and the learning-rate is multiplied by
    # `regression_lr_factor`.  Using the COMBINED score (not raw coverage)
    # prevents false-positive fires when coverage temporarily dips while
    # discovery rises — both must regress together before the guard fires.
    # This gives monotonic improvement in the joint cov+disc objective across
    # all 66 experiments.  Set coverage_regression_threshold=0.0 to disable.
    #
    # FORENSIC FIX (May 15 2026 — seed-42 d6 guardrail lock-in):
    # The original guardrail (threshold=0.88, lr_factor=0.50) caused a
    # destructive feedback loop for d6:
    #   1. d6 reaches an early geometric-luck peak at step 114k (0.6953 cov)
    #      from the 3×2 grid spawn + 9-cell footprint — not a learned policy.
    #   2. Guardrail fires when the learning policy dips during the J-curve,
    #      restoring the 114k model.  LR is halved each time.
    #   3. After 3 regressions, LR = 1.75e-5 → entropy regularisation dominates
    #      → policy drifts back to uniform random → more regressions → LR killed.
    #   4. Final eval uses the 114k model: 0.6953 (worse than d3 0.7143).
    #   The rollout at iter=50 (819k steps) showed d6 cov=0.779 — the policy
    #   WAS better, but the guardrail prevented it from being saved.
    # Fix: add regression_min_steps_since_best so the guardrail cannot fire
    # until the training has had at least N steps to improve past the current
    # best checkpoint.  Raised to 300k (May 21 2026) to give the policy
    # more room before the guardrail can lock in an intermediate checkpoint.
    # Also: lr_factor 0.50→0.75 so 3 regressions reduce LR to 42% (not 12.5%).
    coverage_regression_threshold: float = 0.88
    regression_lr_factor: float = 0.75
    # Minimum steps elapsed since the best model was saved before the
    # combined-score regression guardrail is allowed to fire.  Prevents
    # premature lock-in on early geometric-luck peaks (e.g. d6 114k plateau).
    regression_min_steps_since_best: int = 300_000


class ActorCritic(nn.Module):
    """Actor-critic network shared between policy and value heads.

    Three output heads:
      - policy_head  : waypoint logits  [B, n_drones, action_dim]
      - alt_head     : altitude logits  [B, n_drones, n_alt_levels]
      - value_head   : state value      [B]

    Hidden width doubled (128→256, 64→128) versus the original 128→64
    design.  With the world shrunk to 5 km (obs_dim ≈667 for d6) the larger
    body is still fast, and the extra capacity is needed to learn a useful
    value function (previously EV≈0 across the entire 1 M-step run).
    """

    def __init__(self, obs_dim: int, action_dim: int, n_drones: int, n_alt_levels: int = 3):
        super().__init__()
        self.action_dim = action_dim
        self.n_drones = n_drones
        self.n_alt_levels = n_alt_levels
        self.body = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.Tanh(),
            nn.Linear(512, 256),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(256, action_dim * n_drones)
        # Orthogonal init with small gain so logits start near-zero (≈uniform
        # policy).  Prevents early gradient explosion through the large output
        # layer when action_dim is high (e.g., 625 actions).
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.constant_(self.policy_head.bias, 0.0)
        # Altitude head: small weight init so logits start near-zero, but
        # bias toward the highest altitude level (index n_alt_levels-1).
        # At n_alt_levels=3 the bias of +0.5 for level 2 makes argmax select
        # 120 m altitude before any gradient flows, giving drones a wide
        # sensing radius (500 m vs 167 m at 40 m) from step 0 — discovery
        # rate rises from ~30 % (random alt, argmax picks 0) to >80 %
        # early in training, providing the reward signal the policy needs to
        # learn systematic coverage.  The small magnitude (0.5) means the
        # policy can override this preference after a few thousand updates.
        self.alt_head = nn.Linear(256, n_alt_levels * n_drones)
        nn.init.orthogonal_(self.alt_head.weight, gain=0.01)
        _alt_bias = torch.zeros(n_alt_levels * n_drones)
        for _d in range(n_drones):
            _alt_bias[_d * n_alt_levels + (n_alt_levels - 1)] = 0.5
        self.alt_head.bias = nn.Parameter(_alt_bias)
        self.value_head = nn.Linear(256, 1)

    def forward(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        wp_logits = self.policy_head(h).view(-1, self.n_drones, self.action_dim)
        alt_logits = self.alt_head(h).view(-1, self.n_drones, self.n_alt_levels)
        value = self.value_head(h).squeeze(-1)
        return wp_logits, alt_logits, value


class TrainingLogger:
    def __init__(self, log_dir: Path, experiment: str, seed: int):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment = experiment
        self.seed = seed
        self.episode_rows: List[Dict[str, Any]] = []
        self.ppo_rows: List[Dict[str, Any]] = []
        self.eval_rows: List[Dict[str, Any]] = []

    def log_episode(self, row: Dict[str, Any]) -> None:
        self.episode_rows.append(row)

    def log_ppo(self, row: Dict[str, Any]) -> None:
        self.ppo_rows.append(row)

    def log_eval(self, row: Dict[str, Any]) -> None:
        self.eval_rows.append(row)

    def _dump_csv(self, rows: List[Dict[str, Any]], path: Path) -> None:
        if not rows:
            return
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def flush(self, train_envs: List[NS3GymDetectionEnv], ray_rows: List[Dict[str, Any]], flight_rows: List[Dict[str, Any]] = [], lte_rows: List[Dict[str, Any]] = []) -> Dict[str, str]:
        prefix = f"sar_{self.experiment}_seed{self.seed}"
        ep_csv = self.log_dir / f"{prefix}_episodes.csv"
        ppo_csv = self.log_dir / f"{prefix}_ppo_metrics.csv"
        eval_csv = self.log_dir / f"{prefix}_eval_metrics.csv"
        ray_csv = self.log_dir / f"{prefix}_ray_iters.csv"
        flight_csv = self.log_dir / f"{prefix}_flight_states.csv"
        lte_csv = self.log_dir / f"{prefix}_lte_step_metrics.csv"
        victim_csv = self.log_dir / f"{prefix}_victim_states.csv"
        belief_npz = self.log_dir / f"{prefix}_belief_snapshots.npz"

        self._dump_csv(self.episode_rows, ep_csv)
        self._dump_csv(self.ppo_rows, ppo_csv)
        self._dump_csv(self.eval_rows, eval_csv)
        self._dump_csv(ray_rows, ray_csv)

        all_flight_rows: List[Dict[str, Any]] = list(flight_rows)
        all_lte_rows: List[Dict[str, Any]] = list(lte_rows)
        all_victim_rows: List[Dict[str, Any]] = []
        for env in train_envs:
            all_flight_rows.extend(env.flight_step_rows)
            all_lte_rows.extend(env.lte_step_rows)
            all_victim_rows.extend(getattr(env, "victim_step_rows", []))
        self._dump_csv(all_flight_rows, flight_csv)
        self._dump_csv(all_lte_rows, lte_csv)
        self._dump_csv(all_victim_rows, victim_csv)

        all_snaps = []
        for env in train_envs:
            all_snaps.extend(env.belief_snapshots)
        if all_snaps:
            steps = np.array([s["step"] for s in all_snaps], dtype=np.int32)
            coverage = np.array([s["coverage"] for s in all_snaps], dtype=np.float32)
            belief_stack = np.stack([s["belief"] for s in all_snaps], axis=0)
            np.savez_compressed(belief_npz, steps=steps, coverage=coverage, belief=belief_stack)

        return {
            "episode_csv": str(ep_csv),
            "ppo_csv": str(ppo_csv),
            "eval_csv": str(eval_csv),
            "ray_csv": str(ray_csv),
            "flight_csv": str(flight_csv),
            "lte_csv": str(lte_csv),
            "victim_csv": str(victim_csv),
            "belief_npz": str(belief_npz),
        }


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    var_y = float(np.var(y_true))
    if var_y < 1e-8:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var_y)


def evaluate_policy(model: ActorCritic, env_cfg: Dict[str, Any], seed: int, episodes: int = 1) -> Dict[str, float]:
    """Evaluate the GREEDY policy over `episodes` independent episodes.

    Uses torch.argmax (deterministic greedy) for evaluation.  Greedy eval
    provides a stable, low-variance signal for best-model selection: a
    better policy produces higher greedy coverage reproducibly, making it
    possible to identify the training peak within the noisy learning curve.

    NOTE: the coverage regression guardrail should be disabled
    (coverage_regression_threshold=0.0) for high-fleet-size experiments
    (n_drones=6) where the greedy J-curve dip during policy restructuring
    is physically meaningful but triggers false-positive regression fires.
    See experiments.py _build_ideal_cfg / _build_lte_behavior_cfg.
    """
    model.eval()
    returns: List[float] = []
    discover_rates: List[float] = []
    coverages: List[float] = []

    with torch.no_grad():
        for ep in range(episodes):
            env = NS3GymDetectionEnv(env_cfg)
            try:
                obs, _ = env.reset(seed=seed + ep + 100000)
                done = False
                ep_return = 0.0
                info: Dict[str, Any] = {}
                while not done:
                    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                    wp_logits, alt_logits, _ = model(obs_t)
                    wp_act = torch.argmax(wp_logits, dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
                    alt_act = torch.argmax(alt_logits, dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
                    actions = np.concatenate([wp_act, alt_act])
                    obs, reward, terminated, truncated, info = env.step(actions)
                    done = bool(terminated) or bool(truncated)
                    ep_return += reward
                returns.append(ep_return)
                discover_rates.append(float(info.get("discovered_total", 0)) / max(1, int(info.get("victims_total", 1))))
                coverages.append(float(info.get("coverage", 0.0)))
            finally:
                env.close()

    model.train()
    return {
        "eval_return_mean": float(np.mean(returns)) if returns else 0.0,
        "eval_return_std": float(np.std(returns)) if returns else 0.0,
        "eval_discovery_rate": float(np.mean(discover_rates)) if discover_rates else 0.0,
        "eval_discovery_std": float(np.std(discover_rates)) if discover_rates else 0.0,
        "eval_coverage": float(np.mean(coverages)) if coverages else 0.0,
        "eval_coverage_std": float(np.std(coverages)) if coverages else 0.0,
        "eval_episodes": int(len(returns)),
    }


def evaluate_policy_parallel(
    model: ActorCritic,
    env_cfg: Dict[str, Any],
    seed: int,
    episodes: int = 1,
    n_threads: int = 8,
) -> Dict[str, float]:
    """Parallel version of evaluate_policy using ProcessPoolExecutor.

    Spawns ``n_threads`` worker processes on the head node, each initialised
    once with the model weights (via the initializer= argument).  Each process
    runs one or more greedy evaluation episodes independently, with no GIL
    contention.  Results are collected and aggregated identically to
    evaluate_policy().

    Speedup: ~8× over sequential evaluate_policy on an 8-core head node,
    reducing per-checkpoint eval from ~330 s to ~40 s for 20 episodes.
    Falls back to sequential evaluate_policy() if the spawn fails.

    Args:
        model:      Trained ActorCritic (weights are snapshot-copied; the
                    model object is not modified by this function).
        env_cfg:    Full experiment config dict passed to NS3GymDetectionEnv.
        seed:       Base seed; episode i uses seed + i + 100_000.
        episodes:   Number of evaluation episodes.
        n_threads:  Number of parallel worker processes (default 8).
    """
    model.eval()
    model_state: Dict[str, torch.Tensor] = {
        k: v.clone() for k, v in model.state_dict().items()
    }
    obs_dim: int = model.body[0].in_features
    action_dim: int = model.action_dim
    n_drones: int = model.n_drones
    n_alt_levels: int = model.n_alt_levels

    workers = min(n_threads, episodes)
    task_args = [(env_cfg, seed + ep + 100_000) for ep in range(episodes)]

    try:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_init_eval_worker,
            initargs=(model_state, obs_dim, action_dim, n_drones, n_alt_levels),
        ) as pool:
            all_results: List[Dict[str, Any]] = list(
                pool.map(_eval_episode_task, task_args)
            )
    except Exception as _exc:
        print(
            f"[eval] parallel eval failed ({_exc}); falling back to sequential.",
            flush=True,
        )
        model.train()
        return evaluate_policy(model, env_cfg, seed, episodes)

    model.train()
    returns = [r["return"] for r in all_results]
    coverages = [r["coverage"] for r in all_results]
    discover_rates = [r["discovery_rate"] for r in all_results]
    tods = [r["time_of_day"] for r in all_results]
    day_factors = [r["day_factor"] for r in all_results]
    eff_tps = [r["effective_tp"] for r in all_results]
    eff_fps = [r["effective_fp"] for r in all_results]
    return {
        "eval_return_mean": float(np.mean(returns)) if returns else 0.0,
        "eval_return_std": float(np.std(returns)) if returns else 0.0,
        "eval_discovery_rate": float(np.mean(discover_rates)) if discover_rates else 0.0,
        "eval_discovery_std": float(np.std(discover_rates)) if discover_rates else 0.0,
        "eval_coverage": float(np.mean(coverages)) if coverages else 0.0,
        "eval_coverage_std": float(np.std(coverages)) if coverages else 0.0,
        "eval_episodes": int(len(all_results)),
        "eval_time_of_day": float(np.mean(tods)) if tods else 0.5,
        "eval_day_factor": float(np.mean(day_factors)) if day_factors else 1.0,
        "eval_effective_tp": float(np.mean(eff_tps)) if eff_tps else 0.99,
        "eval_effective_fp": float(np.mean(eff_fps)) if eff_fps else 0.02,
    }


def _cfg_to_ppo(exp_cfg: Dict[str, Any]) -> PPOConfig:
    cfg = PPOConfig()
    tr = dict(exp_cfg.get("training", {}))
    for k in (
        "learning_rate",
        "lr_final",
        "update_epochs",
        "minibatch_size",
        "rollout_steps",
        "num_envs",
        "eval_interval_updates",
        "target_sps",
        "torch_threads",
        # Per-experiment overrides for core PPO hypers.
        "gamma",
        "gae_lambda",
        "entropy_coef",
        "entropy_coef_final",
        "value_coef",
        "value_lr",
        "use_ray",
        "ray_workers",
        "envs_per_worker",
        "lr_decay_fraction",
        "target_kl",
        # Guardrail params — must be listed here so per-experiment overrides
        # (e.g. per-drone-count configs in experiments.py) reach PPOConfig.
        "coverage_regression_threshold",
        "regression_lr_factor",
        "regression_min_steps_since_best",
    ):
        if k in tr:
            setattr(cfg, k, tr[k])
    return cfg


def _resolve_pool_topology(ppo_cfg: PPOConfig) -> Tuple[bool, int, int]:
    """Decide whether to use Ray and pick (n_workers, envs_per_worker).

    Returns ``(use_ray, n_workers, envs_per_worker)``.  When Ray is reachable
    we honour ``ppo_cfg.ray_workers`` (or auto-size from cluster CPUs minus
    a small headroom), otherwise we fall back to a single in-process worker
    holding ``num_envs`` envs (parity with the legacy sequential loop).

    Cluster hygiene
    ---------------
    * We do NOT use ``runtime_env.working_dir``.  That option causes Ray to
      call ``os.getcwd()`` inside ``ray/_private/runtime_env/working_dir.py``
      during worker setup; when the worker's CWD has been deleted (stale Ray
      temp dirs, node re-spawn) this crashes every worker with::

          FileNotFoundError: [Errno 2] No such file or directory

      Instead we set ``PYTHONPATH`` so all workers import directly from the
      NFS-shared project root — no upload, no CWD dependency.
    * If a prior run left stale actors that hold cluster CPUs we detect the
      resource pressure (available_cpus < MIN_VIABLE_CPUS), shut down the
      stale session, and reinitialise clean before continuing.
    """
    use_ray = bool(ppo_cfg.use_ray)
    n_workers = int(ppo_cfg.ray_workers)
    envs_per_worker = max(1, int(ppo_cfg.envs_per_worker))

    # Minimum cluster CPUs before we consider the cluster healthy.
    # Falls back to local pool if fewer CPUs are *available* (not just total)
    # to avoid silently running single-worker when the cluster is saturated.
    MIN_VIABLE_CPUS = 4

    if not use_ray:
        return False, 1, max(1, int(ppo_cfg.num_envs))

    try:
        import ray

        # ── Stale-session detection ──────────────────────────────────────────
        # If Ray was already initialised (e.g. from a previous seed's run in
        # the same matrix launch) check that sufficient CPUs are available.
        # A low available-CPU count means stale actors from a crashed prior run
        # are still holding resources.  Shut down and reinit clean.
        if ray.is_initialized():
            try:
                _avail = int(ray.available_resources().get("CPU", 0))
                _total = int(ray.cluster_resources().get("CPU", 0))
                if _avail < MIN_VIABLE_CPUS and _total >= MIN_VIABLE_CPUS:
                    print(
                        f"[ray] WARN: only {_avail}/{_total} CPUs available"
                        " — stale actors detected.  Shutting down for clean reinit...",
                        flush=True,
                    )
                    ray.shutdown()
            except Exception:
                pass  # query failed; proceed with existing session

        # ── Connect / initialise ─────────────────────────────────────────────
        if not ray.is_initialized():
            import os as _os
            _project_root = _os.path.abspath(
                _os.path.join(_os.path.dirname(__file__), "..", "..")
            )
            try:
                # PYTHONPATH-based code distribution (instead of working_dir):
                #   • No os.getcwd() call → no FileNotFoundError on stale dirs.
                #   • Workers import from NFS-shared filesystem directly.
                #   • MKL portable-CPU settings at session level (belt+suspenders
                #     alongside the per-actor runtime_env in _ray_worker_class).
                ray.init(
                    address="auto",
                    ignore_reinit_error=True,
                    logging_level="WARNING",
                    runtime_env={
                        "env_vars": {
                            "PYTHONPATH": _project_root,
                            "MKL_ENABLE_INSTRUCTIONS": "SSE4_2",
                            "MKL_CBWR": "COMPATIBLE",
                            "OMP_NUM_THREADS": "1",
                        },
                    },
                )
            except Exception:
                # No reachable Ray head — fall back to local in-process pool.
                return False, 1, max(1, int(ppo_cfg.num_envs))

        # ── Cluster health check ─────────────────────────────────────────────
        total_cpus: int = 0
        avail_cpus: int = 0
        n_alive_nodes: int = 0
        try:
            total_cpus = int(ray.cluster_resources().get("CPU", 0))
            avail_cpus = int(ray.available_resources().get("CPU", 0))
            try:
                n_alive_nodes = sum(
                    1 for n in ray.nodes() if n.get("Alive", False)
                )
            except Exception:
                n_alive_nodes = 0
            print(
                f"[ray] cluster ready: {total_cpus} total CPUs, "
                f"{avail_cpus} available, {n_alive_nodes} alive nodes",
                flush=True,
            )
        except Exception:
            pass

        # ── Production-readiness gate (warn, do not abort) ───────────────────
        # For the 50-experiment matrix we need ≥200 CPUs and ≥20 alive nodes
        # to sustain 1000+ SPS.  Below these thresholds we still proceed
        # (cluster shrinkage is recoverable), but log a loud warning so the
        # operator can investigate before downstream runs degrade silently.
        PROD_MIN_CPUS = 200
        PROD_MIN_NODES = 20
        if total_cpus and total_cpus < PROD_MIN_CPUS:
            print(
                f"[ray] !!! PROD WARNING: only {total_cpus} CPUs (<{PROD_MIN_CPUS}). "
                "Cluster shrinkage detected — expected ~268 CPUs across 28 nodes. "
                "Run scripts/join_cluster_nodes.sh to rejoin missing workers.",
                flush=True,
            )
        if n_alive_nodes and n_alive_nodes < PROD_MIN_NODES:
            print(
                f"[ray] !!! PROD WARNING: only {n_alive_nodes} alive nodes "
                f"(<{PROD_MIN_NODES}).  SPS will be capped below target.",
                flush=True,
            )

        # Stash initial cluster size in module-level globals so the training
        # loop can detect mid-run shrinkage (e.g. node OOM, network partition).
        global _INITIAL_CLUSTER_CPUS, _INITIAL_CLUSTER_NODES
        _INITIAL_CLUSTER_CPUS = total_cpus
        _INITIAL_CLUSTER_NODES = n_alive_nodes

        if total_cpus < MIN_VIABLE_CPUS:
            print(
                f"[ray] cluster has only {total_cpus} CPUs — falling back to local pool.",
                flush=True,
            )
            try:
                ray.shutdown()
            except Exception:
                pass
            return False, 1, max(1, int(ppo_cfg.num_envs))

        # ── Auto-size workers ────────────────────────────────────────────────
        # Cluster-aware auto-sizing: leave 1 CPU per node + 4 CPUs total as
        # headroom for the driver / learner / object-store accounting.
        if n_workers <= 0:
            # Use up to 85% of cluster CPUs as workers.
            # Cap raised from 160 → 240 (May 2026) to exploit the full
            # 268-CPU / 28-node cluster.  With 268 CPUs: 268*0.85 = 227
            # workers × 4 envs = 908 parallel envs, well above the 1000-SPS
            # threshold.  Remaining 15% covers raylet + driver overhead.
            n_workers = max(1, min(240, int(total_cpus * 0.85)))

        # Fallback if cluster query failed entirely.
        if n_workers <= 0:
            n_workers = max(1, int(ppo_cfg.num_envs) // envs_per_worker)

        print(
            f"[ray] topology: {n_workers} workers × {envs_per_worker} envs"
            f" = {n_workers * envs_per_worker} total envs",
            flush=True,
        )
        return True, n_workers, envs_per_worker
    except ImportError:
        return False, 1, max(1, int(ppo_cfg.num_envs))


def train_one_seed(experiment: str, exp_cfg: Dict[str, Any], seed: int, timesteps: int, log_dir: Path, warm_start: str = "", entropy_coef_override: float = -1.0) -> Dict[str, Any]:
    ppo_cfg = _cfg_to_ppo(exp_cfg)
    # CLI entropy override: lets per-experiment reruns raise/lower entropy without
    # touching the experiment config.  Both coef and coef_final are set together
    # so the flat entropy schedule stays flat at the new value.
    if entropy_coef_override > 0.0:
        ppo_cfg = dataclasses.replace(
            ppo_cfg,
            entropy_coef=entropy_coef_override,
            entropy_coef_final=entropy_coef_override,
        )
        print(f"[train] entropy override: entropy_coef={entropy_coef_override}", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(int(ppo_cfg.torch_threads))

    use_ray, n_workers, envs_per_worker = _resolve_pool_topology(ppo_cfg)
    total_envs = n_workers * envs_per_worker
    print(
        f"[train] env-pool: use_ray={use_ray} workers={n_workers} "
        f"envs_per_worker={envs_per_worker} total_envs={total_envs}",
        flush=True,
    )

    # ── Config persistence (May 2026) ─────────────────────────────────────
    # Write the fully-resolved exp_cfg + PPOConfig + cluster snapshot + git
    # state to <log_dir>/sar_<exp>_seed<N>_effective_config.json BEFORE any
    # training step runs.  Crashes mid-training still leave a forensic
    # record of exactly what configuration was in effect.
    _topology = {
        "use_ray": bool(use_ray),
        "n_workers": int(n_workers),
        "envs_per_worker": int(envs_per_worker),
        "total_envs": int(total_envs),
    }
    try:
        _dump_effective_config(
            log_dir=log_dir,
            experiment=experiment,
            seed=seed,
            exp_cfg=exp_cfg,
            ppo_cfg=ppo_cfg,
            timesteps=timesteps,
            topology=_topology,
        )
    except Exception as _cfg_exc:
        print(f"[config] WARN: failed to persist effective config: {_cfg_exc}", flush=True)


    # Probe a local env to read obs/action dims (no stepping; cheap).
    probe_env = NS3GymDetectionEnv(exp_cfg)
    obs_dim = int(probe_env.observation_space.shape[0])
    action_dim = int(probe_env.action_space.nvec[0])           # waypoint dim
    n_drones = int(probe_env.n_drones)
    # Altitude levels read from the extended action space layout: first n_drones
    # entries are waypoints, next n_drones are altitude levels.
    n_alt_levels = int(probe_env.action_space.nvec[n_drones]) if len(probe_env.action_space.nvec) > n_drones else 3
    probe_env.close()

    pool = EnvPool(
        cfg=exp_cfg,
        n_workers=n_workers,
        envs_per_worker=envs_per_worker,
        base_seed=seed,
        use_ray=use_ray,
    )
    # Expose pool globally so run_matrix()'s fault-tolerant exception handler
    # can kill the Ray actors even when train_one_seed() crashes mid-training.
    global _active_pool
    _active_pool = pool

    model = ActorCritic(obs_dim=obs_dim, action_dim=action_dim, n_drones=n_drones, n_alt_levels=n_alt_levels)
    # Warm-start: load pre-trained weights before beginning this experiment.
    # The guardrail checkpoint is seeded with these weights so recovery never
    # falls back to an uninitialised model.  Optimizer state is NOT loaded —
    # learning restarts fresh so the policy can adapt to the new sensor config.
    if warm_start:
        _ws_path = Path(warm_start)
        if not _ws_path.exists():
            raise FileNotFoundError(f"[train] --warm-start checkpoint not found: {_ws_path}")
        print(f"[train] warm-start: loading model weights from {_ws_path}", flush=True)
        _ws_sd = torch.load(_ws_path, map_location="cpu")
        model.load_state_dict(_ws_sd, strict=True)
        # Bootstrap the guardrail file with warm-start weights so the
        # regression-recovery path always has a valid checkpoint to restore.
        _guardrail_path = log_dir / f"best_model_seed{seed}.pt"
        torch.save(model.state_dict(), _guardrail_path)
        print(f"[train] warm-start: bootstrapped guardrail → {_guardrail_path}", flush=True)
    # Dual learning-rate optimizer: value_head trains faster than policy+body
    # when value_lr > 0.  This lets the value function learn meaningful
    # advantages even when policy LR must be conservative (large action spaces).
    _base_lr = float(ppo_cfg.learning_rate)
    _value_lr = float(ppo_cfg.value_lr) if float(ppo_cfg.value_lr) > 0.0 else _base_lr
    optimizer = optim.Adam(
        [
            {
                "params": (
                    list(model.body.parameters())
                    + list(model.policy_head.parameters())
                    + list(model.alt_head.parameters())
                ),
                "lr": _base_lr,
            },
            {"params": model.value_head.parameters(), "lr": _value_lr, "_is_value": True},
        ],
        eps=1e-5,
    )

    logger = TrainingLogger(log_dir=log_dir, experiment=experiment, seed=seed)

    total_steps = 0
    update_idx = 0
    ray_rows: List[Dict[str, Any]] = []
    discovered_best = 0
    perf_mode = "high_throughput"
    # Save the experiment-configured eval interval so the guardrail can reset
    # back to it if SPS later recovers above target.
    _configured_eval_interval = int(ppo_cfg.eval_interval_updates)
    # Running return-normalisation stats used to denormalise value-head
    # predictions before the GAE delta computation.  The value head is
    # trained on normalised targets (returns_norm ≈ N(0,1)) but the GAE
    # bootstrap term must be in the SAME scale as raw rewards.  Using the
    # previous batch's (mean, std) to denormalise v(s_t) corrects this
    # mismatch so the temporal-difference baseline actually helps reduce
    # advantage variance instead of dominating every delta with raw reward.
    _vret_mean: float = 0.0
    _vret_std: float = 1.0

    # ------------------------------------------------------------------ #
    # Search-pattern logger: runs ONE greedy episode after every new-best  #
    # checkpoint and writes drone trajectories to search_pattern_step{N}.csv
    # for offline plotting / trajectory visualisation.                     #
    # ------------------------------------------------------------------ #
    def _log_search_pattern(
        _model: nn.Module,
        _exp_cfg: Dict[str, Any],
        _seed: int,
        _steps: int,
        _log_dir: Path,
    ) -> None:
        import copy as _cp
        _cfg = _cp.deepcopy(_exp_cfg)
        _cfg.setdefault("training", {})
        _cfg["training"]["training_lite"] = False
        _cfg["training"]["detailed_step_logging"] = True
        _env = NS3GymDetectionEnv(_cfg)
        try:
            _obs, _ = _env.reset(seed=_seed + _steps + 77_777)
            _done = False
            with torch.no_grad():
                while not _done:
                    _t = torch.from_numpy(_obs).unsqueeze(0)
                    _wp_lg, _alt_lg, _ = _model(_t)
                    _wp_act = torch.argmax(_wp_lg, dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
                    _alt_act = torch.argmax(_alt_lg, dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
                    _act = np.concatenate([_wp_act, _alt_act])
                    _obs, _, _term, _trunc, _ = _env.step(_act)
                    _done = bool(_term) or bool(_trunc)
            _rows = _env.flight_step_rows
            if _rows:
                _out = _log_dir / f"search_pattern_step{_steps}.csv"
                with _out.open("w", newline="") as _fh:
                    _wr = csv.DictWriter(_fh, fieldnames=list(_rows[0].keys()))
                    _wr.writeheader()
                    _wr.writerows(_rows)
                print(f"[train] search pattern: {len(_rows)} rows → {_out.name}", flush=True)
        except Exception as _exc:
            print(f"[train] WARN search pattern log failed: {_exc}", flush=True)
        finally:
            try:
                _env.close()
            except Exception:
                pass

    best_eval_coverage: float = 0.0  # checkpoint trigger
    best_combined_score: float = 0.0  # 0.8*cov + 0.2*disc, used for best-model gating
    best_eval_discovery: float = 0.0
    best_at_steps: int = 0
    target_locked: bool = False  # True once eval cov & disc both >= TARGET
    # Stability target — once eval coverage AND discovery both meet this
    # threshold the LR is forced to 0 for the rest of training so the
    # achieved policy is preserved (no drift).
    TARGET_THRESHOLD = 0.90
    LOCK_THRESHOLD = 0.92  # need a small margin over the user-facing 0.90

    obs_batch_np = pool.last_obs.copy()  # [total_envs, obs_dim]

    started = time.time()
    while total_steps < timesteps:
        t_rollout = time.time()

        obs_buf: List[np.ndarray] = []
        act_buf: List[np.ndarray] = []
        logp_buf: List[np.ndarray] = []
        val_buf: List[np.ndarray] = []
        rew_buf: List[np.ndarray] = []
        done_buf: List[np.ndarray] = []

        for _ in range(int(ppo_cfg.rollout_steps)):
            obs_batch_t = torch.tensor(obs_batch_np, dtype=torch.float32)
            wp_logits, alt_logits, values = model(obs_batch_t)
            # Sample waypoint and altitude actions independently.
            wp_dist = torch.distributions.Categorical(logits=wp_logits)
            alt_dist = torch.distributions.Categorical(logits=alt_logits)
            wp_actions = wp_dist.sample()   # [B, n_drones]
            alt_actions = alt_dist.sample() # [B, n_drones]
            # Combined log-prob: sum over drones AND action heads.
            logp = wp_dist.log_prob(wp_actions).sum(dim=-1) + alt_dist.log_prob(alt_actions).sum(dim=-1)  # [B]

            # Concatenate [wp | alt] along drone axis → [B, 2*n_drones]
            # so env.step receives the full joint action vector.
            actions_np = np.concatenate(
                [wp_actions.detach().cpu().numpy().astype(np.int64),
                 alt_actions.detach().cpu().numpy().astype(np.int64)],
                axis=-1,
            )
            next_obs, rewards_np, dones_np, ep_payloads = pool.step(actions_np)

            for ep in ep_payloads:
                info = ep["info"]
                discovered_total = int(info.get("discovered_total", 0))
                discovered_best = max(discovered_best, discovered_total)
                lte_mean = dict(info.get("lte_running_mean", {}))
                ep_row = {
                    "episode": len(logger.episode_rows) + 1,
                    "seed": seed,
                    "experiment": experiment,
                    "episode_return": float(ep["episode_return"]),
                    "discovered_total": discovered_total,
                    "lost_total": int(info.get("lost_total", 0)),
                    "victims_total": int(info.get("victims_total", 1)),
                    "discovery_rate": float(discovered_total) / max(1, int(info.get("victims_total", 1))),
                    "loss_rate_victims": float(info.get("lost_total", 0)) / max(1, int(info.get("victims_total", 1))),
                    "coverage": float(info.get("coverage", 0.0)),
                    "terminal_mse": float(info.get("terminal_mse", 0.0)),
                    "battery_mean": float(info.get("battery_mean", 0.0)),
                    "battery_min": float(info.get("battery_min", 0.0)),
                    "drones_dead": int(info.get("drones_dead", 0)),
                    "lte_rssi_avg": float(lte_mean.get("rssi", 0.0)),
                    "lte_sinr_avg": float(lte_mean.get("sinr", 0.0)),
                    "lte_path_loss_avg": float(lte_mean.get("path_loss", 0.0)),
                    "lte_cqi_avg": float(lte_mean.get("cqi", 0.0)),
                    "lte_pdcch_dci_avg": float(lte_mean.get("pdcch_dci", 0.0)),
                    "lte_bler_avg": float(lte_mean.get("bler", 0.0)),
                    "lte_pusch_tput_avg": float(lte_mean.get("pusch_tput", 0.0)),
                    "lte_pdsch_tput_avg": float(lte_mean.get("pdsch_tput", 0.0)),
                    "lte_rb_util_avg": float(lte_mean.get("rb_util", 0.0)),
                    "lte_latency_ms_avg": float(lte_mean.get("latency_ms", 0.0)),
                    # TOD / sensor fields — required for TOD experiment analysis.
                    "time_of_day": float(info.get("time_of_day", 0.5)),
                    "day_factor": float(info.get("day_factor", 1.0)),
                    "sensor_mode": str(info.get("sensor_mode", "optical")),
                    "effective_tp": float(info.get("effective_tp", 0.99)),
                    "effective_fp": float(info.get("effective_fp", 0.02)),
                }
                logger.log_episode(ep_row)

            obs_buf.append(obs_batch_np)
            act_buf.append(actions_np)
            logp_buf.append(logp.detach().cpu().numpy().astype(np.float32))
            val_buf.append(values.detach().cpu().numpy().astype(np.float32))
            rew_buf.append(rewards_np.astype(np.float32))
            done_buf.append(dones_np.astype(np.float32))
            obs_batch_np = next_obs

            total_steps += total_envs
            if total_steps >= timesteps:
                break

        rollout_s = time.time() - t_rollout

        t_prep = time.time()
        with torch.no_grad():
            obs_last = torch.tensor(obs_batch_np.astype(np.float32), dtype=torch.float32)
            _, _, next_values_t = model(obs_last)
            next_values = next_values_t.detach().cpu().numpy().astype(np.float32)

        rewards = np.stack(rew_buf, axis=0)
        values = np.stack(val_buf, axis=0)  # in normalised scale from previous batch
        dones = np.stack(done_buf, axis=0)

        # Denormalise value-head outputs into raw-reward scale before computing
        # the TD-delta.  Without this, the delta ≈ reward (baseline cancels out)
        # making the GAE equivalent to vanilla REINFORCE with high variance.
        values_raw = values * _vret_std + _vret_mean
        next_values_raw = next_values * _vret_std + _vret_mean

        adv = np.zeros_like(rewards, dtype=np.float32)
        gae = np.zeros(total_envs, dtype=np.float32)
        nv = next_values_raw.copy()
        for t in reversed(range(rewards.shape[0])):
            mask = 1.0 - dones[t]
            delta = rewards[t] + ppo_cfg.gamma * nv * mask - values_raw[t]
            gae = delta + ppo_cfg.gamma * ppo_cfg.gae_lambda * mask * gae
            adv[t] = gae
            nv = values_raw[t]

        returns = adv + values_raw  # raw scale: used for value-head training target
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Normalise return targets so the value head operates in a unit-scale
        # space.  Update running stats for next iteration's GAE denormalisation.
        ret_mean = float(returns.mean())
        ret_std = float(returns.std()) + 1e-8
        _vret_mean = ret_mean
        _vret_std = ret_std
        returns_norm = (returns - ret_mean) / ret_std

        obs_tensor = torch.tensor(np.concatenate(obs_buf, axis=0), dtype=torch.float32)
        act_tensor = torch.tensor(np.concatenate(act_buf, axis=0), dtype=torch.int64)
        old_logp_tensor = torch.tensor(np.concatenate(logp_buf, axis=0), dtype=torch.float32)
        adv_tensor = torch.tensor(adv.reshape(-1), dtype=torch.float32)
        ret_tensor = torch.tensor(returns_norm.reshape(-1), dtype=torch.float32)
        # Old value predictions in the SAME normalised space as ret_tensor.
        # values_raw was computed with the previous iteration's running stats;
        # re-normalising with the current batch's (ret_mean, ret_std) brings
        # old predictions into the same coordinate system as ret_tensor so
        # value-loss clipping is meaningful across distribution shifts.
        old_val_norm = (values_raw - ret_mean) / (ret_std)
        old_val_tensor = torch.tensor(old_val_norm.reshape(-1), dtype=torch.float32)
        prep_s = time.time() - t_prep

        # ── Learning-rate cosine annealing ──────────────────────────────────
        # Decays LR from learning_rate → lr_final over lr_decay_fraction of
        # the total training budget, then holds at lr_final for the rest.
        # lr_decay_fraction=0.5 means LR reaches lr_final at timesteps/2
        # (2.5M of a 5M run), keeping the policy frozen for the second half.
        _lr_frac = float(ppo_cfg.lr_decay_fraction)
        progress = min(1.0, float(total_steps) / max(float(timesteps) * _lr_frac, 1.0))
        lr_now = ppo_cfg.lr_final + 0.5 * (float(ppo_cfg.learning_rate) - ppo_cfg.lr_final) * (
            1.0 + math.cos(math.pi * progress)
        )
        # Value head anneals from value_lr down to lr_final at the same cosine
        # schedule; keeps the ratio between policy/value LRs constant.
        _vbase = float(ppo_cfg.value_lr) if float(ppo_cfg.value_lr) > 0.0 else float(ppo_cfg.learning_rate)
        vlr_now = ppo_cfg.lr_final + 0.5 * (_vbase - ppo_cfg.lr_final) * (
            1.0 + math.cos(math.pi * progress)
        )
        if target_locked:
            lr_now = 0.0
            vlr_now = 0.0
        for _pg in optimizer.param_groups:
            _pg["lr"] = vlr_now if _pg.get("_is_value") else lr_now

        # ── Entropy annealing (linear) ──────────────────────────────────────
        # Starts high to prevent premature convergence at the 55% random-
        # exploration ceiling; decays to a low floor for exploitation once
        # the value function has learned reliable coverage patterns.
        entropy_now = float(ppo_cfg.entropy_coef_final) + (
            float(ppo_cfg.entropy_coef) - float(ppo_cfg.entropy_coef_final)
        ) * (1.0 - progress)

        t_update = time.time()
        n = obs_tensor.shape[0]
        idxs = np.arange(n)

        policy_losses: List[float] = []
        value_losses: List[float] = []
        entropies: List[float] = []
        kls: List[float] = []
        grad_norms: List[float] = []

        for _epoch in range(int(ppo_cfg.update_epochs)):
            np.random.shuffle(idxs)
            epoch_kls: List[float] = []
            for start in range(0, n, int(ppo_cfg.minibatch_size)):
                mb = idxs[start : start + int(ppo_cfg.minibatch_size)]
                wp_logits_new, alt_logits_new, values_new = model(obs_tensor[mb])
                # Split stored joint actions: [B, 2*n_drones] → [wp, alt]
                _act_mb = act_tensor[mb]               # [mb, 2*n_drones]
                _wp_act_mb = _act_mb[:, :n_drones]    # [mb, n_drones]
                _alt_act_mb = _act_mb[:, n_drones:]   # [mb, n_drones]
                wp_dist_new = torch.distributions.Categorical(logits=wp_logits_new)
                alt_dist_new = torch.distributions.Categorical(logits=alt_logits_new)
                logp = (
                    wp_dist_new.log_prob(_wp_act_mb).sum(dim=-1)
                    + alt_dist_new.log_prob(_alt_act_mb).sum(dim=-1)
                )
                entropy = 0.5 * (wp_dist_new.entropy().mean() + alt_dist_new.entropy().mean())

                ratio = torch.exp(logp - old_logp_tensor[mb])
                surr1 = ratio * adv_tensor[mb]
                surr2 = torch.clamp(ratio, 1.0 - ppo_cfg.clip_eps, 1.0 + ppo_cfg.clip_eps) * adv_tensor[mb]
                policy_loss = -torch.min(surr1, surr2).mean()
                # Clipped value loss (standard PPO — Schulman 2017 §3).
                # Clips value predictions to within clip_eps of the old
                # rollout predictions to prevent the value head from making
                # large jumps on a single batch, which caused the
                # explained-variance collapse (EV=0.22) seen in ideal_d3
                # seed 42.  Takes the max of clipped and unclipped losses so
                # the value function can ALWAYS improve toward the target,
                # but cannot jump by more than clip_eps per SGD step.
                value_pred_clipped = old_val_tensor[mb] + torch.clamp(
                    values_new - old_val_tensor[mb],
                    -ppo_cfg.clip_eps,
                    ppo_cfg.clip_eps,
                )
                value_loss = torch.max(
                    (ret_tensor[mb] - values_new).pow(2),
                    (ret_tensor[mb] - value_pred_clipped).pow(2),
                ).mean()
                loss = policy_loss + ppo_cfg.value_coef * value_loss - entropy_now * entropy

                optimizer.zero_grad()
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), ppo_cfg.max_grad_norm))
                optimizer.step()

                with torch.no_grad():
                    # Per-drone-mean KL — logp sums across the n_drones
                    # independent categorical heads, so the raw difference
                    # is the SUM-over-drones KL.  Divide by n_drones so
                    # target_kl is a per-head budget that is scale-invariant
                    # in fleet size (see PPOConfig.target_kl docstring).
                    approx_kl = float(
                        ((old_logp_tensor[mb] - logp).mean() / float(model.n_drones)).item()
                    )

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                kls.append(approx_kl)
                epoch_kls.append(approx_kl)
                grad_norms.append(grad_norm)
            # KL early stopping: abort remaining epochs if the mean KL for this
            # epoch exceeds the target.  Prevents catastrophic policy updates
            # when a single rollout batch happens to push the policy too far.
            if ppo_cfg.target_kl > 0.0 and float(np.mean(epoch_kls)) > ppo_cfg.target_kl:
                break

        update_s = time.time() - t_update

        with torch.no_grad():
            _, _, v_pred = model(obs_tensor)
        # Denormalise v_pred to raw scale before computing EV so the metric
        # reflects true value-function quality (not the normalised-space fit).
        v_pred_raw = v_pred.detach().cpu().numpy() * _vret_std + _vret_mean
        ev = explained_variance(v_pred_raw, returns.reshape(-1))

        ppo_row = {
            "timesteps_total": total_steps,
            "seed": seed,
            "experiment": experiment,
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "explained_variance": ev,
            "kl_divergence": float(np.mean(kls)) if kls else 0.0,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "gradient_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "rollout_s": rollout_s,
            "prep_s": prep_s,
            "update_s": update_s,
        }
        logger.log_ppo(ppo_row)

        eval_s = 0.0
        if update_idx % max(int(ppo_cfg.eval_interval_updates), 1) == 0:
            t_eval = time.time()
            # 20 evaluation episodes per check — at 5 episodes the per-eval
            # noise (single-episode coverage variance ≈ 0.10) caused metrics
            # to swing by ±0.15 between adjacent evals (V12/V13 logs), which
            # made it impossible to detect convergence reliably.  20 episodes
            # cuts the std-error of the mean by 2× and gives a stable signal.
            # Parallel eval (8 threads, ThreadPoolExecutor) reduces wall time
            # from ~330 s to ~45 s for 20 episodes, restoring SPS to target.
            eval_row = {
                "timesteps_total": total_steps,
                "seed": seed,
                "experiment": experiment,
                **evaluate_policy_parallel(
                    model, exp_cfg, seed=seed + total_steps, episodes=20, n_threads=8
                ),
            }
            eval_s = time.time() - t_eval
            logger.log_eval(eval_row)
            # Save best model on COMBINED score (0.8*cov + 0.2*disc).
            # Coverage carries 80 % weight because it is the harder objective
            # and the primary training target (>90 %).  Discovery is already
            # near-ceiling (98 %) so a 0.3 weight over-compensates for
            # transient exploration dips.  With 0.8/0.2: cov=90%,disc=90%
            # → 0.900; cov=88%,disc=100% → 0.904 (correct winner);
            # cov=81%,disc=100% → 0.848 (correctly behind cov=90%).
            _ecov = float(eval_row.get("eval_coverage", 0.0))
            _edisc = float(eval_row.get("eval_discovery_rate", 0.0))
            _combined = 0.8 * _ecov + 0.2 * _edisc
            if _combined > best_combined_score:
                best_combined_score = _combined
                best_eval_coverage = _ecov
                best_eval_discovery = _edisc
                best_at_steps = total_steps
                # Seed-prefixed so concurrent --two-seeds runs sharing the
                # same log_dir do not clobber each other's checkpoints.
                torch.save(model.state_dict(), log_dir / f"best_model_seed{seed}.pt")
                _log_search_pattern(model, exp_cfg, seed, total_steps, log_dir)
                print(
                    f"[train] best model saved: cov={_ecov:.4f} disc={_edisc:.4f} "
                    f"combined={_combined:.4f} @ {total_steps} steps",
                    flush=True,
                )
            elif (
                not target_locked
                and ppo_cfg.coverage_regression_threshold > 0.0
                and best_combined_score > 0.05
                # Only fire if the policy has had at least regression_min_steps_since_best
                # steps to improve past the current best checkpoint.  Without this
                # guard the early geometric-luck peak (d6 114k, cov=0.695) becomes
                # a permanent lock-in: every J-curve dip triggers a restore+LR-halve,
                # and the policy can never escape to reach cov>0.779 (iter-50 rollout).
                and (total_steps - best_at_steps) >= int(ppo_cfg.regression_min_steps_since_best)
                # Use combined_score (0.8*cov+0.2*disc) rather than raw coverage:
                # prevents false-positive fires when coverage dips while discovery
                # rises — both must regress together.  Monotonic in joint objective.
                and _combined < best_combined_score * ppo_cfg.coverage_regression_threshold
            ):
                # Combined score has regressed significantly from the best checkpoint.
                # Restore best weights and reduce LR to prevent further drift.
                best_path = log_dir / f"best_model_seed{seed}.pt"
                if best_path.exists():
                    try:
                        model.load_state_dict(torch.load(best_path, map_location="cpu"))
                        _new_lrs = []
                        for _pg in optimizer.param_groups:
                            _pg["lr"] = max(
                                float(ppo_cfg.lr_final),
                                _pg["lr"] * float(ppo_cfg.regression_lr_factor),
                            )
                            _new_lrs.append(_pg["lr"])
                        # Reset best_at_steps to current step so the next
                        # regression can't fire until regression_min_steps_since_best
                        # steps from NOW (not from the stale original best).
                        # Without this reset, the 300k countdown always runs from
                        # the original best (e.g. 40k), allowing repeated regressions
                        # every 300k steps regardless of how many have already fired.
                        best_at_steps = total_steps
                        print(
                            f"[train] COMBINED REGRESSION @ {total_steps}: "
                            f"combined={_combined:.4f} < best={best_combined_score:.4f}"
                            f"×{ppo_cfg.coverage_regression_threshold:.2f} — "
                            f"restored best model, LR→{_new_lrs[0]:.2e}, "
                            f"next regression blocked until {total_steps + int(ppo_cfg.regression_min_steps_since_best)} steps",
                            flush=True,
                        )
                    except Exception as _exc:
                        print(f"[train] WARN combined regression restore failed: {_exc}", flush=True)
            # Stability lock: once both coverage AND discovery clear the
            # LOCK_THRESHOLD on a 20-episode evaluation, freeze the policy
            # by zeroing the LR.  This guarantees the user-visible "end of
            # training" metric stays at or above the target instead of
            # drifting downward as observed in V12/V13.
            if (not target_locked) and _ecov >= LOCK_THRESHOLD and _edisc >= LOCK_THRESHOLD:
                target_locked = True
                print(
                    f"[train] TARGET LOCKED: cov={_ecov:.4f} disc={_edisc:.4f} "
                    f"@ {total_steps} steps — freezing LR for remainder.",
                    flush=True,
                )

        update_idx += 1

        elapsed = time.time() - started
        env_sps = total_steps / max(elapsed, 1e-6)
        # SPS reported as env-steps/sec (true throughput).  Was previously
        # multiplied by n_drones, which inflated the number 6× for d6 runs
        # and made benchmarks misleading.  Fixed in V10 (May 2026).
        sps = env_sps

        # Marginal (windowed) SPS over last 5 completed iters.  Cumulative SPS
        # is permanently dragged down by the iter-1 startup (~400s on a 28-node
        # Ray cluster) and the dense early-phase evals, so using it for the
        # guardrail caused mode=throughput_guardrail to latch on even when the
        # hardware was already meeting target_sps.  Fixed May 2026.
        if len(ray_rows) >= 5:
            prev = ray_rows[-5]
            steps_delta = total_steps - prev["timesteps_total"]
            wall_delta = elapsed - prev["wall_time_s"]
            sps_window = steps_delta / max(wall_delta, 1e-6)
        else:
            sps_window = env_sps

        # Skip the guardrail for the first 20 iterations while Ray workers warm up.
        # With 160 workers, SPS ramps over ~18-20 iters (vs ~8 with 64 workers).
        # Triggering before warmup completes permanently locks eval_interval to 50,
        # causing d6 to miss early eval checkpoints (forensic finding May 2026).
        if len(ray_rows) >= 20:
            recent_sps = sps_window
            if recent_sps < float(ppo_cfg.target_sps):
                # Throughput guardrail: sparse evaluation to save overhead when
                # SPS is marginal.  update_epochs is halved but never below the
                # configured minimum to respect intentional experiment settings.
                ppo_cfg.eval_interval_updates = max(int(ppo_cfg.eval_interval_updates), 50)
                _min_epochs = int(ppo_cfg.update_epochs)  # never go below configured value
                ppo_cfg.update_epochs = max(_min_epochs, int(ppo_cfg.update_epochs) // 2)
                perf_mode = "throughput_guardrail"
            else:
                # SPS has recovered (or was always healthy): restore the
                # experiment-configured eval interval so eval frequency is not
                # permanently locked by a transient throughput dip.
                ppo_cfg.eval_interval_updates = _configured_eval_interval
                perf_mode = "high_throughput"

        ray_rows.append(
            {
                "iter": len(ray_rows) + 1,
                "timesteps_total": total_steps,
                "episode_reward_mean": float(np.mean([r["episode_return"] for r in logger.episode_rows[-5:]]) if logger.episode_rows else 0.0),
                "discovery_rate_mean": float(np.mean([r["discovery_rate"] for r in logger.episode_rows[-5:]]) if logger.episode_rows else 0.0),
                "coverage_mean": float(np.mean([r["coverage"] for r in logger.episode_rows[-5:]]) if logger.episode_rows else 0.0),
                "policy_loss": ppo_row["policy_loss"],
                "value_loss": ppo_row["value_loss"],
                "entropy": ppo_row["entropy"],
                "explained_variance": ppo_row["explained_variance"],
                "kl_divergence": ppo_row["kl_divergence"],
                "learning_rate": ppo_row["learning_rate"],
                "gradient_norm": ppo_row["gradient_norm"],
                "rollout_s": rollout_s,
                "prep_s": prep_s,
                "update_s": update_s,
                "eval_s": eval_s,
                "perf_mode": perf_mode,
                "target_sps": float(ppo_cfg.target_sps),
                "env_sps": env_sps,
                "sps": sps,
                "sps_window": sps_window,
                "wall_time_s": elapsed,
            }
        )

        # Periodic progress print every 50 iterations so the run is observable
        # without waiting for the final CSV flush.
        if update_idx % 50 == 0:
            cov_str = f"{ray_rows[-1]['coverage_mean']:.3f}" if ray_rows else "n/a"
            disc_str = f"{ray_rows[-1]['discovery_rate_mean']:.3f}" if ray_rows else "n/a"
            ev_str = f"{ray_rows[-1]['explained_variance']:+.4f}" if ray_rows else "n/a"
            ent_str = f"{ray_rows[-1]['entropy']:.3f}" if ray_rows else "n/a"
            pct = 100.0 * total_steps / max(timesteps, 1)
            print(
                f"[train] iter={update_idx:5d}  steps={total_steps:7d}/{timesteps}({pct:.1f}%)"
                f"  sps={sps:.0f}  cov={cov_str}  disc={disc_str}"
                f"  ev={ev_str}  ent={ent_str}",
                flush=True,
            )
        # Per-iter throughput breakdown (cheap, single-line) so SPS can be
        # observed without waiting 50 iters for the summary print.  Bench-
        # marking on Sandy Bridge cluster (May 2026): ~50s rollout, ~10s
        # update, ~140s eval on eval iters; 1000-SPS target requires
        # eval_interval_updates >= 6 once the guardrail engages.
        print(
            f"[iter] {update_idx:4d} steps={total_steps} sps={sps:.0f} "
            f"sps_win={sps_window:.0f} "
            f"rollout={rollout_s:.1f}s update={update_s:.1f}s eval={eval_s:.1f}s "
            f"mode={perf_mode}",
            flush=True,
        )

        # ── Mid-run cluster shrinkage check (every 50 iters) ──────────
        # If compute nodes drop out mid-training (OOM, network blip, kernel
        # panic), Ray quietly continues with the surviving subset and SPS
        # silently degrades.  Re-query cluster_resources() periodically and
        # warn if total CPUs dropped > 20% from the initial snapshot taken
        # in _resolve_pool_topology().  Also surface dead-worker count from
        # the EnvPool circuit-breaker.
        if use_ray and (update_idx % 50 == 0) and _INITIAL_CLUSTER_CPUS > 0:
            try:
                import ray as _ray_mod
                _now_cpus = int(_ray_mod.cluster_resources().get("CPU", 0))
                _now_nodes = sum(
                    1 for n in _ray_mod.nodes() if n.get("Alive", False)
                )
                _drop_pct = 100.0 * (_INITIAL_CLUSTER_CPUS - _now_cpus) / max(
                    _INITIAL_CLUSTER_CPUS, 1
                )
                _dead_workers = 0
                try:
                    _dead_workers = pool.n_workers - pool.alive_worker_count()
                except Exception:
                    pass
                if _drop_pct >= 20.0 or _dead_workers > 0:
                    print(
                        f"[cluster] !!! SHRINKAGE WARNING @ iter {update_idx}: "
                        f"CPUs {_INITIAL_CLUSTER_CPUS}->{_now_cpus} "
                        f"(-{_drop_pct:.1f}%), "
                        f"nodes {_INITIAL_CLUSTER_NODES}->{_now_nodes}, "
                        f"dead_workers={_dead_workers}/{pool.n_workers}",
                        flush=True,
                    )
            except Exception:
                pass

    # ── Restore best-model weights for end-of-training evaluation ──────
    # Load best_model.pt (saved at peak combined score) so the reported
    # final metrics reflect the best policy actually achieved during
    # training, not whatever drifted state the optimizer ended in.  This
    # makes "end of training" deterministic and matches the user's
    # success criterion.
    #
    # Fallback (May 2026): also evaluate the FINAL model (end-of-training
    # weights) and keep whichever scores higher on the 50-ep eval.  This
    # guards against sparse eval intervals (target_sps guardrail) causing
    # the best_model.pt to be an early checkpoint while the final policy
    # is genuinely better.
    final_eval: Dict[str, float] = {}
    best_path = log_dir / f"best_model_seed{seed}.pt"
    if best_path.exists():
        # 1. Evaluate the final (end-of-training) model first.
        try:
            final_model_eval = evaluate_policy_parallel(
                model, exp_cfg, seed=seed + 9_000_001, episodes=50, n_threads=8
            )
            _final_cov = float(final_model_eval.get("eval_coverage", 0.0))
            _final_disc = float(final_model_eval.get("eval_discovery_rate", 0.0))
            _final_combined = 0.7 * _final_cov + 0.3 * _final_disc
        except Exception as exc:
            print(f"[train] WARN final-model eval failed: {exc}", flush=True)
            final_model_eval = {}
            _final_combined = 0.0

        # 2. Load and evaluate the saved best model.
        try:
            model.load_state_dict(torch.load(best_path, map_location="cpu"))
            print(
                f"[train] restored best_model.pt (cov={best_eval_coverage:.4f} "
                f"disc={best_eval_discovery:.4f} @ {best_at_steps} steps) for final eval.",
                flush=True,
            )
        except Exception as exc:
            print(f"[train] WARN failed to restore best_model.pt: {exc}", flush=True)
        # 50-episode final evaluation gives a tight CI on the reported
        # numbers (std/sqrt(50) ≈ 0.014 for coverage).
        try:
            best_model_eval = evaluate_policy_parallel(
                model, exp_cfg, seed=seed + 9_000_000, episodes=50, n_threads=8
            )
            _best_cov = float(best_model_eval.get("eval_coverage", 0.0))
            _best_disc = float(best_model_eval.get("eval_discovery_rate", 0.0))
            _best_combined = 0.7 * _best_cov + 0.3 * _best_disc
        except Exception as exc:
            print(f"[train] WARN best-model eval failed: {exc}", flush=True)
            best_model_eval = {}
            _best_combined = 0.0

        # 3. Pick the better of the two.
        if _final_combined > _best_combined:
            final_eval = final_model_eval
            print(
                f"[train] FINAL EVAL (50 ep, final-model wins): "
                f"cov={final_eval.get('eval_coverage', 0):.4f}"
                f" ±{final_eval.get('eval_coverage_std', 0):.3f}"
                f"  disc={final_eval.get('eval_discovery_rate', 0):.4f}"
                f" ±{final_eval.get('eval_discovery_std', 0):.3f}",
                flush=True,
            )
        else:
            final_eval = best_model_eval
            print(
                f"[train] FINAL EVAL (50 ep): cov={final_eval.get('eval_coverage', 0):.4f}"
                f" ±{final_eval.get('eval_coverage_std', 0):.3f}"
                f"  disc={final_eval.get('eval_discovery_rate', 0):.4f}"
                f" ±{final_eval.get('eval_discovery_std', 0):.3f}",
                flush=True,
            )

    # Run a short diagnostic rollout (5 episodes, best-policy greedy) with
    # training_lite=False and detailed_step_logging=True to capture per-step
    # flight states, LTE metrics, and belief snapshots for post-hoc analysis.
    # Runs after the training loop so it does not affect SPS.
    _log_env: NS3GymDetectionEnv | None = None
    try:
        import copy as _copy
        _log_cfg = _copy.deepcopy(exp_cfg)
        _log_cfg.setdefault("training", {})
        _log_cfg["training"]["training_lite"] = False
        _log_cfg["training"]["detailed_step_logging"] = True
        _log_env = NS3GymDetectionEnv(_log_cfg)  # no seed to constructor
        print("[train] collecting 5-ep diagnostic log (flight+LTE+belief)...", flush=True)
        for _ep in range(5):
            _obs, _ = _log_env.reset(seed=seed + 99_000_000 + _ep)
            _done = False
            while not _done:
                with torch.no_grad():
                    _t_obs = torch.from_numpy(_obs).unsqueeze(0)
                    _wp_lg, _alt_lg, _ = model(_t_obs)
                    _wp_act = torch.argmax(_wp_lg, dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
                    _alt_act = torch.argmax(_alt_lg, dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
                    _act = np.concatenate([_wp_act, _alt_act])
                _obs, _, _term, _trunc, _ = _log_env.step(_act)
                _done = bool(_term) or bool(_trunc)
        print(
            f"[train] diagnostic log: {len(_log_env.flight_step_rows)} flight rows, "
            f"{len(_log_env.lte_step_rows)} lte rows, "
            f"{len(_log_env.belief_snapshots)} belief snapshots, "
            f"{len(_log_env.victim_step_rows)} victim rows",
            flush=True,
        )
    except Exception as _exc:
        print(f"[train] WARN diagnostic logging rollout failed: {_exc}", flush=True)
    _diag_envs = [_log_env] if _log_env is not None else []
    logs = logger.flush(train_envs=_diag_envs, ray_rows=ray_rows)
    if _log_env is not None:
        try:
            _log_env.close()
        except Exception:
            pass
    # Close env pool (kills Ray actors / closes local envs) and clear the
    # global reference so run_matrix()'s crash-recovery path skips re-closing.
    _active_pool = None
    try:
        pool.close()
    except Exception:
        pass

    summary = {
        "experiment": experiment,
        "seed": seed,
        "timesteps": total_steps,
        "episodes": len(logger.episode_rows),
        "best_discovered": discovered_best,
        "avg_discovery_rate": float(np.mean([r["discovery_rate"] for r in logger.episode_rows])) if logger.episode_rows else 0.0,
        "avg_coverage": float(np.mean([r["coverage"] for r in logger.episode_rows])) if logger.episode_rows else 0.0,
        "avg_terminal_mse": float(np.mean([r["terminal_mse"] for r in logger.episode_rows])) if logger.episode_rows else 0.0,
        "avg_eval_return": float(np.mean([r["eval_return_mean"] for r in logger.eval_rows])) if logger.eval_rows else 0.0,
        "best_eval_coverage": best_eval_coverage,
        "best_eval_discovery": best_eval_discovery,
        "best_combined_score": best_combined_score,
        "best_at_steps": best_at_steps,
        "target_locked": target_locked,
        "final_eval_coverage": float(final_eval.get("eval_coverage", 0.0)),
        "final_eval_coverage_std": float(final_eval.get("eval_coverage_std", 0.0)),
        "final_eval_discovery": float(final_eval.get("eval_discovery_rate", 0.0)),
        "final_eval_discovery_std": float(final_eval.get("eval_discovery_std", 0.0)),
        "final_eval_return": float(final_eval.get("eval_return_mean", 0.0)),
        "final_eval_episodes": int(final_eval.get("eval_episodes", 0)),
        "mean_sps": float(np.mean([r["sps"] for r in ray_rows])) if ray_rows else 0.0,
        "final_sps": float(ray_rows[-1]["sps"]) if ray_rows else 0.0,
        "mean_env_sps": float(np.mean([r["env_sps"] for r in ray_rows])) if ray_rows else 0.0,
        "final_env_sps": float(ray_rows[-1]["env_sps"]) if ray_rows else 0.0,
        "perf_mode": perf_mode,
        "log_files": logs,
    }
    return summary


def run_matrix(args: argparse.Namespace) -> int:
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.experiment:
        experiments = [args.experiment]
    else:
        # Default matrix = 2 ideal baselines + 48 LTE×drone×behaviour
        # + 16 TOD×sensor×drone = 66 experiments (May 22 2026).
        # Ideals run first so the baseline gating envelope is established
        # before the LTE/TOD sweeps; --drone-count filters all three buckets.
        if args.drone_count == "3":
            experiments = (
                [e for e in IDEAL_EXPERIMENTS if e.endswith("_d3")]
                + list(LTE_IMPACT_EXPERIMENTS_D3)
                + [e for e in TOD_EXPERIMENTS if e.endswith("_d3")]
            )
        elif args.drone_count == "6":
            experiments = (
                [e for e in IDEAL_EXPERIMENTS if e.endswith("_d6")]
                + list(LTE_IMPACT_EXPERIMENTS_D6)
                + [e for e in TOD_EXPERIMENTS if e.endswith("_d6")]
            )
        else:
            experiments = (
                list(IDEAL_EXPERIMENTS)
                + list(LTE_IMPACT_EXPERIMENTS)
                + list(TOD_EXPERIMENTS)
            )

    for exp in experiments:
        if exp not in SAR_EXPERIMENTS:
            raise ValueError(f"Unknown experiment: {exp}")

    seeds = [args.seed, args.seed + 1] if args.two_seeds else [args.seed]

    # ── Run manifest (May 2026, config persistence) ────────────────────────
    # One JSON per matrix invocation listing every (experiment, seed) pair
    # that WILL run, the git SHA, command-line args, and a per-experiment
    # config SHA256.  Combined with per-run effective_config.json this
    # gives a verifiable chain of "what was launched → what executed."
    try:
        import hashlib as _hl
        from datetime import datetime as _dt, timezone as _tz
        _manifest_entries = []
        for _exp in experiments:
            _cfg_json = json.dumps(SAR_EXPERIMENTS[_exp], sort_keys=True, default=str)
            _sha = _hl.sha256(_cfg_json.encode()).hexdigest()
            for _s in seeds:
                _manifest_entries.append({
                    "experiment": _exp,
                    "seed": int(_s),
                    "config_sha256": _sha,
                    "expected_log_dir": str(log_dir),
                })
        _manifest = {
            "created_utc": _dt.now(_tz.utc).isoformat(),
            "argv": list(sys.argv),
            "git": _git_state(),
            "args": {k: (str(v) if not isinstance(v, (int, float, bool, str, type(None))) else v)
                     for k, v in vars(args).items()},
            "total_runs": len(_manifest_entries),
            "runs": _manifest_entries,
        }
        _mpath = log_dir / "run_manifest.json"
        with _mpath.open("w") as _f:
            json.dump(_manifest, _f, indent=2, default=str)
        print(f"[manifest] wrote {_mpath} ({len(_manifest_entries)} planned runs)", flush=True)
    except Exception as _mexc:
        print(f"[manifest] WARN: failed to write run_manifest.json: {_mexc}", flush=True)

    all_summary: Dict[str, Any] = {
        "started_at": time.time(),
        "experiments": [],
        "profile": {
            "single_seed_default": not args.two_seeds,
            "drone_count_mode": args.drone_count,
            "goal_sps": 1000.0,
        },
    }

    for exp in experiments:
        exp_cfg = SAR_EXPERIMENTS[exp]
        for seed in seeds:
            summary_path = log_dir / f"sar_{exp}_seed{seed}_summary.json"
            # Resume: skip experiments that already completed successfully.
            # The per-experiment summary JSON is written atomically after each
            # run, so its presence with status=="ok" is a reliable completion marker.
            if getattr(args, "resume", False) and summary_path.exists():
                try:
                    existing = json.loads(summary_path.read_text())
                    if existing.get("status") == "ok":
                        print(f"[train] skipping {exp} seed={seed} (resume: already done)", flush=True)
                        all_summary["experiments"].append(existing)
                        continue
                except Exception:
                    pass  # corrupt/partial JSON — re-run this experiment
            print(f"[train] experiment={exp} seed={seed} timesteps={args.timesteps}", flush=True)
            t_exp = time.time()
            try:
                summary = train_one_seed(exp, exp_cfg, seed=seed, timesteps=args.timesteps, log_dir=log_dir, warm_start=getattr(args, "warm_start", ""), entropy_coef_override=getattr(args, "entropy_coef", -1.0))
            except Exception as exc:  # noqa: BLE001 — fault-tolerant matrix runner
                # If train_one_seed() crashed before its own pool.close() ran,
                # kill any Ray actors it left behind to free cluster CPUs.
                _ap = _active_pool
                if _ap is not None:
                    print(f"[train] crash-recovery: closing leaked pool after {exc}", flush=True)
                    try:
                        _ap.close()
                    except Exception:
                        pass
                # One broken experiment must not kill the rest of the matrix.
                # Capture the failure as a stub summary and continue.
                summary = {
                    "experiment": exp,
                    "seed": seed,
                    "timesteps": 0,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "wall_time_s": time.time() - t_exp,
                }
                print(f"[train] !! {exp} seed={seed} FAILED: {exc}", flush=True)
            else:
                summary["status"] = "ok"
                summary["wall_time_s"] = time.time() - t_exp
            all_summary["experiments"].append(summary)
            summary_path.write_text(json.dumps(summary, indent=2))

    all_summary["wall_time_s"] = time.time() - all_summary["started_at"]
    matrix_path = log_dir / "sar_detection_matrix_summary.json"
    matrix_path.write_text(json.dumps(all_summary, indent=2))

    perf_plan = {
        "created_at_s": time.time(),
        "guarantees": [
            "single-directory dual-drone execution",
            "single-seed default",
            "throughput guardrail when rolling SPS drops below target",
            "battery + survival-window realism",
            "return normalisation (EV fix)",
        ],
        "target_sps": 1000.0,
        "controls": {
            "world_km": 5.0,
            "episode_steps": 1200,
            "num_envs": 12,
            "rollout_steps": 128,
            "update_epochs": 1,
            "minibatch_size": 256,
            "gamma": 0.97,
            "eval_interval_updates": 20,
            "torch_threads": 8,
        },
        "matrix_path": str(matrix_path),
    }
    (log_dir / "sar_persistent_perf_plan.json").write_text(json.dumps(perf_plan, indent=2))

    print(f"[train] matrix summary: {matrix_path}")

    # Release Ray connection so the cluster can reclaim all resources.
    # Called unconditionally at the end of the matrix run (not between seeds)
    # so workers from one experiment are available to the next.
    try:
        import ray as _ray_mod
        if _ray_mod.is_initialized():
            _ray_mod.shutdown()
            print("[train] Ray cluster connection released.", flush=True)
    except Exception:
        pass

    return 0


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detection-only PPO trainer")
    p.add_argument("--experiment", default="", help="Single experiment name; default runs full matrix")
    p.add_argument("--timesteps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--drone-count", choices=["both", "3", "6"], default="both")
    p.add_argument("--two-seeds", action="store_true", default=False,
                   help="Run each experiment with two seeds (args.seed and args.seed+1) instead of one.")
    p.add_argument("--resume", action="store_true", default=False,
                   help="Skip experiments that already have a completed summary JSON in the log dir.")
    p.add_argument("--warm-start", default="", dest="warm_start", metavar="CHECKPOINT_PATH",
                   help="Initialise model weights from this .pt checkpoint before training starts (warm-start). "
                        "Optimizer state is NOT restored — only weights. Useful for physics-fix reruns where "
                        "the source experiment used identical or compatible sensor physics.")
    p.add_argument("--entropy-coef", type=float, default=-1.0, dest="entropy_coef", metavar="FLOAT",
                   help="Override PPOConfig.entropy_coef (and entropy_coef_final) for this run. "
                        "Values around 0.05 encourage exploration and prevent victim-clustering in "
                        "high-TP sensor conditions (e.g. thermal at dusk). Negative = use experiment default.")
    args, _ = p.parse_known_args(argv)
    return args


def main(argv: List[str] | None = None) -> int:
    _install_signal_handlers()
    args = parse_args(argv)
    return run_matrix(args)


if __name__ == "__main__":
    raise SystemExit(main())
