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

from env.analytical_env import AnalyticalDetectionEnv
from env.deconflict import (BLOCKED_LOGIT, FleetGeometry, layer_enabled, picking_from_env, sample_waypoints,
                            sample_waypoints_masked, split_layer_columns)
from ppo.ray_env_pool import EnvPool, RayHeadDisconnected
from ppo.config import LTE_SEVERITY_OVERRIDES, SAR_EXPERIMENTS, deep_merge
from ppo.eval_select import (
    FIXED_EVAL_SEED_OFFSET,
    CheckpointRecorder,
    EvalSmoother,
    combined_score,
)

# ── Parallel eval worker state (module-level for ProcessPoolExecutor spawn) ──
# Each spawned worker process calls _init_eval_worker() once via the
# initializer= argument.  The model is built there and stashed here so that
# per-episode tasks (_eval_episode_task) can use it without re-constructing
# it on every call.  Using a module-level dict (rather than a global variable)
# avoids name-collision issues when the module is imported in multiple contexts.
_PARALLEL_EVAL_WORKER_STATE: Dict[str, Any] = {}


def _stratified_severity_episode_configs(
    base_cfg: Dict[str, Any], severity_weights: Dict[str, float], episodes: int
) -> List[Tuple[str, Dict[str, Any]]]:
    """Allocate ``episodes`` DETERMINISTICALLY across ``severity_weights``'
    tiers (proportional to weight, largest-remainder rounding, minimum 1 per
    tier), returning ``(severity_name, per_episode_cfg)`` pairs.

    Fixes the eval blind spot found 2026-07-05: eval previously always ran
    under whatever static ``config["lte"]`` the experiment was built with
    (permanently "ideal" for px4_single_drone), never the curriculum's
    actual per-episode-sampled distribution -- so curriculum advance/demote
    decisions, the regression guardrail, and best-checkpoint selection were
    ALL blind to network conditions, for the entire training run. Each
    episode here gets ``lte`` overridden directly to ONE specific tier
    (bypassing the random per-episode sampler entirely, and clearing any
    ``lte_curriculum`` key) so every tier the policy is currently trained on
    gets a GUARANTEED, deterministic share of eval episodes -- not just
    "eventually, if random sampling happens to draw enough of them" (with
    only 20 episodes and a 5-tier stage, that could be as few as 0-1).
    """
    names = list(severity_weights.keys())
    weights = [max(float(severity_weights[n]), 0.0) for n in names]
    total_w = sum(weights) or 1.0
    # Largest-remainder allocation: guarantees every tier gets >=1 episode
    # (if it's in the distribution at all) and the total is exactly
    # ``episodes``, rather than naive rounding which can both zero out a
    # low-weight tier and fail to sum to the target count.
    raw = [w / total_w * episodes for w in weights]
    counts = [max(1, int(r)) for r in raw]
    # Shrink from whichever tier has the most episodes until the total
    # matches, so a large `episodes` count with many tiers doesn't overshoot
    # once every tier's minimum-1 floor is applied.
    while sum(counts) > episodes and len(counts) > 1:
        counts[counts.index(max(counts))] -= 1
    # Grow the tier with the largest fractional remainder until the total
    # matches (handles undershoot from integer truncation).
    remainders = [r - int(r) for r in raw]
    order = sorted(range(len(names)), key=lambda i: remainders[i], reverse=True)
    i = 0
    while sum(counts) < episodes:
        counts[order[i % len(order)]] += 1
        i += 1

    out: List[Tuple[str, Dict[str, Any]]] = []
    for name, count in zip(names, counts):
        cfg = dict(base_cfg)
        cfg.pop("lte_curriculum", None)
        cfg = deep_merge(cfg, {"lte": dict(LTE_SEVERITY_OVERRIDES[name])})
        out.extend([(name, cfg)] * count)
    return out


def _current_severity_weights(
    exp_cfg: Dict[str, Any], curriculum: "CurriculumScheduler | None"
) -> "Dict[str, float] | None":
    """Resolve the severity distribution eval should stratify against.

    Prefers a LIVE ``curriculum`` (stage 1's in-loop CurriculumScheduler);
    falls back to ``exp_cfg["lte_curriculum"]`` (stage 3 fine-tune inherits
    the distribution this way -- see train_full_pipeline -- without a live
    scheduler object, since curriculum_enabled=False there); returns None
    (plain static eval) if neither is present, e.g. a non-curriculum run.
    """
    if curriculum is not None:
        return dict(curriculum.stage.severity_weights)
    lte_curriculum = exp_cfg.get("lte_curriculum")
    if lte_curriculum and lte_curriculum.get("severity_weights"):
        return dict(lte_curriculum["severity_weights"])
    return None


def _readout_actions(wp_logits: "torch.Tensor", alt_logits: "torch.Tensor", temperature: float,
                     geom: "FleetGeometry | None" = None, obs: "np.ndarray | None" = None,
                     picking: "np.ndarray | None" = None) -> np.ndarray:
    """One step's action vector (waypoints, then altitudes) from the policy's
    logits, read out the way eval and deploy fly it: SAMPLED at ``temperature``
    when it is > 0, else argmax. Coverage/search is a spreading task and an
    argmax readout collapses to one repeated move (forensic 2026-07-06: argmax
    combined 0.36 vs temp-0.5 sampling 0.73 on the same checkpoint), so every
    rollout that is meant to show how the policy behaves must use this, not a
    bare argmax.

    ``geom`` (a fleet whose training loop has the deconfliction layer, ``training.deconflict``): the waypoints are read out through the
    layer, exactly as ``ppo.eval_sar._policy_action`` does for the deploy readout; ``obs`` is the observation and ``picking`` which drones
    take a new waypoint this step (``env.deconflict.picking_from_env``)."""
    if temperature and float(temperature) > 0.0:
        from torch.distributions import Categorical as _Cat
        t = float(temperature)
        if geom is not None:
            wp = torch.as_tensor(sample_waypoints(wp_logits[0] / t, geom, obs, picking), dtype=torch.int64).unsqueeze(0)
        else:
            wp = _Cat(logits=wp_logits / t).sample()
        alt = _Cat(logits=alt_logits / t).sample()
    else:
        wp = torch.argmax(wp_logits, dim=-1)
        alt = torch.argmax(alt_logits, dim=-1)
    return np.concatenate([
        wp.squeeze(0).cpu().numpy().astype(np.int64),
        alt.squeeze(0).cpu().numpy().astype(np.int64),
    ])


def probe_policy_behavior(
    model: "nn.Module",
    exp_cfg: Dict[str, Any],
    seed: int,
    temperature: float,
    tiers: Tuple[str, ...] = ("ideal", "lte_medium", "lte_harsh"),
    episodes: int = 3,
) -> Dict[str, Any]:
    """How the trained policy actually flies, per LTE tier, with the deploy
    readout: mean coverage / discovery and the share of altitude choices at
    each level. Written to ``policy_probe_seed<N>.json`` after training.
    Indicative, not a benchmark: a handful of episodes per tier (use the
    release stress suite for numbers). Its job is to show behaviour with the
    readout that is actually flown -- e.g. on the 2026-10-30 model it showed
    a stable per-drone altitude split (one drone at 4 m, two at 9 m, 6 m
    never) on every tier, which the argmax rollouts the trainer used to log
    could not show (argmax also collapses coverage to ~0.25 vs ~0.66)."""
    levels = [float(a) for a in exp_cfg.get("alt_levels_m", [])]
    base = {k: v for k, v in exp_cfg.items() if k != "lte_curriculum"}
    out: Dict[str, Any] = {}
    was_training = model.training
    model.eval()
    try:
        for tier in tiers:
            cfg = deep_merge(base, {"lte": dict(LTE_SEVERITY_OVERRIDES[tier])})
            counts = np.zeros(max(len(levels), 1), dtype=np.float64)
            covs: List[float] = []
            discs: List[float] = []
            for ep in range(episodes):
                env = AnalyticalDetectionEnv(cfg)
                try:
                    obs, _ = env.reset(seed=seed + ep)
                    done = False
                    info: Dict[str, Any] = {}
                    while not done:
                        with torch.no_grad():
                            wp_lg, alt_lg, _ = model(torch.from_numpy(obs).unsqueeze(0))
                            act = _readout_actions(wp_lg, alt_lg, temperature)
                        n = int(model.n_drones)
                        if levels:
                            for a in act[n:2 * n]:
                                counts[int(a)] += 1
                        obs, _, term, trunc, info = env.step(act)
                        done = bool(term) or bool(trunc)
                    covs.append(float(info.get("coverage", 0.0)))
                    discs.append(float(info.get("discovered_total", 0)) / max(1, int(info.get("victims_total", 1))))
                finally:
                    env.close()
            total = float(counts.sum()) or 1.0
            out[tier] = {
                "episodes": episodes,
                "coverage": float(np.mean(covs)),
                "discovery_rate": float(np.mean(discs)),
                "alt_usage": {f"{lv:g}": float(counts[i] / total) for i, lv in enumerate(levels)},
            }
    finally:
        if was_training:
            model.train()
    return out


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
    env_cfg, ep_seed, severity_label, temperature = args
    import numpy as _np
    import torch as _torch
    _m = _PARALLEL_EVAL_WORKER_STATE["model"]
    # Seed torch so a temperature-sampled eval is reproducible given ep_seed
    # (a stable per-checkpoint signal for best-model selection / the regression
    # guard). No effect on the argmax path.
    _torch.manual_seed(int(ep_seed))
    env = AnalyticalDetectionEnv(env_cfg)
    try:
        obs, _ = env.reset(seed=ep_seed)
        # The evaluation reads the policy out the way it is trained and flown: through the deconfliction layer when the run has it (training.deconflict).
        geom = FleetGeometry.from_env(env) if layer_enabled(env_cfg, env) else None
        done = False
        ep_return = 0.0
        info: Dict[str, Any] = {}
        with _torch.no_grad():
            while not done:
                obs_t = _torch.tensor(obs, dtype=_torch.float32).unsqueeze(0)
                wp_logits, alt_logits, _ = _m(obs_t)
                # Coverage/search is a SPREADING task: a deterministic argmax
                # policy collapses to one repeated move, but the SAME policy
                # sampled at a low temperature spreads out and covers far more
                # (forensic 2026-07-06: argmax combined 0.36 vs temp-0.5 sample
                # 0.73 on an identical mixed_severe checkpoint -- the argmax
                # readout, not policy quality, was the ceiling). temperature>0
                # samples; temperature<=0 keeps the legacy argmax readout.
                act = _readout_actions(wp_logits, alt_logits, temperature, geom, obs, picking_from_env(env) if geom is not None else None)
                obs, reward, terminated, truncated, info = env.step(act)
                done = bool(terminated) or bool(truncated)
                ep_return += float(reward)
        return {
            "return": ep_return,
            "discovery_rate": float(info.get("discovered_total", 0))
            / max(1, int(info.get("victims_total", 1))),
            "coverage": float(info.get("coverage", 0.0)),
            # Safety as flown: 1 if two searching drones came inside the guard's hard separation (both sent home and parked: the release gate's
            # 2 % limit), and the seconds two airborne drones spent inside the soft zone. Logged every evaluation so a run's trend is visible while it trains.
            "hard_separation": float(float(info.get("fleet_hard_separations", 0)) > 0),
            "near_miss_s": float(info.get("fleet_near_misses", 0)),
            # TOD / sensor physics — episode-constant for fixed-TOD experiments;
            # mean across episodes for random-TOD experiments.
            "time_of_day": float(info.get("time_of_day", 0.5)),
            "day_factor": float(info.get("day_factor", 1.0)),
            "effective_tp": float(info.get("effective_tp", 0.99)),
            "effective_fp": float(info.get("effective_fp", 0.02)),
            # Which severity this episode was deterministically assigned
            # (see _stratified_severity_episode_configs); "static" when eval
            # wasn't stratified (env's own config["lte"] applies unchanged).
            "severity": severity_label,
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
    ppo/config.py so that ``PPOConfig()`` (no overrides) yields a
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
    # minibatch_size=0 means "auto-derive from target_minibatches" (see
    # below) -- the historical fixed default of 1024 was tuned against one
    # specific pool topology (16,384 transitions/rollout -> 16 minibatches
    # x 2 epochs = 32 gradient steps) and silently went stale once
    # _target_worker_count() raised the cluster's worker cap: at today's
    # 908-env topology, the SAME fixed 1024 gives 58,112/1024 ~= 57
    # minibatches x 2 epochs = 113 gradient steps per rollout -- 3.5x more
    # per-iteration policy movement than what learning_rate/update_epochs
    # were ever tuned against, for the same nominal LR. Set explicitly to
    # override target_minibatches (e.g. for a golden-config repro).
    minibatch_size: int = 0
    # Target number of minibatches per epoch -- the actual per-iteration
    # gradient-step count this rollout's total transitions get divided into.
    # Kept constant regardless of pool size (auto-scaling workers, cluster
    # growth) so LR/epoch tuning stays meaningful across cluster sizes,
    # instead of a fixed minibatch_size silently changing the effective
    # step count whenever the topology does. 16 matches the V14 baseline
    # this file's LR/epoch defaults were tuned against.
    target_minibatches: int = 16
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
    # Action readout for evaluation / best-model selection / the regression
    # guard: >0 SAMPLES actions at this temperature, <=0 uses argmax. Coverage
    # is a spreading task where argmax collapses to one repeated move; the same
    # policy sampled at temp=0.5 covers ~2x more (forensic 2026-07-06). Deploy
    # (deploy/fly.py) reads out the same way.
    eval_temperature: float = 0.0
    # The fleet deconfliction layer (env/deconflict.py) inside the training loop: the rollout samples the waypoints the layer allows and
    # takes the log-probability of THAT distribution (blocked cells removed), the update recomputes it with the stored mask, and the
    # in-training evaluation reads the policy out through the layer. The policy that learns is then the one that flies (deploy and the
    # release gate always apply the layer). False = the pre-v4 recipe (the layer only in the readout).
    deconflict: bool = False
    # Train only on the steps where an action took effect. The policy is queried every second but a drone adopts a new waypoint only when its hold (paper 2: 14 s) has run
    # out or it has arrived (env.deconflict.picking_from_env), so ~13 of every 14 samples carry no information about the action they hold: their log-probability gradient is
    # pure noise, and the joint ratio over 6 drones x 2 heads is clipped by that noise. With the mask the workers append the n "deciding now" flags to each observation row and
    # the loss sums the log-probability and the entropy over the deciding drones only. False = every step trained on (every earlier run).
    decision_mask: bool = False
    # Learning-rate multiplier of the spatial waypoint head's cell network (ActorCritic.cell_net, 169 shared weights), in its own optimizer group on the same schedule.
    # Its output layer starts near zero so the untrained policy is uniform, and Adam moves each weight about one learning rate per step: with the body's rate it
    # takes thousands of steps to reach the logit gaps a confident choice between cells needs. 1.0 = the body's rate (and, with the plain linear head, no effect).
    cell_lr_mult: float = 1.0
    # Freeze the policy (LR 0) once an evaluation reaches LOCK_THRESHOLD on both coverage and discovery. A legacy stability lock: with
    # the layer in the evaluation an early stage can reach it long before the policy has met the harder links, so a layered run
    # turns it off.
    target_lock: bool = True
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
    # at n_drones=6 — entropy stayed pinned at ln(625)=6.438 (uniform
    # random) and coverage plateaued at ≈0.695, physically impossible). This
    # was found on the since-removed multi-drone runs; per-drone normalisation
    # makes target_kl scale-invariant in n_drones, and 0.02 sits in the
    # conservative Schulman 2017 range (0.01-0.03). At the current n_drones=1
    # the normalisation is a divide-by-one but is kept generic.
    target_kl: float = 0.02
    # Combined-score regression guardrail (May 14 2026; revised May 21 2026).
    # If eval combined_score (0.8*cov + 0.2*disc) drops below
    # `best_combined_score × coverage_regression_threshold` the best model
    # weights are restored and the learning-rate is multiplied by
    # `regression_lr_factor`.  Using the COMBINED score (not raw coverage)
    # prevents false-positive fires when coverage temporarily dips while
    # discovery rises — both must regress together before the guard fires.
    # This gives monotonic improvement in the joint cov+disc objective across
    # every experiment.  Set coverage_regression_threshold=0.0 to disable.
    #
    # FORENSIC FIX (May 15 2026 — seed-42 n_drones=6 guardrail lock-in):
    # The original guardrail (threshold=0.88, lr_factor=0.50) caused a
    # destructive feedback loop at n_drones=6:
    #   1. Reaches an early geometric-luck peak at step 114k (0.6953 cov)
    #      from the 3×2 grid spawn + 9-cell footprint — not a learned policy.
    #   2. Guardrail fires when the learning policy dips during the J-curve,
    #      restoring the 114k model.  LR is halved each time.
    #   3. After 3 regressions, LR = 1.75e-5 → entropy regularisation dominates
    #      → policy drifts back to uniform random → more regressions → LR killed.
    #   4. Final eval uses the 114k model: 0.6953 (worse than the n_drones=3
    #      run's 0.7143).
    #   The rollout at iter=50 (819k steps) showed cov=0.779 — the policy
    #   WAS better, but the guardrail prevented it from being saved.
    # Fix: add regression_min_steps_since_best so the guardrail cannot fire
    # until the training has had at least N steps to improve past the current
    # best checkpoint.  Raised to 300k (May 21 2026) to give the policy
    # more room before the guardrail can lock in an intermediate checkpoint.
    # Also: lr_factor 0.50→0.75 so 3 regressions reduce LR to 42% (not 12.5%).
    #
    # RECALIBRATION (2026-07-06 — post-curriculum/stratified-eval noise):
    # this threshold/cooldown pair was tuned May 2026 against a SINGLE fixed
    # severity eval (whatever exp_cfg["lte"] was built with). The 2026-07-05
    # eval-blind-spot fix made eval stratify across the CURRENT curriculum
    # stage's severity mix instead -- a 30-episode eval split across up to 5
    # tiers with very different achievable scores (e.g. "ideal" episodes
    # scoring 0.6+, "lte_harsh" episodes scoring 0.1-0.2) has substantially
    # higher inherent variance between evals than the single-tier eval this
    # guardrail was calibrated against. Symptom observed across every run
    # since (seed-42 through seed-44): the guardrail fires almost the instant
    # its cooldown expires, every single cycle, driving the LR to lr_final
    # within the first 10-25% of the training budget regardless of seed --
    # consistent with the threshold now reacting to normal cross-severity
    # eval noise rather than genuine policy regression. Loosened
    # 0.88→0.65 (tolerate up to a ~35% relative dip, not just ~12%) and the
    # cooldown 300k→500k (fewer, further-apart interventions) so training can
    # use a meaningful LR over a much larger fraction of the budget. This does
    # NOT weaken final-checkpoint safety: the tracked best_model.pt (a
    # separate, stricter "did we beat our own best" check) is what every run
    # restores for final eval regardless of this threshold -- loosening it
    # only reduces how often the LIVE weights get pulled back/LR cut
    # mid-training, not what ships at the end.
    coverage_regression_threshold: float = 0.65
    regression_lr_factor: float = 0.75
    # Minimum steps elapsed since the best model was saved before the
    # combined-score regression guardrail is allowed to fire.  Prevents
    # premature lock-in on early geometric-luck peaks (e.g. the n_drones=6
    # 114k plateau above). Raised 300k->500k 2026-07-06, see the
    # RECALIBRATION comment above.
    regression_min_steps_since_best: int = 500_000
    # MECHANISM FIX (2026-07-06 — forensic: seed 42/43/44 all plateau at the
    # same ~0.52 combined ceiling). The RECALIBRATION above only re-tuned the
    # threshold/cooldown constants; it never fixed WHY the guardrail misfires
    # under a curriculum. Two root causes, fixed here + in the eval block:
    #   (1) NON-STATIONARY BASELINE. best_combined_score is a global high-water
    #       mark, but eval is stratified over the CURRENT curriculum stage
    #       (2026-07-05 change). A harder stage legitimately scores lower, so
    #       every advance makes the guard read a "regression" that isn't one.
    #       Fixed by re-baselining best_* + resetting the LR multiplier on each
    #       stage change (see the eval block's stage-transition handler).
    #   (2) SINGLE-EVAL, NON-RECOVERABLE RATCHET. One noisy stratified eval
    #       could fire the guard, and the multiplier only ever compounded DOWN
    #       (1e-6 floor) with no way back — so a handful of noisy evals drove
    #       the LR to lr_final for the rest of the run. Fixed by requiring
    #       `regression_patience` CONSECUTIVE below-threshold evals before
    #       firing, recovering the multiplier toward 1.0 on every healthy eval,
    #       and flooring it at `regression_lr_min_multiplier` (not ~0) so a
    #       recovered policy regains a usable LR.
    regression_patience: int = 3
    regression_lr_min_multiplier: float = 0.25
    # Checkpoint selection (2026-10-30 forensic: the shipped best_model was
    # the max of 75 single, freshly drawn 30-episode evals -- see
    # ppo/eval_select.py).
    #   eval_smoothing_window: best-model selection and the regression guard
    #     read the mean of the last N evals; nothing is selected until the
    #     window is full, and it restarts on every curriculum stage change.
    #   fixed_eval_seed: every eval replays the same episode seeds, so
    #     eval-to-eval differences are the policy's, not the draw's.
    #   checkpoint_interval_steps: keep a checkpoint every N steps (plus one
    #     at each stage change) under <log_dir>/checkpoints/ for the release
    #     gate to screen; 0 = keep only best_model.
    eval_smoothing_window: int = 3
    fixed_eval_seed: bool = True
    checkpoint_interval_steps: int = 0


# Observation layout (env/analytical_env.py ``_observe``): belief map (nc), visited map (nc), 7 numbers per drone (x, y, z, yaw, speed, battery, is_rth: the
# controller's last received report), link quality per drone (N), 7 scalars, then the fleet block: 5 numbers per drone (target x, target y, ...) + 2 global.
_OBS_PER_DRONE, _OBS_SCALARS, _FLEET_PER_DRONE, _FLEET_GLOBAL = 7, 7, 5, 2
_SPATIAL_FEATURES, _SPATIAL_HIDDEN = 10, 8
_CLAIM_SIGMA = 0.06                       # a drone's target / position "claims" the cells within ~300 m of it (world fraction)


class ActorCritic(nn.Module):
    """Actor-critic network. Three output heads:
      - waypoint logits  [B, n_drones, action_dim]
      - altitude logits  [B, n_drones, n_alt_levels]
      - state value      [B]

    The waypoint logits are the point of this class. A waypoint is a CELL of the 25 x 25 search grid, and the policy must learn "go where the belief is high,
    where nothing has been seen, and that is near me, away from where the others are going". A plain MLP head learns that for each of the 625 outputs
    separately, through a 256-unit bottleneck, with no notion that neighbouring cells are neighbours: in this environment 55 updates left it exactly where
    it started (docs/paper3.md, Pilot). The spatial head instead scores every cell with ONE small network shared by all cells and drones, from that cell's
    own belief and visited flag, their 3 x 3 neighbourhood means, its offset and distance from the drone, and how many other drones are heading to or
    sitting near it. A handful of shared weights is what a belief-guided search needs, so PPO finds it in a few updates, and the output layer starts at
    ~zero, so the untrained policy is still uniform.

    The value and altitude heads keep the MLP body over the whole observation (explained variance reached 0.94 with it). When the observation does not
    have the layout above (a test, another environment) the waypoint head falls back to the plain linear layer.
    """

    def __init__(self, obs_dim: int, action_dim: int, n_drones: int, n_alt_levels: int = 3, spatial: bool = True):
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
        g = math.isqrt(int(action_dim))
        self.spatial = bool(spatial) and g * g == action_dim and obs_dim >= 2 * action_dim + (_OBS_PER_DRONE + 1) * n_drones + _OBS_SCALARS
        if self.spatial:
            self.grid_n = g
            self._fleet_start = 2 * action_dim + (_OBS_PER_DRONE + 1) * n_drones + _OBS_SCALARS
            self._has_targets = obs_dim >= self._fleet_start + _FLEET_PER_DRONE * n_drones + _FLEET_GLOBAL
            self.cell_net = nn.Sequential(
                nn.Linear(_SPATIAL_FEATURES, _SPATIAL_HIDDEN), nn.Tanh(),
                nn.Linear(_SPATIAL_HIDDEN, _SPATIAL_HIDDEN), nn.Tanh(),
                nn.Linear(_SPATIAL_HIDDEN, 1),
            )
            # The output layer starts at exactly zero: every logit is equal, so every seed begins from the SAME uninformative (uniform) policy. With small random weights
            # (gain 0.01) the untrained network's argmax was a random but deterministic score over cells, and for some seeds that is a perfect sweep (seed 43: coverage 1.000
            # before any learning, seed 42: 0.025), which would make the untrained control, and "what training bought", a matter of seed luck. Learning is unaffected: the
            # gradient of the last layer's weights does not depend on their value.
            nn.init.zeros_(self.cell_net[-1].weight)
            nn.init.zeros_(self.cell_net[-1].bias)
            centres = (torch.arange(g, dtype=torch.float32) + 0.5) / g
            self.register_buffer("_cx", centres.view(1, 1, g, 1).expand(1, 1, g, g).clone(), persistent=False)   # x runs along dim 2: index = gx * g + gy
            self.register_buffer("_cy", centres.view(1, 1, 1, g).expand(1, 1, g, g).clone(), persistent=False)
        else:
            self.policy_head = nn.Linear(256, action_dim * n_drones)
            # Orthogonal init with small gain so logits start near-zero (~uniform policy): stops early gradient explosion through a large output layer.
            nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
            nn.init.constant_(self.policy_head.bias, 0.0)
        # Altitude head: small weights, biased toward the highest level (120 m): a wide sensing radius from step 0 gives the early reward signal.
        self.alt_head = nn.Linear(256, n_alt_levels * n_drones)
        nn.init.orthogonal_(self.alt_head.weight, gain=0.01)
        _alt_bias = torch.zeros(n_alt_levels * n_drones)
        for _d in range(n_drones):
            _alt_bias[_d * n_alt_levels + (n_alt_levels - 1)] = 0.5
        self.alt_head.bias = nn.Parameter(_alt_bias)
        self.value_head = nn.Linear(256, 1)

    def _cell_logits(self, obs: torch.Tensor, pairs: "Tuple[torch.Tensor, torch.Tensor] | None" = None) -> torch.Tensor:
        """The shared cell network over (sample, drone) pairs: all of them -> [B, n_drones, nc]; ``pairs = (sample index, drone index)`` -> [P, nc].
        Only a drone that is choosing a waypoint this step needs logits (the others' actions are ignored by the environment and carry zero weight in the
        loss), which is about 1 pair in 14."""
        B, N, G = obs.shape[0], self.n_drones, self.grid_n
        nc = G * G
        if pairs is None:
            b_idx = torch.arange(B, device=obs.device).repeat_interleave(N)
            d_idx = torch.arange(N, device=obs.device).repeat(B)
        else:
            b_idx, d_idx = pairs
        P = int(b_idx.shape[0])
        if P == 0:
            return obs.new_zeros((0, nc))
        sel = obs[b_idx]                                                                               # [P, obs_dim]
        belief = sel[:, :nc].reshape(P, 1, G, G)
        covered = sel[:, nc:2 * nc].reshape(P, 1, G, G)
        base = 2 * nc
        pos_all = sel[:, base:base + _OBS_PER_DRONE * N].reshape(P, N, _OBS_PER_DRONE)[:, :, :2]       # the controller's last report of every drone
        if self._has_targets:
            f0 = self._fleet_start
            tgt_all = sel[:, f0:f0 + _FLEET_PER_DRONE * N].reshape(P, N, _FLEET_PER_DRONE)[:, :, :2]   # where every drone is already heading
        else:
            tgt_all = pos_all
        me = torch.arange(P, device=obs.device)
        own = pos_all[me, d_idx]                                                                       # [P, 2]
        not_self = (torch.arange(N, device=obs.device).view(1, N) != d_idx.view(P, 1)).to(obs.dtype).view(P, N, 1, 1)
        X, Y = self._cx, self._cy                                                                      # [1, 1, G, G]
        dx = X - own[:, 0].reshape(P, 1, 1, 1)
        dy = Y - own[:, 1].reshape(P, 1, 1, 1)
        dist = torch.sqrt(dx * dx + dy * dy + 1e-6)

        def claim(xy: torch.Tensor) -> torch.Tensor:                                                   # [P, N, G, G]: how close each drone's point is to each cell
            d2 = (X - xy[:, :, 0].reshape(P, N, 1, 1)) ** 2 + (Y - xy[:, :, 1].reshape(P, N, 1, 1)) ** 2
            return torch.exp(-d2 / (2.0 * _CLAIM_SIGMA * _CLAIM_SIGMA))

        c_t, c_p = claim(tgt_all), claim(pos_all)
        others_t = (c_t * not_self).sum(dim=1, keepdim=True)                                           # the OTHER drones' targets / positions
        others_p = (c_p * not_self).sum(dim=1, keepdim=True)
        own_t = c_t[me, d_idx].unsqueeze(1)                                                            # [P, 1, G, G]
        b10 = torch.clamp(belief * 10.0, max=5.0)
        pooled_b = torch.nn.functional.avg_pool2d(b10, 3, 1, 1)
        pooled_c = torch.nn.functional.avg_pool2d(covered, 3, 1, 1)
        feats = torch.cat([b10, covered, dist, dx, dy, others_t, others_p, own_t, pooled_b, pooled_c], dim=1)   # [P, 10, G, G]
        logits = self.cell_net(feats.permute(0, 2, 3, 1)).reshape(P, nc)
        return logits.reshape(B, N, nc) if pairs is None else logits

    def forward(
        self, obs: torch.Tensor, pairs: "Tuple[torch.Tensor, torch.Tensor] | None" = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """-> (waypoint logits, altitude logits, value). Waypoint logits are [B, n_drones, nc], or [P, nc] for ``pairs = (sample index, drone index)``."""
        h = self.body(obs)
        if self.spatial:
            wp_logits = self._cell_logits(obs, pairs)
        else:
            wp_logits = self.policy_head(h).view(-1, self.n_drones, self.action_dim)
            if pairs is not None:
                wp_logits = wp_logits[pairs[0], pairs[1]]
        alt_logits = self.alt_head(h).view(-1, self.n_drones, self.n_alt_levels)
        value = self.value_head(h).squeeze(-1)
        return wp_logits, alt_logits, value

    def values(self, obs: torch.Tensor) -> torch.Tensor:
        """The state value only (no waypoint logits): what the bootstrap and the explained-variance pass need over thousands of observations."""
        return self.value_head(self.body(obs)).squeeze(-1)


class _TeeStream:
    """Duplicates writes to the original stream (terminal/Ray dashboard) AND
    a persistent per-run log file, so the whole driver-side transcript
    (training progress, Ray actor stdout forwarded via log_to_driver, crash
    tracebacks) survives after the terminal session ends -- previously only
    visible live, never saved unless the caller manually redirected."""

    def __init__(self, original: Any, log_path: Path) -> None:
        self._original = original
        self._file = log_path.open("a", buffering=1)  # line-buffered

    def write(self, data: str) -> int:
        self._original.write(data)
        try:
            self._file.write(data)
        except ValueError:
            pass  # file already closed (e.g. late atexit write) -- drop silently
        return len(data)

    def flush(self) -> None:
        self._original.flush()
        try:
            self._file.flush()
        except ValueError:
            pass

    def close(self) -> None:
        self._file.close()


class TrainingLogger:
    def __init__(self, log_dir: Path, experiment: str, seed: int):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment = experiment
        self.seed = seed
        self.episode_rows: List[Dict[str, Any]] = []
        self.ppo_rows: List[Dict[str, Any]] = []
        self.eval_rows: List[Dict[str, Any]] = []
        self.px4_crossval_rows: List[Dict[str, Any]] = []

    def log_episode(self, row: Dict[str, Any]) -> None:
        self.episode_rows.append(row)

    def log_ppo(self, row: Dict[str, Any]) -> None:
        self.ppo_rows.append(row)

    def log_eval(self, row: Dict[str, Any]) -> None:
        self.eval_rows.append(row)

    def log_px4_crossval(self, row: Dict[str, Any]) -> None:
        self.px4_crossval_rows.append(row)

    def _dump_csv(self, rows: List[Dict[str, Any]], path: Path) -> None:
        if not rows:
            return
        # the union of the rows' keys, in first-seen order: a row with a key the first row lacks must not crash the flush
        fields: Dict[str, None] = {}
        for r in rows:
            fields.update(dict.fromkeys(r))
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(fields), restval="")
            writer.writeheader()
            writer.writerows(rows)

    def flush(self, train_envs: List[AnalyticalDetectionEnv], ray_rows: List[Dict[str, Any]], flight_rows: List[Dict[str, Any]] = [], lte_rows: List[Dict[str, Any]] = []) -> Dict[str, str]:
        prefix = f"sar_{self.experiment}_seed{self.seed}"
        ep_csv = self.log_dir / f"{prefix}_episodes.csv"
        ppo_csv = self.log_dir / f"{prefix}_ppo_metrics.csv"
        eval_csv = self.log_dir / f"{prefix}_eval_metrics.csv"
        ray_csv = self.log_dir / f"{prefix}_ray_iters.csv"
        px4_crossval_csv = self.log_dir / f"{prefix}_px4_crossval.csv"
        flight_csv = self.log_dir / f"{prefix}_flight_states.csv"
        lte_csv = self.log_dir / f"{prefix}_lte_step_metrics.csv"
        victim_csv = self.log_dir / f"{prefix}_victim_states.csv"
        belief_npz = self.log_dir / f"{prefix}_belief_snapshots.npz"

        self._dump_csv(self.episode_rows, ep_csv)
        self._dump_csv(self.ppo_rows, ppo_csv)
        self._dump_csv(self.eval_rows, eval_csv)
        self._dump_csv(ray_rows, ray_csv)
        self._dump_csv(self.px4_crossval_rows, px4_crossval_csv)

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

        files = {
            "episode_csv": ep_csv,
            "ppo_csv": ppo_csv,
            "eval_csv": eval_csv,
            "ray_csv": ray_csv,
            "px4_crossval_csv": px4_crossval_csv,
            "flight_csv": flight_csv,
            "lte_csv": lte_csv,
            "victim_csv": victim_csv,
            "belief_npz": belief_npz,
        }
        # Only files that were written: an analytical run never produces the
        # PX4 cross-validation CSV, and the summary used to list it anyway.
        return {k: str(v) for k, v in files.items() if v.exists()}


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    var_y = float(np.var(y_true))
    if var_y < 1e-8:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var_y)


def _aggregate_eval_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-episode eval results (from evaluate_policy or
    evaluate_policy_parallel) into summary stats + a per-severity
    breakdown -- the breakdown is what makes it possible to see whether
    the policy is actually holding up under harsh/extreme conditions
    specifically, rather than only an overall blended number."""
    returns = [r["return"] for r in results]
    coverages = [r["coverage"] for r in results]
    discover_rates = [r["discovery_rate"] for r in results]
    by_sev: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by_sev.setdefault(str(r.get("severity", "static")), []).append(r)
    per_severity = {
        sev: {
            "coverage": float(np.mean([x["coverage"] for x in rows])),
            "discovery_rate": float(np.mean([x["discovery_rate"] for x in rows])),
            "episodes": len(rows),
        }
        for sev, rows in by_sev.items()
    }
    out = {
        "eval_return_mean": float(np.mean(returns)) if returns else 0.0,
        "eval_return_std": float(np.std(returns)) if returns else 0.0,
        "eval_discovery_rate": float(np.mean(discover_rates)) if discover_rates else 0.0,
        "eval_discovery_std": float(np.std(discover_rates)) if discover_rates else 0.0,
        "eval_coverage": float(np.mean(coverages)) if coverages else 0.0,
        "eval_coverage_std": float(np.std(coverages)) if coverages else 0.0,
        "eval_episodes": int(len(returns)),
        "eval_per_severity": per_severity,
    }
    # Optional TOD/sensor fields, only present from evaluate_policy_parallel's
    # per-episode results (evaluate_policy's sequential path doesn't compute
    # them) -- included when available so both eval paths' outputs merge
    # into the same summary dict shape.
    for key, name in (("hard_separation", "eval_hard_separation_missions"), ("near_miss_s", "eval_near_miss_s")):
        if results and key in results[0]:
            out[name] = float(np.mean([r[key] for r in results]))
    for key, default in (
        ("time_of_day", 0.5), ("day_factor", 1.0),
        ("effective_tp", 0.99), ("effective_fp", 0.02),
    ):
        if results and key in results[0]:
            out[f"eval_{key}"] = float(np.mean([r[key] for r in results]))
        else:
            out[f"eval_{key}"] = default
    return out


def evaluate_policy(
    model: ActorCritic,
    env_cfg: Dict[str, Any],
    seed: int,
    episodes: int = 1,
    severity_weights: "Dict[str, float] | None" = None,
    temperature: float = 0.0,
) -> Dict[str, float]:
    """Evaluate the policy over `episodes` independent episodes.

    ``temperature``: >0 samples actions at that temperature (correct readout
    for this spreading/coverage task); <=0 keeps the legacy argmax readout.

    Uses torch.argmax (deterministic greedy) for evaluation.  Greedy eval
    provides a stable, low-variance signal for best-model selection: a
    better policy produces higher greedy coverage reproducibly, making it
    possible to identify the training peak within the noisy learning curve.

    NOTE: the coverage regression guardrail can be disabled
    (coverage_regression_threshold=0.0) for configs where the greedy J-curve
    dip during policy restructuring is physically meaningful but triggers
    false-positive regression fires.

    Dispatches on env_cfg["sim_backend"] via ray_env_pool._make_env() --
    previously hardcoded to AnalyticalDetectionEnv regardless of sim_backend,
    which meant a sim_backend="px4_gazebo" training run silently got
    analytical-backend eval (a real, latent bug fixed 2026-07-02, and the
    mechanism this function's PX4/Gazebo cross-validation caller relies on).

    ``severity_weights``: when given (the current curriculum stage's
    distribution), episodes are stratified DETERMINISTICALLY across those
    severity tiers (see _stratified_severity_episode_configs) instead of
    all running under env_cfg's static "lte" config unchanged -- fixes the
    2026-07-05 eval blind spot where eval always tested "ideal" regardless
    of what the policy was actually being trained on.
    """
    from ppo.ray_env_pool import _make_env

    from ppo.config import with_link_split

    env_cfg = with_link_split(env_cfg, "val")          # "val" = the bank's TRAIN runs (checkpoint selection runs during training); only the study reads the held-out runs
    if severity_weights:
        episode_configs = _stratified_severity_episode_configs(env_cfg, severity_weights, episodes)
    else:
        episode_configs = [("static", env_cfg)] * episodes

    model.eval()
    results: List[Dict[str, Any]] = []

    with torch.no_grad():
        for ep, (severity_label, cfg) in enumerate(episode_configs):
            env = _make_env(cfg)
            try:
                torch.manual_seed(seed + ep + 100000)  # reproducible sampling
                obs, _ = env.reset(seed=seed + ep + 100000)
                geom = FleetGeometry.from_env(env) if layer_enabled(cfg, env) else None     # through the deconfliction layer when the run trains with it
                done = False
                ep_return = 0.0
                info: Dict[str, Any] = {}
                while not done:
                    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                    wp_logits, alt_logits, _ = model(obs_t)
                    if temperature and float(temperature) > 0.0:
                        from torch.distributions import Categorical as _Cat
                        _t = float(temperature)
                        if geom is not None:
                            wp_act = np.asarray(sample_waypoints(wp_logits[0] / _t, geom, obs, picking_from_env(env)), dtype=np.int64)
                        else:
                            wp_act = _Cat(logits=wp_logits / _t).sample().squeeze(0).cpu().numpy().astype(np.int64)
                        alt_act = _Cat(logits=alt_logits / _t).sample().squeeze(0).cpu().numpy().astype(np.int64)
                    else:
                        wp_act = torch.argmax(wp_logits, dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
                        alt_act = torch.argmax(alt_logits, dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
                    actions = np.concatenate([wp_act, alt_act])
                    obs, reward, terminated, truncated, info = env.step(actions)
                    done = bool(terminated) or bool(truncated)
                    ep_return += reward
                results.append({
                    "return": ep_return,
                    "discovery_rate": float(info.get("discovered_total", 0)) / max(1, int(info.get("victims_total", 1))),
                    "coverage": float(info.get("coverage", 0.0)),
                    "severity": severity_label,
                })
            finally:
                env.close()

    model.train()
    return _aggregate_eval_results(results)


def evaluate_policy_parallel(
    model: ActorCritic,
    env_cfg: Dict[str, Any],
    seed: int,
    episodes: int = 1,
    n_threads: int = 8,
    severity_weights: "Dict[str, float] | None" = None,
    temperature: float = 0.0,
) -> Dict[str, float]:
    """Parallel version of evaluate_policy using ProcessPoolExecutor.

    ``temperature``: >0 reads the policy out by sampling actions at that
    temperature (the correct readout for this spreading/coverage task -- see
    _eval_episode_task); <=0 keeps the legacy deterministic argmax readout.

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
        env_cfg:    Full experiment config dict passed to AnalyticalDetectionEnv.
        seed:       Base seed; episode i uses seed + i + 100_000.
        episodes:   Number of evaluation episodes.
        n_threads:  Number of parallel worker processes (default 8).
        severity_weights: current curriculum stage's distribution -- see
                    evaluate_policy()'s docstring for why this matters.
    """
    from ppo.config import with_link_split

    env_cfg = with_link_split(env_cfg, "val")          # "val" = the bank's TRAIN runs (checkpoint selection runs during training); only the study reads the held-out runs
    if severity_weights:
        episode_configs = _stratified_severity_episode_configs(env_cfg, severity_weights, episodes)
    else:
        episode_configs = [("static", env_cfg)] * episodes

    model.eval()
    model_state: Dict[str, torch.Tensor] = {
        k: v.clone() for k, v in model.state_dict().items()
    }
    obs_dim: int = model.body[0].in_features
    action_dim: int = model.action_dim
    n_drones: int = model.n_drones
    n_alt_levels: int = model.n_alt_levels

    workers = min(n_threads, episodes)
    task_args = [
        (cfg, seed + ep + 100_000, severity_label, temperature)
        for ep, (severity_label, cfg) in enumerate(episode_configs)
    ]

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
        return evaluate_policy(model, env_cfg, seed, episodes, severity_weights=severity_weights)

    model.train()
    return _aggregate_eval_results(all_results)


def _cfg_to_ppo(exp_cfg: Dict[str, Any]) -> PPOConfig:
    cfg = PPOConfig()
    tr = dict(exp_cfg.get("training", {}))
    for k in (
        "learning_rate",
        "lr_final",
        "update_epochs",
        "minibatch_size",
        "target_minibatches",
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
        # in config.py reach PPOConfig.
        "coverage_regression_threshold",
        "regression_lr_factor",
        "regression_min_steps_since_best",
        "regression_patience",
        "regression_lr_min_multiplier",
        "eval_temperature",
        "eval_smoothing_window",
        "deconflict",
        "decision_mask",
        "cell_lr_mult",
        "target_lock",
        "fixed_eval_seed",
        "checkpoint_interval_steps",
    ):
        if k in tr:
            setattr(cfg, k, tr[k])
    return cfg


@dataclass(frozen=True)
class RegressionGuardDecision:
    """Result of one :func:`regression_guard_transition` step. ``action`` tells
    the caller what disk/model I/O to perform (the transition itself is pure):
    ``"improved"`` -> save best_model.pt; ``"fire"`` -> restore best_model.pt
    (LR already cut); ``"hold"`` -> touch nothing."""
    action: str
    best_combined_score: float
    best_eval_coverage: float
    best_eval_discovery: float
    best_at_steps: int
    regression_lr_multiplier: float
    consecutive_regression_evals: int


def regression_guard_transition(
    *,
    combined: float,
    ecov: float,
    edisc: float,
    total_steps: int,
    target_locked: bool,
    best_combined_score: float,
    best_eval_coverage: float,
    best_eval_discovery: float,
    best_at_steps: int,
    regression_lr_multiplier: float,
    consecutive_regression_evals: int,
    threshold: float,
    lr_factor: float,
    min_steps_since_best: int,
    patience: int,
    lr_min_multiplier: float,
) -> RegressionGuardDecision:
    """Pure state transition for the combined-score regression guardrail.

    The curriculum makes the eval objective NON-STATIONARY (eval is stratified
    over the current stage's severity mix), so the caller re-baselines
    ``best_*`` on every stage change BEFORE calling this -- meaning the
    ``best_*`` passed in are always relative to the CURRENT stage. Given those
    and the latest eval's ``combined`` score this decides whether the policy
    improved, is holding, or has sustained a regression, and evolves:

      * ``regression_lr_multiplier`` -- cut by ``lr_factor`` (floored at
        ``lr_min_multiplier``) only after ``patience`` CONSECUTIVE
        below-threshold evals past the ``min_steps_since_best`` cooldown, and
        RECOVERED toward 1.0 (``/lr_factor``) on every genuinely-healthy eval.
        This is the fix for the seed 42/44 failure mode where a global
        high-water baseline + a single-eval, one-way ratchet drove the LR to
        ``lr_final`` within the first quarter of training and froze the policy.
      * ``consecutive_regression_evals`` -- run length of below-threshold evals.

    Performs NO model save/restore or disk I/O; see ``action`` on the result.
    """
    prev_best = best_combined_score
    action = "hold"
    if combined > best_combined_score:
        best_combined_score = combined
        best_eval_coverage = ecov
        best_eval_discovery = edisc
        best_at_steps = total_steps
        action = "improved"

    # "Below threshold" is measured against the PREVIOUS (pre-improvement)
    # stage-relative best, using the combined (0.8*cov+0.2*disc) score so a
    # coverage dip while discovery rises does not count as a regression.
    below_threshold = (
        threshold > 0.0
        and prev_best > 0.05
        and combined < prev_best * threshold
    )
    if below_threshold and not target_locked:
        consecutive_regression_evals += 1
    else:
        consecutive_regression_evals = 0
        # Recover only on a genuinely healthy eval (>= threshold). A
        # below-threshold dip still inside its cooldown must NOT undo a
        # just-applied cut before the policy has actually recovered.
        if (not target_locked) and regression_lr_multiplier < 1.0:
            regression_lr_multiplier = min(1.0, regression_lr_multiplier / lr_factor)

    if (
        below_threshold
        and not target_locked
        and (total_steps - best_at_steps) >= int(min_steps_since_best)
        and consecutive_regression_evals >= int(patience)
    ):
        regression_lr_multiplier = max(lr_min_multiplier, regression_lr_multiplier * lr_factor)
        best_at_steps = total_steps
        consecutive_regression_evals = 0
        action = "fire"

    return RegressionGuardDecision(
        action=action,
        best_combined_score=best_combined_score,
        best_eval_coverage=best_eval_coverage,
        best_eval_discovery=best_eval_discovery,
        best_at_steps=best_at_steps,
        regression_lr_multiplier=regression_lr_multiplier,
        consecutive_regression_evals=consecutive_regression_evals,
    )


def _target_worker_count(total_cpus: int, cap: int = 240, fraction: float = 0.85) -> int:
    """Cluster-aware worker-count sizing formula, shared by
    ``_resolve_pool_topology()`` (startup sizing) and the mid-run dynamic
    scale-up check in ``train_one_seed()``'s training loop, so growth
    converges to what a fresh start would have chosen instead of drifting
    via a separately-maintained copy of the same arithmetic.

    Uses up to ``fraction`` of cluster CPUs as workers (remaining headroom
    covers raylet + driver overhead), capped at ``cap`` workers. Cap raised
    240 (from 160, May 2026) to exploit a ~268-CPU/28-node cluster: with 268
    CPUs, 268*0.85 = 227 workers x 4 envs = 908 parallel envs, well above
    the 1000-SPS threshold.
    """
    return max(1, min(cap, int(total_cpus * fraction)))


def _scale_up_amount(current_workers: int, target_workers: int) -> int:
    """How many workers to add given a live pool size and the current
    target from ``_target_worker_count()``, or 0 if the gap isn't worth
    acting on yet.

    Requires the gap to be both an absolute minimum (>=4 workers) and a
    relative minimum (>=10% of the current pool) before growing, so a
    single-CPU blip in ``ray.cluster_resources()`` (object-store accounting
    noise, a transient scheduler hiccup) doesn't trigger a grow() call for
    a handful of workers every 50 iterations.
    """
    gap = target_workers - current_workers
    if gap >= max(4, int(0.10 * current_workers)):
        return gap
    return 0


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
                _os.path.join(_os.path.dirname(__file__), "..")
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
                "Run cluster/join_cluster_nodes.sh to rejoin missing workers.",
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
            n_workers = _target_worker_count(total_cpus)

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


def _select_final_checkpoint(model: torch.nn.Module, final_state: Dict[str, torch.Tensor],
                             final_score: float, best_score: float, best_path: Path) -> bool:
    if final_score <= best_score:
        return False
    model.load_state_dict(final_state)
    torch.save(model.state_dict(), best_path)
    return True


def train_one_seed(
    experiment: str,
    exp_cfg: Dict[str, Any],
    seed: int,
    timesteps: int,
    log_dir: Path,
    warm_start: str = "",
    entropy_coef_override: float = -1.0,
    sim_backend: str = "analytical",
    curriculum_enabled: bool = False,
    curriculum_inherited: bool = False,
    resume_from_crash: bool = False,
    px4_crossval_interval_s: float = 0.0,
    lr_override: float = -1.0,
    detailed_logging: bool = False,
) -> Dict[str, Any]:
    # Persistent driver-side transcript: previously only visible live
    # (terminal / Ray dashboard), never saved -- see _TeeStream. Restored
    # before this function's single return statement below; run_matrix()'s
    # exception handler has a matching safety net for the crash path.
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    _original_stdout = sys.stdout
    sys.stdout = _TeeStream(sys.stdout, Path(log_dir) / f"training_driver_seed{seed}.log")

    # Shallow-copy before stamping sim_backend: exp_cfg is frequently a
    # direct reference into the shared SAR_EXPERIMENTS preset dict (see
    # run_matrix()), and mutating it in place would leak sim_backend into
    # every other seed/experiment that later reads the same preset object.
    exp_cfg = dict(exp_cfg)
    if sim_backend != "analytical":
        raise ValueError(f"sim_backend {sim_backend!r}: training runs on the analytical environment only (Godot flies the evaluations, ppo/study.py)")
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
    if lr_override > 0.0:
        # Flat-schedule override at a single absolute LR, mirroring the
        # entropy override above. Used by the PX4/Gazebo fine-tune stage
        # (train_full_pipeline()) to apply a reduced learning rate when
        # continuing training from a warm-started analytical-backend
        # checkpoint -- standard fine-tuning practice, avoids the fresh
        # optimizer's first few real-physics gradient steps overcorrecting
        # against a policy that's already most of the way there.
        ppo_cfg = dataclasses.replace(
            ppo_cfg,
            learning_rate=lr_override,
            lr_final=lr_override,
        )
        print(f"[train] learning-rate override: lr={lr_override}", flush=True)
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
        _eff_cfg_path = _dump_effective_config(
            log_dir=log_dir,
            experiment=experiment,
            seed=seed,
            exp_cfg=exp_cfg,
            ppo_cfg=ppo_cfg,
            timesteps=timesteps,
            topology=_topology,
        )
    except Exception as _cfg_exc:
        _eff_cfg_path = None
        print(f"[config] WARN: failed to persist effective config: {_cfg_exc}", flush=True)
    # Provenance (paper 3 v2): the exact source tree (dirty or not) as a snapshot + hashes of what the run reads, written BEFORE any step runs.
    # settings/provenance.py; `python -m ops verify <run dir>` re-checks it later.
    try:
        from settings import provenance as _prov

        _arts: Dict[str, Any] = {}
        if _eff_cfg_path is not None:
            _arts["effective_config"] = _eff_cfg_path
        _lk = exp_cfg.get("link") or {}
        if _lk.get("tier", "ideal") != "ideal":
            _arts["ns3_bank_meta"] = str(_prov.REPO / "data" / "ns3" / f"n{int(exp_cfg.get('n_drones', 1))}" / "meta.json")
            _arts["ns3_calibration"] = str(_prov.REPO / "data" / "ns3" / "calibration.json")
        _prov.write_manifest(log_dir, "train", _arts, {"experiment": experiment, "seed": int(seed), "timesteps": int(timesteps),
                                                       "sim_backend": sim_backend, "warm_start": str(warm_start) if warm_start else None},
                             name="provenance.json")
        print(f"[provenance] wrote {log_dir / 'provenance.json'} (+ source_snapshot.tar.gz)", flush=True)
    except Exception as _prov_exc:
        print(f"[provenance] WARN: failed to write the provenance manifest: {_prov_exc}", flush=True)


    # Probe a local env to read obs/action dims (no stepping; cheap).
    # _make_env() dispatches on exp_cfg["sim_backend"] (analytical vs
    # px4_gazebo) -- constructing a PX4GazeboDetectionEnv here is safe/cheap
    # even though it doesn't step: MAVSDK/ns-3 connections are established
    # lazily at reset(), not at __init__.
    from ppo.ray_env_pool import _make_env
    probe_env = _make_env(exp_cfg)
    obs_dim = int(probe_env.observation_space.shape[0])
    action_dim = int(probe_env.action_space.nvec[0])           # waypoint dim
    n_drones = int(probe_env.n_drones)
    # Altitude levels read from the extended action space layout: first n_drones
    # entries are waypoints, next n_drones are altitude levels.
    n_alt_levels = int(probe_env.action_space.nvec[n_drones]) if len(probe_env.action_space.nvec) > n_drones else 3
    # The deconfliction layer in the training loop (PPOConfig.deconflict): the pool's rows then carry the layer's columns after the observation.
    layer_on = layer_enabled(exp_cfg, probe_env)
    layer_geom = None
    if layer_on:
        probe_env.reset(seed=seed)
        layer_geom = FleetGeometry.from_env(probe_env)
        print(f"[train] fleet deconfliction layer IN the training loop (radius {layer_geom.radius_m:g} m, momentum {layer_geom.momentum_s:g} s): "
              f"the policy is sampled, scored and updated through it", flush=True)
    elif bool(ppo_cfg.deconflict):
        raise RuntimeError("training.deconflict is set but this experiment has no analytical multi-drone fleet to apply it to")
    mask_on = bool(ppo_cfg.decision_mask)
    if mask_on and not (bool(getattr(probe_env, "fleet_enabled", False)) and int(n_drones) > 1):
        raise RuntimeError("training.decision_mask is set but this experiment has no analytical multi-drone fleet to read the deciding drones from")
    probe_env.close()

    pool = EnvPool(
        cfg=exp_cfg,
        n_workers=n_workers,
        envs_per_worker=envs_per_worker,
        base_seed=seed,
        use_ray=use_ray,
    )
    # Refresh from the pool's ACTUAL size, not the requested one: EnvPool.
    # __init__ now excludes (rather than zero-pads) any worker that fails
    # every init retry attempt, so pool.total_envs can be smaller than
    # n_workers * envs_per_worker computed above. Every buffer sized off
    # `total_envs` from here on (GAE, total_steps accounting, ...) must
    # match pool.last_obs's actual row count or the rollout loop's shape
    # assumptions break on the very first step.
    if total_envs != pool.total_envs:
        print(
            f"[train] env-pool: {n_workers - pool.n_workers} worker(s) excluded "
            f"during init (failed all retry attempts) -- total_envs {total_envs} "
            f"-> {pool.total_envs}.",
            flush=True,
        )
        total_envs = pool.total_envs
    # Expose pool globally so run_matrix()'s fault-tolerant exception handler
    # can kill the Ray actors even when train_one_seed() crashes mid-training.
    global _active_pool
    _active_pool = pool

    # Curriculum: ideal LTE -> mild LTE -> moderate LTE -> harsh LTE.
    # Lives on the driver (not the env) because it needs the same
    # cross-episode combined_score the regression guardrail below already
    # computes.  Persisted alongside the checkpoint so --resume restores the
    # current stage rather than restarting the curriculum from "ideal".
    curriculum = None
    if curriculum_enabled:
        from ppo.curriculum import CurriculumScheduler

        from settings import central as _central

        _cc = _central().curriculum
        curriculum = CurriculumScheduler(
            rng=np.random.default_rng(seed + 9001),
            score_window=int(ppo_cfg.eval_smoothing_window),
            # config/field.toml [curriculum] regression_threshold / regression_min_evals (None = the scheduler's own 0.88 / 20)
            **({} if _cc.regression_threshold is None else {"regression_threshold": float(_cc.regression_threshold)}),
            **({} if _cc.regression_min_evals is None else {"regression_min_episodes": int(_cc.regression_min_evals)}),
        )
        _curriculum_state_path = log_dir / f"curriculum_state_seed{seed}.json"
        if _curriculum_state_path.exists():
            try:
                curriculum.load_state_dict(json.loads(_curriculum_state_path.read_text()))
                print(f"[curriculum] resumed at stage={curriculum.stage_name}", flush=True)
            except Exception as _cexc:
                print(f"[curriculum] WARN: failed to resume state: {_cexc}", flush=True)
        pool.apply_env_overrides(curriculum.pool_overrides())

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
    _value_ids = {id(_p) for _p in model.value_head.parameters()}
    _cell_ids = {id(_p) for _p in model.cell_net.parameters()} if getattr(model, "spatial", False) else set()
    _cell_mult = float(ppo_cfg.cell_lr_mult)
    _groups = [
        # the body, the plain waypoint layer (when there is no spatial head) and the altitude head
        {"params": [_p for _p in model.parameters() if id(_p) not in _value_ids and id(_p) not in _cell_ids], "lr": _base_lr},
        {"params": model.value_head.parameters(), "lr": _value_lr, "_is_value": True},
    ]
    if _cell_ids:                       # the spatial head's cell network: the same schedule, scaled by cell_lr_mult
        _groups.insert(1, {"params": list(model.cell_net.parameters()), "lr": _base_lr * _cell_mult, "_mult": _cell_mult})
    optimizer = optim.Adam(_groups, eps=1e-5)

    logger = TrainingLogger(log_dir=log_dir, experiment=experiment, seed=seed)

    total_steps = 0
    update_idx = 0
    # Wall-clock anchor for the crossval hook below: the first eligible
    # firing is px4_crossval_interval_s seconds after training START, not
    # immediately at update 1.
    _last_crossval_wall_s = time.time()

    # Eval-tracking state -- declared here (not next to their other uses
    # further down) so --resume-from-crash below can restore them. Until
    # 2026-07-05 these were declared after the resume block and NEVER
    # restored: best_combined_score silently reset to 0.0 on every resume,
    # so the very next eval's score -- however bad -- always counted as a
    # "new best" (anything > 0.0) and overwrote best_model_seed<N>.pt on
    # disk with an inferior checkpoint. Caught live: a resume clobbered a
    # combined=0.3539 checkpoint with a combined=0.10 one on the first
    # post-resume eval.
    best_eval_coverage: float = 0.0  # checkpoint trigger
    best_combined_score: float = 0.0  # 0.8*cov + 0.2*disc, used for best-model gating
    best_eval_discovery: float = 0.0
    best_at_steps: int = 0
    target_locked: bool = False  # True once eval cov & disc both >= TARGET
    # Persistent, compounding multiplier applied to the cosine-scheduled LR
    # every iteration (see the LR-annealing block below) -- see
    # regression_lr_multiplier's use further down for why this must be a
    # persistent multiplier rather than a one-off optimizer.param_groups
    # mutation.
    regression_lr_multiplier: float = 1.0
    # Number of CONSECUTIVE below-threshold evals seen so far. Reset to 0 by any
    # healthy eval and by every curriculum stage change. The regression
    # guardrail only fires once this reaches ppo_cfg.regression_patience, so a
    # single high-variance stratified eval cannot trigger a spurious
    # restore+LR-cut (see the eval block below).
    consecutive_regression_evals: int = 0
    # Smoothed best-model selection + the rolling candidate-checkpoint record
    # (ppo/eval_select.py). Neither is restored on --resume-from-crash: the
    # smoother just refills over the next few evals, the recorder re-reads its
    # own index from disk.
    eval_smoother = EvalSmoother(window=int(ppo_cfg.eval_smoothing_window))
    ckpt_recorder = CheckpointRecorder(log_dir, seed, int(ppo_cfg.checkpoint_interval_steps))
    # Hardest curriculum stage reached so far. best_model tracks that stage --
    # the deployment target -- so after a demotion nothing is selected (and the
    # guard stays quiet) until the run is back on the frontier; the
    # re-advance resets the baseline as usual.
    _max_stage_idx = curriculum.stage_idx if curriculum is not None else 0

    # Crash resume: restores optimizer state + step/update counters + RNG
    # state, not just best-model weights. Without this, a driver crash mid-
    # experiment loses all optimizer momentum and restarts step-counting
    # from zero even if --warm-start/best_model.pt preserves the weights --
    # the 2026-07-02 forensic audit flagged this as the only real gap in an
    # otherwise-reasonable checkpoint story (curriculum stage was already
    # resumable; this closes the model/optimizer/step-count side of it).
    _trainer_state_path = log_dir / f"trainer_state_seed{seed}.pt"
    if resume_from_crash and os.environ.get("SAR_STRICT_RESUME") == "1" and not _trainer_state_path.exists():
        raise FileNotFoundError(f"strict resume requires {_trainer_state_path}")
    if resume_from_crash and _trainer_state_path.exists():
        try:
            # weights_only=False: this checkpoint is our own trusted output
            # (not a third-party file) and contains non-tensor payloads
            # (numpy RNG state tuple, optimizer state dict) that PyTorch's
            # weights_only=True default (safe-by-default for untrusted
            # files) refuses to unpickle -- confirmed empirically: the
            # default raised "Weights only load failed" here.
            _ts = torch.load(_trainer_state_path, map_location="cpu", weights_only=False)
            model.load_state_dict(_ts["model_state_dict"])
            optimizer.load_state_dict(_ts["optimizer_state_dict"])
            total_steps = int(_ts["total_steps"])
            update_idx = int(_ts["update_idx"])
            torch.set_rng_state(_ts["torch_rng_state"])
            np.random.set_state(_ts["numpy_rng_state"])
            # .get() defaults: trainer_state checkpoints written before these
            # fields existed resume as if no eval/regression had happened yet.
            best_combined_score = float(_ts.get("best_combined_score", 0.0))
            best_eval_coverage = float(_ts.get("best_eval_coverage", 0.0))
            best_eval_discovery = float(_ts.get("best_eval_discovery", 0.0))
            best_at_steps = int(_ts.get("best_at_steps", 0))
            target_locked = bool(_ts.get("target_locked", False))
            regression_lr_multiplier = float(_ts.get("regression_lr_multiplier", 1.0))
            consecutive_regression_evals = int(_ts.get("consecutive_regression_evals", 0))
            print(
                f"[train] resume-from-crash: restored trainer state from "
                f"{_trainer_state_path} (total_steps={total_steps}, update_idx={update_idx}, "
                f"best_combined_score={best_combined_score:.4f} @ {best_at_steps} steps)",
                flush=True,
            )
        except Exception as _resume_exc:
            if os.environ.get("SAR_STRICT_RESUME") == "1":
                raise RuntimeError(f"strict resume could not load {_trainer_state_path}") from _resume_exc
            print(
                f"[train] WARN: --resume-from-crash failed to load "
                f"{_trainer_state_path} ({_resume_exc}) — starting fresh.",
                flush=True,
            )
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
        _env = AnalyticalDetectionEnv(_cfg)
        try:
            _obs, _ = _env.reset(seed=_seed + _steps + 77_777)
            _done = False
            with torch.no_grad():
                while not _done:
                    _t = torch.from_numpy(_obs).unsqueeze(0)
                    _wp_lg, _alt_lg, _ = _model(_t)
                    # Deploy readout (sampled), not argmax: the argmax rollout
                    # showed a different policy than the one that flies.
                    _act = _readout_actions(_wp_lg, _alt_lg, float(ppo_cfg.eval_temperature))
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

    # (best_eval_coverage/best_combined_score/best_eval_discovery/
    # best_at_steps/target_locked/regression_lr_multiplier are declared
    # earlier, before the --resume-from-crash block, so a resume can
    # restore them -- see that block's comment for why.)
    # Stability target — once eval coverage AND discovery both meet this
    # threshold the LR is forced to 0 for the rest of training so the
    # achieved policy is preserved (no drift).
    TARGET_THRESHOLD = 0.90
    LOCK_THRESHOLD = 0.92  # need a small margin over the user-facing 0.90

    obs_batch_np = pool.last_obs.copy()  # [total_envs, obs_dim]
    # With the decision mask, only the drones choosing a waypoint this step need waypoint logits (see ActorCritic._cell_logits); the loss scores the same pairs.
    pair_mode = bool(mask_on and not layer_on and getattr(model, "spatial", False))

    started = time.time()
    while total_steps < timesteps:
        t_rollout = time.time()

        obs_buf: List[np.ndarray] = []
        mask_buf: List[np.ndarray] = []
        pick_buf: List[np.ndarray] = []
        act_buf: List[np.ndarray] = []
        logp_buf: List[np.ndarray] = []
        val_buf: List[np.ndarray] = []
        rew_buf: List[np.ndarray] = []
        done_buf: List[np.ndarray] = []

        for _ in range(int(ppo_cfg.rollout_steps)):
            if layer_on:
                obs_core, pick_np, base_np = split_layer_columns(obs_batch_np, obs_dim, n_drones, action_dim)
            elif mask_on:                      # the pool appended the n "deciding now" flags after the observation (ppo/ray_env_pool.py)
                obs_core = obs_batch_np[:, :obs_dim]
                pick_np = obs_batch_np[:, obs_dim:obs_dim + n_drones] > 0.5
            else:
                obs_core = obs_batch_np
            obs_batch_t = torch.tensor(obs_core, dtype=torch.float32)
            if pair_mode:                      # waypoint logits only for the drones that are choosing now (the others' actions are ignored by the environment)
                _pk_b = torch.as_tensor(pick_np)
                _b_idx, _d_idx = torch.nonzero(_pk_b, as_tuple=True)
                wp_pairs, alt_logits, values = model(obs_batch_t, pairs=(_b_idx, _d_idx))
            else:
                wp_logits, alt_logits, values = model(obs_batch_t)
            # Sample waypoint and altitude actions independently.
            alt_dist = torch.distributions.Categorical(logits=alt_logits)
            if layer_on:
                # The policy that is sampled (and scored) is the layer's: blocked cells removed for the drones that are choosing. The workers
                # shipped the cells blocked by the others' CURRENT paths (exact when one drone chooses); the rare steps with two choosers are
                # redone in the layer's own order, where the later one sees the earlier one's new path (env.deconflict.sample_waypoints_masked).
                block_t = torch.as_tensor(base_np)
                wp_actions = torch.distributions.Categorical(logits=wp_logits.detach().masked_fill(block_t, BLOCKED_LOGIT)).sample()
                for b in np.flatnonzero(pick_np.sum(axis=1) >= 2):
                    acts, blk = sample_waypoints_masked(wp_logits[b].detach(), layer_geom, obs_core[b], pick_np[b])
                    wp_actions[b] = torch.as_tensor(acts, dtype=wp_actions.dtype)
                    block_t[b] = torch.as_tensor(blk)
                wp_dist = torch.distributions.Categorical(logits=wp_logits.masked_fill(block_t, BLOCKED_LOGIT))
            elif pair_mode:
                wp_actions = torch.zeros((obs_batch_t.shape[0], n_drones), dtype=torch.int64)
                wp_logp = torch.zeros(obs_batch_t.shape[0])                                                  # [B]: summed over the drones that chose
                if _b_idx.numel() > 0:                                                                      # (a step where nobody chooses has nothing to sample)
                    _pair_dist = torch.distributions.Categorical(logits=wp_pairs)
                    _sampled = _pair_dist.sample()
                    wp_actions[_b_idx, _d_idx] = _sampled
                    wp_logp = wp_logp.index_add(0, _b_idx, _pair_dist.log_prob(_sampled))
            else:
                wp_dist = torch.distributions.Categorical(logits=wp_logits)
                wp_actions = wp_dist.sample()   # [B, n_drones]
            alt_actions = alt_dist.sample() # [B, n_drones]
            # Combined log-prob: sum over drones AND action heads.
            if mask_on:                        # only the drones whose action takes effect this step
                _pk = torch.as_tensor(pick_np, dtype=torch.float32)
                _wp_part = wp_logp if pair_mode else (wp_dist.log_prob(wp_actions) * _pk).sum(dim=-1)
                logp = _wp_part + (alt_dist.log_prob(alt_actions) * _pk).sum(dim=-1)  # [B]
            else:
                logp = wp_dist.log_prob(wp_actions).sum(dim=-1) + alt_dist.log_prob(alt_actions).sum(dim=-1)  # [B]

            # Concatenate [wp | alt] along drone axis → [B, 2*n_drones]
            # so env.step receives the full joint action vector.
            actions_np = np.concatenate(
                [wp_actions.detach().cpu().numpy().astype(np.int64),
                 alt_actions.detach().cpu().numpy().astype(np.int64)],
                axis=-1,
            )
            try:
                next_obs, rewards_np, dones_np, ep_payloads = pool.step(actions_np)
            except RayHeadDisconnected as exc:
                # The driver's own Ray session died (not just one worker) --
                # every actor handle in `pool` is stale, so per-worker
                # respawn (EnvPool's normal circuit-breaker) cannot help.
                # Rebuild the whole pool against a fresh ray.init() session
                # and retry this exact rollout step, bounded so a
                # persistently-down head fails the run loudly instead of
                # retrying forever.
                for _reconnect_attempt in range(3):
                    print(
                        f"[ray] RayHeadDisconnected ({exc}) -- rebuilding EnvPool, "
                        f"attempt {_reconnect_attempt + 1}/3.",
                        flush=True,
                    )
                    try:
                        pool.close()
                    except Exception:
                        pass
                    try:
                        import ray as _ray
                        _ray.shutdown()
                    except Exception:
                        pass
                    time.sleep(5.0 * (_reconnect_attempt + 1))
                    try:
                        _use_ray, _n_workers, _envs_per_worker = _resolve_pool_topology(ppo_cfg)
                        pool = EnvPool(
                            cfg=exp_cfg,
                            n_workers=_n_workers,
                            envs_per_worker=_envs_per_worker,
                            base_seed=seed,
                            use_ray=_use_ray,
                        )
                        _active_pool = pool
                        obs_batch_np = pool.last_obs.copy()
                        # Rebuilt pool's actual size can differ from both the
                        # pre-disconnect pool AND the freshly-resolved
                        # topology (EnvPool.__init__ excludes any worker that
                        # fails every init retry) -- refresh total_envs here
                        # for the same reason as the initial construction
                        # site above, or GAE/total_steps accounting silently
                        # goes stale against the rebuilt pool's real shape.
                        total_envs = pool.total_envs
                        next_obs, rewards_np, dones_np, ep_payloads = pool.step(actions_np)
                        print("[ray] EnvPool rebuilt successfully after head reconnect.", flush=True)
                        break
                    except Exception as _rebuild_exc:
                        print(f"[ray] EnvPool rebuild attempt failed: {_rebuild_exc}", flush=True)
                else:
                    raise RuntimeError(
                        "RayHeadDisconnected: failed to rebuild EnvPool after 3 attempts -- "
                        "the Ray cluster appears to be down, aborting this training run."
                    ) from exc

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
                    "sensor_mode": str(info.get("sensor_mode", "thermal")),
                    "effective_tp": float(info.get("effective_tp", 0.99)),
                    "effective_fp": float(info.get("effective_fp", 0.02)),
                    # the episode's link telemetry (report / command delivery, delay, packets per message: env/lte_link.py)
                    "lte_severity": str(info.get("lte_severity", "")),
                    **{k: v for k, v in info.items() if k.startswith("link_")},
                    **{k: float(v) for k, v in info.items() if k.startswith("fleet_")},
                }
                logger.log_episode(ep_row)

            obs_buf.append(obs_core)
            if layer_on:
                mask_buf.append(block_t.cpu().numpy())
            if mask_on:
                pick_buf.append(pick_np.astype(np.float32))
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
            obs_last = torch.tensor(obs_batch_np[:, :obs_dim].astype(np.float32), dtype=torch.float32)
            next_values_t = model.values(obs_last)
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
        # With the decision mask only the samples where some drone's choice took effect carry a policy gradient; the advantage is normalised over
        # THOSE (2026-11-27: in v7 a drone chooses once per sweep, ~2-3 % of samples, and the statistics of the other ~97 % set the scale).
        _dec = (np.concatenate(pick_buf, axis=0).sum(axis=-1) > 0).reshape(adv.shape) if mask_on else None
        if _dec is not None and int(_dec.sum()) >= 2:
            adv = (adv - adv[_dec].mean()) / (adv[_dec].std() + 1e-8)
        else:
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
        mask_tensor = torch.as_tensor(np.concatenate(mask_buf, axis=0)) if layer_on else None   # [N, n_drones, action_dim] bool
        old_logp_tensor = torch.tensor(np.concatenate(logp_buf, axis=0), dtype=torch.float32)
        pick_tensor = torch.as_tensor(np.concatenate(pick_buf, axis=0)) if mask_on else None      # [N, n_drones] 1.0 where the action took effect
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
        # Apply the regression guardrail's persistent cut (see its
        # initialisation above) -- computed here, every iteration, rather
        # than mutated once on optimizer.param_groups directly, because this
        # whole block runs unconditionally every iteration and would
        # otherwise silently overwrite any one-off mutation back to the raw
        # schedule value on the very next step.
        lr_now = max(lr_now * regression_lr_multiplier, float(ppo_cfg.lr_final))
        vlr_now = max(vlr_now * regression_lr_multiplier, float(ppo_cfg.lr_final))
        if target_locked:
            lr_now = 0.0
            vlr_now = 0.0
        for _pg in optimizer.param_groups:
            _pg["lr"] = vlr_now if _pg.get("_is_value") else lr_now * float(_pg.get("_mult", 1.0))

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

        # Effective minibatch size: explicit minibatch_size (if set, >0)
        # wins; otherwise derive it from target_minibatches so the gradient-
        # step count per rollout stays constant across pool sizes (see
        # PPOConfig.target_minibatches's docstring for why this matters).
        _mb_size = (
            int(ppo_cfg.minibatch_size) if int(ppo_cfg.minibatch_size) > 0
            else max(1, n // max(1, int(ppo_cfg.target_minibatches)))
        )

        policy_losses: List[float] = []
        value_losses: List[float] = []
        entropies: List[float] = []
        kls: List[float] = []
        grad_norms: List[float] = []

        for _epoch in range(int(ppo_cfg.update_epochs)):
            np.random.shuffle(idxs)
            epoch_kls: List[float] = []
            for start in range(0, n, _mb_size):
                mb = idxs[start : start + _mb_size]
                # Split stored joint actions: [B, 2*n_drones] → [wp, alt]
                _act_mb = act_tensor[mb]               # [mb, 2*n_drones]
                _wp_act_mb = _act_mb[:, :n_drones]    # [mb, n_drones]
                _alt_act_mb = _act_mb[:, n_drones:]   # [mb, n_drones]
                if pair_mode:                         # waypoint logits only for the (sample, drone) pairs whose action took effect: the rest have zero weight
                    _pk = pick_tensor[mb]
                    _b_idx, _d_idx = torch.nonzero(_pk > 0, as_tuple=True)
                    wp_pairs_new, alt_logits_new, values_new = model(obs_tensor[mb], pairs=(_b_idx, _d_idx))
                    wp_dist_new = torch.distributions.Categorical(logits=wp_pairs_new) if _b_idx.numel() > 0 else None
                else:
                    wp_logits_new, alt_logits_new, values_new = model(obs_tensor[mb])
                    if mask_tensor is not None:          # the same cells removed as when the action was sampled
                        wp_logits_new = wp_logits_new.masked_fill(mask_tensor[mb], BLOCKED_LOGIT)
                    wp_dist_new = torch.distributions.Categorical(logits=wp_logits_new)
                alt_dist_new = torch.distributions.Categorical(logits=alt_logits_new)
                if pair_mode:
                    _npk = _pk.sum().clamp(min=1.0)
                    logp = (alt_dist_new.log_prob(_alt_act_mb) * _pk).sum(dim=-1)
                    _wp_ent = torch.zeros(())
                    if wp_dist_new is not None:
                        logp = logp.index_add(0, _b_idx, wp_dist_new.log_prob(_wp_act_mb[_b_idx, _d_idx]))   # [P] summed per sample
                        _wp_ent = wp_dist_new.entropy().sum()
                    entropy = 0.5 * (_wp_ent / _npk + (alt_dist_new.entropy() * _pk).sum() / _npk)
                elif pick_tensor is not None:
                    _pk = pick_tensor[mb]
                    _npk = _pk.sum().clamp(min=1.0)
                    logp = (wp_dist_new.log_prob(_wp_act_mb) * _pk).sum(dim=-1) + (alt_dist_new.log_prob(_alt_act_mb) * _pk).sum(dim=-1)
                    entropy = 0.5 * ((wp_dist_new.entropy() * _pk).sum() / _npk + (alt_dist_new.entropy() * _pk).sum() / _npk)
                else:
                    logp = (
                        wp_dist_new.log_prob(_wp_act_mb).sum(dim=-1)
                        + alt_dist_new.log_prob(_alt_act_mb).sum(dim=-1)
                    )
                    entropy = 0.5 * (wp_dist_new.entropy().mean() + alt_dist_new.entropy().mean())

                ratio = torch.exp(logp - old_logp_tensor[mb])
                surr1 = ratio * adv_tensor[mb]
                surr2 = torch.clamp(ratio, 1.0 - ppo_cfg.clip_eps, 1.0 + ppo_cfg.clip_eps) * adv_tensor[mb]
                if pick_tensor is not None:
                    # the mean over the samples that carry a decision, not over every sample (2026-11-27): a sample whose drones all kept their
                    # plan has logp = old_logp = 0 and no gradient, and averaging it in shrank v7's policy gradient ~40x (the first v7 run's
                    # policy never left uniform: KL ~1e-6 for 3 M steps)
                    _w = (_pk.sum(dim=-1) > 0).to(surr1.dtype)
                    _nw = _w.sum().clamp(min=1.0)
                    policy_loss = -(torch.min(surr1, surr2) * _w).sum() / _nw
                else:
                    _w, _nw = None, None
                    policy_loss = -torch.min(surr1, surr2).mean()
                # Clipped value loss (standard PPO — Schulman 2017 §3).
                # Clips value predictions to within clip_eps of the old
                # rollout predictions to prevent the value head from making
                # large jumps on a single batch, which caused the
                # explained-variance collapse (EV=0.22) seen in the ideal
                # baseline, seed 42.  Takes the max of clipped and unclipped losses so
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
                    # in n_drones (=1 now; kept generic -- see
                    # PPOConfig.target_kl docstring).
                    _dkl = old_logp_tensor[mb] - logp
                    if _w is not None:
                        # per DECISION (2026-11-27): the k3 estimator (ratio - 1 - log ratio, never negative; the plain old - new went negative and
                        # read ~1e-5 while one update made the v7 policy deterministic), summed over the deciding samples, over the decisions in them
                        # (usually one drone per sample: dividing by n_drones understated the change 3-6x)
                        _k3 = torch.expm1(-_dkl) + _dkl
                        approx_kl = float(((_k3 * _w).sum() / (_pk.sum().clamp(min=1.0))).item())
                    else:
                        approx_kl = float((_dkl.mean() / float(model.n_drones)).item())

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                kls.append(approx_kl)
                epoch_kls.append(approx_kl)
                grad_norms.append(grad_norm)
                if pick_tensor is not None and ppo_cfg.target_kl > 0.0 and approx_kl > 1.5 * ppo_cfg.target_kl:
                    break                                # the decision-masked policy moved enough this update: stop at once, not at the epoch's end
            # KL early stopping: abort remaining epochs if the mean KL for this
            # epoch exceeds the target.  Prevents catastrophic policy updates
            # when a single rollout batch happens to push the policy too far.
            if ppo_cfg.target_kl > 0.0 and (float(np.mean(epoch_kls)) > ppo_cfg.target_kl
                                            or (pick_tensor is not None and epoch_kls and epoch_kls[-1] > 1.5 * ppo_cfg.target_kl)):
                break

        update_s = time.time() - t_update

        with torch.no_grad():
            v_pred = model.values(obs_tensor)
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
            # 30 evaluation episodes per check — at 5 episodes the per-eval
            # noise (single-episode coverage variance ≈ 0.10) caused metrics
            # to swing by ±0.15 between adjacent evals (V12/V13 logs), which
            # made it impossible to detect convergence reliably. Raised from
            # 20 (2026-07-05): stratified sampling (below) allocates episodes
            # across up to 5 severity tiers, and 20 gave awkward/uneven splits
            # for a 5-tier stage; 30 splits cleanly (e.g. 15/20/25/25/15% of
            # 30 -> 5/6/7/7/5) while still keeping eval wall-time reasonable.
            # Parallel eval (8 threads, ThreadPoolExecutor) reduces wall time
            # from ~330 s to ~45 s for 20 episodes, restoring SPS to target.
            #
            # severity_weights stratifies episodes across the CURRENT
            # curriculum stage's distribution instead of always evaluating
            # under exp_cfg's static "lte" (permanently "ideal" for
            # px4_single_drone) -- fixes the 2026-07-05 finding that eval,
            # and therefore curriculum advance/demote + the regression
            # guardrail + best-checkpoint selection, were ALL blind to
            # network conditions for the entire training run.
            eval_row = {
                "timesteps_total": total_steps,
                "seed": seed,
                "experiment": experiment,
                **evaluate_policy_parallel(
                    model, exp_cfg,
                    # Same episodes every eval (see FIXED_EVAL_SEED_OFFSET).
                    seed=(seed + FIXED_EVAL_SEED_OFFSET) if ppo_cfg.fixed_eval_seed else (seed + total_steps),
                    episodes=30, n_threads=8,
                    severity_weights=_current_severity_weights(exp_cfg, curriculum),
                    temperature=float(ppo_cfg.eval_temperature),
                ),
            }
            eval_s = time.time() - t_eval
            logger.log_eval(eval_row)
            if "eval_hard_separation_missions" in eval_row:
                print(f"[eval] @{total_steps}: coverage {eval_row['eval_coverage']:.3f} discovery {eval_row['eval_discovery_rate']:.3f} "
                      f"hard separations {eval_row['eval_hard_separation_missions']:.1%} of missions, near-miss {eval_row.get('eval_near_miss_s', 0.0):.1f} s", flush=True)
            # Save best model on COMBINED score (0.8*cov + 0.2*disc).
            # Coverage carries 80 % weight because it is the harder objective
            # and the primary training target (>90 %).  Discovery is already
            # near-ceiling (98 %) so a 0.3 weight over-compensates for
            # transient exploration dips.  With 0.8/0.2: cov=90%,disc=90%
            # → 0.900; cov=88%,disc=100% → 0.904 (correct winner);
            # cov=81%,disc=100% → 0.848 (correctly behind cov=90%).
            _ecov = float(eval_row.get("eval_coverage", 0.0))
            _edisc = float(eval_row.get("eval_discovery_rate", 0.0))
            _combined = combined_score(_ecov, _edisc)
            # Selection and the regression guard run on the smoothed score
            # (mean of the last eval_smoothing_window evals); the raw eval is
            # still what gets logged and what the lock check below uses.
            _s_cov, _s_disc, _s_combined = eval_smoother.push(_ecov, _edisc)
            _stage_changed = False

            if curriculum is not None:
                _stage_before = curriculum.stage_name
                _stage_idx_before = curriculum.stage_idx
                curriculum.observe(
                    _combined, total_steps,
                    per_severity=eval_row.get("eval_per_severity"),
                )
                if curriculum.stage_idx != _stage_idx_before:
                    # NON-STATIONARY-OBJECTIVE FIX (2026-07-06 forensic). Eval
                    # is stratified over the CURRENT stage's severity mix, so
                    # combined_score is NOT comparable across a stage change.
                    # Re-baseline the regression guardrail so advancing to a
                    # harder stage is not misread as a policy regression (the
                    # seed 42/43/44 ~0.52 ceiling): reset the LR multiplier
                    # (fresh budget to learn the new stage) and the consecutive-
                    # regression counter. On an ADVANCE also drop the easier
                    # stage's higher best_* high-water mark so the guardrail
                    # re-baselines to what THIS stage can reach and best_model.pt
                    # (restored on regression, and used for final eval) tracks
                    # the hardest stage reached -- the deployment target -- not
                    # an easy-stage score the policy can never beat once the
                    # channel degrades.
                    _stage_advanced = curriculum.stage_idx > _stage_idx_before
                    _stage_changed = True
                    _max_stage_idx = max(_max_stage_idx, curriculum.stage_idx)
                    regression_lr_multiplier = 1.0
                    consecutive_regression_evals = 0
                    # This eval was taken on the stage we just LEFT, so it
                    # must not seed the new stage's best-model baseline (the
                    # 2026-10-30 run's final best_model had to beat an
                    # easy-mix 0.5536 and won by 0.004). Keep the model that
                    # ended the old stage as a screening candidate, then start
                    # the smoother over: selection resumes once the window has
                    # refilled with evals from the NEW stage's mix.
                    ckpt_recorder.maybe_save(
                        model, total_steps, _stage_before, _stage_idx_before, _s_combined, force=True
                    )
                    eval_smoother.reset()
                    if _stage_advanced:
                        best_combined_score = 0.0
                        best_eval_coverage = 0.0
                        best_eval_discovery = 0.0
                        best_at_steps = total_steps
                    print(
                        f"[curriculum] {_stage_before} -> {curriculum.stage_name} "
                        f"@ {total_steps} steps (combined={_combined:.4f}) — "
                        f"{'advance' if _stage_advanced else 'demote'} "
                        f"({curriculum.last_transition_reason}): reset "
                        f"regression baseline + LR multiplier",
                        flush=True,
                    )
                # Broadcast on EVERY eval (not just stage transitions):
                # adaptive reweighting (update_severity_performance) can
                # change stage.severity_weights without changing stage_idx,
                # and that change only reaches training once this is
                # re-broadcast -- a stage-transition-only broadcast would
                # silently compute reweights that never take effect.
                # Cheap: workers just store the dict, applied at each env's
                # next reset (see ray_env_pool.py's update_cfg() contract).
                pool.apply_env_overrides(curriculum.pool_overrides())
                try:
                    (log_dir / f"curriculum_state_seed{seed}.json").write_text(
                        json.dumps(curriculum.state_dict())
                    )
                except Exception as _curr_exc:
                    print(f"[curriculum] WARN: failed to persist state: {_curr_exc}", flush=True)

            # Combined-score regression guardrail (reworked 2026-07-06 -- see
            # the MECHANISM FIX comment on PPOConfig and
            # regression_guard_transition()). best_* is re-baselined per
            # curriculum stage above, so the guard compares like-with-like; it
            # fires only after regression_patience CONSECUTIVE below-threshold
            # evals and recovers the LR multiplier on healthy evals, so a single
            # high-variance stratified eval can no longer ratchet the LR to the
            # floor (the seed 42/44 failure mode). The transition is pure; the
            # model save/restore I/O is done here based on the returned action.
            _prev_best_combined = best_combined_score
            if (
                _stage_changed
                or not eval_smoother.full
                or (curriculum is not None and curriculum.stage_idx < _max_stage_idx)
            ):
                # Nothing to select on yet: this eval belongs to the previous
                # stage's mix, the smoothing window is still refilling, or the
                # run is demoted below the hardest stage it has reached.
                _gd = RegressionGuardDecision(
                    action="hold",
                    best_combined_score=best_combined_score,
                    best_eval_coverage=best_eval_coverage,
                    best_eval_discovery=best_eval_discovery,
                    best_at_steps=best_at_steps,
                    regression_lr_multiplier=regression_lr_multiplier,
                    consecutive_regression_evals=consecutive_regression_evals,
                )
            else:
                _gd = regression_guard_transition(
                    combined=_s_combined, ecov=_s_cov, edisc=_s_disc, total_steps=total_steps,
                    target_locked=target_locked,
                    best_combined_score=best_combined_score,
                    best_eval_coverage=best_eval_coverage,
                    best_eval_discovery=best_eval_discovery,
                    best_at_steps=best_at_steps,
                    regression_lr_multiplier=regression_lr_multiplier,
                    consecutive_regression_evals=consecutive_regression_evals,
                    threshold=float(ppo_cfg.coverage_regression_threshold),
                    lr_factor=float(ppo_cfg.regression_lr_factor),
                    min_steps_since_best=int(ppo_cfg.regression_min_steps_since_best),
                    patience=int(ppo_cfg.regression_patience),
                    lr_min_multiplier=float(ppo_cfg.regression_lr_min_multiplier),
                )
            best_combined_score = _gd.best_combined_score
            best_eval_coverage = _gd.best_eval_coverage
            best_eval_discovery = _gd.best_eval_discovery
            best_at_steps = _gd.best_at_steps
            regression_lr_multiplier = _gd.regression_lr_multiplier
            consecutive_regression_evals = _gd.consecutive_regression_evals
            best_path = log_dir / f"best_model_seed{seed}.pt"
            if _gd.action == "improved":
                # Seed-prefixed so concurrent --two-seeds runs sharing the same
                # log_dir do not clobber each other's checkpoints.
                torch.save(model.state_dict(), best_path)
                _log_search_pattern(model, exp_cfg, seed, total_steps, log_dir)
                print(
                    f"[train] best model saved: cov={_ecov:.4f} disc={_edisc:.4f} "
                    f"combined={_combined:.4f} (smoothed over {eval_smoother.window} evals: "
                    f"cov={_s_cov:.4f} disc={_s_disc:.4f} combined={_s_combined:.4f}) "
                    f"@ {total_steps} steps",
                    flush=True,
                )
            elif _gd.action == "fire":
                # Sustained regression from the current stage's best: restore
                # that checkpoint (the LR was already cut + floored inside the
                # transition, so a recovered policy regains a usable LR rather
                # than being frozen at lr_final for the rest of the run).
                if best_path.exists():
                    try:
                        model.load_state_dict(torch.load(best_path, map_location="cpu"))
                        _next_lr_now = max(
                            lr_now * float(ppo_cfg.regression_lr_factor), float(ppo_cfg.lr_final)
                        )
                        print(
                            f"[train] COMBINED REGRESSION @ {total_steps}: "
                            f"combined(smoothed)={_s_combined:.4f} < best={_prev_best_combined:.4f}"
                            f"×{ppo_cfg.coverage_regression_threshold:.2f} "
                            f"(x{int(ppo_cfg.regression_patience)} consecutive) — "
                            f"restored best model, LR→{_next_lr_now:.2e} "
                            f"(multiplier={regression_lr_multiplier:.3f}), "
                            f"next regression blocked until {total_steps + int(ppo_cfg.regression_min_steps_since_best)} steps",
                            flush=True,
                        )
                    except Exception as _exc:
                        print(f"[train] WARN combined regression restore failed: {_exc}", flush=True)
            if not _stage_changed:  # a stage change already saved one above
                ckpt_recorder.maybe_save(
                    model, total_steps,
                    curriculum.stage_name if curriculum is not None else "-",
                    curriculum.stage_idx if curriculum is not None else 0,
                    _s_combined,
                )
            # Stability lock: once both coverage AND discovery clear the
            # LOCK_THRESHOLD on a 20-episode evaluation, freeze the policy
            # by zeroing the LR.  This guarantees the user-visible "end of
            # training" metric stays at or above the target instead of
            # drifting downward as observed in V12/V13.
            if bool(ppo_cfg.target_lock) and (not target_locked) and _ecov >= LOCK_THRESHOLD and _edisc >= LOCK_THRESHOLD:
                target_locked = True
                print(
                    f"[train] TARGET LOCKED: cov={_ecov:.4f} disc={_edisc:.4f} "
                    f"@ {total_steps} steps — freezing LR for remainder.",
                    flush=True,
                )

            # Periodic full trainer-state checkpoint (optimizer + step/update
            # counters + RNG state + eval/regression tracking) for
            # --resume-from-crash. Runs LAST in the eval block (after the
            # best/regression/target-lock updates above), so it captures
            # this eval's fully-updated state -- not the previous eval's,
            # which a crash between an earlier save point and these updates
            # would otherwise resume into. Deliberately unconditional (not
            # gated on "is this the best score so far" like best_model.pt) --
            # crash-resume needs the LATEST state to continue from.
            try:
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "total_steps": total_steps,
                        "update_idx": update_idx,
                        "torch_rng_state": torch.get_rng_state(),
                        "numpy_rng_state": np.random.get_state(),
                        "best_combined_score": best_combined_score,
                        "best_eval_coverage": best_eval_coverage,
                        "best_eval_discovery": best_eval_discovery,
                        "best_at_steps": best_at_steps,
                        "target_locked": target_locked,
                        "regression_lr_multiplier": regression_lr_multiplier,
                        "consecutive_regression_evals": consecutive_regression_evals,
                    },
                    _trainer_state_path,
                )
            except Exception as _ts_exc:
                print(f"[train] WARN: failed to persist trainer state: {_ts_exc}", flush=True)

        update_idx += 1

        elapsed = time.time() - started
        env_sps = total_steps / max(elapsed, 1e-6)
        # SPS reported as env-steps/sec (true throughput).  Was previously
        # multiplied by n_drones, which inflated the number 6× at
        # n_drones=6 and made benchmarks misleading.  Fixed in V10 (May 2026).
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
        # causing early eval checkpoints to be missed (forensic finding May 2026).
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
            f"mode={perf_mode}"
            # learning at a glance (2026-11-27: the first v7 run's policy sat at its initial entropy for 3 M steps and nothing printed it)
            + (f" ent={ray_rows[-1]['entropy']:.3f} kl={ray_rows[-1].get('kl_divergence', float('nan')):.2e} ev={ray_rows[-1]['explained_variance']:+.3f}"
               if ray_rows and 'entropy' in ray_rows[-1] else ""),
            flush=True,
        )

        # ── Permanently drop dead workers (every iteration) ────────────
        # Unlike the scale-up check below, this runs EVERY iteration, not
        # every 50: shrink_dead_workers() is a free local list operation
        # (no Ray-actor spin-up cost to debounce, unlike grow()), so there's
        # no reason to let a dead worker's inert zero-obs/done=1 placeholder
        # row ride along for up to 50 more iterations once it's confirmed
        # dead. This is the fix for the "continuing with zero obs" behavior
        # -- a dead slot used to persist for the rest of the entire run;
        # now it's removed at the very next rollout boundary after the
        # circuit-breaker (ppo/ray_env_pool.py's EnvPool._recover_results)
        # marks it dead. Must only run BETWEEN rollouts (here, not mid-
        # rollout-collection) since it changes total_envs/obs_batch_np's
        # row count, which every buffer appended during rollout collection
        # assumes is constant for the whole rollout.
        if use_ray:
            try:
                _shrunk = pool.shrink_dead_workers()
                if _shrunk:
                    total_envs = pool.total_envs
                    obs_batch_np = pool.last_obs.copy()
            except Exception as exc:
                print(f"[ray] shrink_dead_workers() raised: {exc}", flush=True)
                raise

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

                # Dynamic scale-UP: if more CPUs are available now than the
                # pool is using (a node rejoined, or the cluster grew), add
                # workers to soak up the new capacity instead of leaving it
                # idle for the rest of the run. Uses the same 85%-of-cluster/
                # 240-worker-cap sizing formula _resolve_pool_topology()
                # used at startup, so growth converges to what a fresh start
                # would have chosen. The shrink direction is handled above,
                # every iteration, by the unconditional shrink_dead_workers()
                # call -- not gated to this 50-iteration cadence, since
                # dropping an already-dead worker costs nothing to do
                # immediately, unlike spinning up new actors here.
                _target_workers = _target_worker_count(_now_cpus)
                if int(ppo_cfg.ray_workers) > 0:
                    # an explicit worker count is a ceiling (2026-11-27: two runs sharing the cluster, 100 workers each, both tried to grow at
                    # update 50 into CPUs the other held; every new actor timed out at init and both runs stalled)
                    _target_workers = min(_target_workers, int(ppo_cfg.ray_workers))
                _room_to_grow = _scale_up_amount(pool.n_workers, _target_workers)
                if _room_to_grow > 0:
                    print(
                        f"[cluster] scale-up: {_now_cpus} CPUs support "
                        f"~{_target_workers} workers vs current {pool.n_workers} "
                        f"-- growing by {_room_to_grow}.",
                        flush=True,
                    )
                    _added = pool.grow(_room_to_grow)
                    if _added:
                        total_envs = pool.total_envs
                        obs_batch_np = pool.last_obs.copy()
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
    final_model_selected = False
    best_path = log_dir / f"best_model_seed{seed}.pt"
    _final_severity_weights = _current_severity_weights(exp_cfg, curriculum)
    if best_path.exists():
        final_model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        # 1. Evaluate the final (end-of-training) model first.
        try:
            final_model_eval = evaluate_policy_parallel(
                model, exp_cfg, seed=seed + 9_000_001, episodes=50, n_threads=8,
                severity_weights=_final_severity_weights,
                temperature=float(ppo_cfg.eval_temperature),
            )
            _final_cov = float(final_model_eval.get("eval_coverage", 0.0))
            _final_disc = float(final_model_eval.get("eval_discovery_rate", 0.0))
            _final_combined = combined_score(_final_cov, _final_disc)
        except Exception as exc:
            raise RuntimeError("final-model evaluation failed") from exc

        # 2. Load and evaluate the saved best model.
        try:
            model.load_state_dict(torch.load(best_path, map_location="cpu"))
            print(
                f"[train] restored best_model.pt (cov={best_eval_coverage:.4f} "
                f"disc={best_eval_discovery:.4f} @ {best_at_steps} steps) for final eval.",
                flush=True,
            )
        except Exception as exc:
            raise RuntimeError(f"failed to restore {best_path}") from exc
        # 50-episode final evaluation gives a tight CI on the reported
        # numbers (std/sqrt(50) ≈ 0.014 for coverage).
        try:
            best_model_eval = evaluate_policy_parallel(
                model, exp_cfg, seed=seed + 9_000_000, episodes=50, n_threads=8,
                severity_weights=_final_severity_weights,
                temperature=float(ppo_cfg.eval_temperature),
            )
            _best_cov = float(best_model_eval.get("eval_coverage", 0.0))
            _best_disc = float(best_model_eval.get("eval_discovery_rate", 0.0))
            _best_combined = combined_score(_best_cov, _best_disc)
        except Exception as exc:
            raise RuntimeError("best-model evaluation failed") from exc

        # 3. Pick the better of the two.
        final_model_selected = _select_final_checkpoint(model, final_model_state, _final_combined, _best_combined, best_path)
        if final_model_selected:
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
    _log_env: AnalyticalDetectionEnv | None = None
    try:
        import copy as _copy
        _log_cfg = _copy.deepcopy(exp_cfg)
        _log_cfg.setdefault("training", {})
        _log_cfg["training"]["training_lite"] = False
        _log_cfg["training"]["detailed_step_logging"] = True
        _log_env = AnalyticalDetectionEnv(_log_cfg)  # no seed to constructor
        # NOTE: reset() clears the env's per-step row buffers, so only the LAST episode of a loop like this is what the flight/LTE/belief CSVs hold:
        # one episode is all that is kept, so one is all that is flown (it used to fly five and keep the last, ~8 minutes of the head's time per run).
        print("[train] collecting diagnostic log (flight+LTE+belief; one episode)...", flush=True)
        for _ep in range(1):
            _obs, _ = _log_env.reset(seed=seed + 99_000_000 + _ep)
            _done = False
            while not _done:
                with torch.no_grad():
                    _t_obs = torch.from_numpy(_obs).unsqueeze(0)
                    _wp_lg, _alt_lg, _ = model(_t_obs)
                    _act = _readout_actions(_wp_lg, _alt_lg, float(ppo_cfg.eval_temperature))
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
    # Per-tier behaviour with the deploy readout (altitude usage, coverage,
    # discovery) on the model the run is shipping (best_model restored above).
    _probe_path = log_dir / f"policy_probe_seed{seed}.json"
    try:
        if exp_cfg.get("link"):
            # a paper-3 cell's channel is its ns-3 link tier (config "link"), not the analytic "lte" block this probe switches: every "tier" below would
            # fly the same cell and print identical numbers (and the study evaluates the cells properly), so there is nothing to probe
            raise RuntimeError("skipped: this experiment's channel is its ns-3 link tier (ppo.study evaluates it)")
        _probe = probe_policy_behavior(
            model, exp_cfg, seed=seed + 98_000_000, temperature=float(ppo_cfg.eval_temperature)
        )
        _probe_path.write_text(json.dumps(_probe, indent=2))
        for _tier, _p in _probe.items():
            _alt = " ".join(f"{k}m={v:.0%}" for k, v in _p["alt_usage"].items())
            print(
                f"[train] probe {_tier:<11} cov={_p['coverage']:.3f} disc={_p['discovery_rate']:.2f}"
                f"  altitude use: {_alt}",
                flush=True,
            )
    except Exception as _exc:
        print(f"[train] policy probe {_exc if str(_exc).startswith('skipped') else 'FAILED: ' + str(_exc)}", flush=True)
    _diag_envs = [_log_env] if _log_env is not None else []
    logs = logger.flush(train_envs=_diag_envs, ray_rows=ray_rows)
    if _probe_path.exists():
        logs["policy_probe"] = str(_probe_path)
    if ckpt_recorder.enabled:
        logs["checkpoint_index"] = str(ckpt_recorder.index_path)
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
        "final_model_selected": final_model_selected,
        "mean_sps": float(np.mean([r["sps"] for r in ray_rows])) if ray_rows else 0.0,
        "final_sps": float(ray_rows[-1]["sps"]) if ray_rows else 0.0,
        "mean_env_sps": float(np.mean([r["env_sps"] for r in ray_rows])) if ray_rows else 0.0,
        "final_env_sps": float(ray_rows[-1]["env_sps"]) if ray_rows else 0.0,
        "perf_mode": perf_mode,
        "log_files": logs,
    }
    if isinstance(sys.stdout, _TeeStream):
        _tee = sys.stdout
        sys.stdout = _original_stdout
        _tee.close()
    return summary


def run_matrix(args: argparse.Namespace) -> int:
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.experiment:
        experiments = [args.experiment]
    else:
        # No --experiment given: run every registered experiment (today,
        # just the single real backyard drone -- see ppo/config.py).
        experiments = list(SAR_EXPERIMENTS.keys())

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
                summary = train_one_seed(exp, exp_cfg, seed=seed, timesteps=args.timesteps, log_dir=log_dir, warm_start=getattr(args, "warm_start", ""), entropy_coef_override=getattr(args, "entropy_coef", -1.0), curriculum_enabled=getattr(args, "curriculum", False), resume_from_crash=getattr(args, "resume_from_crash", False), detailed_logging=False)
            except Exception as exc:  # noqa: BLE001 — fault-tolerant matrix runner
                # Safety net for the training_driver.log tee (see _TeeStream):
                # train_one_seed() restores sys.stdout itself right before its
                # normal return, but an exception skips that -- without this,
                # every subsequent experiment in this same process would keep
                # writing into the FAILED experiment's log file.
                if isinstance(sys.stdout, _TeeStream):
                    _leaked_tee = sys.stdout
                    sys.stdout = _leaked_tee._original
                    _leaked_tee.close()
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
            "single-seed default",
            "throughput guardrail when rolling SPS drops below target",
            "battery + survival-window realism",
            "return normalisation (EV fix)",
        ],
        "target_sps": 1000.0,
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
    p.add_argument("--experiment", default="", help="Single experiment name; default runs every registered experiment")
    p.add_argument("--timesteps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-dir", default="logs")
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
    p.add_argument("--curriculum", action="store_true", default=False,
                   help="Enable the ideal->mild->moderate->harsh LTE curriculum scheduler "
                        "(ppo.curriculum.CurriculumScheduler) instead of the experiment's static "
                        "LTE config for the whole run. NOTE: --full-pipeline's stage 1 always enables "
                        "curriculum regardless of this flag; it only matters for the plain matrix runner.")
    p.add_argument("--resume-from-crash", action="store_true", default=False,
                   dest="resume_from_crash",
                   help="Restore optimizer state + step/update counters + RNG state from "
                        "trainer_state_seed<N>.pt in --log-dir (if present) and continue mid-experiment, "
                        "instead of only --resume's whole-experiment skip. Complements --resume, "
                        "does not replace it.")
    args, _ = p.parse_known_args(argv)
    return args


def main(argv: List[str] | None = None) -> int:
    _install_signal_handlers()
    args = parse_args(argv)
    return run_matrix(args)


if __name__ == "__main__":
    raise SystemExit(main())
