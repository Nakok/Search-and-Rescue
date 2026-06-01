from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from PPO.sar.env.ns3_detection_env import NS3GymDetectionEnv
from PPO.sar.experiments import (
    IDEAL_EXPERIMENTS,
    LTE_IMPACT_EXPERIMENTS,
    SAR_EXPERIMENTS,
    TOD_EXPERIMENTS,
)
from PPO.sar.train_sar import ActorCritic


def _policy_action(model: ActorCritic, obs: np.ndarray, mode: str) -> np.ndarray:
    """Sample joint [waypoint, altitude] action from ActorCritic.

    The model returns three heads (wp_logits, alt_logits, value).  Both
    discrete action sub-vectors are sampled (or argmax'd) independently and
    concatenated into the [wp_0..wp_{N-1}, alt_0..alt_{N-1}] layout the env
    expects.  Prior to this fix the eval crashed at unpack-time because the
    code still assumed the legacy 2-tuple (logits, value).
    """
    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        wp_logits, alt_logits, _ = model(obs_t)
    if mode == "greedy":
        wp_act = torch.argmax(wp_logits, dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
        alt_act = torch.argmax(alt_logits, dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
    else:
        wp_act = (
            torch.distributions.Categorical(logits=wp_logits)
            .sample().squeeze(0).cpu().numpy().astype(np.int64)
        )
        alt_act = (
            torch.distributions.Categorical(logits=alt_logits)
            .sample().squeeze(0).cpu().numpy().astype(np.int64)
        )
    return np.concatenate([wp_act, alt_act])


def evaluate_one(
    exp: str,
    cfg: Dict[str, Any],
    seed: int,
    episodes: int,
    mode: str,
    model_path: Path | None = None,
) -> List[Dict[str, Any]]:
    probe_env = NS3GymDetectionEnv(cfg)
    try:
        # n_alt_levels probed from env action_space so eval and training share
        # the exact head sizing.  ActorCritic defaults to 3 levels but a
        # mismatch would silently produce wrong-shape logits / load failures.
        nvec = list(probe_env.action_space.nvec)
        n_alt_levels = int(nvec[probe_env.n_drones]) if len(nvec) > probe_env.n_drones else 3
        model = ActorCritic(
            obs_dim=probe_env.observation_space.shape[0],
            action_dim=int(probe_env.action_space.nvec[0]),
            n_drones=probe_env.n_drones,
            n_alt_levels=n_alt_levels,
        )
    finally:
        probe_env.close()   # always release; was leaked before (fd/socket leak)
    if model_path is not None:
        state = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state)
        print(f"[eval] loaded weights from {model_path}", flush=True)
    else:
        print(
            f"[eval] WARNING: no --model-path supplied for {exp}; evaluating random policy.",
            flush=True,
        )
    model.eval()
    rows: List[Dict[str, Any]] = []
    for ep in range(episodes):
        env = NS3GymDetectionEnv(cfg)
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ret = 0.0
        info: Dict[str, Any] = {}
        while not done:
            joint = _policy_action(model, obs, mode)
            obs, r, terminated, truncated, info = env.step(joint)
            done = bool(terminated) or bool(truncated)
            ret += r
        rows.append(
            {
                "experiment": exp,
                "seed": seed,
                "episode": ep,
                "return": ret,
                "discovered_total": int(info.get("discovered_total", 0)),
                "victims_total": int(info.get("victims_total", env.n_victims)),
                "discovery_rate": float(info.get("discovered_total", 0) / max(1, int(info.get("victims_total", env.n_victims)))),
                "coverage": float(info.get("coverage", 0.0)),
                "terminal_mse": float(info.get("terminal_mse", 0.0)),
                # TOD / sensor (constant per-episode; included so eval CSVs are
                # self-describing for the 16 TOD ablation experiments).
                "time_of_day": float(info.get("time_of_day", 0.5)),
                "day_factor": float(info.get("day_factor", 1.0)),
                "sensor_mode": str(info.get("sensor_mode", "optical")),
                "effective_tp": float(info.get("effective_tp", 0.99)),
                "effective_fp": float(info.get("effective_fp", 0.02)),
            }
        )
    return rows


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Detection-only evaluator")
    p.add_argument("--experiments", nargs="*", default=None)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--policy", choices=["greedy", "sample"], default="greedy")
    p.add_argument("--log-dir", default="logs")
    p.add_argument(
        "--model-path",
        default=None,
        help="Path to best_model.pt checkpoint.  Required for meaningful evaluation.",
    )
    args = p.parse_args(argv)
    model_path = Path(args.model_path) if args.model_path else None

    # Default to the FULL 66-experiment matrix (2 ideal + 48 LTE + 16 TOD)
    # so eval coverage matches training.  Previously this defaulted to only
    # the 48 LTE experiments, silently skipping ideal baselines and the TOD
    # ablation set when --experiments was omitted.
    exps = (
        args.experiments
        if args.experiments
        else list(IDEAL_EXPERIMENTS) + list(LTE_IMPACT_EXPERIMENTS) + list(TOD_EXPERIMENTS)
    )
    rows: List[Dict[str, Any]] = []
    for exp in exps:
        if exp not in SAR_EXPERIMENTS:
            raise ValueError(f"unknown experiment: {exp}")
        rows.extend(evaluate_one(exp, SAR_EXPERIMENTS[exp], args.seed, args.episodes, args.policy, model_path=model_path))

    out_dir = Path(args.log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "sar_eval_detection.csv"
    if rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "episodes": len(rows),
        "avg_return": float(np.mean([r["return"] for r in rows])) if rows else 0.0,
        "avg_discovery_rate": float(np.mean([r["discovery_rate"] for r in rows])) if rows else 0.0,
        "avg_coverage": float(np.mean([r["coverage"] for r in rows])) if rows else 0.0,
        "avg_terminal_mse": float(np.mean([r["terminal_mse"] for r in rows])) if rows else 0.0,
        "csv": str(csv_path),
    }
    summary_path = out_dir / "sar_eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[eval] wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
