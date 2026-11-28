from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Sequence

import numpy as np
import torch

from env.analytical_env import AnalyticalDetectionEnv
from env.deconflict import FleetGeometry, picking_from_env, sample_waypoints
from ppo.config import SAR_EXPERIMENTS
from ppo.train_sar import ActorCritic


def _policy_action(model: ActorCritic, obs: np.ndarray, mode: str,
                   force_alt_level: Optional[int] = None, geom: Optional[FleetGeometry] = None,
                   picking: Optional[np.ndarray] = None, stats: Optional[Dict[str, int]] = None) -> np.ndarray:
    """Sample joint [waypoint, altitude] action from ActorCritic.

    The model returns three heads (wp_logits, alt_logits, value).  Both
    discrete action sub-vectors are sampled (or argmax'd) independently and
    concatenated into the [wp_0..wp_{N-1}, alt_0..alt_{N-1}] layout the env
    expects.  Prior to this fix the eval crashed at unpack-time because the
    code still assumed the legacy 2-tuple (logits, value).

    ``force_alt_level`` pins every drone's altitude level and leaves the
    waypoints to the policy -- the same override deploy applies
    (deploy.fleet.fleet_obs.sample_joint_action(force_alt_idx=...)).

    ``geom`` (fleet, "deploy" readout): waypoints are deconflicted
    (env.deconflict), the same rule deploy flies; ``picking`` = which drones
    take a new waypoint this step (env.deconflict.picking_from_env).
    """
    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        wp_logits, alt_logits, _ = model(obs_t)
    if mode in ("deploy", "deploy_nolayer"):
        # The readout deploy/fly.py actually flies (decode_action: sampling at
        # temperature 0.5, = training's eval_temperature). "deploy_nolayer" is the SAME readout without the fleet's
        # deconfliction layer (a diagnostic: evaluate_one gives only "deploy" a FleetGeometry).
        wp_logits, alt_logits, mode = wp_logits / 0.5, alt_logits / 0.5, "sample"
    if mode == "argmax":
        wp_act = torch.argmax(wp_logits, dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
        alt_act = torch.argmax(alt_logits, dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
    else:
        if geom is not None:
            wp_act = np.asarray(sample_waypoints(wp_logits[0], geom, obs, picking, stats), dtype=np.int64)
        else:
            wp_act = (
                torch.distributions.Categorical(logits=wp_logits)
                .sample().squeeze(0).cpu().numpy().astype(np.int64)
            )
        alt_act = (
            torch.distributions.Categorical(logits=alt_logits)
            .sample().squeeze(0).cpu().numpy().astype(np.int64)
        )
    if force_alt_level is not None:
        alt_act = np.full_like(alt_act, int(force_alt_level))
    return np.concatenate([wp_act, alt_act])


class LawnmowerBaseline:
    """Paper 2's fixed lawnmower sweep, flown under the SAME conditions as the policy it is compared with.

    It is the planner the flight stack flies as its fallback (``env.lanes.LanePlanner``; ``deploy.fleet.coordinator`` uses the same class): the
    square is cut into one band per drone, each drone sweeps its band with parallel tracks spaced by the camera's guaranteed swath (2 x the
    coverage radius), no messages between drones, looping when the band is done. It flies at ``alt_level`` -- the level the policy is pinned to
    (the gate and the study pin PPO to the kit's 9 m), else the maximum, as paper 2's lawnmower "flies at a fixed [maximum] altitude to maximize its
    sensing footprint". Everything else is the environment's: matching episode seeds, dynamics, battery and swaps, detector,
    safety rules and the same link (a frame that does not arrive earns no coverage). Only the CHOICE of waypoint differs: the policy picks an
    action-grid cell, the sweep commands its planner's point (``env.scripted_targets``). Seed pairing does not guarantee identical
    random draws after the controllers' trajectories or random-number consumption diverge."""

    def __init__(self, env: AnalyticalDetectionEnv, alt_level: Optional[int] = None) -> None:
        from env.lanes import band_planners

        self.env = env
        self.alt_level = (env.n_alt_levels - 1) if alt_level is None else int(alt_level)
        self.lanes = band_planners(env.world_m, env.n_drones, env.coverage_radius_m, env.arrival_radius_m, base_y=float(env.battery_home_xy[1]))
        env.scripted_targets = np.array([lane.wps[0] for lane in self.lanes], dtype=np.float64)

    def act(self) -> np.ndarray:
        env = self.env
        for i, lane in enumerate(self.lanes):
            if env._link is not None:       # a ground-side controller knows where a drone is from its last received report
                x, y = float(env._rep[i, 0]) * env.world_m, float(env._rep[i, 1]) * env.world_m
            else:
                x, y = env.drones[i].x, env.drones[i].y
            env.scripted_targets[i] = lane.next_target(x, y)
        n = env.n_drones
        return np.array([0] * n + [self.alt_level] * n, dtype=np.int64)


def build_policy(cfg: Dict[str, Any], model_path: Path | None = None, exp: str = "", quiet: bool = False) -> ActorCritic:
    """The policy network sized from the environment's own spaces, with the checkpoint's weights when given."""
    probe_env = AnalyticalDetectionEnv(cfg)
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
    elif not quiet:
        print(
            f"[eval] WARNING: no --model-path supplied for {exp}; evaluating random policy.",
            flush=True,
        )
    return model


def evaluate_one(
    exp: str,
    cfg: Dict[str, Any],
    seed: int,
    episodes: int,
    mode: str,
    model_path: Path | None = None,
    obs_transform: Optional[Callable[[np.ndarray, AnalyticalDetectionEnv], np.ndarray]] = None,
    force_alt_level: Optional[int] = None,
    physics: str = "analytic",
    init_seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """``episodes`` episodes (seeds ``seed`` .. ``seed + episodes - 1``) of one controller. ``physics = "godot"`` flies them in Godot 4
    (env/godot_flight.py; one Godot process for all of them), "analytic" with the environment's own kinematics (as training)."""
    if mode != "lawnmower":
        if init_seed is not None and model_path is None:
            torch.manual_seed(int(init_seed))             # the untrained network of that training seed (train_sar seeds torch, then builds the same model)
        model = build_policy(cfg, model_path, exp, quiet=init_seed is not None)
        model.eval()
    fleet = None
    if physics == "godot":
        from env.godot_flight import GodotDetectionEnv, GodotFleet
        fleet = GodotFleet(int(cfg.get("n_drones", 1)))
    elif physics != "analytic":
        raise ValueError(f"physics must be analytic or godot, not {physics!r}")
    rows: List[Dict[str, Any]] = []
    for ep in range(episodes):
        env = GodotDetectionEnv(cfg, fleet) if fleet is not None else AnalyticalDetectionEnv(cfg)
        obs, _ = env.reset(seed=seed + ep)
        # The policy samples its actions (deploy readout). One torch stream per episode: a condition's numbers then do not
        # depend on what ran before it or in which process (the gate fans conditions out), and a gate re-run is reproducible.
        torch.manual_seed(seed + ep)
        mower = LawnmowerBaseline(env, force_alt_level) if mode == "lawnmower" else None
        # The deploy readout deconflicts a fleet's waypoints exactly as deploy.fleet does (env.deconflict).
        geom = FleetGeometry.from_env(env) if mode == "deploy" and env.fleet_enabled and env.n_drones > 1 else None
        dstats: Dict[str, int] = {}
        done = False
        ret = 0.0
        info: Dict[str, Any] = {}
        while not done:
            if obs_transform is not None:
                obs = obs_transform(obs, env)
            joint = mower.act() if mower is not None else _policy_action(
                model, obs, mode, force_alt_level, geom, picking_from_env(env) if geom is not None else None, dstats)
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
                "coverage_15min": float(info.get("coverage_15min", 0.0)),
                "coverage_30min": float(info.get("coverage_30min", 0.0)),
                "coverage_60min": float(info.get("coverage_60min", float("nan"))),
                "first_find_s": float(info.get("first_find_s", -1.0)),
                "terminal_mse": float(info.get("terminal_mse", 0.0)),
                # Fleet coordination (near misses, crashes, swaps, overlap...).
                **{k: float(v) for k, v in info.items() if k.startswith("fleet_")},
                "lte_severity": str(info.get("lte_severity", "")),
                **{k: (v if isinstance(v, str) else float(v)) for k, v in info.items() if k.startswith("link_")},
                # 1 if two searching drones came inside the guard's hard zone (both sent home and parked): the gate
                # holds the fraction of missions against the policy (ppo.field_release.MAX_HARD_SEPARATION_MISSIONS).
                "fleet_hard_separation_missions": float(float(info.get("fleet_hard_separations", 0)) > 0),
                "fleet_deconflicted": float(dstats.get("deconflicted", 0)),
                "fleet_deconflict_unresolvable": float(dstats.get("unresolvable", 0)),
                # TOD / sensor (constant per-episode; included so eval CSVs
                # are self-describing).
                "time_of_day": float(info.get("time_of_day", 0.5)),
                "day_factor": float(info.get("day_factor", 1.0)),
                "sensor_mode": str(info.get("sensor_mode", "thermal")),
                "effective_tp": float(info.get("effective_tp", 0.99)),
                "effective_fp": float(info.get("effective_fp", 0.02)),
                "physics": physics,
            }
        )
        env.close()
    if fleet is not None:
        fleet.close()
    return rows


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Detection-only evaluator")
    p.add_argument("--experiments", nargs="*", default=None)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--policy", choices=["argmax", "sample", "deploy", "lawnmower"], default=None,
                   help="argmax = paper 2's readout (the default), sample / deploy = sampled at the trained temperature, lawnmower = the fixed sweep.")
    p.add_argument("--log-dir", default="logs")
    p.add_argument(
        "--model-path",
        default=None,
        help="Path to best_model.pt checkpoint.  Required for meaningful evaluation.",
    )
    args = p.parse_args(argv)
    model_path = Path(args.model_path) if args.model_path else None

    args.policy = args.policy or "argmax"

    # Default to every registered experiment so eval coverage matches
    # training when --experiments is omitted.
    exps = args.experiments if args.experiments else list(SAR_EXPERIMENTS.keys())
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
