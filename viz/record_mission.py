"""Fly one search mission in the simulator and record everything a viewer needs to replay it.

The mission is flown by the same code the evaluation study uses (``ppo.eval_sar``): the same environment configuration
(``ppo.config.v7_experiment``, held-out link realisations), the same controller (the trained CPPO policy with the study's
argmax readout, or the lawnmower baseline) and the same seeds. The recorder only observes; it never changes the mission.

Output: one JSON file with, per second and per drone, position, flight phase, battery and assigned search block; the
area each second's camera frames imaged (as a "first imaged at" raster); the probability map; every launch, return,
landing, battery swap and find as an event; and the radio sites and terrain for the 3D scene.

    python -m viz.record_mission --cell v7_ideal_d3 --controller cppo \\
        --model logs/v7/v7_ideal_d3/seed_43/run_*/best_model_seed43.pt --episode 3 --out docs/missions/cppo_ideal_d3.json
    python -m viz.record_mission --cell v7_ideal_d3 --controller lawnmower --episode 3 --out docs/missions/lawnmower_ideal_d3.json
    python -m viz.record_mission --cell v7_ideal_d3 --controller cppo --model ... --scan 20     # summary of 20 missions, no file
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from env.terrain import make_elevation_map
from ppo.config import V7_RADIO_WORLD_M, v7_experiment
from ppo.eval_sar import LawnmowerBaseline, _policy_action, build_policy
from ppo.study_v7 import STUDY_SEED, parse_v7_cell

# Flight phases, in the order the viewer's legend lists them.
PHASES = ("wait", "takeoff", "transit", "sweep", "search", "hold", "rth", "landing", "queued", "swap", "parked", "crashed")
P = {name: k for k, name in enumerate(PHASES)}

# The 12 LTE sites of the ns-3 network (simulation/ns3/v7_lte.cc), in the 5 km radio world; sites 0 and 1 serve the area.
LTE_SITES = [(x, y) for y in (2500.0, -2500.0, 7500.0) for x in (1250.0, 3750.0, -1250.0, 6250.0)]
LTE_MAST_M = 35.0

COVERAGE_RES_M = 10.0          # the viewer's coverage raster (the simulator images at 5 m)
NEVER = 65535                  # "never imaged" in the uint16 first-imaged raster
BELIEF_EVERY_S = 10
TERRAIN_N = 49
TERRAIN_RELIEF_M = 35.0        # illustrative relief for the 3D scene; the search model flies a constant 120 m above ground


def _phase(env: Any, i: int, cell: int) -> int:
    if env._crashed[i]:
        return P["crashed"]
    mode = int(env.drone_mode[i])
    if mode == 4:
        return P["parked"]
    if mode == 3:
        return P["queued"]
    if mode == 2:
        if env._swapping[i]:
            return P["swap"]
        return P["takeoff"] if env._takeoff_left[i] > 0 else P["wait"]
    if mode == 1:
        return P["landing"] if env._landing_left[i] > 0 else P["rth"]
    if env._guard_held_steps[i] > 0:
        return P["hold"]
    if env.scripted_targets is not None or env._v7 is None:
        return P["search"]                         # the lawnmower sweeps its band from launch to return
    if cell < 0:
        return P["transit"]
    cx, cy = env._action_to_xy(cell)
    half = env.action_cell_m / 2.0 + 15.0
    d = env.drones[i]
    return P["sweep"] if abs(d.x - cx) <= half and abs(d.y - cy) <= half else P["transit"]


def _visual_z(env: Any, i: int, phase: int) -> float:
    """Height above ground for display. The simulator models take-off and landing as timed phases over the pad (60 s climb, 90 s
    descent, measured against PX4); the drone's height through them is interpolated here."""
    alt = float(env.altitude_m)
    if phase == P["takeoff"]:
        return alt * (1.0 - float(env._takeoff_left[i]) / max(env._takeoff_steps(), 1))
    if phase == P["landing"]:
        return alt * float(env._landing_left[i]) / max(env._landing_steps(), 1)
    if phase in (P["wait"], P["queued"], P["swap"], P["parked"], P["crashed"]):
        return 0.0
    return alt


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:                                                     # noqa: BLE001
        return "unknown"


def _block_name(env: Any, cell: int) -> str:
    gx, gy = cell // env.action_grid_n, cell % env.action_grid_n
    return f"{chr(ord('A') + gx)}{gy + 1}"


class Recorder:
    def __init__(self, env: Any) -> None:
        self.env = env
        n = env.n_drones
        self.n = n
        self.tracks: List[Dict[str, List[float]]] = [{"x": [], "y": [], "z": [], "phase": [], "bat": [], "cell": []} for _ in range(n)]
        self.link: List[List[str]] = [[] for _ in range(n)]
        self.events: List[Dict[str, Any]] = []
        self.plans: List[Dict[str, Any]] = []
        self.belief: List[List[float]] = []
        self.series: Dict[str, List[float]] = {"t": [], "coverage": [], "frames_captured": [], "frames_decoded": []}
        self.cov_n = int(round(env.world_m / COVERAGE_RES_M))
        self.first_imaged = np.full((self.cov_n, self.cov_n), NEVER, dtype=np.uint16)
        self.prev_phase = [-1] * n
        self.prev_cell = [-1] * n
        self.active = [-1] * n         # the block whose uploaded sweep the drone is flying (-1: none)
        self.qlen = [0] * n            # length of the onboard sweep queue last second (it grows only when a new sweep is uploaded)
        self.sortie = [0] * n
        self.found_s: Optional[float] = None
        self.found_by: Optional[int] = None
        self._failsafe_seen = 0.0

    # ---------------------------------------------------------------------------------------------------- per step
    def observe(self, info: Dict[str, Any]) -> None:
        env = self.env
        t = int(round(env.sim_time_s))
        v7 = env._v7
        for i in range(self.n):
            qn = len(v7.queue[i]) if v7 is not None else 0
            new_plan = False
            if int(env.drone_mode[i]) != 0:
                self.active[i] = -1                    # a returning / landed drone flies no block (the simulator keeps the last index)
            elif v7 is not None and qn > self.qlen[i]:
                self.active[i] = int(v7.assigned[i])   # a new sweep arrived onboard
                new_plan = True
            self.qlen[i] = qn
            cell = self.active[i]
            ph = _phase(env, i, cell)
            d = env.drones[i]
            tr = self.tracks[i]
            tr["x"].append(round(float(d.x), 1))
            tr["y"].append(round(float(d.y), 1))
            tr["z"].append(round(_visual_z(env, i, ph), 1))
            tr["phase"].append(ph)
            tr["bat"].append(int(round(100.0 * float(d.battery) / max(float(env.battery_capacity_j), 1e-9))))
            tr["cell"].append(cell)
            self._events_for(i, t, ph, cell, new_plan)
        self._link_chars()
        self._coverage(t)
        if t % BELIEF_EVERY_S == 0:
            self.belief.append([round(float(b), 4) for b in env.belief.astype(np.float64).ravel()])
            st = v7.stats if v7 is not None else {}
            self.series["t"].append(t)
            self.series["coverage"].append(round(float(v7.coverage()) if v7 is not None else float(info.get("coverage", 0.0)), 4))
            self.series["frames_captured"].append(int(st.get("frames_captured", 0)))
            self.series["frames_decoded"].append(int(st.get("frames_decoded", 0)))
        first = float(info.get("first_find_s", getattr(env, "_first_find_s", -1.0)))
        if self.found_s is None and first >= 0.0:
            self.found_s = first
            vx, vy = float(env.victim_xy[0, 0]), float(env.victim_xy[0, 1])
            air = [i for i in range(self.n) if self.tracks[i]["phase"][-1] in (P["transit"], P["sweep"], P["search"], P["hold"], P["rth"])]
            pool = air or list(range(self.n))
            self.found_by = min(pool, key=lambda i: math.hypot(env.drones[i].x - vx, env.drones[i].y - vy))
            self._event(int(round(first)), self.found_by, "found",
                        f"Person found at {_mmss(first)}: the ground station's detector confirmed a camera frame from drone {self.found_by + 1}")

    def _event(self, t: int, drone: Optional[int], kind: str, text: str, **extra: Any) -> None:
        self.events.append({"t": t, "drone": drone, "kind": kind, "text": text, **extra})

    def _events_for(self, i: int, t: int, ph: int, cell: int, new_plan: bool) -> None:
        env, prev = self.env, self.prev_phase[i]
        name, k = PHASES[ph], i + 1
        if ph != prev:
            pn = PHASES[prev] if prev >= 0 else ""
            if name == "wait" and prev < 0:
                self._event(t, i, "ready", f"Drone {k} on pad {k}, full battery, waiting for its launch slot")
            elif name == "takeoff":
                self.sortie[i] += 1
                why = "launch slot reached" if self.sortie[i] == 1 else "fresh battery in"
                self._event(t, i, "launch", f"Drone {k} takes off (sortie {self.sortie[i]}, {why}): climbing to 120 m")
            elif name in ("transit", "sweep", "search") and pn == "takeoff":
                self._event(t, i, "airborne", f"Drone {k} at survey height, searching")
            elif name == "rth":
                fs = float(env._v7.stats.get("failsafe_rtl", 0.0)) if env._v7 is not None else 0.0
                if fs > self._failsafe_seen:
                    self._failsafe_seen = fs
                    why = "datalink lost: PX4 return-to-launch failsafe"
                elif bool(env._fault_return[i]):
                    why = "separation fault: the safety guard sends it home"
                else:
                    why = f"battery reserve reached ({self.tracks[i]['bat'][-1]} %): return-to-launch"
                self._event(t, i, "rth", f"Drone {k} returns to base: {why}")
            elif name == "landing":
                self._event(t, i, "landing", f"Drone {k} over its pad: descending to land")
            elif name == "swap":
                self._event(t, i, "swap", f"Drone {k} landed: crew swaps the battery ({int(env.swap_s)} s)")
            elif name == "queued":
                self._event(t, i, "queued", f"Drone {k} landed: waits for a free swap station")
            elif name == "parked":
                self._event(t, i, "parked", f"Drone {k} parked for the rest of the mission")
            elif name == "crashed":
                self._event(t, i, "crash", f"Drone {k} battery empty before reaching base: lost")
            elif name == "hold" and pn != "hold":
                self._event(t, i, "hold", f"Drone {k} held by the separation guard (another drone is close)")
            self.prev_phase[i] = ph
        if new_plan and cell >= 0:
            v7 = env._v7
            path = [[round(float(env.targets[i, 0]), 1), round(float(env.targets[i, 1]), 1)]] + \
                   [[round(float(x), 1), round(float(y), 1)] for x, y in v7.queue[i]]
            block = _block_name(env, cell)
            self.plans.append({"t": t, "drone": i, "cell": cell, "block": block, "path": path})
            self._event(t, i, "assign", f"Drone {k} assigned search block {block} ({len(path)} waypoints uploaded over LTE)",
                        cell=cell)
            twins = [j + 1 for j in range(self.n) if j != i and self.prev_cell[j] == cell]
            if twins:
                self._event(t, i, "overlap", f"Drone {k} and drone {twins[0]} are both assigned block {block}: duplicated sweep "
                                             f"(the policy has no explicit deconfliction)", cell=cell)
        if cell != self.prev_cell[i]:
            self.prev_cell[i] = cell

    def _link_chars(self) -> None:
        """One character per drone per second: o = a camera frame reached the ground station, x = lost, s = skipped by the
        sender's pacing, . = no frame (on the ground)."""
        v7 = self.env._v7
        frames = (v7.st.frames if v7 is not None and v7.st is not None else ()) or ()
        status = ["."] * self.n
        for i, _cap, _deliv, st, _nb in frames:
            c = "o" if st == 1 else ("x" if st == 0 else "s")
            if status[i] == "." or c == "x" or (c == "s" and status[i] == "o"):
                status[i] = c
        for i in range(self.n):
            self.link[i].append(status[i])

    def _coverage(self, t: int) -> None:
        v7 = self.env._v7
        if v7 is None:
            return
        k = int(round(COVERAGE_RES_M / 5.0))
        f = v7.fine
        n = self.cov_n
        coarse = f[: n * k, : n * k].reshape(n, k, n, k).any(axis=(1, 3))
        new = coarse & (self.first_imaged == NEVER)
        if new.any():
            self.first_imaged[new] = min(t, NEVER - 1)

    # ---------------------------------------------------------------------------------------------------- output
    def document(self, meta: Dict[str, Any], info: Dict[str, Any]) -> Dict[str, Any]:
        env = self.env
        v7 = env._v7
        off = v7.offset if v7 is not None else np.zeros(2)
        sites = [{"x": round(sx - float(off[0]), 1), "y": round(sy - float(off[1]), 1), "h": LTE_MAST_M, "serving": k < 2}
                 for k, (sx, sy) in enumerate(LTE_SITES)]
        terrain = make_elevation_map(TERRAIN_N, int(getattr(env, "seed_layout", 0)) + 131)
        terrain = (terrain - terrain.min()) / max(float(terrain.max() - terrain.min()), 1e-9) * TERRAIN_RELIEF_M
        st = v7.stats if v7 is not None else {}
        summary = {
            "coverage": round(float(info.get("coverage", 0.0)), 4),
            "coverage_60min": round(float(info.get("coverage_60min", float("nan"))), 4),
            "found": self.found_s is not None,
            "found_s": self.found_s,
            "found_by": self.found_by,
            "swaps": int(env._fleet_stats.get("swaps", 0)),
            "sorties": int(sum(self.sortie)),
            "crashes": int(env._fleet_stats.get("crashes", 0)),
            "near_misses": int(env._fleet_stats.get("near_misses", 0)),
            "frames_captured": int(st.get("frames_captured", 0)),
            "frames_decoded": int(st.get("frames_decoded", 0)),
            "failsafe_rtl": int(st.get("failsafe_rtl", 0)),
        }
        return {
            "meta": {**meta, "phases": list(PHASES), "steps": len(self.tracks[0]["x"]), "dt_s": float(env.dt_s),
                     "world_m": float(env.world_m), "block_m": float(env.action_cell_m), "blocks_n": int(env.action_grid_n),
                     "altitude_m": float(env.altitude_m), "speed_mps": float(env.max_speed_mps),
                     "swath_m": round(float(v7.footprint(env.altitude_m)[0]), 2) if v7 is not None else None,
                     "footprint_m": [round(float(a), 2) for a in v7.footprint(env.altitude_m)] if v7 is not None else None,
                     "takeoff_s": float(env.takeoff_s), "landing_s": float(env.landing_s), "swap_s": float(env.swap_s),
                     "launch_stagger_s": float(env.launch_stagger_s), "radio_world_m": V7_RADIO_WORLD_M},
            "base": {"lkp": [round(float(env.battery_home_xy[0]), 1), round(float(env.battery_home_xy[1]), 1)],
                     "pads": [[round(float(x), 1), round(float(y), 1)] for x, y in env.home_xy_per_drone]},
            "incident": {"prior_mean": [round(float(v), 1) for v in env.prior_mean_xy], "prior_sigma_m": float(env.lkp_sigma_m),
                         "person": [round(float(env.victim_xy[0, 0]), 1), round(float(env.victim_xy[0, 1]), 1)]},
            "radio": {"offset": [round(float(off[0]), 1), round(float(off[1]), 1)], "sites": sites},
            "terrain": {"n": TERRAIN_N, "relief_m": TERRAIN_RELIEF_M, "z": [round(float(v), 1) for v in terrain.ravel()]},
            "drones": self.tracks,
            "link": ["".join(s) for s in self.link],
            "coverage": {"res_m": COVERAGE_RES_M, "n": self.cov_n, "order": "x-major",
                         "first_imaged_u16_b64": base64.b64encode(self.first_imaged.astype("<u2").tobytes()).decode()},
            "belief": {"every_s": BELIEF_EVERY_S, "n": int(env.grid_n), "order": "x-major", "frames": self.belief},
            "plans": self.plans,
            "events": sorted(self.events, key=lambda e: (e["t"], e["drone"] if e["drone"] is not None else -1)),
            "series": self.series,
            "summary": summary,
        }


def _mmss(s: float) -> str:
    s = int(round(s))
    return f"{s // 60:02d}:{s % 60:02d}"


def fly(cell: str, controller: str, episode: int, model_path: Optional[Path], record: bool = True) -> Dict[str, Any]:
    n, tier = parse_v7_cell(cell)
    cfg = v7_experiment(n, tier, "adaptive", "bank", split="test")     # what the study flies: held-out link realisations
    from env.analytical_env import AnalyticalDetectionEnv

    model = None
    if controller == "cppo":
        if model_path is None:
            raise SystemExit("--model is required for --controller cppo")
        model = build_policy(cfg, model_path, cell, quiet=True)
        model.eval()
    env = AnalyticalDetectionEnv(cfg)
    seed = STUDY_SEED + int(episode)
    obs, _ = env.reset(seed=seed)
    torch.manual_seed(seed)
    mower = LawnmowerBaseline(env) if controller == "lawnmower" else None
    rec = Recorder(env) if record else None
    info: Dict[str, Any] = {}
    if rec is not None:
        rec.observe(info)
    done = False
    while not done:
        joint = mower.act() if mower is not None else _policy_action(model, obs, "argmax")
        obs, _r, terminated, truncated, info = env.step(joint)
        done = bool(terminated) or bool(truncated)
        if rec is not None:
            rec.observe(info)
    out: Dict[str, Any] = {"coverage": float(info.get("coverage", 0.0)), "first_find_s": float(info.get("first_find_s", -1.0)),
                           "swaps": int(env._fleet_stats.get("swaps", 0)), "seed": seed}
    if rec is not None:
        label = {"cppo": "CPPO (trained policy)", "lawnmower": "Lawnmower (fixed sweep)"}[controller]
        meta = {"title": f"{label}, {n} drones, {'ideal link' if tier == 'ideal' else 'LTE ' + tier}",
                "controller": controller, "controller_label": label, "cell": cell, "tier": tier, "n_drones": n,
                "episode": int(episode), "seed": seed, "readout": "argmax" if controller == "cppo" else None,
                "model": str(model_path) if model_path else None, "commit": _git_sha(),
                "recorded_with": "python -m viz.record_mission"}
        out["doc"] = rec.document(meta, info)
    env.close()
    return out


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cell", default="v7_ideal_d3", help="experiment cell, e.g. v7_ideal_d3, v7_lte_harsh_d3")
    p.add_argument("--controller", choices=("cppo", "lawnmower"), default="cppo")
    p.add_argument("--model", default=None, help="CPPO checkpoint (a glob is expanded; the first match is used)")
    p.add_argument("--episode", type=int, default=0, help="held-out mission index (seed = 900000 + episode, as the study)")
    p.add_argument("--scan", type=int, default=0, help="fly this many missions from --episode and print a summary instead of recording")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    model_path = None
    if a.model:
        hits = sorted(glob.glob(a.model))
        if not hits:
            raise SystemExit(f"no checkpoint matches {a.model}")
        model_path = Path(hits[0])
    if a.scan:
        for ep in range(a.episode, a.episode + a.scan):
            r = fly(a.cell, a.controller, ep, model_path, record=False)
            ttf = "-" if r["first_find_s"] < 0 else _mmss(r["first_find_s"])
            print(f"episode {ep:3d} seed {r['seed']}  coverage {r['coverage']:.3f}  found {ttf:>6}  swaps {r['swaps']}", flush=True)
        return 0
    if not a.out:
        raise SystemExit("--out is required when recording")
    r = fly(a.cell, a.controller, a.episode, model_path)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r["doc"], separators=(",", ":")))
    s = r["doc"]["summary"]
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB): coverage {s['coverage']:.3f}, found "
          f"{_mmss(s['found_s']) if s['found'] else 'no'}, {s['sorties']} sorties, {s['swaps']} swaps", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
