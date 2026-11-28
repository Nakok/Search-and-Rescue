"""v7 sensing (docs/paper3_v7_plan.md): what the ground controller learns, and when, from each drone's camera frames over the v7 link.

The environment's own sensing (a 300 m coverage radius and a 500 m detection radius, evidence every second) is replaced, for experiments whose
``config["link"]["model"] == "v7"``, by:

  * the CAMERA: an OV9281 (1280 x 720, 3 um pixels) behind an 8 mm M12 lens (f = 2,667 px), nadir, long side across the track. At 120 m: 4.5 cm per
    pixel, a 58 x 32 m footprint, a 0.5 m person ~11 px. One frame per second is captured; the v7 link (env/v7_link.py) says whether it was
    decoded at the controller, and when;
  * EVIDENCE ON ARRIVAL: a decoded frame's look is applied when it is delivered + the ground computer's detection time (``camera.detect_s``,
    0.13 s: ~86 ms per frame -- the field kit's detector measured on the ground computer, 2026-11-01 -- plus the M/D/1 wait at six drones x
    1 frame/s, 52 % busy), from the pose it was captured at. Coverage is the frame's footprint
    on a 5 m raster; each 200 m belief cell gets the search-theory negative update weighted by the fraction of it the frame imaged
    (p' = p (1 - pd a) / (1 - p pd a)); a person inside the footprint is detected with probability pd(pixels on target). A frame that was lost or
    skipped is no look at all;
  * the DETECTION CURVE pd(px): data/v7/detection_curve.json (YOLOv9-tiny fine-tuned on VisDrone, recall against person width in pixels) when it
    exists, else a flagged placeholder (logistic, 50 % at 8 px, saturating at 0.9) -- reported in every episode's info;
  * AREA ASSIGNMENT: the policy's action is a 200 m cell to SEARCH, not a point to visit (a 58 m swath cannot image a 200 m cell from its centre).
    The controller uploads the cell's sweep -- 5 tracks 40 m apart (< the swath with 20 % sidelap: no gaps), boustrophedon from the corner nearest
    the drone, 10 waypoints -- by the MAVLink MISSION PROTOCOL (+ MISSION_START: 12 request/answer exchanges, ~0.5 s on a good link), and PX4
    flies it onboard (~80-110 s with the transit). The controller assigns a cell only to a drone it knows is idle (its sweep done, a position
    report from it within the last second) and with no upload in flight; an upload that completes within the second takes effect at once, a
    later one when it completes, a failed one leaves the drone loitering at its last waypoint (the controller tries again next second);
  * the LAWNMOWER's plan is a PX4 mission uploaded on the pad (the dock's link) and flown onboard: it sends nothing in flight;
  * PX4's DATALINK-LOSS failsafe: a drone that has heard no GCS heartbeat for COM_DL_LOSS_T = 10 s returns to launch (NAV_DLL_ACT = RTL);
  * the CONTROLLER'S VIEW of a drone is its newest delivered GLOBAL_POSITION_INT; the policy's per-drone link slot is the fraction of captured
    frames that were decoded (30 s EWMA).
"""
from __future__ import annotations

import heapq
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from env.v7_link import make_v7_link

ROOT = Path(__file__).resolve().parents[1]
DETECTION_CURVE = ROOT / "data" / "v7" / "detection_curve.json"
CAMERA = {"f_px": 8.0e-3 / 3.0e-6, "img_w": 1280, "img_h": 720, "person_m": 0.5}
FINE_M = 5.0
COM_DL_LOSS_T = 10
FRAME_EMA_S = 30.0


def load_detection_curve() -> Tuple[np.ndarray, np.ndarray, str]:
    if DETECTION_CURVE.exists():
        d = json.loads(DETECTION_CURVE.read_text())
        return np.asarray(d["px"], dtype=float), np.asarray(d["recall"], dtype=float), str(d.get("source", DETECTION_CURVE.name))
    px = np.linspace(0, 40, 81)
    return px, 0.9 / (1.0 + np.exp(-(px - 8.0) / 1.5)), "placeholder"


class V7Sensing:
    def __init__(self, env: Any, config: Dict[str, Any]) -> None:
        self.env = env
        lk = config["link"]
        self.link = make_v7_link(str(lk["tier"]), str(lk.get("arm", "none")), env.n_drones, str(lk.get("source", "bank")), str(lk.get("split", "train")))
        cam = {**CAMERA, **config.get("camera", {})}
        self.f_px, self.img_w, self.img_h, self.person_m = float(cam["f_px"]), int(cam["img_w"]), int(cam["img_h"]), float(cam["person_m"])
        self.curve_px, self.curve_p, self.curve_source = load_detection_curve()
        self.fine_n = int(round(env.world_m / FINE_M))
        self.cell_fine = int(round(env.cell_m / FINE_M))
        n = env.n_drones
        self.n = n
        self.fine = np.zeros((self.fine_n, self.fine_n), dtype=bool)
        self.cell_frac = np.zeros((env.grid_n, env.grid_n), dtype=np.float32)
        self.pending: List[Tuple[float, int, int, float, float, float, float]] = []
        self.seq = 0
        self.ema = np.ones(n, dtype=np.float32)
        self.no_hb = np.zeros(n, dtype=np.int64)
        self.pending_cmd: List[Optional[Tuple[float, List[Tuple[float, float]]]]] = [None] * n
        self.pos_age = np.zeros(n, dtype=np.int64)           # seconds since the controller last received a position report from the drone
        self.sending = np.zeros(n, dtype=bool)               # the drones the controller uploads a cell to this second
        self.queue: List[List[Tuple[float, float]]] = [[] for _ in range(n)]      # the rest of each drone's sweep, flown onboard
        self.sidelap = float(config.get("camera", {}).get("sidelap", 0.2))
        self.detect_s = float(config.get("camera", {}).get("detect_s", 0.13))
        self.wp_actions: Optional[np.ndarray] = None
        self.st = None
        self.poses: List[Dict[int, Tuple[float, float, float, float]]] = [dict() for _ in range(n)]
        self.stats: Dict[str, float] = {}
        # The SEARCH AREA inside the radio world (2026-11-27): the environment's world is the planner's search area around the LKP; the
        # ns-3 world (12 sites, the calibrated tiers) is larger (link.radio_world_m, 5 km). Each episode puts the area somewhere in it
        # (uniform), so over many missions the drones meet the whole calibrated radio map; the link is asked at the drones' radio-world places.
        self.radio_world_m = float(lk.get("radio_world_m", env.world_m))
        self.offset = np.zeros(2, dtype=np.float64)
        self.gain_cov = 0.0              # fraction of the search area newly imaged since the environment last asked (take_gains)
        self.gain_pos = 0.0              # prior probability searched out since then (the belief mass removed, over the mass at the start)
        self.mass0 = 1.0
        self.assigned = np.full(n, -1, dtype=np.int64)        # the cell each drone's onboard sweep searches (-1: none)
        self.pending_idx = np.full(n, -1, dtype=np.int64)     # the cell of an upload still in flight

    # ------------------------------------------------------------------------------------------------ geometry
    def footprint(self, z: float) -> Tuple[float, float]:
        """(across-track, along-track) metres of a nadir frame at altitude z."""
        return self.img_w * z / self.f_px, self.img_h * z / self.f_px

    def pd(self, z: float) -> float:
        px = self.person_m * self.f_px / max(z, 1.0)
        return float(np.interp(px, self.curve_px, self.curve_p))

    # ------------------------------------------------------------------------------------------------ episode
    def reset(self, seed: int) -> None:
        self.link.reset(np.random.default_rng([int(seed), 0x5637]))
        span = max(self.radio_world_m - float(self.env.world_m), 0.0)
        self.offset = np.random.default_rng([int(seed), 0x0FF5]).uniform(0.0, span, size=2) if span > 0 else np.zeros(2)
        self.gain_cov = self.gain_pos = 0.0
        self.mass0 = max(float(self.env.belief.astype(np.float64).sum()), 1e-9)
        self.assigned[:] = -1
        self.pending_idx[:] = -1
        self.fine[:] = False
        self.cell_frac[:] = 0.0
        self.pending.clear()
        self.ema[:] = 1.0
        self.no_hb[:] = 0
        self.pending_cmd = [None] * self.n
        self.pos_age[:] = 0
        self.sending[:] = False
        self.queue = [[] for _ in range(self.n)]
        self.poses = [dict() for _ in range(self.n)]
        self.stats = {k: 0.0 for k in ("frames_captured", "frames_decoded", "frames_lost", "frames_skipped", "frame_latency_sum", "frame_bytes",
                                       "looks_applied", "commands", "commands_delivered", "commands_late", "commands_failed", "commands_deferred", "command_copies", "pos_reports",
                                       "pos_ok", "failsafe_rtl")}

    def _airborne(self) -> np.ndarray:
        return self.env._airborne()

    def choosing(self) -> np.ndarray:
        """The drones the controller assigns a cell to now: the environment's target rule (hold over or arrived; a drone mid-sweep is not
        'arrived': advance_sweeps moved its target on) AND the controller knows it is idle (a position report within the last second) AND no
        upload to it is in flight. The decision mask trains on exactly these (env.deconflict.picking_from_env)."""
        e = self.env
        out = np.zeros(self.n, dtype=bool)
        if e.scripted_targets is not None:
            return out                                   # the lawnmower flies its onboard mission: no uploads in flight
        for i, d in enumerate(e.drones):
            if int(e.drone_mode[i]) != 0 or self.pending_cmd[i] is not None or self.pos_age[i] > 1 or self.queue[i]:
                continue
            out[i] = e.target_hold_remaining[i] <= 0 or math.hypot(float(e.targets[i, 0]) - d.x, float(e.targets[i, 1]) - d.y) <= e.arrival_radius_m
        return out

    def link_step(self) -> None:
        e = self.env
        t = float(e.sim_time_s)
        air = self._airborne()
        xy = np.array([[d.x, d.y] for d in e.drones], dtype=np.float64) + self.offset      # radio-world places
        self.sending = self.choosing()
        st = self.link.step(t, xy, air, self.sending)
        self.st = st
        for i, done in (st.cmd_late or ()):            # live link: uploads started earlier, resolved now
            p = self.pending_cmd[i]
            if p is not None and not math.isfinite(p[0]):
                if math.isfinite(done):
                    self.pending_cmd[i] = (done, p[1])
                    # a late success counts as delivered (and late), as the bank path counts it (until 2026-11-27 the live path counted only
                    # its failures: the gate read live upload delivery 0.1-0.3 below the bank)
                    self.stats["commands_delivered"] += 1
                    self.stats["commands_late"] += 1
                else:
                    self.pending_cmd[i] = None
                    self.stats["commands_failed"] += 1
        key = int(round(t))
        for i, d in enumerate(e.drones):
            if air[i]:
                self.poses[i][key] = (d.x, d.y, d.z, d.yaw)
                self.poses[i].pop(key - 30, None)
        a = 1.0 - math.exp(-e.dt_s / FRAME_EMA_S)
        for i, cap, deliv, status, nbytes in st.frames:
            self.stats["frames_captured"] += 1
            self.stats["frame_bytes"] += nbytes
            ok = status == 1
            self.ema[i] += a * (float(ok) - self.ema[i])
            if status == 1:
                self.stats["frames_decoded"] += 1
                self.stats["frame_latency_sum"] += max(deliv - cap, 0.0)
                # the pose of the second the frame was captured IN (the live link reports fractional capture times: rounding looked up the next
                # second's pose, which does not exist yet for a frame decoded within its own second -- such frames were dropped, 2026-11-26)
                pose = self.poses[i].get(int(math.floor(cap + 1e-6)))
                if pose is not None:
                    heapq.heappush(self.pending, (deliv + self.detect_s, self.seq, i, *pose))
                    self.seq += 1
            elif status == 0:
                self.stats["frames_lost"] += 1
            else:
                self.stats["frames_skipped"] += 1
        for i in range(self.n):
            if air[i]:
                self.no_hb[i] = 0 if st.hb_ok[i] else self.no_hb[i] + 1
                self.pos_age[i] = 0 if st.pos_ok[i] else self.pos_age[i] + 1
                self.stats["pos_reports"] += 1
                self.stats["pos_ok"] += float(st.pos_ok[i])
            else:
                self.no_hb[i] = 0
                self.pos_age[i] = 0                       # on the pad: the dock's own link

    # ------------------------------------------------------------------------------------------------ commands and the failsafe
    def sweep(self, i: int, idx: int) -> List[Tuple[float, float]]:
        """The boustrophedon over action cell ``idx`` at the survey altitude, starting at the corner nearest drone i."""
        e = self.env
        cx, cy = e._action_to_xy(int(idx))
        half = e.action_cell_m / 2.0
        swath = self.footprint(float(e.alt_levels_m[-1]))[0] * (1.0 - self.sidelap)
        k = max(1, int(math.ceil(2 * half / max(swath, 1.0) - 1e-9)))
        ys = [cy - half + 2 * half * (j + 0.5) / k for j in range(k)]
        # Replan the remaining area (2026-11-27), as a survey planner does: a track whose strip is already imaged (>= 90 %: an earlier sweep cut
        # short by a battery swap, a neighbour's edge) is not flown again. A cell imaged everywhere is swept once more in full (a second look).
        x_lo, x_hi = cx - half, cx + half
        fi0, fi1 = max(int(x_lo / FINE_M), 0), min(int(math.ceil(x_hi / FINE_M)), self.fine_n)
        keep = []
        for y in ys:
            fj0, fj1 = max(int((y - swath / 2) / FINE_M), 0), min(int(math.ceil((y + swath / 2) / FINE_M)), self.fine_n)
            strip = self.fine[fi0:fi1, fj0:fj1]
            if strip.size == 0 or float(strip.mean()) < 0.9:
                keep.append(y)
        ys = keep or ys
        d = e.drones[i]
        if abs(d.y - ys[-1]) < abs(d.y - ys[0]):
            ys = ys[::-1]
        x0, x1 = (cx - half, cx + half) if abs(d.x - (cx - half)) <= abs(d.x - (cx + half)) else (cx + half, cx - half)
        pts: List[Tuple[float, float]] = []
        for j, y in enumerate(ys):
            a, b = (x0, x1) if j % 2 == 0 else (x1, x0)
            pts += [(float(np.clip(a, 1.0, e.world_m - 1.0)), float(y)), (float(np.clip(b, 1.0, e.world_m - 1.0)), float(y))]
        return pts

    def target(self, i: int, idx: int) -> Tuple[float, float]:
        """env._target_xy for a policy-driven drone: the sweep's first point; the rest queues onboard."""
        pts = self.sweep(i, idx)
        self.queue[i] = pts[1:]
        self.assigned[i] = int(idx)
        return pts[0]

    def advance_sweeps(self) -> None:
        """PX4 flying the uploaded sweep: at each track end the next point, so the drone is not 'arriving' (asking for a cell) mid-sweep."""
        e = self.env
        for i, d in enumerate(e.drones):
            if int(e.drone_mode[i]) != 0:
                self.queue[i] = []
                continue
            while self.queue[i] and math.hypot(float(e.targets[i, 0]) - d.x, float(e.targets[i, 1]) - d.y) <= e.arrival_radius_m:
                e.targets[i, 0], e.targets[i, 1] = self.queue[i].pop(0)
                e.target_hold_remaining[i] = e.action_hold_steps

    def command(self, i: int) -> bool:
        """env._command_arrives for drone i: True = its new target takes effect now. The lawnmower's waypoints are onboard (always True, no link);
        a policy drone the controller does not upload to this second (``choosing``) keeps its plan; otherwise the upload's fate from the link."""
        e, st = self.env, self.st
        if e.scripted_targets is not None:
            return True
        if st is None or not self.sending[i]:
            self.stats["commands_deferred"] += 1
            return False
        self.stats["commands"] += 1
        d = float(st.cmd_deliv_s[i])
        self.stats["command_copies"] += float(st.cmd_tx[i])
        if d == -1.0 and self.wp_actions is not None:           # live link: still in flight at the end of the second
            self.pending_cmd[i] = (math.inf, self.sweep(i, int(self.wp_actions[i])))
            self.pending_idx[i] = int(self.wp_actions[i])
            return False
        if 0.0 <= d < e.dt_s:
            self.stats["commands_delivered"] += 1
            return True
        if math.isfinite(d) and d >= e.dt_s and self.wp_actions is not None:
            self.pending_cmd[i] = (float(e.sim_time_s) + d, self.sweep(i, int(self.wp_actions[i])))
            self.pending_idx[i] = int(self.wp_actions[i])
            self.stats["commands_delivered"] += 1
            self.stats["commands_late"] += 1
            return False
        self.stats["commands_failed"] += 1
        return False

    def apply_pending_commands(self) -> None:
        e = self.env
        for i, p in enumerate(self.pending_cmd):
            if p is not None and p[0] <= float(e.sim_time_s):
                if int(e.drone_mode[i]) == 0:
                    e.targets[i, 0], e.targets[i, 1] = p[1][0]
                    self.queue[i] = list(p[1][1:])
                    e.target_hold_remaining[i] = e.action_hold_steps
                    self.assigned[i] = int(self.pending_idx[i])
                self.pending_cmd[i] = None
                self.pending_idx[i] = -1

    def failsafe(self) -> None:
        e = self.env
        for i in range(self.n):
            if self.no_hb[i] >= COM_DL_LOSS_T and int(e.drone_mode[i]) == 0:
                e.drone_mode[i] = 1          # PX4 NAV_DLL_ACT = RTL: no heartbeat from the ground for COM_DL_LOSS_T seconds
                self.stats["failsafe_rtl"] += 1
                self.no_hb[i] = 0

    # ------------------------------------------------------------------------------------------------ evidence
    def _look(self, x: float, y: float, z: float, yaw: float) -> Tuple[List[float], int]:
        """Apply one delivered frame: coverage, the belief's negative evidence, detection. -> (the survival weight of each person found -- the
        environment's discovery reward is weighted by it, as in its own sensing -- , cells newly covered)."""
        e = self.env
        W, H = self.footprint(z)
        c, s = math.cos(yaw), math.sin(yaw)
        r = 0.5 * math.hypot(W, H)
        i0, i1 = max(int((x - r) / FINE_M), 0), min(int((x + r) / FINE_M) + 1, self.fine_n)
        j0, j1 = max(int((y - r) / FINE_M), 0), min(int((y + r) / FINE_M) + 1, self.fine_n)
        if i0 >= i1 or j0 >= j1:
            return [], 0
        gx = (np.arange(i0, i1) + 0.5) * FINE_M - x
        gy = (np.arange(j0, j1) + 0.5) * FINE_M - y
        dx, dy = np.meshgrid(gx, gy, indexing="ij")
        along = dx * c + dy * s
        across = -dx * s + dy * c
        inside = (np.abs(along) <= H / 2) & (np.abs(across) <= W / 2)
        if not inside.any():
            return [], 0
        ii, jj = np.nonzero(inside)
        ii += i0
        jj += j0
        new = ~self.fine[ii, jj]
        self.fine[ii, jj] = True
        # the fraction of each 200 m cell this frame imaged
        ci, cj = ii // self.cell_fine, jj // self.cell_fine
        frac = np.zeros((e.grid_n, e.grid_n), dtype=np.float64)
        np.add.at(frac, (ci, cj), 1.0 / (self.cell_fine * self.cell_fine))
        cells = np.nonzero(frac)
        pd = self.pd(z)
        prior = e.belief[cells].astype(np.float64)
        pda = pd * frac[cells]
        found: List[float] = []
        for v in range(e.n_victims):
            if e.discovered[v] or e.victim_lost[v]:
                continue
            vx, vy = float(e.victim_xy[v, 0]) - x, float(e.victim_xy[v, 1]) - y
            if abs(vx * c + vy * s) <= H / 2 and abs(-vx * s + vy * c) <= W / 2 and e.ep_rng.random() < pd:
                e.discovered[v] = 1
                elapsed = max(float(e.sim_time_s) - float(e.victims[v]["window_start"]), 0.0)
                found.append(math.exp(-elapsed / max(float(e.victims[v]["survival_s"]), 1e-6)))
        post = np.clip(prior * (1.0 - pda) / np.maximum(1.0 - prior * pda, 1e-9), 0.001, 0.999)
        e.belief[cells] = post.astype(np.float32)
        self.gain_pos += float((prior - post).sum()) / self.mass0
        self.gain_cov += float(new.sum()) / float(self.fine_n * self.fine_n)
        before = self.cell_frac >= 0.5
        np.add.at(self.cell_frac, (ci[new], cj[new]), 1.0 / (self.cell_fine * self.cell_fine))      # imaged area per 200 m cell, cumulative
        newly = (self.cell_frac >= 0.5) & ~before
        e.covered[newly] += 1          # the 200 m grid counts a cell as covered once half of it has been imaged
        self.stats["looks_applied"] += 1
        return found, int(newly.sum())

    def apply_evidence(self) -> Tuple[List[float], int]:
        """The frames delivered by now -> (survival weights of the people found, cells newly covered)."""
        t = float(self.env.sim_time_s)
        found: List[float] = []
        newly = 0
        while self.pending and self.pending[0][0] <= t:
            _, _, i, x, y, z, yaw = heapq.heappop(self.pending)
            f, nw = self._look(x, y, z, yaw)
            found += f
            newly += nw
        return found, newly

    def potential(self, cov_coef: float, pos_coef: float) -> float:
        """The shaping potential (2026-11-27): the search reward still to come from the sweeps the drones are committed to -- each committed cell
        (counted once, however many drones sweep it) is worth its unimaged share of the area (x cov_coef) and the probability its unimaged part
        would search out (x pos_coef), as the dense reward will pay them. The environment adds gamma * phi' - phi each step (Ng, Harada & Russell
        1999: shaping by a potential leaves the optimal policy unchanged), so a drone's choice is credited when it is made and the transit is
        charged through the discount -- a decision's payoff otherwise arrives over the next ~10 min, beyond what the advantage sees."""
        e = self.env
        if e.scripted_targets is not None:
            return 0.0
        cells = set()
        for i, d in enumerate(e.drones):
            if int(e.drone_mode[i]) != 0 or self.assigned[i] < 0:
                continue
            if self.queue[i] or math.hypot(float(e.targets[i, 0]) - d.x, float(e.targets[i, 1]) - d.y) > e.arrival_radius_m:
                cells.add(int(self.assigned[i]))
        if not cells:
            return 0.0
        g = e.action_grid_n
        z = float(e.alt_levels_m[-1])
        looks = max(self.footprint(z)[1] / max(float(e.max_speed_mps) * float(e.dt_s), 1e-6), 1.0)   # frames per ground point on a track (12 m/s: 2.7)
        pd_eff = 1.0 - (1.0 - self.pd(z)) ** looks
        phi = 0.0
        for c in cells:
            gx, gy = divmod(c, g)
            u = 1.0 - min(float(self.cell_frac[gx, gy]), 1.0)
            b = float(e.belief[gx, gy])
            q = pd_eff * u
            phi += cov_coef * u / float(g * g) + pos_coef * (b - b * (1.0 - q) / max(1.0 - b * q, 1e-9)) / self.mass0
        return phi

    def take_gains(self) -> Tuple[float, float]:
        """(fraction of the search area newly imaged, prior probability searched out) since the last call: the dense search reward."""
        g = (self.gain_cov, self.gain_pos)
        self.gain_cov = self.gain_pos = 0.0
        return g

    def controller_view(self) -> None:
        e, st = self.env, self.st
        air = self._airborne()
        for i in range(self.n):
            if not air[i] or (st is not None and bool(st.pos_ok[i])):
                e._rep[i] = e._true_report(i)
        e.last_eta_per_drone[:] = self.ema

    def coverage(self) -> float:
        return float(self.fine.mean())

    def info(self) -> Dict[str, Any]:
        s = self.stats
        cap = max(s["frames_captured"], 1.0)
        out = {"link_frames_captured": s["frames_captured"], "link_frame_decoded": s["frames_decoded"] / cap, "link_frame_lost": s["frames_lost"] / cap,
               "link_frame_skipped": s["frames_skipped"] / cap, "link_frame_latency_s": s["frame_latency_sum"] / max(s["frames_decoded"], 1.0),
               "link_frame_kbytes": s["frame_bytes"] / cap / 1000.0, "link_commands": s["commands"],
               "link_command_delivery": s["commands_delivered"] / s["commands"] if s["commands"] else float("nan"), "link_commands_late": s["commands_late"],
               "link_commands_deferred": s["commands_deferred"],
               "link_packets_per_command": s["command_copies"] / s["commands"] if s["commands"] else float("nan"), "link_pos_report_delivery": s["pos_ok"] / max(s["pos_reports"], 1.0),
               "fleet_failsafe_rtl": s["failsafe_rtl"], "v7_detection_curve": self.curve_source}
        return out

    def close(self) -> None:
        self.link.close()
