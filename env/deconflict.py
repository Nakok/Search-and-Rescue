"""Waypoint deconfliction: the fleet readout never sends a drone along a path that brings it inside another drone's
separation zone.

Why (found 2026-11-08 flying the seed-44 bundle in PX4 SITL, ``logs/flights/sitl_20261108_182401``): the policy sent
drone 2 to a waypoint 8 m from where drone 3 was being held by the separation guard; drone 2 flew through it (3.3 m,
same altitude), the guard's hard rule sent BOTH home, and with no spare packs both were out for the mission (coverage
0.69, 0 of 2 markers). In the analytical env the same policy brought two searching drones within 6 m in ~20 % of
missions. The gate only counted seconds inside 12 m (~3 s a mission), which hid it.

The rule, applied to every drone that is choosing a new waypoint: a candidate cell is blocked if the drone's path to it
comes within ``radius_m`` of any other airborne drone's path -- unless the two are already that close, in which case
only paths that bring them CLOSER are blocked (moving away must stay possible, or two drones that are already near each
other could never separate). A path is a two-leg polyline: where the drone is, where its current velocity carries it in
``momentum_s`` (it does not turn on the spot: in the env's PID the old heading persists for seconds -- the surviving
hard separations of the first, straight-line version were nearly all that -- and the guard predicts conflicts over the
same 5 s), then its target (a returning drone's target is its pad; a held drone's path still starts where it is held).
A drone's own momentum leg is unavoidable, so it never makes a choice worse: only the leg after it is judged. Drones
that choose in the same step see each other's new choice (lowest index first). If every cell is blocked the policy's
own distribution is used unchanged: the in-flight guard is the backstop, and an empty choice is worse than a guarded
one.

Time is ignored on purpose (two paths that cross at different times are still blocked): conservative, cheap, and
measured to cost little (coverage 0.947 -> 0.939 at 10 m on 60 missions).

Version 2 (2026-11-19, from a forensic of 2,000 gate-style missions of the v3 policy: 33 with a hard separation, 26 pair events, ``docs/paper3_v5_plan.md``). Replaying the
events step by step showed the layer let drones in through four gaps, all of them in the path MODEL, not in the policy:
  1. the flown path is not the two-leg polyline. The env's drone turns within about two steps and then flies nearly straight to the new target, so the polyline's 5 s momentum leg
     put the modelled path somewhere the drone never went (drone 1 chose a target whose straight path passed 2.5 m from a hovering neighbour: "11 m clear" on the polyline).
     A cell is now blocked if EITHER path conflicts: the momentum polyline (as before) or the direct leg from where the drone is. Other drones' regions gain their direct leg too.
  2. the clearance limit ``min(radius, d_unavoidable - margin)`` went to zero or below whenever the drone's own momentum leg already conflicted, and then NOTHING was blocked
     (0 of 100 cells removed for a path that passed 1 m from a neighbour). The direct path's limit is ``min(radius, d_now - margin)`` with d_now the distance from where the drone IS
     to the other's region, so the layer keeps protecting when the unavoidable leg is bad: a path may never come closer than the drone is now.
  3. a drone on the ground that can still launch (a swap, the staggered start) was invisible: it appears at its pad as a SEARCHING drone and anything passing within 6 m is a hard
     separation (6 of 26 events). Such drones are now static points at their pads (``ground_points``).
  4. when every cell was blocked the policy's own distribution was used unchanged (``unresolvable``). Now the least-bad cells are kept (``least_bad``): those within ``SLACK_TOL_M`` of
     the best clearance, and the policy chooses among them.
The guard (deploy/fleet/safety.py) is not changed: it is the backstop, and the env's model of it was checked against the real ``check_separation`` (the same rule).

This is a READOUT, the same code in both places that sample the policy: ``ppo.eval_sar._policy_action`` (every number
the release gate reports) and ``deploy.fleet.fleet_obs.sample_joint_action`` (what flies). Everything it needs is in the
observation (``env.analytical_env._observe`` / ``deploy.fleet.fleet_obs.assemble_fleet_observation``) except which
drones are choosing now, which both callers derive by the env's own target rule (``picking``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from env.analytical_env import FLEET_OBS_PER_DRONE

PER_DRONE_STATE = 7          # x, y, z, yaw, speed, battery, is_not_active (env.analytical_env._observe)
BLOCKED_LOGIT = -1e9
CLOSER_MARGIN_M = 0.1        # already inside the radius: a path may not come closer than it is now (numerical slack)
SLACK_TOL_M = 1.0            # when every cell conflicts, the cells within this of the best clearance stay open (``least_bad``)
PARKED_LEFT = 0.999          # a ground drone whose time-left feature is at the horizon is parked (never relaunches): not a pad obstacle


def point_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from point(s) ``p`` (..., 2) to segment ``a``-``b`` (..., 2), broadcasting. (Component-wise arithmetic: the same numbers as the
    ``np.linalg.norm`` / ``np.sum`` formulation, without their per-call overhead, which dominated the learner's time at six drones.)"""
    abx, aby = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    denom = abx * abx + aby * aby
    t = np.where(denom > 1e-12, ((p[..., 0] - a[..., 0]) * abx + (p[..., 1] - a[..., 1]) * aby) / np.maximum(denom, 1e-12), 0.0)
    t = np.minimum(np.maximum(t, 0.0), 1.0)
    dx, dy = p[..., 0] - (a[..., 0] + abx * t), p[..., 1] - (a[..., 1] + aby * t)
    return np.sqrt(dx * dx + dy * dy)


def segment_segment_dist(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> np.ndarray:
    """Exact minimum distance between 2-D segments a0-a1 and b0-b1 (all (..., 2), broadcasting): 0 if they cross,
    else the least of the four endpoint-to-segment distances."""
    a0, a1, b0, b1 = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (a0, a1, b0, b1)))

    def cross(o, p, q):
        return (p[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1]) - (p[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0])

    d1, d2 = cross(b0, b1, a0), cross(b0, b1, a1)
    d3, d4 = cross(a0, a1, b0), cross(a0, a1, b1)
    crossing = (d1 * d2 < 0) & (d3 * d4 < 0)
    d = np.minimum.reduce([point_segment_dist(a0, b0, b1), point_segment_dist(a1, b0, b1),
                           point_segment_dist(b0, a0, a1), point_segment_dist(b1, a0, a1)])
    return np.where(crossing, 0.0, d)


@dataclass
class FleetGeometry:
    """How to read drone positions and targets out of a fleet observation, and the waypoint grid."""
    n_drones: int
    n_cells: int                 # coverage cells (the belief/covered blocks at the start of the observation)
    world_m: float
    cell_xy: np.ndarray          # (n_action_cells, 2) waypoint centres; any further action index (swap) is never blocked
    radius_m: float
    arrival_m: float
    max_speed_mps: float = 3.0   # the observation's speed normaliser
    momentum_s: float = 5.0      # = the guard's prediction horizon (deploy/fleet/safety.py SeparationConfig.horizon_s)

    @classmethod
    def from_env(cls, env, radius_m: Optional[float] = None, momentum_s: Optional[float] = None) -> "FleetGeometry":
        """From an ``AnalyticalDetectionEnv`` (the eval env, or the coordinator's probe). ``radius_m`` defaults to the
        trained ``fleet.min_separation_m`` (= the guard's soft zone, 12 m), so the readout adds no new setting and a
        finished run is not made stale by it."""
        cells = np.array([env._action_to_xy(a) for a in range(env.n_action_cells)], dtype=np.float64)
        return cls(n_drones=int(env.n_drones), n_cells=int(env.n_cells), world_m=float(env.world_m), cell_xy=cells,
                   radius_m=float(env.min_separation_m if radius_m is None else radius_m),
                   arrival_m=float(env.arrival_radius_m), max_speed_mps=float(env._nominal["max_speed_mps"]),
                   momentum_s=float(cls.momentum_s if momentum_s is None else momentum_s))

    def decode(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(pos (n,2), target (n,2), airborne (n,), active (n,), momentum point (n,2)) from the observation. airborne =
        searching or returning (the fleet block's on-ground flag is 0); active = under the policy's control (searching);
        the momentum point is where the current velocity (direction of travel x speed) carries the drone in
        ``momentum_s``, inside the square."""
        n, base = self.n_drones, 2 * self.n_cells
        st = np.asarray(obs[base:base + n * PER_DRONE_STATE], dtype=np.float64).reshape(n, PER_DRONE_STATE)
        f0 = base + n * (PER_DRONE_STATE + 1) + 7
        fl = np.asarray(obs[f0:f0 + n * FLEET_OBS_PER_DRONE], dtype=np.float64).reshape(n, FLEET_OBS_PER_DRONE)
        pos = st[:, 0:2] * self.world_m
        tgt = fl[:, 0:2] * self.world_m
        airborne = fl[:, 3] < 0.5
        active = (st[:, 6] < 0.5) & airborne
        yaw = st[:, 3] * 2.0 * np.pi - np.pi
        speed = st[:, 4] * self.max_speed_mps
        mom = pos + (speed * self.momentum_s)[:, None] * np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
        mom = np.clip(mom, 0.0, self.world_m)
        return pos, tgt, airborne, active, mom

    def ground_points(self, obs: np.ndarray) -> List[np.ndarray]:
        """Pads of the drones that are on the ground and can still launch (swap, the staggered start, queued): each is a point other drones' paths must keep clear of, because it
        appears there as a searching drone. Parked drones (the time-left feature saturated at the horizon) never relaunch and are not obstacles."""
        n, base = self.n_drones, 2 * self.n_cells
        st = np.asarray(obs[base:base + n * PER_DRONE_STATE], dtype=np.float64).reshape(n, PER_DRONE_STATE)
        f0 = base + n * (PER_DRONE_STATE + 1) + 7
        fl = np.asarray(obs[f0:f0 + n * FLEET_OBS_PER_DRONE], dtype=np.float64).reshape(n, FLEET_OBS_PER_DRONE)
        on_ground = (fl[:, 3] >= 0.5) & (fl[:, 4] < PARKED_LEFT)
        return [st[j, 0:2] * self.world_m for j in range(n) if on_ground[j]]

    def blocked_slack(self, p: np.ndarray, m: np.ndarray, others: Sequence[Sequence[np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        """``(blocked, slack)``, each (n_action_cells,): True where a path to the cell conflicts with any of ``others`` (polylines: sequences of points; a single point is a static
        obstacle), and the clearance left beyond what is required (negative = conflict, by how much).

        A drone that picks a cell flies it by one of two paths, and the cell is judged against both: the momentum polyline p -> m -> cell (it does not turn on the spot) and the direct
        leg p -> cell (what it flies once it has turned, about two steps later). Every other drone's region is the same: its legs p_j -> m_j, m_j -> target_j and, new, p_j -> target_j.
        The leg p -> m is unavoidable, so the polyline's cell leg is judged against ``min(radius, d_unavoidable - margin)``; the direct leg against ``min(radius, d_now - margin)``, d_now
        being the distance from where the drone IS to that region: a path never comes closer than the drone is now, and the check does not switch itself off when the unavoidable leg is bad.

        All legs of all others are judged in ONE vectorised pass (legs x cells): with six drones the training loop calls this ~10^4 times per update on the learner."""
        n_cells = len(self.cell_xy)
        if not len(others):
            return np.zeros(n_cells, dtype=bool), np.full(n_cells, np.inf)
        a_pts, b_pts, owner = [], [], []
        for k, poly in enumerate(others):
            pts = [np.asarray(x, dtype=np.float64) for x in poly]
            legs = list(zip(pts[:-1], pts[1:])) if len(pts) > 1 else [(pts[0], pts[0])]
            if len(pts) >= 3:
                legs.append((pts[0], pts[-1]))                       # where it is -> where it is going: the path it flies once it has turned
            for a, b in legs:
                a_pts.append(a)
                b_pts.append(b)
                owner.append(k)
        A, B, own = np.asarray(a_pts, dtype=np.float64), np.asarray(b_pts, dtype=np.float64), np.asarray(owner)
        P, M = np.asarray(p, dtype=np.float64), np.asarray(m, dtype=np.float64)
        n_own = len(others)
        # momentum polyline: the unavoidable leg p -> m, then m -> cell
        d_un = np.full(n_own, np.inf)
        np.minimum.at(d_un, own, segment_segment_dist(P[None, :], M[None, :], A, B))
        lim_m = np.minimum(self.radius_m, d_un - CLOSER_MARGIN_M)
        d_cell_m = segment_segment_dist(M[None, None, :], self.cell_xy[None, :, :], A[:, None, :], B[:, None, :])        # (legs, cells)
        d_m = np.full((n_own, n_cells), np.inf)
        np.minimum.at(d_m, own, d_cell_m)
        # direct leg: p -> cell, judged against how close the drone already is
        d_now = np.full(n_own, np.inf)
        np.minimum.at(d_now, own, point_segment_dist(P[None, :], A, B))
        lim_d = np.minimum(self.radius_m, d_now - CLOSER_MARGIN_M)
        d_cell_d = segment_segment_dist(P[None, None, :], self.cell_xy[None, :, :], A[:, None, :], B[:, None, :])
        d_d = np.full((n_own, n_cells), np.inf)
        np.minimum.at(d_d, own, d_cell_d)
        slack = np.minimum((d_m - lim_m[:, None]).min(axis=0), (d_d - lim_d[:, None]).min(axis=0))
        return slack < 0.0, slack

    def blocked(self, p: np.ndarray, m: np.ndarray, others: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
        """``blocked_slack``'s boolean half (True = a path to this cell conflicts)."""
        return self.blocked_slack(p, m, others)[0]


def least_bad(block: np.ndarray, slack: np.ndarray) -> np.ndarray:
    """``block`` made usable: unchanged unless EVERY cell conflicts, in which case the cells within ``SLACK_TOL_M`` of the best clearance stay open (an empty choice is worse than the
    least-bad one: the policy's own distribution, which v1 fell back to, could pick the worst cell). The result is never all True."""
    if block.all():
        return slack < (slack.max() - SLACK_TOL_M)
    return block


def picking_now(active: Sequence[bool], hold_left: Sequence[float], pos: np.ndarray, target: np.ndarray,
                arrival_m: float) -> np.ndarray:
    """Which drones take a new waypoint this step: the env's target rule (``AnalyticalDetectionEnv._fleet_step``, and
    ``deploy.fleet.coordinator.Coordinator._apply``): the hold has run out or the drone has arrived."""
    act = np.asarray(active, dtype=bool)
    arrived = np.linalg.norm(np.asarray(pos, float) - np.asarray(target, float), axis=-1) <= arrival_m
    return act & ((np.asarray(hold_left, float) <= 0) | arrived)


def picking_from_env(env) -> np.ndarray:
    v7 = getattr(env, "_v7", None)
    if v7 is not None:
        return v7.choosing()          # v7: a cell is assigned only to an idle drone the controller has heard from, with no upload in flight
    pos = np.array([[d.x, d.y] for d in env.drones], dtype=np.float64)
    return picking_now(np.asarray(env.drone_mode) == 0, env.target_hold_remaining, pos, env.targets, env.arrival_radius_m)


def sample_waypoints_masked(wp_logits, geom: Optional[FleetGeometry], obs: np.ndarray,
                            picking: Optional[Sequence[bool]] = None, stats: Optional[Dict[str, int]] = None) -> Tuple[List[int], np.ndarray]:
    """``sample_waypoints`` that also says which cells it removed: ``(waypoints, blocked)``, ``blocked`` an (n, A) bool array,
    True where drone i's distribution had that cell removed when it was sampled (all False for a drone that was not choosing; a drone whose cells ALL
    conflicted keeps the least-bad ones, ``least_bad``, so this is never all True). The policy that was actually sampled is
    ``softmax(wp_logits[i] with blocked -> -inf)``, which is what a trainer must take the log-probability of
    (ppo.train_sar: the layer in the training loop). Same random draws as ``sample_waypoints``: that function is this one."""
    import torch
    from torch.distributions import Categorical

    n, a_dim = int(wp_logits.shape[0]), int(wp_logits.shape[1])
    blocked_out = np.zeros((n, a_dim), dtype=bool)
    if geom is None or n < 2:
        return [int(x) for x in Categorical(logits=wp_logits).sample().tolist()], blocked_out
    pos, tgt, airborne, active, mom = geom.decode(obs)
    pick = active if picking is None else (np.asarray(picking, dtype=bool) & active)
    segs: Dict[Tuple[int, int], Tuple[np.ndarray, ...]] = {(j, 0): (pos[j], mom[j], tgt[j]) for j in range(n) if airborne[j]}
    statics = [(pt,) for pt in geom.ground_points(obs)] if pick.any() else []        # drones on the ground that can still launch: points at their pads
    ncell = len(geom.cell_xy)
    out: List[int] = []
    for i in range(n):
        logits = wp_logits[i]
        if pick[i]:
            others = [s for (j, _), s in segs.items() if j != i] + statics
            if others:
                block, slack = geom.blocked_slack(pos[i], mom[i], others)
                if block.any():
                    if block.all() and stats is not None:
                        stats["unresolvable"] = stats.get("unresolvable", 0) + 1         # every cell conflicts: the least-bad ones stay open
                    block = least_bad(block, slack)
                    logits = logits.clone()
                    logits[:ncell][torch.as_tensor(block)] = BLOCKED_LOGIT
                    blocked_out[i, :ncell] = block
                    if stats is not None:
                        stats["deconflicted"] = stats.get("deconflicted", 0) + 1
        w = int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())        # = Categorical(logits=logits).sample(), without building the distribution (validation costs 80 us)
        out.append(w)
        if pick[i] and w < ncell:
            if picking is not None:
                segs.pop((i, 0), None)       # it really is leaving its old path
            segs[(i, 1)] = (pos[i], mom[i], geom.cell_xy[w])
    return out, blocked_out


def sample_waypoints(wp_logits, geom: Optional[FleetGeometry], obs: np.ndarray,
                     picking: Optional[Sequence[bool]] = None, stats: Optional[Dict[str, int]] = None) -> List[int]:
    """One waypoint index per drone from ``wp_logits`` (torch, (n, A), temperature already applied), deconflicted.

    ``geom`` None = plain sampling (single drone, or the check is off). ``picking`` None = every active drone may be
    choosing (conservative: each sampled path is added to the others' constraints without removing its current one).
    ``stats`` (optional) counts ``deconflicted`` (choices that had cells removed) and ``unresolvable`` (every cell
    blocked: the policy's own choice was used)."""
    return sample_waypoints_masked(wp_logits, geom, obs, picking, stats)[0]


# ── the layer inside the training loop ───────────────────────────────────────────────────────────────────────
# Training samples the policy with this layer applied (ppo.train_sar, ``training.deconflict``), so the policy that learns is the
# one that flies. A trainer cannot run the layer for every environment on the learner (1.4 ms an env-step against ~0.2 ms for the
# rest of the learner's step, 856 environments): the WORKERS, which hold the environment, compute for each drone that is choosing
# its blocked cells against the others' CURRENT paths and ship them next to the observation. That is exact whenever one drone
# chooses (the layer's own order is lowest index first, and the first chooser sees only current paths); the 1-2 % of env-steps in
# which two or more drones choose at once are redone sequentially on the learner (``sample_waypoints_masked``), where a later chooser
# sees the earlier one's new path, exactly as deploy does.

def base_blocks(geom: FleetGeometry, obs: np.ndarray, picking: Sequence[bool], n_actions: int) -> np.ndarray:
    """(n, n_actions) bool: for each drone that is choosing now, the cells its path may not take given every OTHER airborne drone's
    current path (= what ``sample_waypoints_masked`` removes for the first chooser). All False for a drone that is not choosing; when every
    cell conflicts the least-bad ones stay open (``least_bad``), as in the sampler."""
    n = geom.n_drones
    out = np.zeros((n, n_actions), dtype=bool)
    pos, tgt, airborne, active, mom = geom.decode(obs)
    pick = np.asarray(picking, dtype=bool) & active
    if not pick.any() or n < 2:
        return out
    ncell = len(geom.cell_xy)
    statics = [(pt,) for pt in geom.ground_points(obs)]
    for i in np.flatnonzero(pick):
        others = [(pos[j], mom[j], tgt[j]) for j in range(n) if j != i and airborne[j]] + statics
        if not others:
            continue
        block, slack = geom.blocked_slack(pos[i], mom[i], others)
        if block.any():
            out[i, :ncell] = least_bad(block, slack)
    return out


def layer_enabled(cfg: Dict, env) -> bool:
    """Is the layer in this run's training loop: ``training.deconflict`` set, an analytical fleet environment with more than one drone."""
    if not bool((cfg.get("training") or {}).get("deconflict")):
        return False
    from env.analytical_env import AnalyticalDetectionEnv

    return isinstance(env, AnalyticalDetectionEnv) and bool(env.fleet_enabled) and int(env.n_drones) > 1


def layer_columns(env, geom: FleetGeometry, obs: np.ndarray, n_actions: int) -> np.ndarray:
    """What a worker appends to an observation for the trainer: the choosing flags (n) then the base blocked cells (n x n_actions), as float32."""
    pick = picking_from_env(env)
    return np.concatenate([pick.astype(np.float32), base_blocks(geom, obs, pick, n_actions).reshape(-1).astype(np.float32)])


def layer_width(n_drones: int, n_actions: int) -> int:
    return n_drones + n_drones * n_actions


def split_layer_columns(rows: np.ndarray, obs_dim: int, n_drones: int, n_actions: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(obs (B, obs_dim), choosing (B, n) bool, base blocked (B, n, n_actions) bool) from the rows a layered pool returns."""
    obs = rows[:, :obs_dim]
    ext = rows[:, obs_dim:obs_dim + layer_width(n_drones, n_actions)]
    return obs, ext[:, :n_drones] > 0.5, (ext[:, n_drones:] > 0.5).reshape(rows.shape[0], n_drones, n_actions)
