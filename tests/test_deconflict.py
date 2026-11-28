"""Waypoint deconfliction (env.deconflict): the readout the release gate measures and the coordinator flies.

Found in PX4 SITL 2026-11-08: the policy sent drone 2 through the spot where drone 3 was being held; the guard's hard rule
sent both home for the mission. These tests hold the rule (no path through another drone's separation zone, moving away
always allowed), its plumbing (decoded from the observation, same function in eval and deploy), and the env's model of
the guard (soft yield, hard-separation consequence) to the guard's own numbers."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from env.analytical_env import (GUARD_CLOSING_MPS, GUARD_HORIZON_S, GUARD_PRIORITY_HOLD_M, GUARD_SEPARATION_HOLD_MAX_S,
                                GUARD_SOFT_M, HARD_SEPARATION_M, AnalyticalDetectionEnv)
from env.deconflict import SLACK_TOL_M, FleetGeometry, least_bad, picking_from_env, sample_waypoints, segment_segment_dist
from tests.kit_fleet_fixture import field_fleet_experiment
from ppo.config import deep_merge


def _env(**fleet):
    cfg = {k: v for k, v in field_fleet_experiment().items() if k != "episode_randomization"}
    cfg["camera"] = {"lean_deg_per_mps": 0.0, "tilt_std_deg": 0.0}
    if fleet:
        cfg = deep_merge(cfg, {"fleet": fleet})
    env = AnalyticalDetectionEnv(cfg)
    env.reset(seed=3)
    return env


def _place(env, i, x, y, tx, ty, mode=0, v=(0.0, 0.0)):
    d = env.drones[i]
    d.x, d.y = float(x), float(y)
    d.vx, d.vy = float(v[0]), float(v[1])
    d.speed = float(np.hypot(*v))
    d.yaw = float(np.arctan2(v[1], v[0]))
    env.targets[i] = (tx, ty)
    env.drone_mode[i] = mode
    env.target_hold_remaining[i] = 0


def test_segment_distance_is_exact():
    p = lambda *a: np.array(a, float)   # noqa: E731
    assert segment_segment_dist(p(0, 0), p(10, 0), p(5, -5), p(5, 5)) == pytest.approx(0.0)       # crossing
    assert segment_segment_dist(p(0, 0), p(10, 0), p(0, 3), p(10, 3)) == pytest.approx(3.0)       # parallel
    assert segment_segment_dist(p(0, 0), p(1, 0), p(4, 4), p(4, 8)) == pytest.approx(5.0)         # endpoint to endpoint
    many = segment_segment_dist(p(0, 0)[None], np.array([[10, 0], [0, 10]], float), p(5, -5)[None], p(5, 5)[None])
    assert many.shape == (2,) and many[0] == pytest.approx(0.0) and many[1] == pytest.approx(5.0)


def test_the_observation_decodes_to_the_env_state():
    env = _env()
    _place(env, 0, 30, 40, 82.5, 97.5, v=(3.0, 0.0))
    _place(env, 1, 100, 20, 7.5, 7.5)
    env.drone_mode[2] = 2
    geom = FleetGeometry.from_env(env)
    pos, tgt, air, act, mom = geom.decode(env._observe())
    assert pos[0] == pytest.approx([30, 40], abs=1e-3) and tgt[0] == pytest.approx([82.5, 97.5], abs=1e-3)
    assert list(air) == [True, True, False] and list(act) == [True, True, False]
    assert mom[0] == pytest.approx([30 + 3.0 * geom.momentum_s, 40], abs=1e-3)       # the heading carries it on
    assert geom.radius_m == env.min_separation_m == 12.0


def test_a_path_through_another_drone_is_blocked_and_moving_away_is_not():
    env = _env()
    _place(env, 0, 75, 75, 75, 75)          # drone 0 hovering at its target in the middle
    _place(env, 1, 75, 20, 75, 20)          # drone 1 below it, choosing
    _place(env, 2, 140, 140, 140, 140)
    geom = FleetGeometry.from_env(env)
    pos, tgt, air, act, mom = geom.decode(env._observe())
    others = [(pos[0], mom[0], tgt[0]), (pos[2], mom[2], tgt[2])]
    block = geom.blocked(pos[1], mom[1], others)
    cells = geom.cell_xy
    straight_through = int(np.argmin(np.linalg.norm(cells - [82.5, 142.5], axis=1)))
    sideways = int(np.argmin(np.linalg.norm(cells - [7.5, 22.5], axis=1)))
    assert block[straight_through] and not block[sideways]
    # already inside the radius: paths that do not come closer stay open
    _place(env, 1, 75, 67, 75, 67)
    pos, tgt, air, act, mom = geom.decode(env._observe())
    block = geom.blocked(pos[1], mom[1], [(pos[0], mom[0], tgt[0])])
    away = int(np.argmin(np.linalg.norm(cells - [67.5, 7.5], axis=1)))
    across = int(np.argmin(np.linalg.norm(cells - [82.5, 142.5], axis=1)))
    assert not block[away] and block[across]


def test_sampling_never_picks_a_blocked_cell_and_drones_choosing_together_see_each_other():
    env = _env()
    _place(env, 0, 75, 75, 75, 75)
    _place(env, 1, 75, 20, 75, 20)
    _place(env, 2, 20, 75, 20, 75)
    geom = FleetGeometry.from_env(env)
    obs = env._observe()
    A = env.n_action_cells + 1
    torch.manual_seed(0)
    # every drone's policy puts almost all its mass on the centre cell (where drone 0 already is)
    centre = int(np.argmin(np.linalg.norm(geom.cell_xy - [82.5, 82.5], axis=1)))
    logits = torch.full((3, A), -5.0)
    logits[:, centre] = 10.0
    logits[:, env.n_action_cells:] = -50.0        # not the swap action (it has no cell)
    stats = {}
    for _ in range(30):
        w = sample_waypoints(logits, geom, obs, picking=[False, True, True], stats=stats)
        assert w[1] != centre and w[2] != centre
        p1 = np.array([75, 20.0]), geom.cell_xy[w[1]]
        p2 = np.array([20, 75.0]), geom.cell_xy[w[2]]
        assert segment_segment_dist(p1[0], p1[1], p2[0], p2[1]) >= geom.radius_m - 1e-6   # 2 saw 1's new choice
    assert stats["deconflicted"] >= 60
    assert sample_waypoints(logits, None, obs) == [centre] * 3          # geom None = plain sampling


def test_picking_follows_the_env_target_rule():
    env = _env()
    _place(env, 0, 30, 30, 30, 31)          # arrived (within arrival radius)
    _place(env, 1, 30, 90, 120, 90)
    env.target_hold_remaining[1] = 5        # mid-hold
    _place(env, 2, 90, 30, 120, 30)         # hold ran out
    assert list(picking_from_env(env)) == [True, False, True]






def test_two_searching_drones_inside_the_hard_zone_go_home_and_are_parked():
    env = _env(model_guard_holds=False)
    for i in range(3):
        env.drone_mode[i] = 0
        env.drones[i].battery = env.battery_capacity_j
    _place(env, 0, 70, 70, 70, 70)
    _place(env, 1, 74, 70, 74, 70)
    _place(env, 2, 140, 20, 140, 20)
    stay = np.array([env.n_action_cells // 2] * 3 + [env.n_alt_levels - 1] * 3)
    env.step(stay)
    assert env._fleet_stats["hard_separations"] >= 1
    assert int(env.drone_mode[0]) == 1 and int(env.drone_mode[1]) == 1 and int(env.drone_mode[2]) == 0
    for _ in range(300):
        env.step(stay)
        if int(env.drone_mode[0]) == 4 and int(env.drone_mode[1]) == 4:
            break
    assert int(env.drone_mode[0]) == 4 and int(env.drone_mode[1]) == 4      # a fault return: parked, not swapped


def test_the_guard_model_holds_the_yielding_drone_and_stops_the_closing_one():
    env = _env()
    for i in range(3):
        env.drone_mode[i] = 0
    _place(env, 0, 40, 75, 140, 75, v=(3.0, 0.0))    # right of way, flying straight at drone 1
    _place(env, 1, 50, 75, 50, 75)
    _place(env, 2, 140, 10, 140, 10)
    held = env._guard_holds()
    assert held == {0, 1}
    _place(env, 0, 40, 75, 0, 75, v=(-3.0, 0.0))     # moving away: only the yielding drone holds
    assert env._guard_holds() == {1}


# ── version 2 of the layer (2026-11-19): the four gaps found by replaying 26 hard separations of the v3 policy ───────────────────────

def _cell(geom, x, y):
    return int(np.argmin(np.linalg.norm(geom.cell_xy - [x, y], axis=1)))


def test_the_direct_path_through_a_hovering_neighbour_is_blocked_whatever_the_momentum_leg_does():
    """Replay of mission 75: drone 1 at (108.6, 44.2) heading south-west picked (67.5, 37.5), whose straight path passes 2.5 m from drone 2 hovering at (96.9, 44.8).
    The momentum polyline (5 s along the old velocity, then to the cell) cleared it by 11 m, so v1 allowed it; the drone turns within two steps and flies the direct line."""
    env = _env()
    _place(env, 1, 108.6, 44.2, 97.5, 22.5, v=(-1.55, -2.25))
    _place(env, 2, 96.9, 44.8, 112.5, 112.5)                       # held: stationary, its next target far to the north-east
    _place(env, 0, 140, 140, 140, 140)
    geom = FleetGeometry.from_env(env)
    pos, tgt, air, act, mom = geom.decode(env._observe())
    others = [(pos[2], mom[2], tgt[2]), (pos[0], mom[0], tgt[0])]
    cell = _cell(geom, 67.5, 37.5)
    d_poly = min(float(segment_segment_dist(mom[1], geom.cell_xy[cell], a, b)) for a, b in ((pos[2], mom[2]), (mom[2], tgt[2])))
    assert d_poly > 9.0, "the momentum polyline alone judged this path clear (that is how v1 let it through)"
    assert geom.blocked(pos[1], mom[1], others)[cell], "the direct leg passes 2.5 m from the hovering drone"
    away = _cell(geom, 142.5, 22.5)
    assert not geom.blocked(pos[1], mom[1], others)[away], "moving away stays open"


def test_the_layer_keeps_protecting_when_the_unavoidable_leg_already_conflicts():
    """Replay of mission 597: drone 0's own momentum leg already crossed drone 1's path, so v1's limit min(radius, d_unavoidable - margin) was <= 0 and it removed NOTHING
    (0 of 100 cells) for a target whose straight path passed 1 m from drone 1."""
    env = _env()
    _place(env, 0, 117.2, 71.2, 112.5, 142.5, v=(-1.15, 2.07))
    _place(env, 1, 113.2, 90.5, 97.5, 67.5, v=(2.36, 0.05))
    _place(env, 2, 20, 20, 20, 20)
    geom = FleetGeometry.from_env(env)
    pos, tgt, air, act, mom = geom.decode(env._observe())
    others = [(pos[1], mom[1], tgt[1]), (pos[2], mom[2], tgt[2])]
    straight_into = _cell(geom, 112.5, 142.5)
    block, slack = geom.blocked_slack(pos[0], mom[0], others)
    assert block[straight_into] and slack[straight_into] < 0
    assert block.sum() >= 5, "the layer protects: it does not switch itself off when the momentum leg is already bad"


def test_a_ground_drone_that_can_still_launch_is_an_obstacle_at_its_pad_and_a_parked_one_is_not():
    env = _env()
    _place(env, 0, 70, 70, 70, 70)
    _place(env, 1, 5, 75, 5, 75, mode=2)                           # on the ground, about to launch
    _place(env, 2, 5, 90, 5, 90, mode=4)                           # parked: never relaunches
    env.recharge_countdown[1] = 3
    geom = FleetGeometry.from_env(env)
    obs = env._observe()
    pts = geom.ground_points(obs)
    assert len(pts) == 1 and np.allclose(pts[0], [5, 75], atol=1e-2)
    pos, tgt, air, act, mom = geom.decode(obs)
    block, _ = geom.blocked_slack(pos[0], mom[0], [(pts[0],)])
    assert block[_cell(geom, 7.5, 82.5)] and not block[_cell(geom, 100, 100)]        # a path to the pad's neighbourhood is blocked, one far away is not


def test_least_bad_keeps_the_best_cells_when_everything_conflicts_and_changes_nothing_otherwise():
    slack = np.array([-9.0, -3.0, -2.5, -8.0, -2.0])
    all_blocked = np.ones(5, dtype=bool)
    kept = ~least_bad(all_blocked, slack)
    assert list(kept) == [False, True, True, False, True]            # within SLACK_TOL_M (1 m) of the best (-2.0): -3.0 (exactly 1 m), -2.5 and -2.0 stay open; -8 and -9 do not
    some = np.array([True, False, True, False, False])
    assert least_bad(some, slack) is some
    assert SLACK_TOL_M == 1.0
