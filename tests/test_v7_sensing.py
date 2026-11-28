"""v7 sensing (env/v7_sensing.py) in the real environment, with a scripted link: the camera's footprint and sweep, evidence applied when a frame is
DELIVERED from the pose it was CAPTURED at, the belief's search-theory update, detection only inside the footprint, late and failed mission uploads,
the controller assigning cells only to idle drones it has heard from, the lawnmower's onboard mission, PX4's datalink-loss failsafe."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from env.analytical_env import AnalyticalDetectionEnv
from env.v7_link import V7Step
from ppo.config import SAR_EXPERIMENTS


class ScriptedLink:
    """Returns the V7Step the test sets for each second (default: nothing delivered, heartbeat ok)."""
    source = "scripted"

    def __init__(self, n):
        self.n = n
        self.script = {}

    def reset(self, rng):
        pass

    def step(self, t, xy, air, commands):
        f = self.script.get(int(round(t)))
        n = self.n
        base = V7Step([], np.ones(n, dtype=bool), np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool),
                      np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=np.int16), [])
        if f is not None:
            f(base, t, commands)
        return base

    def close(self):
        pass


@pytest.fixture
def env():
    cfg = copy.deepcopy(SAR_EXPERIMENTS["v7_ideal_d3"])
    cfg["episode_steps"] = 200
    cfg["fleet"].update(takeoff_s=0.0, launch_stagger_s=0.0)       # sensing mechanics from the first second (the sortie cycle: test_v7_search_area)
    e = AnalyticalDetectionEnv(cfg)
    e._v7.link = ScriptedLink(e.n_drones)
    e.reset(seed=1)
    yield e
    e.close()


def test_the_footprint_and_resolution_of_the_8_mm_lens_at_120_m(env):
    w, h = env._v7.footprint(120.0)
    assert w == pytest.approx(57.6, abs=0.1) and h == pytest.approx(32.4, abs=0.1)
    assert env._v7.person_m * env._v7.f_px / 120.0 == pytest.approx(11.1, abs=0.1)


def test_a_cell_is_searched_by_tracks_one_swath_apart_from_the_nearest_corner(env):
    """A 600 m cell: 14 tracks 42.9 m apart (the 57.6 m swath with 20 % sidelap is 46.1 m: 13 would leave gaps), from the nearest corner."""
    v = env._v7
    d = env.drones[0]
    idx = env.action_grid_n + 1
    cx, cy = env._action_to_xy(idx)
    half = env.action_cell_m / 2.0
    d.x, d.y = cx - half - 500.0, cy - half - 500.0
    pts = v.sweep(0, idx)
    ys = sorted({round(p[1], 1) for p in pts})
    k = int(np.ceil(2 * half / (57.6 * 0.8)))
    assert len(ys) == k and np.allclose(np.diff(ys), 2 * half / k, atol=0.1) and 2 * half / k <= 46.1
    assert pts[0] == pytest.approx((cx - half, cy - half + half / k))


def test_a_look_covers_only_its_footprint_and_updates_the_belief_by_the_imaged_fraction(env):
    v = env._v7
    x, y = 2503.3, 2507.7                      # off the raster's grid
    gx, gy = env._xy_to_cell(x, y)
    p0 = float(env.belief[gx, gy])
    env.victim_xy[:] = 0.0                       # the victim is far away: a negative look
    v._look(x, y, 120.0, 0.0)
    assert v.fine.sum() * 25.0 == pytest.approx(57.6 * 32.4, rel=0.15)       # 5 m raster
    a = float(v.cell_frac[gx, gy])
    pd = v.pd(120.0)
    assert float(env.belief[gx, gy]) == pytest.approx(p0 * (1 - pd * a) / (1 - p0 * pd * a), rel=1e-4)
    assert env.discovered.sum() == 0


def test_a_person_inside_the_footprint_is_found_only_there(env, monkeypatch):
    v = env._v7
    monkeypatch.setattr(v, "pd", lambda z: 1.0)
    env.victim_xy[0] = (2500.0, 2520.0)          # 20 m across the track: inside the 57.6 m swath
    v._look(2000.0, 2000.0, 120.0, 0.0)
    assert env.discovered[0] == 0
    v._look(2500.0, 2500.0, 120.0, 0.0)
    assert env.discovered[0] == 1


def test_evidence_arrives_when_the_frame_is_delivered_from_the_pose_it_was_captured_at(env):
    v = env._v7
    t1 = int(round(env.sim_time_s + 1))
    def frame(st, t, cmds):
        st.frames.append((0, t, t + 2.5, 1, 180000.0))      # captured now, decoded 2.5 s later
    v.link.script[t1] = frame
    air = np.array([0] * env.n_drones + [0] * env.n_drones)
    env.step(air)
    pose = v.poses[0][t1]
    assert v.stats["looks_applied"] == 0 and len(v.pending) == 1 and v.pending[0][0] == pytest.approx(t1 + 2.5 + v.detect_s)
    env.step(air)
    env.step(air)
    assert v.stats["looks_applied"] == 0
    env.step(air)
    assert v.stats["looks_applied"] == 1
    gx, gy = int(pose[0] / 5.0), int(pose[1] / 5.0)
    assert v.fine[gx, gy]                                   # imaged where the drone WAS, not where it is now


def test_a_late_upload_takes_effect_when_it_completes_and_a_failed_one_never(env):
    v = env._v7
    v.wp_actions = np.zeros(env.n_drones, dtype=np.int64)
    v.sending[:] = True
    v.st = v.link.step(0.0, np.zeros((env.n_drones, 2)), np.ones(env.n_drones, dtype=bool), np.ones(env.n_drones, dtype=bool))
    v.st.cmd_deliv_s[:] = [1.6, math.inf, 0.05]
    before = env.targets.copy()
    assert v.command(2) is True
    assert v.command(0) is False and v.pending_cmd[0] is not None
    assert v.command(1) is False and v.pending_cmd[1] is None and v.stats["commands_failed"] == 1
    env.sim_time_s += 2.0
    v.apply_pending_commands()
    assert not np.allclose(env.targets[0], before[0]) and np.allclose(env.targets[1], before[1])


def test_a_live_upload_still_in_flight_resolves_later(env):
    v = env._v7
    v.wp_actions = np.zeros(env.n_drones, dtype=np.int64)
    v.sending[:] = True
    v.st = v.link.step(0.0, np.zeros((env.n_drones, 2)), np.ones(env.n_drones, dtype=bool), np.ones(env.n_drones, dtype=bool))
    v.st.cmd_deliv_s[:] = [-1.0, -1.0, np.nan]
    assert v.command(0) is False and v.command(1) is False
    assert not math.isfinite(v.pending_cmd[0][0]) and not math.isfinite(v.pending_cmd[1][0])
    t = int(round(env.sim_time_s))                         # link_step called directly: this second
    def late(st, tt, cmds):
        st.cmd_late.extend([(0, tt + 0.4), (1, math.nan)])
    v.link.script[t] = late
    v.link_step()
    assert v.pending_cmd[0][0] == pytest.approx(t + 0.4) and v.pending_cmd[1] is None
    assert v.stats["commands"] == 2 and v.stats["commands_delivered"] == 1 and v.stats["commands_failed"] == 1     # the late success counts


def test_the_controller_tasks_only_an_idle_drone_it_has_heard_from_with_no_upload_in_flight(env):
    v = env._v7
    d = env.drones[0]
    env.targets[0] = (d.x, d.y)                           # arrived: idle
    v.queue[0] = []
    assert v.choosing()[0]
    v.pos_age[0] = 2                                      # no position report for 2 s: the controller does not know it is idle
    assert not v.choosing()[0]
    v.pos_age[0] = 0
    v.pending_cmd[0] = (math.inf, [(0.0, 0.0)])           # an upload in flight
    assert not v.choosing()[0]
    v.pending_cmd[0] = None
    v.queue[0] = [(1.0, 1.0)]                             # mid-sweep
    assert not v.choosing()[0]


def test_the_lawnmower_flies_an_onboard_mission_and_uploads_nothing(env):
    v = env._v7
    env.scripted_targets = np.zeros((env.n_drones, 2))
    assert not v.choosing().any()
    assert v.command(0) is True and v.stats["commands"] == 0


def test_px4_returns_to_launch_after_10_s_without_a_gcs_heartbeat(env):
    v = env._v7
    def no_hb(st, t, cmds):
        st.hb_ok[0] = False
    for k in range(int(env.sim_time_s) + 1, int(env.sim_time_s) + 13):
        v.link.script[k] = no_hb
    air = np.array([0] * env.n_drones + [0] * env.n_drones)
    for _ in range(12):
        env.step(air)
    assert v.stats["failsafe_rtl"] == 1


def test_a_discovery_is_rewarded_like_the_environments_own(env, monkeypatch):
    """2026-11-26: v7 discoveries were counted but earned no reward (the reward weights each by its survival, p_alive_at_detect)."""
    v = env._v7
    monkeypatch.setattr(v, "pd", lambda z: 1.0)
    d = env.drones[0]
    env.victim_xy[0] = (d.x, d.y)
    t1 = int(round(env.sim_time_s + 1))
    v.link.script[t1] = lambda st, t, cmds: st.frames.append((0, t, t, 1, 180000.0))
    air = np.array([0] * env.n_drones + [0] * env.n_drones)
    env.step(air)                                          # decoded now; its evidence lands after the ground detector's 0.13 s
    _, r_found, _, _, info = env.step(air)
    assert env.discovered[0] == 1
    assert r_found > 0.5 * env.discovery_bonus            # survival weight ~1 this early


def test_a_live_frame_captured_mid_second_and_decoded_within_it_counts_and_is_applied(env):
    """2026-11-26: the live link reports fractional capture times; rounding 1.6 s looked up the (not yet recorded) pose of second 2 and the frame
    was dropped -- the gate read live frame delivery 0.2-0.3 below the bank at mild."""
    v = env._v7
    t1 = int(round(env.sim_time_s + 1))
    v.link.script[t1] = lambda st, t, cmds: st.frames.append((0, t + 0.6, t + 0.8, 1, 180000.0))
    air = np.array([0] * env.n_drones + [0] * env.n_drones)
    env.step(air)
    assert v.stats["frames_decoded"] == 1 and len(v.pending) == 1
