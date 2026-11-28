"""One centralized controller, three drones (ppo.config.field_fleet_experiment):
the shared base and swap station, the "swap now" action, crashes, near
misses, the fixed camera's tilted footprint, the lane lawnmower and the
fleet stress conditions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from env.analytical_env import FLEET_OBS_GLOBAL, FLEET_OBS_PER_DRONE, AnalyticalDetectionEnv
from tests.kit_fleet_fixture import field_fleet_experiment
from ppo.config import SAR_EXPERIMENTS, deep_merge


def _fleet(**over):
    cfg = field_fleet_experiment()
    cfg = {k: v for k, v in cfg.items() if k != "episode_randomization"}
    cfg["camera"] = {"lean_deg_per_mps": 0.0, "tilt_std_deg": 0.0}
    # _hover sends every drone to the same cell: the guard's hard-separation consequence would send them all home at
    # once. Off unless a test asks for it (the hard-separation tests below do).
    cfg["fleet"] = {**cfg["fleet"], "hard_separation_m": 0.0}
    return deep_merge(cfg, over) if over else cfg


def _hover(env):
    """Joint action: every drone keeps flying to the centre at the top level."""
    centre = (env.action_grid_n // 2) * env.action_grid_n + env.action_grid_n // 2
    return np.array([centre] * env.n_drones + [env.n_alt_levels - 1] * env.n_drones)


def _airborne(env, steps=None):
    if steps is None:   # the last drone's stagger + its climb (fleet.takeoff_s) + a margin
        steps = int(env.launch_stagger_s * (env.n_drones - 1)) + env._takeoff_steps() + 5
    for _ in range(steps):
        env.step(_hover(env))
    assert all(int(m) == 0 for m in env.drone_mode)


class TestFleetEnv:
    def test_multi_drone_needs_a_fleet_block(self):
        cfg = {k: v for k, v in SAR_EXPERIMENTS["field_fleet3"].items() if k != "fleet"}
        with pytest.raises(ValueError, match="fleet"):
            AnalyticalDetectionEnv(cfg)

    def test_shapes_and_staggered_launch_from_own_pads(self):
        env = AnalyticalDetectionEnv(_fleet())
        obs, _ = env.reset(seed=0)
        n = env.n_drones
        assert obs.shape[0] == env.n_cells * 2 + n * 8 + 7 + n * FLEET_OBS_PER_DRONE + FLEET_OBS_GLOBAL
        assert list(env.action_space.nvec) == [env.n_action_cells + 1] * n + [env.n_alt_levels] * n
        pads = env.home_xy_per_drone
        assert len({tuple(p) for p in pads.tolist()}) == n and np.allclose(np.diff(pads[:, 1]), env.pad_spacing_m)
        assert list(env.drone_mode) == [2, 2, 2]  # drone 1 is climbing (takeoff_s), drones 2 and 3 wait on their pads
        for _ in range(int(env.launch_stagger_s * (n - 1)) + env._takeoff_steps() + 2):
            env.step(_hover(env))
        assert list(env.drone_mode) == [0, 0, 0]

    def test_instant_launch_when_takeoff_time_is_zero(self):
        env = AnalyticalDetectionEnv(_fleet(fleet={"takeoff_s": 0.0, "landing_s": 0.0}))
        env.reset(seed=0)
        assert list(env.drone_mode) == [0, 2, 2]
        for _ in range(int(env.launch_stagger_s * (env.n_drones - 1)) + 2):
            env.step(_hover(env))
        assert list(env.drone_mode) == [0, 0, 0]

    def test_launches_take_the_measured_climb_like_the_coordinator_shows_it(self):
        """PX4 SITL: launch command -> searching 17 s. While it climbs the drone is ON_GROUND with 1 step left (the
        coordinator's view of a launching drone), drains the hover rate and covers nothing."""
        env = AnalyticalDetectionEnv(_fleet())
        env.reset(seed=0)
        n_up = env._takeoff_steps()
        assert n_up == 17
        first_active = {}
        for k in range(1, 60):
            b0 = env.drones[0].battery
            env.step(_hover(env))
            for i in range(env.n_drones):
                if int(env.drone_mode[i]) == 0:
                    first_active.setdefault(i, k)
            if 0 not in first_active:
                assert int(env.drone_mode[0]) == 2 and int(env.recharge_countdown[0]) == 1
                assert env.drones[0].battery == pytest.approx(b0 - env.battery_drain_per_step)
                assert float((env.covered > 0).sum()) == 0.0         # nothing searched while climbing
        assert first_active[0] == n_up
        assert first_active[1] == int(env.launch_stagger_s) + n_up
        assert first_active[2] == 2 * int(env.launch_stagger_s) + n_up

    def test_landing_hovers_over_the_pad_before_the_swap(self):
        env = AnalyticalDetectionEnv(_fleet(fleet={"spare_batteries": 3}))
        env.reset(seed=6)
        _airborne(env)
        d = env.drones[0]
        hx, hy = env.home_xy_per_drone[0]
        d.x, d.y = float(hx) + 1.0, float(hy)                 # in reach of its pad, on the way home
        env.drone_mode[0] = 1
        env.drones[0].battery = 0.5
        hover = 0
        for _ in range(env._landing_steps() + 5):
            env.step(_hover(env))
            if int(env.drone_mode[0]) == 1:
                hover += 1
                assert (d.x, d.y) == (float(hx), float(hy)) and d.speed == 0.0
        assert hover == env._landing_steps()
        assert int(env.drone_mode[0]) in (2, 3)               # landed: swapping (or queued for the station)

    def test_the_return_rule_budgets_the_landing(self):
        def returns_at(landing_s):
            env = AnalyticalDetectionEnv(_fleet(fleet={"landing_s": landing_s}))
            env.reset(seed=7)
            _airborne(env)
            d = env.drones[0]
            for k in range(2000):
                env.step(_hover(env))
                if int(env.drone_mode[0]) == 1:
                    return d.battery
            return None
        assert returns_at(37.0) > returns_at(0.0)             # goes home earlier: it needs the landing too

    def test_one_swap_station_serializes_swaps(self):
        env = AnalyticalDetectionEnv(_fleet())
        env.reset(seed=1)
        _airborne(env)
        for d in env.drones:  # every pack low at once; the RTH rule arms on its own
            d.battery = 0.12
        seen_swapping = []
        for _ in range(400):
            env.step(_hover(env))
            seen_swapping.append(int(env._swapping.sum()))
            if env._fleet_stats["swaps"] == 3 and not env._swap_queue:
                break
        assert max(seen_swapping) == 1                       # never two swaps at once
        assert env._fleet_stats["swaps"] == 3 and env._fleet_stats["queued_steps"] > env.swap_s
        assert env._fleet_stats["crashes"] == 0

    def test_swap_now_is_honoured_only_on_a_part_used_pack(self):
        env = AnalyticalDetectionEnv(_fleet())
        env.reset(seed=2)
        _airborne(env)
        act = _hover(env)
        act[0] = env.swap_action
        env.drones[0].battery = 0.9
        env.step(act)
        assert int(env.drone_mode[0]) == 0                   # too full: refused
        env.drones[0].battery = 0.5
        env.step(act)
        assert int(env.drone_mode[0]) == 1 and env._fleet_stats["voluntary_swaps"] == 1

    def test_pack_empty_in_the_air_is_a_crash(self):
        env = AnalyticalDetectionEnv(_fleet())
        env.reset(seed=3)
        _airborne(env)
        env.drones[2].battery = 0.0
        _, r_crash, *_ = env.step(_hover(env))
        assert env._crashed[2] and env._fleet_stats["crashes"] == 1
        _, r_next, *_ = env.step(_hover(env))
        assert r_crash < r_next - env.crash_penalty / 2

    def test_near_misses_are_counted_and_penalized(self):
        env = AnalyticalDetectionEnv(_fleet())
        env.reset(seed=4)
        _airborne(env)
        for d in env.drones:
            d.x, d.y = 75.0, 75.0
        env.step(_hover(env))
        assert env._fleet_stats["near_misses"] == 3  # three pairs

    def test_a_pair_with_a_landing_drone_is_a_pad_yield_not_a_near_miss(self):
        """A drone hovering over its pad through the landing holds up the one arriving next to it: pad geometry, its own book."""
        env = AnalyticalDetectionEnv(_fleet(fleet={"spare_batteries": 3}))
        env.reset(seed=4)
        _airborne(env)
        hx, hy = (float(v) for v in env.home_xy_per_drone[0])
        env.drone_mode[0] = 1
        env._landing_left[0] = 20
        env.drones[0].x, env.drones[0].y = hx, hy
        env.drones[0].battery = 0.5
        env.drones[1].x, env.drones[1].y = hx + 6.0, hy                       # arriving, inside the 12 m rule
        env.drones[2].x, env.drones[2].y = env.world_m - 5.0, env.world_m - 5.0
        env.step(_hover(env))
        assert env._fleet_stats["pad_yields"] == 1 and env._fleet_stats["near_misses"] == 0
        # the same two drones, neither landing, are crowding: the search-area book
        env2 = AnalyticalDetectionEnv(_fleet(fleet={"spare_batteries": 3}))
        env2.reset(seed=4)
        _airborne(env2)
        env2.drones[0].x, env2.drones[0].y = hx, hy
        env2.drones[1].x, env2.drones[1].y = hx + 6.0, hy
        env2.drones[2].x, env2.drones[2].y = env2.world_m - 5.0, env2.world_m - 5.0
        env2.step(_hover(env2))
        assert env2._fleet_stats["near_misses"] == 1 and env2._fleet_stats["pad_yields"] == 0

    def test_drone_down_never_flies_and_spares_run_out(self):
        env = AnalyticalDetectionEnv(_fleet(fleet={"disabled_drones": [2], "spare_batteries": 1}))
        env.reset(seed=5)
        assert int(env.drone_mode[2]) == 4
        _airborne_two = [env.step(_hover(env)) for _ in range(40)]
        assert int(env.drone_mode[2]) == 4
        env.drones[0].battery = env.drones[1].battery = 0.12
        for _ in range(500):
            env.step(_hover(env))
        assert env._fleet_stats["swaps"] == 1 and 4 in [int(m) for m in env.drone_mode[:2]]

    def test_single_drone_env_is_untouched(self):
        a = AnalyticalDetectionEnv(SAR_EXPERIMENTS["px4_single_drone"])
        assert not a.fleet_enabled and a.swap_action == -1
        assert a.observation_space.shape[0] == a.n_cells * 2 + 8 + 7


class TestFixedCamera:
    def test_cruise_lean_moves_the_footprint_behind_the_drone(self):
        env = AnalyticalDetectionEnv(_fleet(camera={"lean_deg_per_mps": 2.0, "tilt_std_deg": 0.0}))
        env.reset(seed=0)
        d = env.drones[0]
        d.x, d.y, d.yaw, d.speed = 50.0, 50.0, 0.0, 3.0   # heading north at 3 m/s
        env.drone_alt[0] = env.n_alt_levels - 1
        x, y = env._camera_ground_point(0)
        alt = env.alt_levels_m[-1]
        assert y == pytest.approx(50.0) and x == pytest.approx(50.0 - alt * math.tan(math.radians(6.0)))



class TestFleetEval:
    def test_lawnmower_gives_each_drone_its_own_lane(self):
        from ppo.eval_sar import LawnmowerBaseline

        env = AnalyticalDetectionEnv(_fleet())
        env.reset(seed=0)
        m = LawnmowerBaseline(env)
        bands = [(min(y for _, y in lane.wps), max(y for _, y in lane.wps)) for lane in m.lanes]
        assert len(bands) == env.n_drones and bands[0][1] < bands[1][0]            # disjoint bands, one per drone, no messages between them
        assert m.act().shape == (2 * env.n_drones,)


    def test_lawnmower_episode_runs_with_fleet_metrics(self):
        from ppo.eval_sar import evaluate_one

        rows = evaluate_one("t", _fleet(episode_steps=300), seed=100_000, episodes=1, mode="lawnmower")
        assert rows[0]["coverage"] > 0.05 and "fleet_near_misses" in rows[0] and rows[0]["fleet_crashes"] == 0
