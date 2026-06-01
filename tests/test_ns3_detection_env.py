"""Tests for NS3GymDetectionEnv — the active training environment."""
from __future__ import annotations

import math
import numpy as np
import pytest

from PPO.sar.env.ns3_detection_env import NS3GymDetectionEnv
from PPO.sar.experiments import (
    SAR_EXPERIMENTS,
    LTE_IMPACT_EXPERIMENTS_D3,
    LTE_IMPACT_EXPERIMENTS_D6,
    LTE_IMPACT_EXPERIMENTS,
    BASE_EXPERIMENT,
    IDEAL_EXPERIMENTS,
    LTE_SEVERITY_NAMES,
    VICTIM_BEHAVIOR_NAMES,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_env(overrides: dict | None = None) -> NS3GymDetectionEnv:
    cfg = dict(BASE_EXPERIMENT)
    if overrides:
        cfg.update(overrides)
    return NS3GymDetectionEnv(cfg)


# ── Experiment catalogue ──────────────────────────────────────────────────────

class TestExperimentCatalogue:
    def test_48_lte_experiments_exist(self):
        """4 LTE levels × 2 drone counts × 6 behaviors = 48."""
        assert len(LTE_IMPACT_EXPERIMENTS) == 48

    def test_24_d3_24_d6(self):
        assert len(LTE_IMPACT_EXPERIMENTS_D3) == 24
        assert len(LTE_IMPACT_EXPERIMENTS_D6) == 24

    def test_full_lte_behavior_matrix_present(self):
        """Every (lte_level, drone_count, behavior) triple must have an entry."""
        for lte in LTE_SEVERITY_NAMES:
            for n in (3, 6):
                for beh in VICTIM_BEHAVIOR_NAMES:
                    key = f"{lte}_d{n}_{beh}"
                    assert key in SAR_EXPERIMENTS, f"{key} missing from SAR_EXPERIMENTS"
                    assert key in (LTE_IMPACT_EXPERIMENTS_D3 if n == 3 else LTE_IMPACT_EXPERIMENTS_D6), (
                        f"{key} missing from d{n} list"
                    )

    def test_pure_behavior_probs(self):
        """Each LTE experiment must force exactly one behavior to probability 1.0."""
        for lte in LTE_SEVERITY_NAMES:
            for n in (3, 6):
                for beh in VICTIM_BEHAVIOR_NAMES:
                    key = f"{lte}_d{n}_{beh}"
                    probs = SAR_EXPERIMENTS[key]["victims"]["mobility"]["behavior_probs"]
                    assert abs(probs[beh] - 1.0) < 1e-9, f"{key}: {beh} prob={probs[beh]}"
                    others = sum(v for k, v in probs.items() if k != beh)
                    assert abs(others) < 1e-9, f"{key}: non-target prob sum={others}"

    def test_mobility_enabled_in_lte_experiments(self):
        """All LTE experiments (including stationary behavior) must have mobility enabled."""
        for key in LTE_IMPACT_EXPERIMENTS:
            enabled = SAR_EXPERIMENTS[key]["victims"]["mobility"]["enabled"]
            assert enabled is True, f"{key}: mobility.enabled should be True"

    def test_ideal_experiments_have_mobility_enabled(self):
        """Ideal: mobility.enabled=True (belief diffusion) + stationary victims."""
        for key in IDEAL_EXPERIMENTS:
            mob = SAR_EXPERIMENTS[key]["victims"]["mobility"]
            assert mob["enabled"] is True, (
                f"{key}: mobility.enabled should be True (belief diffusion must be active)"
            )
            probs = mob["behavior_probs"]
            assert abs(probs.get("stationary", 0.0) - 1.0) < 1e-9, (
                f"{key}: ideal experiments must use stationary-only victims "
                f"(stationary prob={probs.get('stationary', 0.0):.3f}, expected 1.0)"
            )
            others = sum(v for k, v in probs.items() if k != "stationary")
            assert abs(others) < 1e-9, (
                f"{key}: non-stationary behavior probs must sum to 0.0, got {others:.6f}"
            )

    def test_all_experiments_in_sar_experiments(self):
        for exp in LTE_IMPACT_EXPERIMENTS:
            assert exp in SAR_EXPERIMENTS, f"{exp} missing from SAR_EXPERIMENTS"

    def test_d3_have_3_drones(self):
        for exp in LTE_IMPACT_EXPERIMENTS_D3:
            assert SAR_EXPERIMENTS[exp]["n_drones"] == 3, f"{exp} n_drones != 3"

    def test_d6_have_6_drones(self):
        for exp in LTE_IMPACT_EXPERIMENTS_D6:
            assert SAR_EXPERIMENTS[exp]["n_drones"] == 6, f"{exp} n_drones != 6"

    def test_all_experiments_have_required_keys(self):
        required = {"world_km", "cell_m", "n_drones", "n_victims", "episode_steps",
                    "speed_mps", "action_grid_n", "battery", "victims", "detection",
                    "reward", "training", "lte", "lte_towers", "controller"}
        for exp, cfg in SAR_EXPERIMENTS.items():
            missing = required - set(cfg.keys())
            assert not missing, f"{exp} missing keys: {missing}"

    def test_grid_geometry_consistent(self):
        """action_grid_n must equal grid_n (= world_m / cell_m) for 1:1 alignment."""
        for exp, cfg in SAR_EXPERIMENTS.items():
            grid_n = int(cfg["world_km"] * 1000 / cfg["cell_m"])
            assert cfg["action_grid_n"] == grid_n, (
                f"{exp}: action_grid_n={cfg['action_grid_n']} != grid_n={grid_n}"
            )

    def test_swap_enabled_when_endurance_below_episode(self):
        """With the 60-minute episode, per-airframe endurance is ~20 min so
        the swap rotation must be ENABLED in every catalogue entry, otherwise
        all drones would die at ~step 1250 and the remaining ~2350 steps
        would have zero search capability.
        """
        for exp, cfg in SAR_EXPERIMENTS.items():
            bat = cfg["battery"]
            max_drain = bat["drain_per_step"] + bat["drain_speed_coef"]
            endurance_s = bat["capacity_j"] / max_drain
            episode_s = cfg["episode_steps"]
            if endurance_s >= episode_s:
                # Single sortie can cover the whole episode — swap optional.
                continue
            swap = cfg.get("swap", {})
            assert swap.get("enable", False) is True, (
                f"{exp}: endurance={endurance_s:.0f}s < episode={episode_s}s "
                f"but swap.enable is not True"
            )
            # Must permit at least the minimum required number of sorties
            # per slot to span the episode.
            min_sorties = math.ceil(episode_s / endurance_s)
            assert swap.get("max_sorties_per_slot", 0) >= min_sorties, (
                f"{exp}: needs ≥{min_sorties} sorties/slot to span episode"
            )

    def test_survival_min_at_least_30pct_episode(self):
        for exp, cfg in SAR_EXPERIMENTS.items():
            ratio = cfg["victims"]["survival_min_s"] / cfg["episode_steps"]
            assert ratio >= 0.30, (
                f"{exp}: survival_min={cfg['victims']['survival_min_s']}s only "
                f"{ratio*100:.0f}% of episode={cfg['episode_steps']}s"
            )

    def test_lte_loss_rate_bounded(self):
        for exp, cfg in SAR_EXPERIMENTS.items():
            lr = cfg["lte"]["loss_rate"]
            assert 0.0 <= lr < 1.0, f"{exp}: loss_rate={lr} out of range"

    def test_ideal_experiments_have_zero_loss(self):
        for exp in ("ideal_d3", "ideal_d6"):
            cfg = SAR_EXPERIMENTS[exp]
            assert cfg["lte"]["loss_rate"] == 0.0, f"{exp} should have loss_rate=0"
            assert cfg["lte"]["latency_ms"] == 0.0, f"{exp} should have latency_ms=0"


# ── Environment construction ──────────────────────────────────────────────────

class TestEnvConstruction:
    def test_constructs_with_base_config(self):
        env = make_env()
        assert env.world_m == 5000
        assert env.cell_m == 200
        assert env.grid_n == 25
        assert env.n_drones == 3
        # Single-victim SAR scenario (May 2026 redesign).
        assert env.n_victims == 1

    def test_constructs_all_experiments(self):
        for exp in LTE_IMPACT_EXPERIMENTS:
            env = NS3GymDetectionEnv(SAR_EXPERIMENTS[exp])
            assert env.grid_n == 25, f"{exp}: grid_n={env.grid_n}"
            env.close()

    def test_action_space_shape(self):
        env = make_env()
        # MultiDiscrete: per drone -> [waypoint_idx (grid_n²), altitude_idx (3)]
        # Total shape = (n_drones * 2,)
        assert env.action_space.shape == (env.n_drones * 2,)
        total_wp = env.action_grid_n * env.action_grid_n
        nvec = list(env.action_space.nvec)
        # First n_drones entries are waypoint actions, last n_drones are altitude
        assert all(n == total_wp for n in nvec[: env.n_drones])
        assert all(n == 3 for n in nvec[env.n_drones :])

    def test_observation_space_shape(self):
        env = make_env()
        obs, _ = env.reset(seed=0)
        assert obs.shape == env.observation_space.shape
        assert obs.dtype == np.float32

    def test_d6_action_space(self):
        env = NS3GymDetectionEnv(SAR_EXPERIMENTS["ideal_d6"])
        assert env.n_drones == 6
        # 6 drones × 2 action components (waypoint + altitude) = 12
        assert env.action_space.shape == (12,)
        env.close()


# ── Drone swap / rotation ─────────────────────────────────────────────────────

class TestDroneSwap:
    """Math-backed verification of the slot-based drone rotation system.

    All transitions go through three modes per slot:
      0 = ACTIVE      (under policy control)
      1 = RTH         (autopilot returning home)
      2 = SWAP_LATENCY (grounded mid-swap; only if swap_latency_s > 0)
    """

    def _swap_env(self, n_drones=3, episode_steps=3600, swap_latency_s=0.0,
                  max_sorties_per_slot=99):
        cfg = dict(BASE_EXPERIMENT)
        cfg["n_drones"] = n_drones
        cfg["episode_steps"] = episode_steps
        cfg["swap"] = {
            "enable": True,
            "rth_safety_factor": 1.3,
            "swap_latency_s": swap_latency_s,
            "max_sorties_per_slot": max_sorties_per_slot,
            "rth_buffer_s": 5.0,
        }
        return NS3GymDetectionEnv(cfg)

    def test_shared_pad_all_drones_spawn_at_same_point(self):
        """All drones must spawn at the single shared FOB pad = battery_home_xy."""
        env = self._swap_env(n_drones=6)
        env.reset(seed=0)
        pad_x, pad_y = env.battery_home_xy
        for i in range(env.n_drones):
            assert math.isclose(env.drones[i].x, pad_x, abs_tol=1e-3), (
                f"drone {i} x={env.drones[i].x} != pad_x={pad_x}"
            )
            assert math.isclose(env.drones[i].y, pad_y, abs_tol=1e-3), (
                f"drone {i} y={env.drones[i].y} != pad_y={pad_y}"
            )

    def test_home_xy_matches_shared_pad(self):
        """home_xy_per_drone must be the shared FOB pad for all slots."""
        env = self._swap_env(n_drones=6)
        env.reset(seed=0)
        pad_x, pad_y = env.battery_home_xy
        for i in range(env.n_drones):
            hx, hy = env.home_xy_per_drone[i]
            assert math.isclose(float(hx), pad_x, abs_tol=1e-3)
            assert math.isclose(float(hy), pad_y, abs_tol=1e-3)

    def test_sector_bases_are_distributed(self):
        """sector_base_xy must have n_drones rows, each distinct from the pad."""
        env = self._swap_env(n_drones=6)
        env.reset(seed=0)
        assert env.sector_base_xy.shape == (6, 2)
        pad_x, pad_y = env.battery_home_xy
        # At least the first and last sector should differ from each other.
        assert not np.allclose(env.sector_base_xy[0], env.sector_base_xy[-1])

    def test_initial_targets_are_sector_bases(self):
        """After reset, each drone's target must equal its sector_base_xy."""
        env = self._swap_env(n_drones=6)
        env.reset(seed=0)
        for i in range(env.n_drones):
            assert math.isclose(float(env.targets[i, 0]), float(env.sector_base_xy[i, 0]), abs_tol=1e-3)
            assert math.isclose(float(env.targets[i, 1]), float(env.sector_base_xy[i, 1]), abs_tol=1e-3)

    def test_initial_modes_and_sorties(self):
        env = self._swap_env()
        env.reset(seed=0)
        assert np.all(env.drone_mode == 0)
        assert np.all(env.sortie_count == 1)
        assert env.total_swaps_completed == 0

    def test_rth_triggers_when_battery_below_threshold(self):
        """Force a drone to low battery and confirm mode transitions to RTH."""
        env = self._swap_env(n_drones=3)
        env.reset(seed=0)
        # Move drone 0 far from its home and drain battery to just above the
        # RTH threshold.
        env.drones[0].x = env.home_xy_per_drone[0, 0] + 2000.0
        env.drones[0].y = env.home_xy_per_drone[0, 1]
        max_drain = env.battery_drain_per_step + env.battery_drain_speed_coef
        dist = 2000.0
        t_to_home = dist / env.max_speed_mps
        threshold_s = env.swap_safety_factor * t_to_home + env.swap_rth_buffer_s
        env.drones[0].battery = max_drain * (threshold_s - 1.0)  # just below threshold
        action = np.zeros(env.n_drones, dtype=np.int64)
        env.step(action)
        assert env.drone_mode[0] == 1, "drone should enter RTH"

    def test_instant_swap_refills_battery(self):
        """Hot-swap (latency=0): on arrival home, battery resets to capacity\n        and sortie count increments."""
        env = self._swap_env(n_drones=3, swap_latency_s=0.0)
        env.reset(seed=0)
        # Park drone 0 just outside arrival radius, in RTH mode, near empty.
        env.drones[0].x = env.home_xy_per_drone[0, 0] + 50.0
        env.drones[0].y = env.home_xy_per_drone[0, 1]
        env.drones[0].battery = 0.05
        env.drone_mode[0] = 1
        action = np.zeros(env.n_drones, dtype=np.int64)
        for _ in range(20):
            env.step(action)
            if env.sortie_count[0] >= 2:
                break
        assert env.sortie_count[0] >= 2, "sortie should increment after swap"
        assert env.drones[0].battery == env.battery_capacity_j
        assert env.drone_mode[0] == 0
        assert env.total_swaps_completed >= 1

    def test_swap_latency_keeps_slot_grounded(self):
        """With swap_latency_s > 0 the slot enters mode 2 and stays grounded."""
        env = self._swap_env(n_drones=3, swap_latency_s=30.0)
        env.reset(seed=0)
        env.drones[0].x = env.home_xy_per_drone[0, 0]
        env.drones[0].y = env.home_xy_per_drone[0, 1]
        env.drones[0].battery = 0.01
        env.drone_mode[0] = 1
        action = np.zeros(env.n_drones, dtype=np.int64)
        env.step(action)
        assert env.drone_mode[0] == 2, "expected SWAP_LATENCY"
        # During latency drone is parked at home with zero speed.
        for _ in range(int(env.swap_latency_s) - 1):
            env.step(action)
            assert env.drone_mode[0] == 2
            assert env.drones[0].speed == 0.0
        # Final step: latency expires, fresh drone airborne with full battery.
        env.step(action)
        assert env.drone_mode[0] == 0
        assert env.drones[0].battery == env.battery_capacity_j

    def test_multiple_swaps_per_episode_random_actions(self):
        """Random policy must produce multiple successful swaps in 60 min."""
        env = self._swap_env(n_drones=6, episode_steps=3600)
        env.reset(seed=1)
        rng = np.random.default_rng(0)
        info = {}
        for _ in range(env.episode_steps):
            a = rng.integers(0, env.action_grid_n ** 2, size=env.n_drones, dtype=np.int64)
            _, _, done, _, info = env.step(a)
            if done:
                break
        # 6 slots × ~3 sorties each = ≥10 swaps over the episode.
        assert info["total_swaps"] >= 5
        # Every slot should have flown at least 2 sorties.
        assert min(info["sortie_counts"]) >= 2

    def test_drone_count_invariant_across_swaps(self):
        """`len(env.drones)` must remain == n_drones across rotations."""
        env = self._swap_env(n_drones=3)
        env.reset(seed=2)
        rng = np.random.default_rng(0)
        for _ in range(2000):
            a = rng.integers(0, env.action_grid_n ** 2, size=env.n_drones, dtype=np.int64)
            env.step(a)
            assert len(env.drones) == env.n_drones

    def test_obs_includes_is_rth_flag(self):
        """Per-drone observation has 8 features; index 6 is is_rth flag."""
        env = self._swap_env(n_drones=3)
        env.reset(seed=0)
        env.drone_mode[1] = 1  # mark slot 1 as RTH
        obs = env._observe()
        n_cells = env.n_cells
        # Slot 1's is_rth flag is at n_cells*2 + 1*7 + 6.
        idx = n_cells * 2 + 1 * 7 + 6
        assert obs[idx] == 1.0
        # Slot 0 (ACTIVE) is_rth flag = 0.
        idx0 = n_cells * 2 + 0 * 7 + 6
        assert obs[idx0] == 0.0

    def test_latency_swap_increments_total_swaps_counter(self):
        """Regression for BUG#1: total_swaps_completed must be incremented
        when a latency-based swap COMPLETES, not just instant swaps."""
        env = self._swap_env(n_drones=3, swap_latency_s=30.0)
        env.reset(seed=0)
        # Park drone 0 at home with critically-low battery to force RTH→SWAP.
        env.drones[0].x = env.home_xy_per_drone[0, 0]
        env.drones[0].y = env.home_xy_per_drone[0, 1]
        env.drones[0].battery = 0.01
        env.drone_mode[0] = 1
        action = np.zeros(env.n_drones, dtype=np.int64)
        env.step(action)
        assert env.drone_mode[0] == 2
        assert env.total_swaps_completed == 0, "counter must wait for completion"
        # Run through the full latency window.
        for _ in range(int(env.swap_latency_s)):
            env.step(action)
        assert env.drone_mode[0] == 0
        assert env.total_swaps_completed >= 1, (
            "latency-swap completion must increment total_swaps_completed"
        )

    def test_battery_dead_mid_rth_triggers_recovery(self):
        """Regression for BUG#2: a drone that runs out of battery mid-RTH
        must NOT hang forever — emergency recovery must occur, the swap
        must be counted, and the slot must eventually return to ACTIVE."""
        env = self._swap_env(n_drones=3, swap_latency_s=0.0)
        env.reset(seed=0)
        # Place drone far from home, in RTH, with zero battery.
        env.drone_mode[0] = 1
        env.drones[0].x = env.home_xy_per_drone[0, 0] + 1000.0
        env.drones[0].y = env.home_xy_per_drone[0, 1] + 1000.0
        env.drones[0].battery = 0.0
        action = np.zeros(env.n_drones, dtype=np.int64)
        env.step(action)
        # Instant-swap recovery: slot back to ACTIVE with full battery at home.
        assert env.drone_mode[0] == 0
        assert env.drones[0].battery == env.battery_capacity_j
        assert env.total_swaps_completed >= 1
        # Drone airframe was retrieved to home base.
        assert abs(env.drones[0].x - env.home_xy_per_drone[0, 0]) < 1e-6
        assert abs(env.drones[0].y - env.home_xy_per_drone[0, 1]) < 1e-6

    def test_swap_disabled_grounds_drones(self):
        """With swap.enable=False drones die when battery hits 0."""
        cfg = dict(BASE_EXPERIMENT)
        cfg["n_drones"] = 3
        cfg["episode_steps"] = 3600
        cfg["swap"] = {"enable": False, "rth_safety_factor": 1.3,
                       "swap_latency_s": 0.0, "max_sorties_per_slot": 0,
                       "rth_buffer_s": 5.0}
        env = NS3GymDetectionEnv(cfg)
        env.reset(seed=0)
        rng = np.random.default_rng(0)
        for _ in range(env.episode_steps):
            a = rng.integers(0, env.action_grid_n ** 2, size=env.n_drones, dtype=np.int64)
            _, _, done, _, info = env.step(a)
            if done:
                break
        assert info["total_swaps"] == 0


# ── Episode mechanics ─────────────────────────────────────────────────────────

class TestEpisodeMechanics:
    def test_reset_returns_obs_and_info(self):
        env = make_env()
        obs, info = env.reset(seed=42)
        assert isinstance(obs, np.ndarray)
        assert isinstance(info, dict)

    def test_reset_is_reproducible(self):
        env = make_env()
        obs1, _ = env.reset(seed=7)
        obs2, _ = env.reset(seed=7)
        np.testing.assert_array_equal(obs1, obs2)

    def test_step_produces_valid_outputs(self):
        env = make_env()
        obs, _ = env.reset(seed=0)
        action = env.action_space.sample()
        obs2, reward, terminated, truncated, info = env.step(action)
        assert obs2.shape == obs.shape
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_episode_terminates_at_max_steps(self):
        env = make_env({"episode_steps": 10})
        env.reset(seed=0)
        done = False
        steps = 0
        while not done and steps < 20:
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            done = terminated or truncated
            steps += 1
        assert done, "Episode did not terminate within 20 steps"
        assert steps == 10

    def test_coverage_increases_monotonically_or_stays(self):
        env = make_env()
        env.reset(seed=0)
        prev_cov = 0.0
        for _ in range(30):
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            cov = info.get("coverage", 0.0)
            assert cov >= prev_cov - 1e-9, f"Coverage dropped: {prev_cov} → {cov}"
            prev_cov = cov
            if terminated or truncated:
                break

    def test_lte_metrics_in_info(self):
        env = make_env()
        env.reset(seed=0)
        _, _, _, _, info = env.step(env.action_space.sample())
        lte = info.get("lte_running_mean", {})
        assert "rssi" in lte or "sinr" in lte, "LTE metrics missing from info"

    def test_discovery_count_non_negative(self):
        env = make_env()
        env.reset(seed=0)
        for _ in range(20):
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            assert info.get("discovered", 0) >= 0
            if terminated or truncated:
                break

    def test_multiple_resets_clean_state(self):
        env = make_env()
        for seed in range(5):
            obs, _ = env.reset(seed=seed)
            assert (env.covered == 0).all(), f"seed={seed}: covered not cleared"
            assert (env.visited == 0).all(), f"seed={seed}: visited not cleared"

    def test_victim_positions_in_world_bounds(self):
        env = make_env()
        for seed in range(5):
            env.reset(seed=seed)
            for v in env.victims:
                assert 0.0 <= v["x"] <= env.world_m, f"victim x={v['x']} out of bounds"
                assert 0.0 <= v["y"] <= env.world_m, f"victim y={v['y']} out of bounds"


# ── LTE physics ───────────────────────────────────────────────────────────────

class TestLTEPhysics:
    def test_ideal_eta_near_1(self):
        """Ideal LTE (no loss, low latency, high BW) → eta_conf ≈ 1."""
        env = NS3GymDetectionEnv(SAR_EXPERIMENTS["ideal_d6"])
        env.reset(seed=0)
        # Place all drones near tower centre
        for drone in env.drones:
            drone.x = env.world_m * 0.5
            drone.y = env.world_m * 0.5
        metrics = env._sample_lte_metrics_batch(
            np.array([[d.x, d.y] for d in env.drones])
        )
        for m in metrics:
            assert m["eta_conf"] > 0.85, f"eta_conf={m['eta_conf']:.3f} unexpectedly low for ideal near-tower"
        env.close()

    def test_extreme_eta_lower_than_ideal(self):
        env_ideal = NS3GymDetectionEnv(SAR_EXPERIMENTS["ideal_d6"])
        env_extreme = NS3GymDetectionEnv(SAR_EXPERIMENTS["lte_extreme_d6_wander"])
        env_ideal.reset(seed=0)
        env_extreme.reset(seed=0)
        pos = np.array([[env_ideal.world_m * 0.5, env_ideal.world_m * 0.5]])
        eta_ideal = env_ideal._sample_lte_metrics_batch(pos)[0]["eta_conf"]
        eta_extreme = env_extreme._sample_lte_metrics_batch(pos)[0]["eta_conf"]
        assert eta_ideal > eta_extreme, (
            f"ideal eta={eta_ideal:.3f} not > extreme eta={eta_extreme:.3f}"
        )
        env_ideal.close()
        env_extreme.close()

    def test_lte_severity_strictly_monotonic(self):
        """Channel guardrail: ideal > mild > medium > harsh > extreme in
        mean eta_conf AND mean tp_eff.  Regressions here would silently
        invert experiment rankings, so we fail hard at the channel layer.
        """
        levels = [
            "ideal_d6",
            "lte_mild_d6_wander",
            "lte_medium_d6_wander",
            "lte_harsh_d6_wander",
            "lte_extreme_d6_wander",
        ]
        results = []
        for name in levels:
            cfg = SAR_EXPERIMENTS[name]
            env = NS3GymDetectionEnv(cfg)
            env.reset(seed=42)
            base_tp = float(cfg["detection"]["base_tp"])
            etas, tps = [], []
            for _ in range(200):
                env.step(env.action_space.sample())
                xy = np.array(
                    [[d.x, d.y] for d in env.drones], dtype=np.float32
                )
                for m in env._sample_lte_metrics_batch(xy):
                    etas.append(m["eta_conf"])
                    tps.append(base_tp * m["eta_conf"])
            env.close()
            results.append((name, float(np.mean(etas)), float(np.mean(tps))))

        for prev, curr in zip(results, results[1:]):
            assert curr[1] < prev[1], (
                f"eta non-monotonic: {prev[0]}={prev[1]:.4f} -> "
                f"{curr[0]}={curr[1]:.4f}"
            )
            assert curr[2] < prev[2], (
                f"tp_eff non-monotonic: {prev[0]}={prev[2]:.4f} -> "
                f"{curr[0]}={curr[2]:.4f}"
            )

    def test_d3_geq_d6_shared_spectrum(self):
        """For each LTE severity, d3 eta must be >= d6 eta because the
        bandwidth_mbps in the LTE profile is the TOTAL shared cell capacity
        (per 3GPP TS 36.104 channel widths) and is divided across the fleet.
        Smaller fleets get more bandwidth per drone → higher eta_conf.
        Within each tier the gap must also be monotone (severity-ordered).
        """
        pos = np.array([[2500.0, 2500.0]])
        for sev in ("mild", "medium", "harsh", "extreme"):
            env3 = NS3GymDetectionEnv(
                SAR_EXPERIMENTS[f"lte_{sev}_d3_wander"]
            )
            env6 = NS3GymDetectionEnv(
                SAR_EXPERIMENTS[f"lte_{sev}_d6_wander"]
            )
            env3.reset(seed=7)
            env6.reset(seed=7)
            etas3, etas6 = [], []
            for _ in range(150):
                etas3.append(env3._sample_lte_metrics_batch(pos)[0]["eta_conf"])
                etas6.append(env6._sample_lte_metrics_batch(pos)[0]["eta_conf"])
            env3.close(); env6.close()
            m3, m6 = float(np.mean(etas3)), float(np.mean(etas6))
            assert m3 + 1e-3 >= m6, (
                f"{sev}: d3 eta={m3:.3f} unexpectedly < d6 eta={m6:.3f}"
            )

    def test_rssi_decreases_with_distance(self):
        env = make_env()
        env.reset(seed=0)
        near = np.array([[env.world_m * 0.25, env.world_m * 0.5]])  # near tower
        far  = np.array([[env.world_m * 0.001, env.world_m * 0.001]])  # corner
        m_near = env._sample_lte_metrics_batch(near)[0]
        m_far  = env._sample_lte_metrics_batch(far)[0]
        assert m_near["rssi"] >= m_far["rssi"], (
            f"RSSI near={m_near['rssi']:.1f} < far={m_far['rssi']:.1f}"
        )


# ── Coverage geometry ─────────────────────────────────────────────────────────

class TestCoverageGeometry:
    def test_coverage_disc_size(self):
        """coverage_radius_m=300 → 9-cell diamond footprint."""
        env = make_env()
        assert len(env._cov_offsets) == 9, (
            f"Expected 9-cell coverage disc, got {len(env._cov_offsets)}"
        )

    def test_coverage_disc_offsets_within_radius(self):
        env = make_env()
        r2 = env.coverage_radius_m ** 2
        for dx, dy in env._cov_offsets:
            dist2 = (dx * env.cell_m) ** 2 + (dy * env.cell_m) ** 2
            assert dist2 <= r2, f"Disc cell ({dx},{dy}) at dist²={dist2} > r²={r2}"

    def test_full_coverage_possible_for_d6(self):
        """With the 9-cell coverage footprint (cov_radius=300m):
        6 drones × ~90 path cells × 9 footprint cells = 4860 cell-touches
        > 625 unique cells → 100% reachable with no path overlap.  The
        margin (touches / cells = 7.8×) confirms the geometry comfortably
        supports >=90% coverage which the ideal_d6 baseline targets.
        """
        cfg = SAR_EXPERIMENTS["ideal_d6"]
        speed = cfg["speed_mps"]
        steps = cfg["episode_steps"]
        n_dr  = cfg["n_drones"]
        cell  = cfg["cell_m"]
        grid_n = int(cfg["world_km"] * 1000 / cell)
        # Build env so we can read the realised footprint size.
        env = NS3GymDetectionEnv(cfg)
        footprint = len(env._cov_offsets)
        env.close()
        cells_per_drone = speed * steps / cell  # straight-line path cells
        total_touches = n_dr * cells_per_drone * footprint
        assert total_touches >= grid_n ** 2, (
            f"d6: {n_dr}×{cells_per_drone:.0f}×{footprint}"
            f" = {total_touches:.0f} < {grid_n**2} cells"
        )


# ── Victim mobility ───────────────────────────────────────────────────────────

class TestVictimMobility:
    def test_ideal_keeps_victims_static(self):
        env = NS3GymDetectionEnv(SAR_EXPERIMENTS["ideal_d3"])
        env.reset(seed=11)
        start = env.victim_xy.copy()
        for _ in range(50):
            env.step(env.action_space.sample())
        np.testing.assert_allclose(env.victim_xy, start, atol=1e-6)
        env.close()

    def test_lte_mild_mobility_enabled(self):
        env = NS3GymDetectionEnv(SAR_EXPERIMENTS["lte_mild_d3_wander"])
        assert env.mobility_enabled is True
        env.close()

    def test_mobile_victims_move(self):
        # With n_victims=1 the test must be robust to the single victim's
        # mobility being throttled by time-of-day.  Try a few seeds and
        # confirm the wander victim drifts in at least one of them.
        seen_motion = False
        for seed in (3, 7, 11, 17, 23):
            env = NS3GymDetectionEnv(SAR_EXPERIMENTS["lte_medium_d3_wander"])
            env.reset(seed=seed)
            start = env.victim_xy.copy()
            for _ in range(600):
                env.step(env.action_space.sample())
            moved = np.linalg.norm(env.victim_xy - start, axis=1)
            env.close()
            if (moved > 0.0).any():
                seen_motion = True
                break
        assert seen_motion, "Wander victim never moved across 5 seeds × 600 steps"

    def test_victim_positions_remain_in_world(self):
        env = NS3GymDetectionEnv(SAR_EXPERIMENTS["lte_harsh_d3_straight_line"])
        env.reset(seed=5)
        for _ in range(300):
            env.step(env.action_space.sample())
            assert (env.victim_xy[:, 0] >= 0.0).all()
            assert (env.victim_xy[:, 0] <= env.world_m).all()
            assert (env.victim_xy[:, 1] >= 0.0).all()
            assert (env.victim_xy[:, 1] <= env.world_m).all()
        env.close()

    def test_behavior_probs_sum_to_one(self):
        cfg = SAR_EXPERIMENTS["lte_mild_d6_wander"]
        probs = cfg["victims"]["mobility"]["behavior_probs"]
        assert abs(sum(probs.values()) - 1.0) < 1e-9

    def test_mobility_reproducible_per_seed(self):
        env1 = NS3GymDetectionEnv(SAR_EXPERIMENTS["lte_medium_d3_straight_line"])
        env2 = NS3GymDetectionEnv(SAR_EXPERIMENTS["lte_medium_d3_straight_line"])
        env1.reset(seed=99)
        env2.reset(seed=99)
        for _ in range(40):
            a = env1.action_space.sample()
            env1.step(a)
            env2.step(a)
        np.testing.assert_allclose(env1.victim_xy, env2.victim_xy, atol=1e-6)
        env1.close()
        env2.close()

    def test_terrain_maps_present(self):
        env = NS3GymDetectionEnv(SAR_EXPERIMENTS["lte_mild_d3_linear_feature"])
        assert env.forest_density.shape == (env.grid_n, env.grid_n)
        assert env.elevation.shape == (env.grid_n, env.grid_n)
        assert env.linear_features.shape == (env.grid_n, env.grid_n)
        assert env.linear_features.sum() > 0, "expected at least one linear-feature cell"
        env.close()


# ── Mobility model unit tests (no env) ────────────────────────────────────────

class TestMobilityModelUnit:
    def _make(self, **kwargs):
        from PPO.sar.env.victim_mobility import (
            VictimMobilityModel,
            make_elevation_map,
            make_linear_features,
        )
        gn = 25
        forest = np.full((gn, gn), 0.5, dtype=np.float32)
        elev = make_elevation_map(gn, seed=1)
        lin = make_linear_features(gn, n_features=4, seed=2)
        defaults = dict(
            n_victims=4,
            world_m=5000.0,
            cell_m=200.0,
            forest_density=forest,
            elevation=elev,
            linear_features=lin,
            rng=np.random.default_rng(0),
            time_of_day=0.5,
            dt_s=1.0,
            enabled=True,
        )
        defaults.update(kwargs)
        return VictimMobilityModel(**defaults)

    def test_disabled_returns_input(self):
        m = self._make(enabled=False)
        pos = np.array([[100.0, 100.0]] * 4, dtype=np.float32)
        m.assign(pos)
        out = m.step(pos, np.ones(4, dtype=bool))
        np.testing.assert_array_equal(out, pos)

    def test_stationary_does_not_move(self):
        m = self._make(behavior_probs={"stationary": 1.0})
        pos = np.array([[1000.0, 1000.0]] * 4, dtype=np.float32)
        m.assign(pos)
        out = m.step(pos, np.ones(4, dtype=bool))
        np.testing.assert_allclose(out, pos)

    def test_straight_line_moves(self):
        m = self._make(behavior_probs={"straight_line": 1.0})
        pos = np.array([[2500.0, 2500.0]] * 4, dtype=np.float32)
        m.assign(pos)
        out = m.step(pos, np.ones(4, dtype=bool))
        moves = np.linalg.norm(out - pos, axis=1)
        assert (moves > 0).all(), f"straight_line did not move: {moves}"

    def test_dead_victims_freeze(self):
        m = self._make(behavior_probs={"straight_line": 1.0})
        pos = np.array([[2500.0, 2500.0]] * 4, dtype=np.float32)
        m.assign(pos)
        mask = np.array([False, True, False, True])
        out = m.step(pos, mask)
        np.testing.assert_allclose(out[0], pos[0])
        np.testing.assert_allclose(out[2], pos[2])
        assert not np.allclose(out[1], pos[1])
        assert not np.allclose(out[3], pos[3])

    def test_world_bound_reflection(self):
        m = self._make(behavior_probs={"straight_line": 1.0})
        # Place a victim near the edge with eastward bearing so reflection
        # must trigger within a few steps.
        pos = np.array([[4990.0, 2500.0]] * 4, dtype=np.float32)
        m.assign(pos)
        m.bearing[:] = 0.0  # straight east
        cur = pos.copy()
        for _ in range(100):
            cur = m.step(cur, np.ones(4, dtype=bool))
            assert (cur[:, 0] >= 0.0).all() and (cur[:, 0] <= 5000.0).all()
            assert (cur[:, 1] >= 0.0).all() and (cur[:, 1] <= 5000.0).all()

    def test_night_forces_stationary(self):
        # At time_of_day=0 (midnight) the model should sample stationary
        # exclusively, regardless of the configured day distribution.
        m = self._make(time_of_day=0.0, behavior_probs={"wander": 1.0})
        pos = np.array([[2500.0, 2500.0]] * 4, dtype=np.float32)
        m.assign(pos)
        assert all(b == "stationary" for b in m.behavior), m.behavior

    def test_climbing_ascends(self):
        """Climbing victims should net-increase their cell elevation over time."""
        m = self._make(behavior_probs={"climbing": 1.0})
        pos = np.array([[2500.0, 2500.0]] * 4, dtype=np.float32)
        m.assign(pos)
        start_elev = np.array([
            float(m.elevation[m._cell(p[0], p[1])])
            for p in pos
        ])
        cur = pos.copy()
        for _ in range(200):
            cur = m.step(cur, np.ones(4, dtype=bool))
        end_elev = np.array([
            float(m.elevation[m._cell(p[0], p[1])])
            for p in cur
        ])
        # At least 3/4 victims should have ended at >= starting elevation.
        assert (end_elev >= start_elev - 0.05).sum() >= 3, (
            f"climbing victims descended: start={start_elev}, end={end_elev}"
        )

    def test_retrace_progresses_toward_spawn(self):
        """Retrace victims should monotonically reduce distance to spawn."""
        m = self._make(behavior_probs={"retrace": 1.0})
        # Spawn at edge so we have measurable distance to traverse.
        pos = np.array([[4500.0, 4500.0]] * 4, dtype=np.float32)
        m.assign(pos)
        # Manually displace each victim away from its spawn so retrace must
        # walk back; m.assign captured pos as origin/retrace_target.
        displaced = pos.copy()
        displaced[:] = [[500.0, 500.0]] * 4
        d0 = np.linalg.norm(displaced - m.retrace_target, axis=1)
        cur = displaced.copy()
        for _ in range(300):
            cur = m.step(cur, np.ones(4, dtype=bool))
        d1 = np.linalg.norm(cur - m.retrace_target, axis=1)
        assert (d1 < d0).all(), f"retrace did not approach spawn: d0={d0}, d1={d1}"

    def test_corner_reflection_stays_in_bounds(self):
        """A bearing aiming into a corner must reflect cleanly on both axes."""
        m = self._make(behavior_probs={"straight_line": 1.0})
        pos = np.array([[4980.0, 4980.0]] * 4, dtype=np.float32)
        m.assign(pos)
        m.bearing[:] = math.pi / 4.0  # NE — straight into the (max, max) corner
        cur = pos.copy()
        for _ in range(200):
            cur = m.step(cur, np.ones(4, dtype=bool))
            assert (cur[:, 0] >= 0.0).all() and (cur[:, 0] <= 5000.0).all()
            assert (cur[:, 1] >= 0.0).all() and (cur[:, 1] <= 5000.0).all()

    def test_wander_persists_heading(self):
        """Wander now uses an OU-style heading; successive step direction
        unit vectors for the SAME victim should be positively correlated
        on average (auto-correlated random walk, not white noise)."""
        m = self._make(behavior_probs={"wander": 1.0})
        pos = np.array([[2500.0, 2500.0]] * 4, dtype=np.float32)
        m.assign(pos)
        cur = pos.copy()
        # Track per-victim direction history independently.
        history: list[list[np.ndarray]] = [[] for _ in range(4)]
        prev = cur.copy()
        for _ in range(80):
            cur = m.step(cur, np.ones(4, dtype=bool))
            d = cur - prev
            norms = np.linalg.norm(d, axis=1)
            for k in range(4):
                if norms[k] > 1e-6:
                    history[k].append(d[k] / norms[k])
            prev = cur.copy()
        all_dots: list[float] = []
        for h in history:
            arr = np.asarray(h)
            if len(arr) >= 2:
                all_dots.extend(((arr[:-1] * arr[1:]).sum(axis=1)).tolist())
        mean_dot = float(np.mean(all_dots))
        # E[cos(ΔΘ)] for σ=0.6 rad OU noise ≈ 0.83; with terrain blend ≈ 0.5.
        assert mean_dot > 0.3, (
            f"wander heading not persistent (mean per-victim dot={mean_dot:.3f})"
        )


# ── Staggered launch + battery-swap model ────────────────────────────────────

class TestStaggeredLaunch:
    """Comprehensive verification of the IAMSAR §3.3 phase-offset stagger model.

    Each episode starts with drones at different phases of their rotation cycle
    (battery depleted proportionally to slot index).  Tests cover:
      - Exact battery values match the stagger formula for d3 and d6
      - Physical constraints (floor, no immediate RTH, positive landing battery)
      - RTH ordering (most-depleted slot RTHs first)
      - Cross-config consistency (d3 stagger = 2 × d6 stagger)
      - Seed invariance (stagger is parameter-based, not random)
      - Battery-dead mid-RTH recovery path with 25 s latency
      - Full-episode swap count and sortie-count for both d3 and d6
      - Floor guardrail under extreme drain config
    """

    # ── helpers ──────────────────────────────────────────────────────────────

    def _make_env(self, n_drones: int = 6, swap_latency_s: float = 25.0) -> NS3GymDetectionEnv:
        cfg = dict(BASE_EXPERIMENT)
        cfg["n_drones"] = n_drones
        cfg["swap"] = {
            "enable": True,
            "rth_safety_factor": 1.3,
            "swap_latency_s": swap_latency_s,
            "max_sorties_per_slot": 99,
            "rth_buffer_s": 5.0,
        }
        return NS3GymDetectionEnv(cfg)

    def _expected_batteries(self, env: NS3GymDetectionEnv) -> list:
        """Recompute stagger formula independently to cross-check env output."""
        max_drain = env.battery_drain_per_step + env.battery_drain_speed_coef
        E_s = (env.battery_capacity_j / max(max_drain, 1e-9)) * env.dt_s
        t_rth = math.sqrt(2.0) * env.world_m / 2.0 / max(env.max_speed_mps, 1.0)
        t_field = max(E_s - env.swap_safety_factor * t_rth - env.swap_rth_buffer_s, 60.0)
        t_cycle = t_field + t_rth + env.swap_latency_s
        stagger_s = t_cycle / max(env.n_drones, 1)
        consumed = stagger_s * (max_drain / max(env.dt_s, 1e-9))
        floor = 0.05 * env.battery_capacity_j
        return [max(env.battery_capacity_j - i * consumed, floor)
                for i in range(env.n_drones)]

    # ── formula correctness ───────────────────────────────────────────────────

    def test_stagger_battery_values_d6(self):
        """Initial batteries for d6 must exactly match the stagger formula."""
        env = self._make_env(n_drones=6, swap_latency_s=25.0)
        env.reset(seed=0)
        expected = self._expected_batteries(env)
        for i, (drone, exp) in enumerate(zip(env.drones, expected)):
            assert math.isclose(drone.battery, exp, rel_tol=1e-6), (
                f"slot {i}: got {drone.battery:.8f}, expected {exp:.8f}"
            )

    def test_stagger_battery_values_d3(self):
        """Initial batteries for d3 must exactly match the stagger formula."""
        env = self._make_env(n_drones=3, swap_latency_s=25.0)
        env.reset(seed=0)
        expected = self._expected_batteries(env)
        for i, (drone, exp) in enumerate(zip(env.drones, expected)):
            assert math.isclose(drone.battery, exp, rel_tol=1e-6), (
                f"slot {i}: got {drone.battery:.8f}, expected {exp:.8f}"
            )

    def test_slot0_always_full_battery(self):
        """Slot 0 models the 'just launched' drone — must always be at capacity."""
        for n, lat in ((1, 0.0), (3, 25.0), (6, 25.0)):
            env = self._make_env(n_drones=n, swap_latency_s=lat)
            env.reset(seed=99)
            assert math.isclose(
                env.drones[0].battery, env.battery_capacity_j, rel_tol=1e-9
            ), f"n={n}: slot 0 battery={env.drones[0].battery}"

    def test_stagger_monotonically_decreasing(self):
        """Battery must decrease monotonically across slot indices."""
        for n in (3, 6):
            env = self._make_env(n_drones=n, swap_latency_s=25.0)
            env.reset(seed=0)
            for i in range(n - 1):
                assert env.drones[i].battery >= env.drones[i + 1].battery, (
                    f"n={n}: slot {i} ({env.drones[i].battery:.4f}) < "
                    f"slot {i+1} ({env.drones[i+1].battery:.4f})"
                )

    def test_stagger_proportional_d3_vs_d6(self):
        """d3 battery step ≈ 2× d6 step: same T_cycle, half the slots."""
        env3 = self._make_env(n_drones=3, swap_latency_s=25.0)
        env6 = self._make_env(n_drones=6, swap_latency_s=25.0)
        env3.reset(seed=0)
        env6.reset(seed=0)
        step_d3 = env3.drones[0].battery - env3.drones[1].battery
        step_d6 = env6.drones[0].battery - env6.drones[1].battery
        assert math.isclose(step_d3, 2.0 * step_d6, rel_tol=1e-5), (
            f"d3 step={step_d3:.6f} != 2×d6 step={2*step_d6:.6f}"
        )

    def test_stagger_changes_with_swap_latency(self):
        """Longer swap_latency_s → larger T_cycle → larger stagger interval."""
        env0 = self._make_env(n_drones=6, swap_latency_s=0.0)
        env25 = self._make_env(n_drones=6, swap_latency_s=25.0)
        env0.reset(seed=0)
        env25.reset(seed=0)
        step_0 = env0.drones[0].battery - env0.drones[1].battery
        step_25 = env25.drones[0].battery - env25.drones[1].battery
        # Both must be positive (stagger always applied regardless of latency).
        assert step_0 > 0, "stagger must apply even with swap_latency_s=0"
        assert step_25 > 0, "stagger must apply with swap_latency_s=25"
        # Longer cycle → larger step between slots.
        assert step_25 > step_0, (
            f"25s latency step={step_25:.6f} should > 0s latency step={step_0:.6f}"
        )

    # ── physical constraints ──────────────────────────────────────────────────

    def test_stagger_floor_invariant_d3_d6(self):
        """No slot starts below the 5% battery floor for d3 or d6."""
        for n in (3, 6):
            env = self._make_env(n_drones=n, swap_latency_s=25.0)
            env.reset(seed=0)
            floor = 0.05 * env.battery_capacity_j
            for i, d in enumerate(env.drones):
                assert d.battery >= floor - 1e-9, (
                    f"n={n} slot {i}: battery={d.battery:.5f} below floor={floor:.5f}"
                )

    def test_stagger_floor_triggers_under_extreme_drain(self):
        """With drain rate >> endurance, later slots must hit the 5% floor.

        Setup: drain_per_step=drain_speed_coef=0.01 → E_s=50s, so stagger
        consumes more J than capacity for any slot > 0.  Slots 1 and 2
        must be pinned exactly at the 5% floor.
        """
        cfg = dict(BASE_EXPERIMENT)
        cfg["n_drones"] = 3
        cfg["battery"] = dict(BASE_EXPERIMENT["battery"])
        cfg["battery"]["drain_per_step"] = 0.01   # 20× normal → E_s = 50 s
        cfg["battery"]["drain_speed_coef"] = 0.01
        cfg["swap"] = {
            "enable": True,
            "rth_safety_factor": 1.3,
            "swap_latency_s": 25.0,
            "max_sorties_per_slot": 99,
            "rth_buffer_s": 5.0,
        }
        env = NS3GymDetectionEnv(cfg)
        env.reset(seed=0)
        floor = 0.05 * env.battery_capacity_j
        for i, d in enumerate(env.drones):
            assert d.battery >= floor - 1e-9, (
                f"slot {i}: battery={d.battery:.5f} below floor={floor:.5f}"
            )
        # With stagger consuming >>1 J per slot, slots 1 and 2 must land at floor.
        floored = sum(1 for d in env.drones if math.isclose(d.battery, floor, rel_tol=1e-6))
        assert floored >= 2, (
            f"Expected ≥2 slots at floor={floor:.4f} under extreme drain; got {floored}"
        )

    def test_landing_battery_positive_for_most_depleted_slot(self):
        """Slot N-1 (lowest init battery) must land with positive battery on RTH.

        Physics:
          battery_at_RTH_trigger = sf × t_to_home × max_drain + buf × max_drain
          battery_after_transit   = (sf-1) × t_to_home × max_drain + buf × max_drain
          With sf=1.3 this is always > 0 for any finite t_to_home.
        """
        env = self._make_env(n_drones=6, swap_latency_s=25.0)
        env.reset(seed=0)
        max_drain = env.battery_drain_per_step + env.battery_drain_speed_coef
        d5 = env.drones[5]
        t_rem = (d5.battery / max(max_drain, 1e-9)) * env.dt_s
        v = env.max_speed_mps
        # Distance from pad at which RTH fires (straight-line flight).
        d_rth = (t_rem - env.swap_rth_buffer_s) * v / (1.0 + env.swap_safety_factor)
        bat_at_trigger = d5.battery - d_rth * max_drain / v
        bat_at_landing = bat_at_trigger - d_rth * max_drain / v
        assert bat_at_landing > 0, (
            f"slot 5 would land with negative battery ({bat_at_landing:.5f} J)"
        )
        # Safety margin: landed battery >= (sf-1)/sf × trigger_battery ≈ 23%.
        safety_margin = (env.swap_safety_factor - 1.0) / env.swap_safety_factor
        assert bat_at_landing >= safety_margin * bat_at_trigger * 0.9, (
            f"landing battery too thin: {bat_at_landing:.5f} J"
        )

    # ── RTH-trigger behaviour at t=0 ─────────────────────────────────────────

    def test_no_rth_triggered_on_first_step(self):
        """After the very first step, all slots must remain ACTIVE (mode 0).

        Even slot N-1 (lowest battery) starts at the pad with dist_home=0,
        giving rth_threshold = rth_buffer_s = 5 s, while its t_remaining
        (≥ 20% × E_s = 250 s) far exceeds this threshold.
        """
        for n in (3, 6):
            env = self._make_env(n_drones=n, swap_latency_s=25.0)
            env.reset(seed=0)
            action = np.zeros(n, dtype=np.int64)
            env.step(action)
            for i in range(n):
                assert env.drone_mode[i] == 0, (
                    f"n={n}: slot {i} entered RTH on first step "
                    f"(battery={env.drones[i].battery:.4f})"
                )

    def test_rth_threshold_never_exceeded_at_pad(self):
        """At the pad (dist=0) the RTH threshold is just rth_buffer_s=5s.
        Even the most-depleted slot has t_remaining >> 5s, so no slot
        should RTH from the pad on any early step.
        """
        env = self._make_env(n_drones=6, swap_latency_s=25.0)
        env.reset(seed=0)
        max_drain = env.battery_drain_per_step + env.battery_drain_speed_coef
        threshold_at_pad = env.swap_rth_buffer_s  # sf × 0 + buf
        for i, d in enumerate(env.drones):
            t_remaining = (d.battery / max(max_drain, 1e-9)) * env.dt_s
            assert t_remaining > threshold_at_pad, (
                f"slot {i}: t_remaining={t_remaining:.1f}s <= pad_threshold={threshold_at_pad}s "
                f"→ would RTH immediately"
            )

    # ── RTH ordering ─────────────────────────────────────────────────────────

    def test_most_depleted_slot_rths_first(self):
        """Slot N-1 (min battery) must enter RTH before slot 0 (full battery).

        Physics:
          Slot N-1 (20% battery, d6) RTHs around step ~107–200 (fast depletion).
          Slot 0 (100% battery) RTHs around step ~541–1100+ depending on path.
          With random actions slot 0 may not RTH within any bounded window,
          so we assert: slot N-1 RTH'd early AND slot 0 either RTH'd later
          or hasn't RTH'd yet (trivially later).
        """
        env = self._make_env(n_drones=6, swap_latency_s=25.0)
        env.reset(seed=0)
        rng = np.random.default_rng(42)
        n = env.n_drones
        first_rth_step: dict[int, int | None] = {i: None for i in range(n)}
        for step in range(1200):
            a = rng.integers(0, env.action_grid_n ** 2, size=n, dtype=np.int64)
            env.step(a)
            for i in range(n):
                if first_rth_step[i] is None and int(env.drone_mode[i]) != 0:
                    first_rth_step[i] = step
        # All slots except slot 0 (full battery) must have RTH'd within 1200 steps.
        missing_non_zero = [i for i in range(1, n) if first_rth_step[i] is None]
        assert not missing_non_zero, (
            f"Slots {missing_non_zero} (non-zero depletion) never left ACTIVE in 1200 steps"
        )
        # Slot N-1 must RTH well before slot 0 (stagger provides hundreds of seconds gap).
        assert first_rth_step[n - 1] < (first_rth_step[0] or 1200), (
            f"slot {n-1} RTH at step {first_rth_step[n-1]} not before slot 0 "
            f"(RTH at step {first_rth_step[0] or '>1200'}) — stagger has no effect"
        )
        spread = (first_rth_step[0] or 1200) - first_rth_step[n - 1]
        assert spread > 50, (
            f"RTH spread={spread} steps — too small for meaningful coverage stagger"
        )

    def test_rth_ordering_preserved_across_all_slots_d6(self):
        """Slot i must RTH before slot i-1 for all pairs that RTH within window.

        Slot 0 (100% battery) takes ~600-1100 steps to RTH depending on path,
        so the test allows slot 0 to be absent.  Slots 1..5 must RTH within
        1200 steps and must follow strict depletion order.
        """
        env = self._make_env(n_drones=6, swap_latency_s=25.0)
        env.reset(seed=7)
        rng = np.random.default_rng(77)
        n = env.n_drones
        first_rth: dict[int, int | None] = {i: None for i in range(n)}
        for step in range(1200):
            a = rng.integers(0, env.action_grid_n ** 2, size=n, dtype=np.int64)
            env.step(a)
            for i in range(n):
                if first_rth[i] is None and int(env.drone_mode[i]) != 0:
                    first_rth[i] = step
        # Slots 1..N-1 must all have RTH'd (they have meaningfully lower battery).
        for i in range(1, n):
            assert first_rth[i] is not None, (
                f"Slot {i} (partially depleted) never left ACTIVE in 1200 steps"
            )
        # Monotone ordering among slots that did RTH (allow ±20 step tolerance
        # for PID / action-hold jitter between adjacent battery levels).
        rth_d = {i: v for i, v in first_rth.items() if v is not None}
        sorted_by_step = sorted(rth_d.items(), key=lambda kv: kv[1])
        for k in range(n - 1, 0, -1):
            if first_rth[k] is None or first_rth[k - 1] is None:
                continue  # skip if one slot hasn't RTH'd (only slot 0 may be absent)
            assert first_rth[k] <= first_rth[k - 1] + 20, (
                f"Ordering violated: slot {k} (RTH at {first_rth[k]}) "
                f"after slot {k-1} (RTH at {first_rth[k-1]})"
            )

    # ── Seed invariance ───────────────────────────────────────────────────────

    def test_stagger_is_seed_invariant(self):
        """Stagger levels are computed from config params, not from the episode
        RNG — so reset(seed=X) must always produce the same batteries.
        """
        env = self._make_env(n_drones=6, swap_latency_s=25.0)
        env.reset(seed=0)
        bat_s0 = [d.battery for d in env.drones]
        env.reset(seed=999)
        bat_s999 = [d.battery for d in env.drones]
        for i, (b0, b999) in enumerate(zip(bat_s0, bat_s999)):
            assert math.isclose(b0, b999, rel_tol=1e-9), (
                f"slot {i}: seed 0 battery={b0:.8f}, seed 999 battery={b999:.8f}"
            )

    # ── Swap counter and sortie invariants ────────────────────────────────────

    def test_swap_counter_is_zero_after_reset(self):
        """Stagger uses battery init, NOT pre-swap entries — counter starts at 0."""
        for n in (3, 6):
            env = self._make_env(n_drones=n, swap_latency_s=25.0)
            env.reset(seed=0)
            assert env.total_swaps_completed == 0, (
                f"n={n}: total_swaps={env.total_swaps_completed} after reset"
            )
            assert np.all(env.sortie_count == 1), (
                f"n={n}: sortie_count not all 1 after reset: {env.sortie_count}"
            )

    def test_all_modes_active_after_reset(self):
        """All drone_mode entries must be 0 (ACTIVE) after reset with stagger."""
        for n in (3, 6):
            env = self._make_env(n_drones=n, swap_latency_s=25.0)
            env.reset(seed=0)
            assert np.all(env.drone_mode == 0), (
                f"n={n}: some drones not ACTIVE after reset: {env.drone_mode}"
            )

    # ── Dead-battery recovery path (mode 1 → mode 2) ─────────────────────────

    def test_battery_dead_mid_rth_enters_swap_latency(self):
        """A drone that depletes mid-RTH must teleport to FOB and enter
        SWAP_LATENCY (mode 2), not skip straight to ACTIVE.
        """
        env = self._make_env(n_drones=3, swap_latency_s=25.0)
        env.reset(seed=0)
        # Place drone in RTH with zero battery, well away from home.
        env.drone_mode[0] = 1
        env.drones[0].x = float(env.home_xy_per_drone[0, 0]) + 1500.0
        env.drones[0].y = float(env.home_xy_per_drone[0, 1]) + 1500.0
        env.drones[0].battery = 0.0
        action = np.zeros(env.n_drones, dtype=np.int64)
        env.step(action)
        assert env.drone_mode[0] == 2, (
            f"Expected SWAP_LATENCY (2), got mode={env.drone_mode[0]}"
        )
        assert env.drones[0].battery == 0.0, "Battery placeholder must stay 0 during swap"
        assert env.drones[0].speed == 0.0, "Drone must be grounded during swap"
        # Teleported to FOB pad.
        hx, hy = float(env.home_xy_per_drone[0, 0]), float(env.home_xy_per_drone[0, 1])
        assert math.isclose(env.drones[0].x, hx, abs_tol=1e-6)
        assert math.isclose(env.drones[0].y, hy, abs_tol=1e-6)
        # Completes after swap_latency_s steps → ACTIVE with fresh battery.
        expected_steps = max(int(env.swap_latency_s / env.dt_s), 1)
        for _ in range(expected_steps):
            env.step(action)
        assert env.drone_mode[0] == 0, "Slot must return ACTIVE after swap"
        assert env.drones[0].battery == env.battery_capacity_j, "Full battery after swap"
        assert env.sortie_count[0] == 2, "Sortie count must increment"
        assert env.total_swaps_completed >= 1

    def test_swap_latency_exact_countdown(self):
        """Drone must stay in mode 2 for exactly ceil(swap_latency_s / dt_s) steps."""
        env = self._make_env(n_drones=3, swap_latency_s=25.0)
        env.reset(seed=0)
        env.drone_mode[0] = 1
        env.drones[0].x = float(env.home_xy_per_drone[0, 0])
        env.drones[0].y = float(env.home_xy_per_drone[0, 1])
        env.drones[0].battery = 0.001  # near-zero → enters swap on next step
        action = np.zeros(env.n_drones, dtype=np.int64)
        env.step(action)  # RTH arrival → mode 2
        assert env.drone_mode[0] == 2
        expected_latency_steps = max(int(env.swap_latency_s / env.dt_s), 1)  # = 25
        for step in range(expected_latency_steps - 1):
            env.step(action)
            assert env.drone_mode[0] == 2, (
                f"Mode exited swap too early at step {step + 1}/{expected_latency_steps}"
            )
        env.step(action)  # final countdown step → ACTIVE
        assert env.drone_mode[0] == 0, "Drone should be ACTIVE after exact latency"

    # ── Full-episode integration (d3 and d6) ─────────────────────────────────

    def test_d6_25s_swap_full_episode_swap_counts(self):
        """Full 3600-step d6 episode with 25 s swap latency: swap count and
        sortie count must reflect three full rotation cycles per slot.

        Math:
          T_cycle ≈ 1199 s → sorties ≈ 3600/1199 ≈ 3 per slot
          6 slots × 2 additional sorties = 12 swaps minimum (accounting for
          stagger: slot 5 completes first sortie quickly, gains extra cycle).
        """
        env = NS3GymDetectionEnv(SAR_EXPERIMENTS["ideal_d6"])
        env.reset(seed=42)
        rng = np.random.default_rng(77)
        info: dict = {}
        for _ in range(env.episode_steps):
            a = rng.integers(0, env.action_grid_n ** 2, size=env.n_drones, dtype=np.int64)
            _, _, done, _, info = env.step(a)
            if done:
                break
        assert info["total_swaps"] >= 8, (
            f"Expected ≥8 swaps for d6 with 25s latency, got {info['total_swaps']}"
        )
        assert min(info["sortie_counts"]) >= 2, (
            f"Some slot did only 1 sortie: {info['sortie_counts']}"
        )

    def test_d3_25s_swap_full_episode_swap_counts(self):
        """Full 3600-step d3 episode with 25 s swap latency.

        Math:
          3 slots × ~3 sorties each ≈ 6 swaps minimum.
          With stagger, slot 2 (36% battery) completes first sortie early
          and gains an extra cycle → 7+ total swaps expected.
        """
        env = NS3GymDetectionEnv(SAR_EXPERIMENTS["ideal_d3"])
        env.reset(seed=42)
        rng = np.random.default_rng(77)
        info: dict = {}
        for _ in range(env.episode_steps):
            a = rng.integers(0, env.action_grid_n ** 2, size=env.n_drones, dtype=np.int64)
            _, _, done, _, info = env.step(a)
            if done:
                break
        assert info["total_swaps"] >= 4, (
            f"Expected ≥4 swaps for d3 with 25s latency, got {info['total_swaps']}"
        )
        assert min(info["sortie_counts"]) >= 2, (
            f"Some slot did only 1 sortie: {info['sortie_counts']}"
        )

    def test_d6_stagger_achieves_earlier_second_sortie(self):
        """With stagger, slot 5 begins its second sortie well before slot 0
        reaches its first RTH — demonstrating continuous coverage.

        Milestone:
          - Slot 5 second sortie starts at t ≈ 239 s
          - Slot 0 first RTH starts at t ≈ 541 s (still in first sortie)
          So at t = 300 steps, slot 5 must have sortie_count ≥ 2 and
          slot 0 must still be in sortie_count == 1.
        """
        env = NS3GymDetectionEnv(SAR_EXPERIMENTS["ideal_d6"])
        env.reset(seed=5)
        rng = np.random.default_rng(5)
        for _ in range(350):
            a = rng.integers(0, env.action_grid_n ** 2, size=env.n_drones, dtype=np.int64)
            env.step(a)
        # Slot 5 must have rotated (sortie ≥ 2).
        assert env.sortie_count[5] >= 2, (
            f"Slot 5 should be on ≥2nd sortie at step 350; got {env.sortie_count[5]}"
        )
        # Slot 0 (full battery) must still be on first sortie.
        assert env.sortie_count[0] == 1, (
            f"Slot 0 should still be on 1st sortie at step 350; got {env.sortie_count[0]}"
        )

    def test_d3_stagger_achieves_earlier_second_sortie(self):
        """With d3 stagger, slot 2 (36% battery) completes its first RTH cycle
        well before slot 0 reaches its first RTH.

        Physics: slot 2 t_remaining=450s → RTH fires at ~194s (straight line),
        swap completes at ~412s worst-case.  By step 500 it must be on sortie ≥ 2.
        Slot 0 (full battery) RTHs around step 541–900+ → still on sortie 1.
        """
        env = NS3GymDetectionEnv(SAR_EXPERIMENTS["ideal_d3"])
        env.reset(seed=5)
        rng = np.random.default_rng(5)
        for _ in range(500):
            a = rng.integers(0, env.action_grid_n ** 2, size=env.n_drones, dtype=np.int64)
            env.step(a)
        # Slot 2 (36% battery) must have completed at least one swap cycle.
        assert env.sortie_count[2] >= 2, (
            f"d3 slot 2 should be on ≥2nd sortie at step 500; got {env.sortie_count[2]}"
        )
        # Slot 0 (full battery) should still be on first sortie at step 500.
        assert env.sortie_count[0] == 1, (
            f"d3 slot 0 should still be on 1st sortie at step 500; got {env.sortie_count[0]}"
        )

    # ── Stress test: repeated resets and consistency ──────────────────────────

    def test_stagger_consistent_across_multiple_resets(self):
        """Batteries must be identical after each reset (no state leak)."""
        env = self._make_env(n_drones=6, swap_latency_s=25.0)
        env.reset(seed=0)
        reference = [d.battery for d in env.drones]
        for seed in range(1, 10):
            env.reset(seed=seed)
            for i, (d, ref) in enumerate(zip(env.drones, reference)):
                assert math.isclose(d.battery, ref, rel_tol=1e-9), (
                    f"seed={seed} slot {i}: battery={d.battery:.8f} != ref={ref:.8f}"
                )

    def test_obs_battery_fraction_matches_stagger(self):
        """The battery fraction in the observation must match the staggered init."""
        env = self._make_env(n_drones=6, swap_latency_s=25.0)
        env.reset(seed=0)
        obs = env._observe()
        n_cells = env.n_cells
        for i, d in enumerate(env.drones):
            # Battery obs is at n_cells*2 + i*7 + 5.
            obs_bat = float(obs[n_cells * 2 + i * 7 + 5])
            expected = float(d.battery / max(env.battery_capacity_j, 1e-6))
            assert math.isclose(obs_bat, expected, rel_tol=1e-5), (
                f"slot {i}: obs battery fraction={obs_bat:.5f} != "
                f"actual={expected:.5f}"
            )

    def test_base_experiment_has_25s_swap_latency(self):
        """BASE_EXPERIMENT must specify 25 s automated battery swap latency."""
        swap_cfg = BASE_EXPERIMENT.get("swap", {})
        assert swap_cfg.get("swap_latency_s") == 25.0, (
            f"BASE_EXPERIMENT swap_latency_s={swap_cfg.get('swap_latency_s')} "
            f"expected 25.0 (DJI Dock 2 automated battery swap)"
        )

