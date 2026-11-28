"""The fleet deconfliction layer inside the training loop (``training.deconflict``, env/deconflict.py, ppo/train_sar.py).

The policy that is sampled, scored and updated is the one the layer leaves (blocked cells removed), so what trains is what flies.
These hold: the masked sampler IS the deploy sampler (same draws), the workers' columns are what the sampler removes for a lone
chooser, the trainer's masked log-probability is a proper distribution that never puts mass on a blocked cell, the pool rows
carry the columns only when asked, and the hard-separation reward is opt-in."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from env.analytical_env import HARD_SEPARATION_M, AnalyticalDetectionEnv
from env.deconflict import (BLOCKED_LOGIT, FleetGeometry, base_blocks, layer_columns, layer_enabled, layer_width, picking_from_env,
                            sample_waypoints, sample_waypoints_masked, split_layer_columns)
from tests.kit_fleet_fixture import field_fleet_experiment
from ppo.config import deep_merge
from ppo.train_sar import PPOConfig, _cfg_to_ppo


def _cfg(**fleet):
    cfg = {k: v for k, v in field_fleet_experiment().items() if k != "episode_randomization"}
    cfg["camera"] = {"lean_deg_per_mps": 0.0, "tilt_std_deg": 0.0}
    if fleet:
        cfg = deep_merge(cfg, {"fleet": fleet})
    return cfg


def _env(**fleet):
    env = AnalyticalDetectionEnv(_cfg(**fleet))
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


def _crossing_scene():
    """Drone 1 stands at (75, 75) heading for (75, 140); drones 0 and 2 may choose: a cell whose path runs through drone 1 is blocked."""
    env = _env()
    _place(env, 0, 40.0, 75.0, 40.0, 75.0)
    _place(env, 1, 75.0, 75.0, 75.0, 140.0)
    _place(env, 2, 120.0, 20.0, 120.0, 20.0)
    env.target_hold_remaining[1] = 5            # drone 1 is mid-leg, not choosing
    return env


def _logits(env, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(env.n_drones, env.action_space.nvec[0], generator=g)


def test_masked_sampler_draws_exactly_what_the_deploy_sampler_draws():
    env = _crossing_scene()
    geom = FleetGeometry.from_env(env)
    obs = env._observe() if hasattr(env, "_observe") else None
    pick = picking_from_env(env)
    logits = _logits(env)
    for seed in range(6):
        torch.manual_seed(seed)
        a = sample_waypoints(logits, geom, obs, pick)
        torch.manual_seed(seed)
        b, blocked = sample_waypoints_masked(logits, geom, obs, pick)
        assert a == b
        assert blocked.shape == tuple(logits.shape) and blocked.dtype == bool
        for i, w in enumerate(b):
            assert not blocked[i, w], "a drawn waypoint is never a cell the layer removed"


def test_a_drone_that_is_not_choosing_gets_no_mask_and_the_swap_column_is_never_blocked():
    env = _crossing_scene()
    geom = FleetGeometry.from_env(env)
    obs = env._observe()
    pick = picking_from_env(env)
    assert pick[0] and not pick[1]
    _, blocked = sample_waypoints_masked(_logits(env), geom, obs, pick)
    assert not blocked[1].any()
    assert blocked[:, len(geom.cell_xy):].sum() == 0          # voluntary-swap action: never removed
    assert blocked[0].any(), "the scene must actually block something for drone 0, or this test proves nothing"


def test_the_workers_columns_are_what_the_sampler_removes_for_a_lone_chooser():
    env = _crossing_scene()
    geom = FleetGeometry.from_env(env)
    obs = env._observe()
    a_dim = int(env.action_space.nvec[0])
    pick = picking_from_env(env)
    lone = pick.copy()
    lone[2:] = False
    lone[1] = False
    lone[0] = True
    base = base_blocks(geom, obs, lone, a_dim)
    _, blocked = sample_waypoints_masked(_logits(env), geom, obs, lone)
    assert np.array_equal(base, blocked)
    assert not base[1:].any()


def test_layer_columns_round_trip_through_the_pool_row_layout():
    env = _crossing_scene()
    geom = FleetGeometry.from_env(env)
    obs = env._observe()
    a_dim = int(env.action_space.nvec[0])
    cols = layer_columns(env, geom, obs, a_dim)
    assert cols.shape == (layer_width(env.n_drones, a_dim),) and cols.dtype == np.float32
    rows = np.stack([np.concatenate([obs, cols])] * 3)
    o, pick, base = split_layer_columns(rows, obs.shape[0], env.n_drones, a_dim)
    assert np.array_equal(o, np.stack([obs] * 3))
    assert pick.shape == (3, env.n_drones) and base.shape == (3, env.n_drones, a_dim)
    assert np.array_equal(pick[0], picking_from_env(env))


def test_the_masked_policy_is_a_proper_distribution_that_never_picks_a_blocked_cell():
    """What the trainer takes the log-probability of: softmax(logits with blocked -> -1e9)."""
    env = _crossing_scene()
    geom = FleetGeometry.from_env(env)
    obs = env._observe()
    logits = _logits(env).requires_grad_(True)
    _, blocked = sample_waypoints_masked(logits.detach(), geom, obs, picking_from_env(env))
    block_t = torch.as_tensor(blocked)
    dist = torch.distributions.Categorical(logits=logits.masked_fill(block_t, BLOCKED_LOGIT))
    probs = dist.probs
    assert torch.allclose(probs.sum(-1), torch.ones(env.n_drones), atol=1e-5)
    assert float(probs.detach()[block_t].max()) < 1e-12
    entropy = dist.entropy()
    assert torch.isfinite(entropy).all()
    # a blocked action has no mass; an allowed one has a finite log-probability and the gradient reaches the logits that are allowed
    allowed = (~block_t[0]).nonzero()[0, 0]
    lp = dist.log_prob(torch.tensor([int(allowed), 0, 0]))[0]
    lp.backward()
    assert torch.isfinite(lp) and logits.grad is not None and float(logits.grad[0][block_t[0]].abs().max()) < 1e-6


def test_unresolvable_choice_keeps_the_least_bad_cells():
    """When every cell conflicts (v1 used the policy's own distribution, which could pick the WORST cell) the cells nearest to clear stay open and the policy chooses among them:
    the row is never all True, and the sampler says so in ``unresolvable``."""
    env = _crossing_scene()
    geom = FleetGeometry.from_env(env)
    obs = env._observe()

    class Everything(FleetGeometry):
        def blocked_slack(self, p, m, others):
            n = len(self.cell_xy)
            slack = -np.arange(n, dtype=float)          # cell 0 the least bad, each later one a metre worse
            return np.ones(n, dtype=bool), slack

    boxed = Everything(**geom.__dict__)
    stats = {}
    picks = []
    for seed in range(20):
        torch.manual_seed(seed)
        acts, blocked = sample_waypoints_masked(_logits(env), boxed, obs, picking_from_env(env), stats)
        picks.append(acts[0])
        assert blocked[0].any() and not blocked[0].all(), "a drone with no clear cell keeps the least bad ones"
        assert not blocked[0][0] and blocked[0][5], "cell 0 is within the tolerance of the best, cell 5 is 5 m worse"
    assert stats.get("unresolvable", 0) >= 1
    assert all(a not in range(2, len(boxed.cell_xy)) for a in picks if a < len(boxed.cell_xy)), "the policy never picks one of the bad cells"


def test_layer_is_only_enabled_for_an_analytical_fleet_when_asked():
    env = _env()
    assert not layer_enabled({}, env)
    assert not layer_enabled({"training": {"deconflict": False}}, env)
    assert layer_enabled({"training": {"deconflict": True}}, env)


def test_pool_rows_carry_the_layer_columns_only_when_asked():
    from ppo.ray_env_pool import _LocalWorker

    base = deep_merge(_cfg(), {"training": {"deconflict": False}})
    plain = _LocalWorker(base, 2, 5, 0)
    layered = _LocalWorker(deep_merge(base, {"training": {"deconflict": True}}), 2, 5, 0)
    o_plain, o_layered = plain.get_initial_obs(), layered.get_initial_obs()
    a_dim = int(layered.envs[0].action_space.nvec[0])
    obs_dim = o_plain.shape[1]
    assert o_layered.shape == (2, obs_dim + layer_width(layered.envs[0].n_drones, a_dim))
    assert np.array_equal(o_layered[:, :obs_dim], o_plain)
    acts = np.zeros((2, 2 * layered.envs[0].n_drones), dtype=np.int64)
    out = layered.step_batch(acts)
    assert out["obs"].shape == o_layered.shape
    assert out["obs"].dtype == np.float32


def test_hard_separation_reward_is_opt_in_and_charged_once_per_event():
    def reward_after_collision(penalty):
        env = _env(hard_separation_penalty=penalty)
        env.drone_mode[:] = 0
        for i in range(env.n_drones):
            env.drones[i].battery = 1.0
        _place(env, 0, 60.0, 60.0, 60.0, 60.0)
        _place(env, 1, 60.0 + HARD_SEPARATION_M / 3.0, 60.0, 60.0, 60.0)
        _place(env, 2, 130.0, 130.0, 130.0, 130.0)
        env.target_hold_remaining[:] = 5
        _, r, *_ = env.step(np.zeros(2 * env.n_drones, dtype=np.int64))
        return float(r), env
    r_off, env_off = reward_after_collision(0.0)
    r_on, env_on = reward_after_collision(50.0)
    assert env_off.hard_separation_penalty == 0.0 and env_on.hard_separation_penalty == 50.0
    assert env_on._fleet_stats["hard_separations"] >= 1
    assert r_off - r_on == pytest.approx(50.0 * env_on._fleet_stats["hard_separations"], rel=0.05)


def test_ppo_config_reads_the_layer_and_lock_switches():
    assert PPOConfig().deconflict is False and PPOConfig().target_lock is True      # the pre-v4 recipe is the default
    cfg = _cfg_to_ppo({"training": {"deconflict": True, "target_lock": False}})
    assert cfg.deconflict is True and cfg.target_lock is False


def test_deconflict_and_penalty_reach_the_shipped_experiment():
    from ppo.config import SAR_EXPERIMENTS

    exp = SAR_EXPERIMENTS["field_fleet3"]
    assert exp["training"].get("deconflict") is True and exp["training"].get("target_lock") is False
    assert exp["fleet"].get("hard_separation_penalty", 0.0) > 0.0


def test_the_training_evaluation_reports_the_flown_systems_hard_separations():
    from ppo.train_sar import _aggregate_eval_results

    rows = [{"return": 1.0, "coverage": 0.9, "discovery_rate": 0.8, "severity": "ideal", "hard_separation": 1.0, "near_miss_s": 3.0},
            {"return": 1.0, "coverage": 0.9, "discovery_rate": 0.8, "severity": "ideal", "hard_separation": 0.0, "near_miss_s": 1.0}]
    out = _aggregate_eval_results(rows)
    assert out["eval_hard_separation_missions"] == 0.5 and out["eval_near_miss_s"] == 2.0
    assert "eval_hard_separation_missions" not in _aggregate_eval_results([{k: v for k, v in rows[0].items() if k not in ("hard_separation", "near_miss_s")}])


# ── the nominal world inside training (p_nominal) ────────────────────────────────────────────────────────

def _env_with_dr(**dr):
    cfg = _cfg()
    cfg["episode_randomization"] = {**cfg.get("episode_randomization", {}), **dr} if dr is not None else cfg.get("episode_randomization")
    return AnalyticalDetectionEnv(cfg)


def test_p_nominal_one_gives_exactly_the_nominal_world_and_zero_leaves_the_draw_unchanged():
    from tests.kit_fleet_fixture import FIELD_EPISODE_RANDOMIZATION

    base = {**FIELD_EPISODE_RANDOMIZATION, "swap_time_scale": [0.7, 1.6], "spare_batteries": [0, 2]}
    for seed in range(6):
        env0 = _env_with_dr(**base, p_nominal=0.0)
        env0.reset(seed=seed)
        env_ref = _env_with_dr(**base)
        env_ref.reset(seed=seed)
        assert env0.episode_dr == env_ref.episode_dr                    # p_nominal = 0 is the pre-v4 draw, bit for bit
        env1 = _env_with_dr(**base, p_nominal=1.0)
        env1.reset(seed=seed)
        dr = env1.episode_dr
        assert dr["footprint_scale"] == dr["tp_scale"] == dr["fp_scale"] == dr["battery_drain_scale"] == dr["speed_scale"] == dr["swap_time_scale"] == 1.0
        assert dr["no_prior"] == 0.0 and dr["lkp_offset_m"] == env1._nominal["lkp_offset_m"]
        assert dr["spare_batteries"] == env_ref.episode_dr["spare_batteries"]      # the spare packs stay as drawn


def test_p_nominal_is_the_share_of_nominal_episodes():
    from tests.kit_fleet_fixture import FIELD_EPISODE_RANDOMIZATION

    env = _env_with_dr(**FIELD_EPISODE_RANDOMIZATION, p_nominal=0.25)
    n = 0
    for seed in range(400):
        env.reset(seed=seed)
        n += int(env.episode_dr["lkp_offset_m"] == env._nominal["lkp_offset_m"] and env.episode_dr["no_prior"] == 0.0 and env.episode_dr["footprint_scale"] == 1.0)
    assert 0.18 < n / 400 < 0.32




def test_nominal_world_prob_reaches_the_shipped_experiment():
    from ppo.config import SAR_EXPERIMENTS

    assert SAR_EXPERIMENTS["field_fleet3"]["episode_randomization"]["p_nominal"] == 0.2
