"""The v7 search area and search reward (2026-11-27): the environment's world is the planner's search area around the last known position,
placed somewhere in the 5 km ns-3 radio world each episode; the person is drawn from the prior's own Gaussian and stays findable all mission;
the reward pays newly imaged area and the prior probability searched out; a cell's sweep skips tracks already imaged."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from env.analytical_env import AnalyticalDetectionEnv
from ppo.config import SAR_EXPERIMENTS, V7_LKP_SIGMA_M, V7_RADIO_WORLD_M, V7_SEARCH_KM, v7_experiment
from tests.test_v7_sensing import ScriptedLink


def _env(cell="v7_ideal_d3", seed=1, steps=200, scripted=True, instant_launch=True):
    cfg = copy.deepcopy(SAR_EXPERIMENTS[cell])
    cfg["episode_steps"] = steps
    if instant_launch:                                  # the search mechanics from the first second; the sortie cycle has its own test
        cfg["fleet"].update(takeoff_s=0.0, launch_stagger_s=0.0)
    e = AnalyticalDetectionEnv(cfg)
    if scripted:
        e._v7.link = ScriptedLink(e.n_drones)
    e.reset(seed=seed)
    return e


def test_the_world_is_the_search_area_with_the_base_at_the_lkp():
    cfg = v7_experiment(6, "lte_harsh")
    assert cfg["world_km"] == V7_SEARCH_KM < V7_RADIO_WORLD_M / 1000.0
    assert cfg["action_grid_n"] * cfg["cell_m"] == pytest.approx(V7_SEARCH_KM * 1000.0)
    assert cfg["battery"]["home_x_m"] == cfg["battery"]["home_y_m"] == pytest.approx(V7_SEARCH_KM * 500.0)
    assert cfg["link"]["model"] == "v7" and cfg["link"]["arm"] == "adaptive" and cfg["link"]["radio_world_m"] == V7_RADIO_WORLD_M
    assert cfg["detection"]["coverage_radius_m"] == pytest.approx(23.0)          # the lawnmower's 46 m track spacing


def test_the_person_follows_the_incidents_prior():
    """Each incident: the likely position moved 400-900 m from the LKP (the area's centre) in a random direction; the person is drawn around it
    with the prior's sigma, inside the area; the prior is centred there."""
    e = _env()
    c = e.world_m / 2.0
    lo, hi = e.victim_travel_m
    assert (lo, hi) == (400.0, 900.0)
    dx, dy, dists, heads = [], [], [], []
    for s_ in range(3000):
        v = e._make_victims(s_)[0]
        mx, my = e.prior_mean_xy
        assert 25.0 <= v["x"] <= e.world_m - 25.0 and 25.0 <= v["y"] <= e.world_m - 25.0
        dx.append(v["x"] - mx)
        dy.append(v["y"] - my)
        dists.append(np.hypot(mx - c, my - c))
        heads.append(np.arctan2(my - c, mx - c))
    assert lo - 1e-6 <= min(dists) and max(dists) <= hi + 1e-6
    assert np.histogram(heads, bins=8, range=(-np.pi, np.pi))[0].min() > 250          # every direction
    assert abs(np.mean(dx)) < 60.0 and 0.75 * V7_LKP_SIGMA_M < np.std(dx) <= V7_LKP_SIGMA_M   # truncated by the area's edge
    e.reset(seed=7)
    mx, my = e.prior_mean_xy
    g = np.unravel_index(int(np.argmax(e.belief)), e.belief.shape)
    assert abs((g[0] + 0.5) * e.cell_m - mx) <= e.cell_m / 2.0 + 1e-6 and abs((g[1] + 0.5) * e.cell_m - my) <= e.cell_m / 2.0 + 1e-6
    e.close()


def test_the_area_moves_around_the_radio_world_and_the_link_sees_radio_world_places():
    offs = []
    for s in range(40):
        e = _env(seed=s)
        offs.append(e._v7.offset.copy())
        e.close()
    offs = np.array(offs)
    span = V7_RADIO_WORLD_M - V7_SEARCH_KM * 1000.0
    assert offs.min() >= 0.0 and offs.max() <= span and offs[:, 0].std() > 0.2 * span
    e = _env(seed=5)
    seen = []
    e._v7.link.step = (lambda orig: (lambda t, xy, air, cmds: (seen.append(xy.copy()), orig(t, xy, air, cmds))[1]))(e._v7.link.step)
    e.step(np.zeros(2 * e.n_drones, dtype=np.int64))
    own = np.array([[d.x, d.y] for d in e.drones])
    assert np.allclose(seen[-1], own + e._v7.offset, atol=20.0)                  # (the drones moved by < 20 m within the step)
    e.close()


def test_the_person_stays_findable_after_the_survival_window():
    e = _env(steps=50)
    e.victims[0]["window_end"] = 0.0
    e.step(np.zeros(2 * e.n_drones, dtype=np.int64))
    assert e.victim_lost[0] == 0
    e.close()


def test_new_ground_pays_coverage_and_probable_ground_pays_more():
    e = _env()
    v = e._v7
    v.take_gains()
    c = e.world_m / 2.0
    e.victim_xy[:] = -1e6
    v._look(c, c, 120.0, 0.0)                                                    # at the LKP
    cov1, pos1 = v.take_gains()
    v._look(c, c, 120.0, 0.0)                                                    # the same ground again
    cov2, pos2 = v.take_gains()
    v._look(150.0, 150.0, 120.0, 0.0)                                            # a corner: as much new ground, little probability
    cov3, pos3 = v.take_gains()
    assert cov1 == pytest.approx(57.6 * 32.4 / e.world_m ** 2, rel=0.15) and cov2 == 0.0 and cov3 == pytest.approx(cov1, rel=0.15)
    assert pos1 > 0.0 and pos2 < pos1 and pos3 < 0.2 * pos1
    e.close()


def test_the_step_reward_carries_the_search_terms():
    e = _env()
    cfg = e.reward_cfg
    assert e.coverage_dense_coef == cfg["coverage_dense_coef"] > 0 and e.pos_coef == cfg["pos_coef"] > 0
    assert e.victim_lost_penalty == 0.0 and e.coverage_terminal_coef == 0.0 and e.dispersion_coef == 0.0 and e.exploration_coef == 0.0
    e.close()


def test_a_sweep_skips_the_tracks_already_imaged():
    e = _env()
    v = e._v7
    idx = (e.action_grid_n // 2) * e.action_grid_n + e.action_grid_n // 2
    full = v.sweep(0, idx)
    ys = sorted({round(p[1], 1) for p in full})
    cx, cy = e._action_to_xy(idx)
    half = e.action_cell_m / 2.0
    for y in ys[: len(ys) // 2]:                                                # image the lower half of the cell's tracks
        x = cx - half
        while x <= cx + half:
            v._look(x, y, 120.0, 0.0)
            x += 15.0
    part = v.sweep(0, idx)
    left = sorted({round(p[1], 1) for p in part})
    assert set(left) <= set(ys) and len(left) == len(ys) - len(ys) // 2
    e.close()


def test_committing_to_a_cell_is_credited_at_once_and_counted_once():
    """Potential-based shaping: the expected search reward of committed sweeps, each cell once; a probable cell is worth more than a corner."""
    e = _env()
    v = e._v7
    g = e.action_grid_n
    centre, corner = (g // 2) * g + g // 2, 0
    assert v.potential(e.coverage_dense_coef, e.pos_coef) == 0.0
    e.drone_mode[:] = 0                                                                       # all airborne (launches are staggered)
    for i, d in enumerate(e.drones):
        d.x, d.y = 10.0, 10.0
    e.targets[0] = v.target(0, centre)
    p_centre = v.potential(e.coverage_dense_coef, e.pos_coef)
    e.targets[1] = v.target(1, centre)
    assert v.potential(e.coverage_dense_coef, e.pos_coef) == pytest.approx(p_centre)          # a second drone on the same cell adds nothing
    e.targets[1] = v.target(1, corner)
    p_both = v.potential(e.coverage_dense_coef, e.pos_coef)
    assert p_centre > p_both - p_centre > 0.0
    v.cell_frac.flat[centre] = 1.0                                                           # the centre imaged everywhere: nothing left to earn
    assert v.potential(e.coverage_dense_coef, e.pos_coef) == pytest.approx(p_both - p_centre)
    e.close()


def test_the_shaping_reward_is_paid_in_the_step_and_ends_at_zero():
    e = _env(steps=30, scripted=False)                                                        # the ideal link: uploads complete
    g = e.action_grid_n
    a = np.zeros(2 * e.n_drones, dtype=np.int64)
    a[: e.n_drones] = (g // 2) * g + g // 2
    _, r0, _, _, _ = e.step(a)
    assert e._phi > 0.0 and r0 > 0.5 * e._phi
    done = False
    while not done:
        _, r, te, tr, _ = e.step(a)
        done = te or tr
    assert e._phi == 0.0
    e.close()


def test_the_training_pool_spreads_its_missions_over_the_hour():
    """training.desync_first_episode: each env's first mission ends at its own random step, later ones run in full (lockstep missions asked for
    cells in bursts and most rollouts held no decision)."""
    from ppo.ray_env_pool import _LocalWorker
    cfg = copy.deepcopy(SAR_EXPERIMENTS["v7_ideal_d3"])
    assert cfg["training"]["desync_first_episode"] is True
    cfg["episode_steps"] = 40
    w = _LocalWorker(cfg, envs_per_worker=4, base_seed=1, worker_idx=0)
    caps = list(w.first_cap)
    assert all(1 <= c < 40 for c in caps) and len(set(caps)) > 1
    n = w.envs[0].n_drones
    first_reset = [None] * 4
    for t in range(1, 41):
        w.step_batch(np.zeros((4, 2 * n), dtype=np.int64))
        for i in range(4):
            if first_reset[i] is None and w.ep_steps[i] == 0:
                first_reset[i] = t
    assert first_reset == caps                                                   # cut at its own step, not reported as a mission
    assert all(c is None for c in w.first_cap)


def test_a_committed_drone_reports_the_cell_it_searches():
    """The fleet block's 'where each drone is headed' is the centre of the cell a committed drone searches (its sweep's next corner sits
    between cells: the policy's claim map then did not mark the taken cell, and four drones were sent to one)."""
    from env.analytical_env import FLEET_OBS_PER_DRONE
    e = _env(scripted=False)
    g = e.action_grid_n
    a = np.zeros(2 * e.n_drones, dtype=np.int64)
    a[: e.n_drones] = g + 1
    for _ in range(3):
        obs, *_ = e.step(a)
    i = 0
    assert e._v7.assigned[i] == g + 1 and int(e.drone_mode[i]) == 0
    cx, cy = e._action_to_xy(g + 1)
    nc = e.n_cells if hasattr(e, "n_cells") else e.grid_n * e.grid_n
    start = len(obs) - (e.n_drones * FLEET_OBS_PER_DRONE + 2)
    assert obs[start] == pytest.approx(cx / e.world_m) and obs[start + 1] == pytest.approx(cy / e.world_m)
    e.close()


def test_the_sortie_cycle_is_a_real_x500s():
    """Full packs at launch, 10 s apart; 60 s from launch to search height; 15 min packs at 12 m/s; return when the remaining flight time is
    1.3 x the time home + 5 s + the 90 s landing; a 75 s swap; then the drone flies again."""
    from ppo.eval_sar import LawnmowerBaseline
    e = _env(cell="v7_ideal_d6", steps=1500, scripted=False, instant_launch=False)
    assert all(d.battery == pytest.approx(1.0) for d in e.drones)
    assert e.max_speed_mps == 12.0 and e.takeoff_s == 60.0 and e.landing_s == 90.0 and e.swap_s == 75.0
    assert 1.0 / (e.battery_drain_per_step + e.battery_drain_speed_coef) == pytest.approx(900.0, rel=0.01)
    m = LawnmowerBaseline(e, None)
    first_air, modes = [None] * e.n_drones, []
    for t in range(1500):
        e.step(m.act())
        modes.append(e.drone_mode.copy())
        for i in range(e.n_drones):
            if first_air[i] is None and int(e.drone_mode[i]) == 0:
                first_air[i] = t + 1
    assert first_air[0] >= 59 and all(b - a == pytest.approx(10, abs=2) for a, b in zip(first_air, first_air[1:]))
    m0 = [int(x[0]) for x in modes]
    rth = m0.index(1)                                    # drone 0 turns home with its landing reserve, lands, swaps, flies again
    assert 600 <= rth <= 900
    back = next(t for t in range(rth, len(m0)) if m0[t] == 0)
    assert back - rth >= 90 + 75
    e.close()
