"""The Godot 4 airframe (simulation/godot, the evaluation physics) against the training environment's kinematics (position_law = "approach").

Measured 2026-11-23: step response within 1.1 m horizontally and 0.14 m vertically over a 2 km leg with a 40 -> 120 m climb; three 60-minute N = 6
lawnmower missions with identical coverage at 15 min (0.861), end coverage 0.933 / 0.934 and identical find times. Skipped where Godot is not installed.
"""
from __future__ import annotations

import numpy as np
import pytest

from env.godot_flight import godot_available

pytestmark = pytest.mark.skipif(not godot_available(), reason="Godot 4.3 mono or the built simulation/godot project is missing")


def _fly(cls, cfg, steps, act, seed=1, targets=None):
    env = cls(cfg)
    env.reset(seed=seed)
    if targets is not None:
        env.scripted_targets = np.asarray(targets, dtype=np.float64)
    tr, info = [], {}
    for t in range(steps):
        _, _, te, tru, info = env.step(act(env, t))
        d = env.drones[0]
        tr.append((d.x, d.y, d.z))
        if te or tru:
            break
    env.close()
    return np.asarray(tr), info


def test_step_response_matches():
    from env.analytical_env import AnalyticalDetectionEnv
    from env.godot_flight import GodotDetectionEnv
    from ppo.config import paper3_experiment

    cfg = paper3_experiment(3, "ideal")
    act = lambda env, t: np.array([0, 0, 0] + [0 if t < 100 else 2] * 3)
    tg = [[2500.0, 500.0], [4500.0, 2500.0], [500.0, 4500.0]]
    a, _ = _fly(AnalyticalDetectionEnv, cfg, 200, act, targets=tg)
    g, _ = _fly(GodotDetectionEnv, cfg, 200, act, targets=tg)
    assert np.abs(a[:, :2] - g[:, :2]).max() < 3.0 and np.abs(a[:, 2] - g[:, 2]).max() < 1.0
    assert np.allclose(g[-1], [2500.0, 500.0, 120.0], atol=1.0)           # stops on the held waypoint (no overshoot)


def test_a_lawnmower_mission_agrees():
    from env.analytical_env import AnalyticalDetectionEnv
    from env.godot_flight import GodotDetectionEnv
    from ppo.config import paper3_experiment
    from ppo.eval_sar import LawnmowerBaseline

    out = {}
    for cls in (AnalyticalDetectionEnv, GodotDetectionEnv):
        env = cls(paper3_experiment(3, "ideal"))
        env.reset(seed=900000)
        m = LawnmowerBaseline(env)
        for _ in range(900):
            _, _, _, _, info = env.step(m.act())
        out[cls.__name__] = info["coverage"]
        env.close()
    assert abs(out["AnalyticalDetectionEnv"] - out["GodotDetectionEnv"]) < 0.01


def test_drones_sent_to_one_waypoint_along_one_line_do_not_jam():
    """2026-11-26: the airframes collided (0.5 m spheres on one physics layer). Drones that a policy sends to the same waypoint from the same pad line
    (every pad and every cell centre share x = 2500) met head on and froze in a column, reporting full speed until their batteries ran out: 51 % of the
    CPPO N = 6 study missions lost drones that way, none in the training physics. The kinematic airframe has no contact model."""
    from env.analytical_env import AnalyticalDetectionEnv
    from env.godot_flight import GodotDetectionEnv
    from ppo.config import paper3_experiment

    cfg = paper3_experiment(6, "ideal")
    tg = [[2500.0, 4700.0]] * 6
    act = lambda env, t: np.array([0] * 6 + [0] * 6)
    out = {}
    for cls in (AnalyticalDetectionEnv, GodotDetectionEnv):
        env = cls(cfg)
        env.reset(seed=900001)
        env.scripted_targets = np.asarray(tg, dtype=np.float64)
        for _ in range(240):
            env.step(act(env, 0))
        out[cls.__name__] = np.array([[d.x, d.y] for d in env.drones])
        env.close()
    g, a = out["GodotDetectionEnv"], out["AnalyticalDetectionEnv"]
    assert np.abs(g - a).max() < 3.0                                  # Godot flies them where the training physics does
    there = np.hypot(a[:, 0] - 2500.0, a[:, 1] - 4700.0) < 5.0        # the drones the training physics brought to the waypoint (a staggered one may still be on its pad)
    assert there.sum() >= 3                                            # the case that jammed: several drones stacked on one point
    assert np.all(np.hypot(g[there, 0] - 2500.0, g[there, 1] - 4700.0) < 5.0)
