"""The spatial waypoint head (ppo/train_sar.py ActorCritic): what it must do and why it exists (docs/paper3.md, Pilot)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from ppo.train_sar import ActorCritic

N, NC, OBS = 6, 625, 1337          # paper 3's N = 6 observation: 2 x 625 maps + 8 x 6 + 7 + (5 x 6 + 2) fleet numbers


def _obs(batch: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(batch, OBS, generator=g)


def test_the_untrained_policy_is_uniform():
    m = ActorCritic(OBS, NC, N, 3)
    assert m.spatial
    wp, alt, val = m(_obs(4))
    assert tuple(wp.shape) == (4, N, NC) and tuple(alt.shape) == (4, N, 3) and tuple(val.shape) == (4,)
    p = torch.softmax(wp, -1)
    entropy = float(-(p * torch.log(p + 1e-12)).sum(-1).mean())
    assert entropy == pytest.approx(math.log(NC), abs=1e-3)             # the untrained network is a uniform random policy


def test_every_seed_starts_from_the_same_waypoint_policy():
    """Seed luck must not decide what the untrained control flies: the waypoint logits are exactly equal at initialisation, for any seed and any observation."""
    for seed in (42, 43, 44):
        torch.manual_seed(seed)
        wp = ActorCritic(OBS, NC, N, 3)(_obs(3, seed))[0]
        assert torch.equal(wp, torch.zeros_like(wp))


def test_logits_for_chosen_pairs_equal_the_full_logits_and_values_agree():
    torch.manual_seed(0)
    m = ActorCritic(OBS, NC, N, 3)
    for p in m.cell_net.parameters():
        torch.nn.init.normal_(p, std=0.5)                                # a non-trivial head, so equality means something
    x = _obs(30, 1)
    wp, _, v = m(x)
    pick = torch.rand(30, N) < 0.25
    b, d = torch.nonzero(pick, as_tuple=True)
    wp_pairs, _, v2 = m(x, pairs=(b, d))
    assert torch.allclose(wp_pairs, wp[b, d], atol=1e-5) and torch.allclose(v, v2) and torch.allclose(m.values(x), v)
    empty = m(x, pairs=(b[:0], d[:0]))[0]
    assert tuple(empty.shape) == (0, NC)


def test_a_drone_is_scored_against_its_own_position_and_the_others_positions_and_targets():
    """Moving drone 0 changes drone 0's logits (its own distance) and drone 3's (drone 0 is one of its "others"); sending drone 1 to the centre changes
    drone 0's logits (a claimed cell)."""
    torch.manual_seed(1)
    m = ActorCritic(OBS, NC, N, 3)
    for p in m.cell_net.parameters():
        torch.nn.init.normal_(p, std=0.5)
    x = _obs(1, 2)
    wp0 = m(x)[0]
    y = x.clone()
    y[0, 2 * NC + 0], y[0, 2 * NC + 1] = 0.9, 0.1                        # drone 0's reported x, y
    wp1 = m(y)[0]
    assert not torch.allclose(wp0[0, 0], wp1[0, 0], atol=1e-4)           # its own position
    assert not torch.allclose(wp0[0, 3], wp1[0, 3], atol=1e-4)           # the others' positions
    f0 = 2 * NC + 8 * N + 7                                              # fleet block: target x, y per drone
    z = x.clone()
    z[0, f0 + 5 * 1], z[0, f0 + 5 * 1 + 1] = 0.5, 0.5                    # drone 1 heads for the centre
    wp2 = m(z)[0]
    assert not torch.allclose(wp0[0, 0], wp2[0, 0], atol=1e-4)           # drone 0's logits react to where drone 1 is going


def _score_target(belief: np.ndarray, covered: np.ndarray, pos: np.ndarray) -> int:
    g = 25
    xs = (np.arange(g) + 0.5) / g
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    dist = np.hypot(X - pos[0], Y - pos[1])
    score = belief * (1 - covered) * 10.0 + (1 - covered) * 0.05 - 0.6 * dist
    return int(np.argmax(score))


def test_the_head_learns_a_belief_and_distance_rule_in_a_few_hundred_steps_where_the_plain_head_does_not():
    """The reason the head exists: "unseen, high belief, near me" is a few shared weights here and 625 x 256 unrelated ones in a linear head."""
    rng = np.random.default_rng(0)
    G = 25

    def make(n: int):
        obs = np.zeros((n, OBS), dtype=np.float32)
        tgt = np.zeros(n, dtype=np.int64)
        xs = np.arange(G)
        for i in range(n):
            gx, gy = rng.integers(0, G, 2)
            belief = 0.02 + 0.10 * np.exp(-((xs[:, None] - gx) ** 2 + (xs[None, :] - gy) ** 2) / (2 * 3.75 ** 2))
            covered = (rng.random((G, G)) < 0.4).astype(np.float32)
            pos = rng.random(2)
            obs[i, :NC] = belief.reshape(-1)
            obs[i, NC:2 * NC] = covered.reshape(-1)
            obs[i, 2 * NC:2 * NC + 2] = pos                              # drone 0's reported position
            tgt[i] = _score_target(belief, covered, pos)
        return torch.tensor(obs), torch.tensor(tgt)

    train_x, train_t = make(1024)
    test_x, test_t = make(256)

    def fit(spatial: bool) -> float:
        torch.manual_seed(0)
        m = ActorCritic(OBS, NC, N, 3, spatial=spatial)
        opt = torch.optim.Adam(m.parameters(), lr=1e-2 if spatial else 1e-3)
        def drone0(x):                                                   # waypoint logits of drone 0 only (the pairs option: what the trainer uses)
            n = x.shape[0]
            return m(x, pairs=(torch.arange(n), torch.zeros(n, dtype=torch.long)))[0]

        for step in range(150):
            idx = torch.randint(0, train_x.shape[0], (128,))
            loss = torch.nn.functional.cross_entropy(drone0(train_x[idx]), train_t[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            return float((drone0(test_x).argmax(-1) == test_t).float().mean())

    spatial, plain = fit(True), fit(False)
    assert spatial > 0.6, spatial                                        # a handful of shared weights recovers the rule
    assert spatial > plain + 0.3, (spatial, plain)


@pytest.mark.parametrize("n", (3, 6))
def test_the_head_reads_the_slots_the_environment_actually_writes(n):
    """The head takes each drone's position and current target from fixed slots of the observation vector. Check them against the real environment, for both
    fleet sizes, so a change to the observation layout can never silently feed the head the wrong numbers."""
    from env.analytical_env import AnalyticalDetectionEnv
    from ppo.config import paper3_experiment

    env = AnalyticalDetectionEnv(paper3_experiment(n, "ideal"))
    obs, _ = env.reset(seed=5)
    for _ in range(3):
        obs, *_ = env.step(np.concatenate([np.arange(n) * 90 + 17, np.full(n, 2)]))
    nc, world = env.n_cells, env.world_m
    m = ActorCritic(obs.shape[0], nc, n, 3)
    assert m.spatial and m._has_targets and m._fleet_start == 2 * nc + 8 * n + 7
    for i, d in enumerate(env.drones):
        j = 2 * nc + i * 7
        assert obs[j] == pytest.approx(d.x / world, abs=1e-4) and obs[j + 1] == pytest.approx(d.y / world, abs=1e-4)
        k = m._fleet_start + i * 5
        assert obs[k] == pytest.approx(env.targets[i, 0] / world, abs=1e-4) and obs[k + 1] == pytest.approx(env.targets[i, 1] / world, abs=1e-4)
    wp, alt, val = m(torch.tensor(obs).unsqueeze(0))
    assert tuple(wp.shape) == (1, n, nc)
    env.close()
