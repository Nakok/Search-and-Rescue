"""ppo.eval_sar's search-altitude override: pins the policy's altitude level only."""
import numpy as np
import pytest
import torch

from ppo.eval_sar import _policy_action
from ppo.train_sar import ActorCritic


def _model(n_drones=3, n_alt=3, wp=10, obs_dim=12):
    torch.manual_seed(0)
    return ActorCritic(obs_dim=obs_dim, action_dim=wp, n_drones=n_drones, n_alt_levels=n_alt).eval()


@pytest.mark.parametrize("mode", ["argmax", "sample", "deploy"])
def test_force_alt_level_pins_altitudes_and_keeps_layout(mode):
    m = _model()
    obs = np.random.default_rng(0).normal(size=12).astype(np.float32)
    for level in (0, 1, 2):
        act = _policy_action(m, obs, mode, force_alt_level=level)
        assert act.shape == (6,)
        assert list(act[3:]) == [level] * 3


def test_argmax_waypoints_unchanged_by_the_override():
    m = _model()
    obs = np.random.default_rng(1).normal(size=12).astype(np.float32)
    free = _policy_action(m, obs, "argmax")
    pinned = _policy_action(m, obs, "argmax", force_alt_level=2)
    assert list(free[:3]) == list(pinned[:3])


