"""Tests for origami_rl/agents/policy.py: the network."""

import torch

from origami_rl.agents.policy import PolicyNetwork
from origami_rl.env.origami_env import OrigamiEnv


def start_of_game():
    env = OrigamiEnv("sea_x3")
    obs, info = env.reset(seed=3)
    net = PolicyNetwork(env.observer.size, len(env.table))
    return net, torch.tensor(obs), torch.tensor(info["action_mask"])


def test_one_probability_per_action():
    net, obs, mask = start_of_game()
    assert net(obs, mask).shape == (258,)


def test_probabilities_add_up_to_one():
    net, obs, mask = start_of_game()
    assert torch.isclose(net(obs, mask).sum(), torch.tensor(1.0))


def test_illegal_actions_get_probability_zero():
    net, obs, mask = start_of_game()
    probs = net(obs, mask)
    assert (probs[mask == 0] == 0).all()
    assert (probs[mask == 1] > 0).all()
