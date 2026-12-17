"""Tests for training: collecting experience, the learning rule, the reward bonus."""

import numpy as np
import torch

from origami_rl.agents.greedy_agent import GreedyAgent
from origami_rl.agents.policy import PolicyNetwork
from origami_rl.agents.policy_agent import PolicyAgent
from origami_rl.agents.random_agent import RandomAgent
from origami_rl.env.origami_env import OrigamiEnv
from origami_rl.training.experience import Episode, play_episode
from origami_rl.training.reinforce import reinforce_update

OBS_SIZE, N_ACTIONS = 144, 258


def test_an_episode_records_every_move():
    ep = play_episode(OrigamiEnv("sea_x3"), RandomAgent(), np.random.default_rng(0), seed=0)
    assert len(ep.observations) == len(ep.masks) == len(ep.actions) > 0
    assert ep.final_reward in (-1.0, 0.0, 1.0)
    for mask, action in zip(ep.masks, ep.actions):
        assert mask[action] == 1


def test_better_than_average_moves_become_more_likely():
    torch.manual_seed(0)
    network = PolicyNetwork(OBS_SIZE, N_ACTIONS)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
    obs = np.ones(OBS_SIZE, dtype=np.float32)
    mask = np.zeros(N_ACTIONS, dtype=np.int8)
    mask[[0, 1, 2, 3]] = 1
    won = Episode([obs], [mask], [2], final_reward=1.0)
    lost = Episode([obs], [mask], [0], final_reward=-1.0)

    def probs():
        with torch.no_grad():
            return network(torch.as_tensor(obs), torch.as_tensor(mask))

    before = probs()
    for _ in range(20):
        reinforce_update(network, optimizer, [won, lost])
    after = probs()
    assert after[2] > before[2] and after[0] < before[0]


def test_no_learning_when_every_game_ends_the_same():
    network = PolicyNetwork(OBS_SIZE, N_ACTIONS)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
    before = [p.clone() for p in network.parameters()]
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    mask = np.zeros(N_ACTIONS, dtype=np.int8)
    mask[[0, 1]] = 1
    same = [Episode([obs], [mask], [a], final_reward=1.0) for a in (0, 1)]
    reinforce_update(network, optimizer, same)
    assert all(torch.equal(b, a) for b, a in zip(before, network.parameters()))


def test_margin_bonus_adds_to_the_final_reward():
    agent = PolicyAgent(PolicyNetwork(OBS_SIZE, N_ACTIONS))
    plain = OrigamiEnv("sea_x3", opponent=GreedyAgent("sea_x3"))
    bonus = OrigamiEnv("sea_x3", opponent=GreedyAgent("sea_x3"), margin_bonus=0.01)
    ep_plain = play_episode(plain, agent, np.random.default_rng(0), seed=3)
    ep_bonus = play_episode(bonus, agent, np.random.default_rng(0), seed=3)
    assert ep_plain.final_reward in (-1.0, 0.0, 1.0)
    assert ep_bonus.final_reward != ep_plain.final_reward  # the margin changed it
