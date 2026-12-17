"""Tests for origami_rl/agents/policy_agent.py."""

import numpy as np

from origami_rl.agents.policy import PolicyNetwork
from origami_rl.agents.policy_agent import PolicyAgent
from origami_rl.env.origami_env import OrigamiEnv
from origami_rl.evaluate import evaluate

OBS = np.zeros(144, dtype=np.float32)
MASK = np.zeros(258, dtype=np.int8)
MASK[[0, 3, 5]] = 1


def new_agent(**kwargs):
    return PolicyAgent(PolicyNetwork(144, 258), **kwargs)


def test_only_legal_actions_are_chosen():
    agent, rng = new_agent(), np.random.default_rng(0)
    assert {agent.act(OBS, MASK, rng) for _ in range(300)} == {0, 3, 5}


def test_without_exploring_it_always_picks_the_same_move():
    agent, rng = new_agent(explore=False), np.random.default_rng(0)
    picks = {agent.act(OBS, MASK, rng) for _ in range(50)}
    assert len(picks) == 1 and picks.pop() in (0, 3, 5)


def test_probabilities_add_up_to_exactly_one():
    probs = new_agent().probabilities(OBS, MASK)
    assert probs.sum() == 1.0 and probs[MASK == 0].sum() == 0


def test_it_can_play_whole_games_in_either_seat():
    r = evaluate(new_agent(), OrigamiEnv("sea_x3"), n_games=5, seed=0)
    assert r["wins"] + r["losses"] + r["draws"] == 5
    r = evaluate(new_agent(), OrigamiEnv("sea_x3", opponent=new_agent()), n_games=5, seed=0)
    assert r["wins"] + r["losses"] + r["draws"] == 5
