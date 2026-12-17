"""Tests for OrigamiEnv.reset()."""

import numpy as np

from origami_rl.env.origami_env import AGENT, OrigamiEnv


def test_reset_returns_an_observation_and_a_mask():
    env = OrigamiEnv("sea_x3")
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info["action_mask"].shape == (258,)


def test_after_reset_the_agent_has_a_real_choice():
    env = OrigamiEnv("sea_x3")
    for seed in range(20):
        _, info = env.reset(seed=seed)
        assert env.state.current_player == AGENT
        assert info["action_mask"].sum() >= 2  # forced moves are played automatically


def test_same_seed_same_game():
    a, b = OrigamiEnv("sea_x3"), OrigamiEnv("sea_x3")
    obs_a, _ = a.reset(seed=123)
    obs_b, _ = b.reset(seed=123)
    assert np.array_equal(obs_a, obs_b)
    assert a.state.deck == b.state.deck


def test_sometimes_the_opponent_moves_first():
    env = OrigamiEnv("sea_x3")
    starts = [env.state.starting_player == AGENT for seed in range(40) if env.reset(seed=seed)]
    assert any(starts) and not all(starts)
