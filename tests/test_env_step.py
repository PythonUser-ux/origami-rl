"""Tests for OrigamiEnv.step()."""

import numpy as np
import pytest

from origami_rl.env.origami_env import AGENT, OrigamiEnv


def random_legal_action(info, rng) -> int:
    return int(rng.choice(np.flatnonzero(info["action_mask"])))


def test_step_returns_five_things():
    env = OrigamiEnv("sea_x3")
    _, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(random_legal_action(info, np.random.default_rng(0)))
    assert env.observation_space.contains(obs)
    assert reward == 0.0 and not terminated and not truncated
    assert "action_mask" in info


def test_after_step_it_is_the_agents_turn_again():
    env = OrigamiEnv("sea_x3")
    _, info = env.reset(seed=0)
    env.step(random_legal_action(info, np.random.default_rng(0)))
    assert env.state.current_player == AGENT


def test_illegal_action_is_rejected():
    env = OrigamiEnv("sea_x3")
    _, info = env.reset(seed=0)
    illegal = int(np.flatnonzero(info["action_mask"] == 0)[0])
    with pytest.raises(ValueError):
        env.step(illegal)


def test_step_before_reset_is_rejected():
    with pytest.raises(RuntimeError):
        OrigamiEnv().step(0)


@pytest.mark.parametrize("variant", ["razza_only", "sea_x3"])
def test_whole_games_end_with_a_reward_of_minus_one_zero_or_one(variant):
    env = OrigamiEnv(variant)
    rng = np.random.default_rng(0)
    for seed in range(15):
        _, info = env.reset(seed=seed)
        rewards, terminated, truncated = [], False, False
        while not (terminated or truncated):
            _, reward, terminated, truncated, info = env.step(random_legal_action(info, rng))
            rewards.append(reward)
        assert terminated and not truncated
        assert all(r == 0.0 for r in rewards[:-1])
        assert rewards[-1] in (-1.0, 0.0, 1.0)


def test_truncation_cuts_long_games():
    env = OrigamiEnv("sea_x3", max_agent_decisions=3)
    _, info = env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(3):
        _, reward, terminated, truncated, info = env.step(random_legal_action(info, rng))
    assert truncated and not terminated and reward == 0.0
