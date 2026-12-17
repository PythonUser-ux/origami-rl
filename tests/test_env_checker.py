"""Gymnasium's official checker, plus evaluation of simple agents."""

import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from origami_rl.agents.random_agent import RandomAgent
from origami_rl.env.origami_env import OrigamiEnv
from origami_rl.evaluate import evaluate


class ReplaceIllegalActions(gym.Wrapper):
    """Test-only helper: the official checker picks actions at random WITHOUT
    looking at the mask. Our environment rejects illegal actions on purpose,
    so for the checker we swap an illegal action for the first legal one."""

    def step(self, action):
        env = self.env.unwrapped
        mask = env.table.mask(env.state)
        if mask[action] == 0:
            action = int(np.flatnonzero(mask)[0])
        return self.env.step(action)


@pytest.mark.parametrize("variant", ["razza_only", "sea_x3"])
def test_gymnasium_official_checker(variant):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*different from the unwrapped.*")
        check_env(ReplaceIllegalActions(OrigamiEnv(variant)), skip_render_check=True)


def test_evaluate_counts_every_game():
    r = evaluate(RandomAgent(), OrigamiEnv("sea_x3"), n_games=20, seed=0)
    assert r["wins"] + r["losses"] + r["draws"] + r["truncated"] == 20
    assert r["truncated"] == 0


def test_evaluate_is_repeatable():
    a = evaluate(RandomAgent(), OrigamiEnv("sea_x3"), n_games=10, seed=7)
    b = evaluate(RandomAgent(), OrigamiEnv("sea_x3"), n_games=10, seed=7)
    assert a == b
