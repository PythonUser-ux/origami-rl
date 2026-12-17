"""Measure how well an agent plays: let it play many games and count the results."""

import numpy as np

from origami_rl.agents.base import Agent
from origami_rl.env.origami_env import OrigamiEnv


def evaluate(agent: Agent, env: OrigamiEnv, n_games: int = 1000, seed: int = 0) -> dict:
    """Play `n_games` full games of `agent` (seat 0) against env's opponent.

    Game i uses reset seed `seed + i`, so the same call always gives the same result.
    """
    rng = np.random.default_rng(seed)  # the agent's own dice
    results = {"wins": 0, "losses": 0, "draws": 0, "truncated": 0}

    for i in range(n_games):
        obs, info = env.reset(seed=seed + i)
        terminated = truncated = False
        while not (terminated or truncated):
            action = agent.act(obs, info["action_mask"], rng)
            obs, reward, terminated, truncated, info = env.step(action)

        if truncated:
            results["truncated"] += 1
        elif reward > 0:
            results["wins"] += 1
        elif reward < 0:
            results["losses"] += 1
        else:
            results["draws"] += 1

    results["games"] = n_games
    results["win_rate"] = results["wins"] / n_games
    return results
