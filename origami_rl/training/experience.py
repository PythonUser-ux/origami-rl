"""Part 3: collecting experience.

Play one whole game and write down, for every move the agent made:
what it saw, which moves were legal, and which move it chose.
At the end, write down how the game finished (the final reward).
"""

from dataclasses import dataclass, field

import numpy as np

from origami_rl.agents.base import Agent
from origami_rl.env.origami_env import OrigamiEnv


@dataclass
class Episode:
    """The record of one game, from the agent's point of view."""

    observations: list[np.ndarray] = field(default_factory=list)  # what it saw, move by move
    masks: list[np.ndarray] = field(default_factory=list)         # legal moves, move by move
    actions: list[int] = field(default_factory=list)              # what it chose, move by move
    final_reward: float = 0.0                                     # +1 win, -1 loss, 0 otherwise
    margin: int = 0               # points: mine minus the best opponent's, at the end


def play_episode(env: OrigamiEnv, agent: Agent, rng: np.random.Generator,
                 seed: int | None = None) -> Episode:
    """Play one full game and return its record."""
    episode = Episode()
    obs, info = env.reset(seed=seed)
    terminated = truncated = False
    while not (terminated or truncated):
        action = agent.act(obs, info["action_mask"], rng)
        # Write down the situation and the choice BEFORE the move happens.
        episode.observations.append(obs)
        episode.masks.append(info["action_mask"])
        episode.actions.append(action)
        obs, reward, terminated, truncated, info = env.step(action)
    episode.final_reward = reward  # only the last reward can be non-zero
    episode.margin = env.point_margin()
    return episode
