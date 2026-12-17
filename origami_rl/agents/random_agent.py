"""The simplest possible player: picks a random legal action."""

import numpy as np


class RandomAgent:
    """Ignores the observation and picks any legal action, all equally likely.

    It is the first opponent the learning agent trains against, and the
    baseline to beat: an agent that can't beat random play has learned nothing.
    """

    def act(self, observation: np.ndarray, action_mask: np.ndarray,
            rng: np.random.Generator) -> int:
        legal = np.flatnonzero(action_mask)  # positions of the 1s
        return int(rng.choice(legal))
