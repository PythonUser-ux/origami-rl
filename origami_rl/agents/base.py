"""What every player (agent) must look like, so they can all be swapped freely."""

from typing import Protocol

import numpy as np


class Agent(Protocol):
    """Anything with this `act` method can play Origami: random, hand-written or learned."""

    def act(
        self,
        observation: np.ndarray,      # what this player sees (step 4)
        action_mask: np.ndarray,      # which action numbers are legal (step 3)
        rng: np.random.Generator,     # dice to use, so games stay repeatable
    ) -> int:
        """Return the number of the chosen action. It must be legal in action_mask."""
        ...
