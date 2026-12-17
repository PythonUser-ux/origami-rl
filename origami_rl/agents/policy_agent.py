"""Training step 2: a player that chooses moves with a PolicyNetwork."""

import numpy as np
import torch

from origami_rl.agents.policy import PolicyNetwork


class PolicyAgent:
    """Follows the Agent protocol (agents/base.py), so it fits any seat:
    the agent's seat in training, or the opponent's seat (self-play, later).

    explore=True  -> pick a move at random, following the network's probabilities
                     (used while training, so the agent keeps trying things)
    explore=False -> always pick the most likely move
                     (used when we just want to see how good it is)
    """

    def __init__(self, network: PolicyNetwork, explore: bool = True, observer=None,
                 table=None):
        self.network = network
        self.explore = explore
        # The menu its numbers mean (the one it was trained with). None: the table's own.
        self.table = table
        # How this AI looks at the game (the one it was trained with). None: the
        # table's own. A saved AI brings its own, so AIs with and without the memory
        # of seen cards can sit at the same table.
        self.observer = observer

    def probabilities(self, observation: np.ndarray, action_mask: np.ndarray) -> np.ndarray:
        """Ask the network for one probability per action."""
        with torch.no_grad():  # only using the network, not training it: skip the bookkeeping
            probs = self.network(torch.as_tensor(observation), torch.as_tensor(action_mask))
        probs = probs.double().numpy()  # tensor -> numpy array, with extra precision
        return probs / probs.sum()      # make the sum exactly 1 despite rounding

    def act(self, observation: np.ndarray, action_mask: np.ndarray,
            rng: np.random.Generator) -> int:
        probs = self.probabilities(observation, action_mask)
        if self.explore:
            return int(rng.choice(len(probs), p=probs))  # weighted random pick
        return int(np.argmax(probs))                      # position of the biggest
