"""Part 4: the learning rule (an algorithm called REINFORCE).

The idea in one sentence: moves made in games that went BETTER than usual
become more likely; moves made in games that went WORSE become less likely.

Two optional extras (Lab: "Learning rule"), used by actor_critic.py too:
- normalise: divide the advantages by how spread out they are, so every update is a
  similar size however alike or different the games of the batch were;
- entropy bonus: a small reward for keeping some variety in its choices, so it keeps
  trying other moves instead of settling on one way of playing too early.
"""

import numpy as np
import torch

from origami_rl.agents.policy import PolicyNetwork
from origami_rl.training.experience import Episode


def normalised(advantages: torch.Tensor) -> torch.Tensor:
    """Average 0, spread 1 (unless they are all the same: then just 0)."""
    if len(advantages) < 2:
        return advantages - advantages.mean()
    return (advantages - advantages.mean()) / (advantages.std() + 1e-8)


def entropy(all_log_probs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """How varied each move's choice is: -sum(p * log p) over the LEGAL actions.
    0 = always the same action; bigger = spread over more of them. One per move.
    (Illegal actions have log p = -infinity; they are left out before multiplying,
    else 0 * -infinity = NaN would spoil the learning.)"""
    safe = all_log_probs.masked_fill(masks == 0, 0.0)
    return -(safe.exp() * safe).masked_fill(masks == 0, 0.0).sum(dim=-1)


def batch(episodes: list[Episode]):
    """Every move of every game in one batch: observations, masks, actions."""
    observations = torch.as_tensor(np.array([o for ep in episodes for o in ep.observations]))
    masks = torch.as_tensor(np.array([m for ep in episodes for m in ep.masks]))
    actions = torch.as_tensor([a for ep in episodes for a in ep.actions])
    return observations, masks, actions


def reinforce_update(network: PolicyNetwork, optimizer: torch.optim.Optimizer,
                     episodes: list[Episode], normalise: bool = False,
                     entropy_bonus: float = 0.0) -> float:
    """Turn the network's knobs once, using a batch of finished games. Returns the loss."""
    # 1. Put every move of every game into one big batch.
    observations, masks, actions = batch(episodes)

    # 2. Score each move: how did ITS game go compared with an average game?
    #    Every move in a game gets that game's final reward (we can't tell which move mattered).
    rewards = [ep.final_reward for ep in episodes]
    baseline = float(np.mean(rewards))  # "an average game" in this batch
    advantages = torch.as_tensor(
        [ep.final_reward - baseline for ep in episodes for _ in ep.actions],
        dtype=torch.float32,
    )
    if normalise:
        advantages = normalised(advantages)

    # 3. How likely was each chosen move, according to the network right now?
    #    (as log-probabilities: one row per move, one column per action)
    all_log_probs = network.log_probabilities(observations, masks)
    log_probs = all_log_probs[torch.arange(len(actions)), actions]  # the chosen move's value

    # 4. The "loss": a number that gets SMALLER when better-than-average moves get more likely.
    loss = -(log_probs * advantages).mean()
    if entropy_bonus:   # ...and, a little, when the choices stay varied
        loss = loss - entropy_bonus * entropy(all_log_probs, masks).mean()

    # 5. Turn the knobs a little in the direction that makes the loss smaller.
    optimizer.zero_grad()   # forget the previous update's directions
    loss.backward()         # work out, for every knob, which way to turn it
    optimizer.step()        # turn every knob a small amount that way
    return loss.item()
