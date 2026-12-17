"""Part 4b: learning rules with a CRITIC (actor-critic and PPO).

REINFORCE gives every move of a game the same credit: the game's result. A good move in
a lost game is punished, a blunder in a won game rewarded; that only evens out over
very many games.

The CRITIC is a second, small network. For any position it learns to estimate how the
game will end from there (about +1 = surely won, -1 = surely lost). Each move is then
judged by how much it changed that estimate: from 0.1 to 0.4 is a good move, even if the
game was lost in the end. Much less noisy, so the same games teach more.

The critic is used only while learning. The AI itself (the "actor", the PolicyNetwork)
stays exactly as with REINFORCE: same files, same game, same web version. The critic is
kept in <id>.last.pt with the optimizer, to continue a training later.

Actor-critic: one learning step per batch, like REINFORCE.
PPO ("proximal policy optimisation"): learns PPO_EPOCHS times from each batch, in
PPO_MINIBATCHES pieces, but never lets a move's probability change by more than
PPO_CLIP (20%) from what it was when the games were played: many small safe steps.
"""

import numpy as np
import torch
from torch import nn

from origami_rl.agents.policy import DEFAULT_HIDDEN, INPUT_SCALE, PolicyNetwork, build_layers
from origami_rl.training.experience import Episode
from origami_rl.training.reinforce import batch, entropy, normalised

GAE_LAMBDA = 0.95     # how far ahead a move's credit looks (1 = the whole game, as REINFORCE)
PPO_EPOCHS = 4        # passes over each batch
PPO_MINIBATCHES = 4   # ...each in this many pieces
PPO_CLIP = 0.2        # a move's probability may change by at most 20% per batch
MAX_GRAD = 1.0        # no single step may be bigger than this (keeps a bad batch harmless)


class Critic(nn.Module):
    """observation -> the same hidden layers as the AI -> one number: the expected result."""

    def __init__(self, obs_size: int, hidden=DEFAULT_HIDDEN):
        super().__init__()
        self.layers = nn.Sequential(*build_layers(obs_size, 1, hidden))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.layers(observations / INPUT_SCALE).squeeze(-1)


def advantages_and_targets(critic: Critic, episodes: list[Episode],
                           observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For every move: its ADVANTAGE (how much better things went than the critic
    expected) and the critic's TARGET (what it should have said).

    Only the last move of a game has a reward, so the "surprise" after a move is the
    change of the critic's estimate: value(next position) - value(this one), and at the
    end: result - value. A move's advantage adds the surprises that follow it, each
    worth GAE_LAMBDA times the one before ("generalised advantage estimation")."""
    with torch.no_grad():
        values = critic(observations).numpy()
    advantages = np.zeros(len(values), dtype=np.float32)
    start = 0
    for ep in episodes:
        end = start + len(ep.actions)
        running = 0.0
        for i in reversed(range(start, end)):
            after = ep.final_reward if i == end - 1 else values[i + 1]
            running = (after - values[i]) + GAE_LAMBDA * running
            advantages[i] = running
        start = end
    advantages = torch.as_tensor(advantages)
    return advantages, advantages + torch.as_tensor(values)


def _step(optimizer, loss, parameters) -> None:
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(parameters, MAX_GRAD)
    optimizer.step()


def actor_critic_update(network: PolicyNetwork, optimizer, critic: Critic, critic_optimizer,
                        episodes: list[Episode], normalise: bool = False,
                        entropy_bonus: float = 0.0) -> float:
    """One learning step for the AI and one for the critic. Returns the AI's loss."""
    observations, masks, actions = batch(episodes)
    advantages, targets = advantages_and_targets(critic, episodes, observations)
    if normalise:
        advantages = normalised(advantages)
    all_log_probs = network.log_probabilities(observations, masks)
    log_probs = all_log_probs[torch.arange(len(actions)), actions]
    loss = -(log_probs * advantages).mean()
    if entropy_bonus:
        loss = loss - entropy_bonus * entropy(all_log_probs, masks).mean()
    _step(optimizer, loss, network.parameters())
    critic_loss = ((critic(observations) - targets) ** 2).mean()
    _step(critic_optimizer, critic_loss, critic.parameters())
    return loss.item()


def ppo_update(network: PolicyNetwork, optimizer, critic: Critic, critic_optimizer,
               episodes: list[Episode], normalise: bool = False,
               entropy_bonus: float = 0.0) -> float:
    """PPO_EPOCHS passes over the batch, in PPO_MINIBATCHES pieces each. Returns the
    AI's loss in the last piece."""
    observations, masks, actions = batch(episodes)
    advantages, targets = advantages_and_targets(critic, episodes, observations)
    if normalise:
        advantages = normalised(advantages)
    with torch.no_grad():   # how likely each move was when the games were played
        old = network.log_probabilities(observations, masks)[torch.arange(len(actions)),
                                                             actions]
    size = max(1, len(actions) // PPO_MINIBATCHES)
    loss = torch.tensor(0.0)
    for _ in range(PPO_EPOCHS):
        order = torch.randperm(len(actions))   # (torch's seed is the run's: same every time)
        for start in range(0, len(actions), size):
            part = order[start:start + size]
            all_log_probs = network.log_probabilities(observations[part], masks[part])
            log_probs = all_log_probs[torch.arange(len(part)), actions[part]]
            ratio = torch.exp(log_probs - old[part])  # now / then, for each chosen move
            gain = advantages[part]
            # the smaller of: the plain gain, and the gain with the change capped at ±20%
            clipped = torch.clamp(ratio, 1 - PPO_CLIP, 1 + PPO_CLIP)
            loss = -torch.min(ratio * gain, clipped * gain).mean()
            if entropy_bonus:
                loss = loss - entropy_bonus * entropy(all_log_probs, masks[part]).mean()
            _step(optimizer, loss, network.parameters())
            critic_loss = ((critic(observations[part]) - targets[part]) ** 2).mean()
            _step(critic_optimizer, critic_loss, critic.parameters())
    return loss.item()
