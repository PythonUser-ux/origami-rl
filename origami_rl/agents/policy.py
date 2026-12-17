"""The policy network, the agent's "brain".

It reads an observation and gives a probability to each action on the menu.
Illegal actions (mask = 0) always get probability 0.
"""

import torch
from torch import nn

INPUT_SCALE = 10.0  # divide every input by this, so the numbers stay small (mostly 0..5)
# The ARCHITECTURE is a list of layers, each written as a short text:
#   "dense:128"   a Dense (fully connected) layer of 128 neurons
#   "relu", "leakyrelu", "tanh", "sigmoid", "gelu"   activation functions
#   "dropout:0.2" Dropout (switches off 20% of the numbers while learning)
#   "layernorm"   LayerNorm (rescales the numbers: average 0, spread 1)
# The input (what the AI sees) and the output layer (one score per action) are always
# there, so they are not in the list. Texts, not objects: easy to save in JSON and to
# type on the command line.
DEFAULT_HIDDEN = ("dense:128", "relu", "dense:128", "relu")  # every AI's, at first
LAYER_TYPES = ["dense", "relu", "leakyrelu", "tanh", "sigmoid", "gelu", "dropout", "layernorm"]
ACTIVATIONS = {"relu": nn.ReLU, "leakyrelu": nn.LeakyReLU, "tanh": nn.Tanh,
               "sigmoid": nn.Sigmoid, "gelu": nn.GELU}
DENSE_SIZES = [8, 16, 32, 64, 128, 256, 512]
DROPOUT_RATES = [0.1, 0.2, 0.3, 0.5]


def normalize(spec) -> tuple:
    """Any way of writing an architecture -> the list of layer texts.
    Numbers are the old way: (128, 128) = Dense 128 + ReLU, twice."""
    layers = []
    for layer in spec:
        if isinstance(layer, int) or str(layer).isdigit():
            layers += [f"dense:{int(layer)}", "relu"]
        else:
            kind, _, value = str(layer).lower().partition(":")
            if kind not in LAYER_TYPES:
                raise ValueError(f"unknown layer {layer!r} (known: {', '.join(LAYER_TYPES)})")
            if kind == "dense":
                layers.append(f"dense:{int(value or 128)}")
            elif kind == "dropout":
                layers.append(f"dropout:{float(value or 0.2):g}")
            else:
                layers.append(kind)
    return tuple(layers)


def layer_kind(layer: str) -> str:
    return layer.partition(":")[0]


def layer_value(layer: str) -> float:
    return float(layer.partition(":")[2])


def sizes(obs_size: int, num_actions: int, spec=DEFAULT_HIDDEN) -> list[int]:
    """The width of the numbers after the input and after every Dense layer (and output)."""
    return [obs_size] + [int(layer_value(l)) for l in normalize(spec)
                         if layer_kind(l) == "dense"] + [num_actions]


def count_weights(obs_size: int, num_actions: int, spec=DEFAULT_HIDDEN) -> int:
    """How many numbers the network learns. A Dense layer from A to B numbers has A*B
    weights (one per connection) plus B biases (one per neuron); a LayerNorm has 2
    per number (a scale and a shift); activations and Dropout learn nothing."""
    total, width = 0, obs_size
    for layer in normalize(spec):
        if layer_kind(layer) == "dense":
            new = int(layer_value(layer))
            total, width = total + (width + 1) * new, new
        elif layer_kind(layer) == "layernorm":
            total += 2 * width
    return total + (width + 1) * num_actions


def build_layers(obs_size: int, num_actions: int, spec=DEFAULT_HIDDEN) -> list[nn.Module]:
    steps, width = [], obs_size
    for layer in normalize(spec):
        kind = layer_kind(layer)
        if kind == "dense":
            new = int(layer_value(layer))
            steps.append(nn.Linear(width, new))  # the previous numbers -> `new` new ones
            width = new
        elif kind == "dropout":
            steps.append(nn.Dropout(layer_value(layer)))
        elif kind == "layernorm":
            steps.append(nn.LayerNorm(width))
        else:
            steps.append(ACTIVATIONS[kind]())
    steps.append(nn.Linear(width, num_actions))  # last layer: one score per action
    return steps


class PolicyNetwork(nn.Module):
    """observation -> hidden layers -> one score per action -> probabilities.

    `hidden` is the ARCHITECTURE, a list of layers (see above). The default, Dense 128,
    ReLU, Dense 128, ReLU, gives exactly the layers the first AIs had, so their saved
    files still load."""

    def __init__(self, obs_size: int, num_actions: int, hidden=DEFAULT_HIDDEN):
        super().__init__()
        self.hidden = normalize(hidden)
        self.layers = nn.Sequential(*build_layers(obs_size, num_actions, self.hidden))

    def masked_scores(self, observation: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        """One score per action; illegal actions get minus infinity."""
        scores = self.layers(observation / INPUT_SCALE)  # make the inputs small first
        return scores.masked_fill(action_mask == 0, float("-inf"))

    def forward(self, observation: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        """Return one probability per action. Illegal actions get exactly 0."""
        return torch.softmax(self.masked_scores(observation, action_mask), dim=-1)

    def log_probabilities(self, observation: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        """log(probability) per action, computed safely (used for learning).

        Taking log(softmax(...)) in two steps breaks when a probability is so tiny
        that the computer rounds it to 0: log(0) = -infinity, and learning turns
        into NaN ("not a number"). log_softmax does both steps at once, safely.
        """
        return torch.log_softmax(self.masked_scores(observation, action_mask), dim=-1)
