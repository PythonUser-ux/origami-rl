"""A simple hand-written strategy: always do the "biggest" thing, never plan ahead."""

import numpy as np

from origami_rl.engine.rules import (
    ChoosePlayer, ClaimObjective, CopyEffect, Discard, Give, MoveTo, Pass, Pay, Pick, Place,
    PlaceBottom,
    PlayCard, StartDraw, Take, UseEffect, UseSpecial,
)
from origami_rl.env.actions import ActionTable


class GreedyAgent:
    """Gives every legal action a score and picks the highest:

      Special Action        100   (play a card AND get something extra)
      play a card           50 + its points   (more points first)
      use / copy an effect  40    (effects are usually good for you)
      take a card           20 + its points
      draw (start)          10
      pay with a card       30 - its points   (pay with the least valuable cards)
      discard / give a card 30 - its points
      place on a collection 1 (left) / 0.5 (right) / 0.4 (under, Serpente)
      pick, move, choose    1     (the first option)
      claim an Objective    200 + its points   (always, the most valuable first)
      pass                  0     (only when nothing else is possible)
    It is a second baseline: a "reasonable beginner".
    """

    def __init__(self, variant: str = "razza_only"):
        self.table = ActionTable(variant)

    def value(self, action) -> float:
        if isinstance(action, ClaimObjective):   # Objectives expansion: points for sure
            from origami_rl.engine.objectives import OBJECTIVES
            return 200 + OBJECTIVES[action.objective].points
        if isinstance(action, UseSpecial):
            return 100
        if isinstance(action, PlayCard):
            return 50 + action.card.points
        if isinstance(action, Take):
            return 20 + action.card.points
        if isinstance(action, StartDraw):
            return 10
        if isinstance(action, (UseEffect, CopyEffect)):
            return 40
        if isinstance(action, (Pay, Discard, Give)):
            return 30 - action.card.points
        if isinstance(action, Place):
            return 1 - 0.5 * action.collection
        if isinstance(action, PlaceBottom):
            return 0.4
        if isinstance(action, (Pick, MoveTo, ChoosePlayer)):
            return 1
        return 0  # Pass

    def act(self, observation: np.ndarray, action_mask: np.ndarray,
            rng: np.random.Generator) -> int:
        legal = np.flatnonzero(action_mask)
        return int(max(legal, key=lambda n: self.value(self.table.decode(int(n)))))
