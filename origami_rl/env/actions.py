"""Give every possible small decision a fixed number, for any deck.

The agent can only choose numbers. This file is the "menu" between those
numbers and the engine's action objects. The menu is built from the deck's
card types, so the same code works for any deck.
"""

import numpy as np

from origami_rl.engine.cards import (
    CHARACTER, CHARACTER_NAMES, FAMILY_KEYS, POLAR, RICE_PAPER, Card, deck_contents,
    has_objectives,
)
from origami_rl.engine.objectives import NUM_OBJECTIVES
from origami_rl.engine.rules import (
    MAX_PICK_INDEX, Action, ChoosePlayer, ClaimObjective, CopyEffect, Discard, FishDraw, Give, MoveTo, Pass,
    Pay, Pick, Place, PlaceBottom, PlayCard, PlayDiscard, StartDraw, Take, TakeTopDiscard,
    UseEffect, UseSpecial, legal_actions,
)
from origami_rl.engine.state import MAX_PLAYERS, GameState


# The deck name of the "general" layout (an AI for many conditions, see training/lab.py
# Mixed): every family, every Character and the Objectives. A general AI's moves and
# inputs are laid out for this deck, whatever game it plays: the cards a game does not
# have are simply never there (zero inputs, moves never legal).
UNIVERSAL_VARIANT = ("families:" + ",".join(f"{key}=1" for key in FAMILY_KEYS)
                     + "+chars:" + ",".join(CHARACTER_NAMES) + "+obj")


def card_types(variant: str) -> list[Card]:
    """The different cards of a deck, in a fixed order (plus Rice Paper with Polar cards)."""
    cards = [card for card, _ in deck_contents(variant)]
    if any(card.family == POLAR for card in cards):
        cards.append(RICE_PAPER)
    return cards


def has_characters(variant: str) -> bool:
    return any(card.family == CHARACTER for card, _ in deck_contents(variant))


class ActionTable:
    """The menu: position in `self.actions` = the action's number.

    First the actions that do not name a card (FIXED of them):
        StartDraw, Pass, UseSpecial(left/right), Place(left/right), PlaceBottom(left/right),
        UseEffect, MoveTo(4 ways), ChoosePlayer(1..4 seats away),
        Pick(seat offset 0-4, collection, position 0-15)  = 160 of these
    then 6 per card type: PlayCard, Take, Pay, Discard, Give, CopyEffect.
    Razza-only deck: FIXED + 6 x 1.  3 x Sea deck: FIXED + 6 x 8.
    With Characters, 3 more at the end: PlayDiscard (Geisha), FishDraw (Pescatore),
    TakeTopDiscard (Mercante). Decks without Characters keep the same menu as before.
    With the Objectives expansion ("+obj"), 10 more at the very end: ClaimObjective(0..9).
    """

    def __init__(self, variant: str):
        cards = card_types(variant)
        self.actions: list[Action] = (
            [StartDraw(), Pass(), UseSpecial(0), UseSpecial(1), Place(0), Place(1),
             PlaceBottom(0), PlaceBottom(1), UseEffect()]
            + [MoveTo(c, b) for c in (0, 1) for b in (False, True)]
            + [ChoosePlayer(k) for k in range(1, MAX_PLAYERS)]
            + [Pick(o, c, i) for o in range(MAX_PLAYERS) for c in (0, 1)
               for i in range(MAX_PICK_INDEX)]
            + [PlayCard(c) for c in cards]
            + [Take(c) for c in cards]
            + [Pay(c) for c in cards]
            + [Discard(c) for c in cards]
            + [Give(c) for c in cards]
            + [CopyEffect(c) for c in cards]
            + ([PlayDiscard(), FishDraw(), TakeTopDiscard()] if has_characters(variant) else [])
            + ([ClaimObjective(i) for i in range(NUM_OBJECTIVES)]
               if has_objectives(variant) else [])
        )
        self._number = {action: n for n, action in enumerate(self.actions)}
        # Two tables with the same menu give the same numbers: a player at a table may
        # bring its own table (a general AI at a one-deck table, or the other way round)
        self.signature = hash(tuple(self.actions))

    def __len__(self) -> int:
        return len(self.actions)

    def encode(self, action: Action) -> int:
        """Game action -> number."""
        return self._number[action]

    def decode(self, number: int) -> Action:
        """Number -> game action."""
        return self.actions[number]

    def mask(self, state: GameState) -> np.ndarray:
        """1 for every number that is legal right now, 0 for the rest."""
        mask = np.zeros(len(self), dtype=np.int8)
        for action in legal_actions(state):
            mask[self.encode(action)] = 1
        return mask
