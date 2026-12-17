"""Turn the game into a list of numbers, as seen by ONE player, for any deck.

Only information that player may see goes in (RULES.md §6): the opponent's hand
and the deck order are never included, only their sizes. With memory=True it also
gets the cards it SAW go into each opponent's hand (state.known, kept by the engine).

Cards are described by COUNTING each card type ("2 Razza, 1 Balena, ..."),
so the agent knows which cards are where, not just how many.
"""

import numpy as np

from origami_rl.engine.cards import (
    CHARACTER_NAMES, FAMILY_KEYS, Card, deck_families, has_objectives, without_objectives,
)
from origami_rl.engine.objectives import OBJECTIVES
from origami_rl.engine.rules import objectives_met, payment_range, score
from origami_rl.engine.state import (
    CHARACTER_DECISION_KINDS, DECISION_KINDS, MAX_PLAYERS, MIN_PLAYERS,
    OBJECTIVE_DECISION_KINDS, GameState, PAY, PLACE,
)
from origami_rl.env.actions import UNIVERSAL_VARIANT, card_types, has_characters

MAX_PAY_SHOWN = 20  # Geisha rosso removes the upper payment limit: show it as 20


class Observer:
    """Builds observations for one deck and one number of players.
    `names` says what every position means.

    The other players are described in seat order, starting from the player on
    your left: "opponent 1" is always the next player, whoever you are. So the
    same network can sit in any seat.
    """

    def __init__(self, variant: str, num_players: int = 2, memory: bool = False,
                 universal: bool = False):
        """memory=True: also what I have SEEN go into each opponent's hand and is still
        there (state.known, kept by the engine). Without it the AI only knows how many
        cards they hold. It adds (players - 1) x card types numbers at the end.
        universal=True: the general layout, the same for every game (`variant` and
        `num_players` are then ignored): every card of every family and Character, the
        Objectives, MAX_PLAYERS seats (the empty ones are zeros) and, at the end, what
        game this is (players, the families and their copies, Characters, Objectives)."""
        self.memory = memory
        self.universal = universal
        if universal:
            variant, num_players = UNIVERSAL_VARIANT, MAX_PLAYERS
        self.cards = card_types(variant)
        self._position = {card: i for i, card in enumerate(self.cards)}  # card -> its index
        self.num_players = num_players   # the seats described (universal: all of them)
        self._game_numbers: dict = {}    # universal: (variant, players) -> those numbers
        k = [c.name for c in self.cards]
        others = ["opponent"] if num_players == 2 else [
            f"opponent {i}" for i in range(1, num_players)]
        names = []
        names += [f"my hand: {n}" for n in k]
        names += [f"{who} hand size" for who in others]
        names += [f"draw line: {n}" for n in k]
        names += [f"discard pile: {n}" for n in k]
        names += ["deck size"]
        names += [f"set aside: {n}" for n in k]      # cards in an effect's pool (Volpe, Gazza)
        names += ["rice paper deck size"]
        self.characters = has_characters(variant)
        if self.characters:  # only decks with Characters get these numbers
            names += [f"in the middle: {n}" for n in k]
        for who in ["my"] + others:
            for side in ("left", "right"):
                names += [f"{who} {side} collection size"]
                names += [f"{who} {side} top is {n}" for n in k]
                names += [f"{who} {side} contains {n}" for n in k]
        names += ["my score"] + [f"{who} score" for who in others]
        names += ["deck run-outs so far", "end triggered", "turns left", "I am the starting player"]
        self.objectives = has_objectives(variant)
        if self.objectives:  # only games with the Objectives expansion get these numbers
            keys = [o.key for o in OBJECTIVES]
            names += [f"objective on the table: {key}" for key in keys]
            names += [f"objective I meet now: {key}" for key in keys]
            names += [f"{who} took objective {key}" for who in ["I"] + others for key in keys]
        self.kinds = (DECISION_KINDS + (CHARACTER_DECISION_KINDS if self.characters else [])
                      + (OBJECTIVE_DECISION_KINDS if self.objectives else []))
        names += [f"deciding: {kind}" for kind in self.kinds]
        names += [f"card in focus: {n}" for n in k]
        names += ["only this family", "discount", "optional", "draw budget",
                  "paid so far", "must pay at least", "may pay at most"]
        if memory:
            names += [f"{who} surely has: {n}" for who in others for n in k]
        if universal:
            names += [f"game: {n} players" for n in range(MIN_PLAYERS, MAX_PLAYERS + 1)]
            names += [f"game: {key} copies" for key in FAMILY_KEYS]
            names += [f"game: Character {name}" for name in CHARACTER_NAMES]
            names += ["game: Objectives"]
        self.names = names
        self.size = len(names)

    def _counts(self, cards: list[Card]) -> list[int]:
        """How many of each card type. One pass over the cards, finding each card's
        position with a dictionary (much faster than comparing every pair of cards)."""
        counts = [0] * len(self.cards)
        for card in cards:
            counts[self._position[card]] += 1
        return counts

    def _one_hot(self, card: Card | None) -> list[int]:
        values = [0] * len(self.cards)
        if card is not None:
            values[self._position[card]] = 1
        return values

    def observe(self, state: GameState, me: int) -> np.ndarray:
        """The game as player `me` sees it."""
        if state.num_players != self.num_players and not (
                self.universal and state.num_players <= self.num_players):
            raise ValueError(f"this Observer is for {self.num_players} players, "
                             f"the game has {state.num_players}")
        mine = state.players[me]
        # the other players, clockwise from my left
        others = [state.players[(me + i) % state.num_players] for i in range(1, state.num_players)]
        empty = self.num_players - state.num_players   # seats nobody sits in (universal)
        end_triggered = state.turns_left is not None
        n_cards = len(self.cards)

        values = []
        values += self._counts(mine.hand)
        values += [len(p.hand) for p in others]    # only HOW MANY: their cards stay hidden
        values += [0] * empty
        values += self._counts(state.draw_line)
        values += self._counts(state.discard)      # the discard pile is public (§7)
        values += [len(state.deck)]                # only how many: the order stays hidden
        values += self._counts(state.pool)         # set-aside cards (only their decider acts)
        values += [state.rice]
        if self.characters:
            values += self._counts(state.characters)
        for player in [mine] + others:
            for collection in player.collections:
                values += [len(collection)]
                values += self._one_hot(collection[-1] if collection else None)
                values += self._counts(collection)
        values += [0] * (empty * 2 * (1 + 2 * n_cards))
        values += [score(p, state) for p in [mine] + others] + [0] * empty
        values += [min(state.deck_runouts, 2), int(end_triggered),
                   state.turns_left if end_triggered else 0,
                   int(state.starting_player == me)]
        if self.objectives:
            n = len(OBJECTIVES)
            meeting = set(objectives_met(state, me))
            values += [int(i in state.objectives) for i in range(n)]
            values += [int(i in meeting) for i in range(n)]
            for player in [mine] + others:
                values += [int(player.objective == i) for i in range(n)]
            values += [0] * (empty * n)

        # The decision being made right now (only filled in when it is MY decision).
        d = (state.pending[-1] if state.pending and not state.game_over
             and state.decider == me else None)
        values += [int(d is not None and d.kind == kind) for kind in self.kinds]
        focus = None
        if d is not None and d.kind in (PAY, PLACE):
            focus = state.in_play
        elif d is not None:
            focus = d.card
        values += self._one_hot(focus)
        low = high = 0
        if d is not None and d.kind == PAY:
            low, high = payment_range(d.card, d.discount, state)
        values += [
            int(d is not None and d.family is not None),
            d.discount if d else 0,
            int(d is not None and d.optional),
            d.budget if d else 0,
            d.paid if d else 0,
            low,
            min(high, MAX_PAY_SHOWN),
        ]
        if self.memory:  # the cards I have seen go into their hands (and still there)
            for k in range(1, state.num_players):
                seat = (me + k) % state.num_players
                known = state.known[me][seat] if state.known is not None else []
                values += self._counts(known)
            values += [0] * (empty * n_cards)
        if self.universal:
            values += self._game(state.variant, state.num_players)
        return np.array(values, dtype=np.float32)

    def _game(self, variant: str, players: int) -> list[int]:
        """Universal: the numbers saying which game this is (worked out once per game)."""
        key = (variant, players)
        if key not in self._game_numbers:
            copies = deck_families(variant)
            base = without_objectives(variant)
            chars = set(base.split("+chars:")[1].split(",")) if "+chars:" in base else set()
            self._game_numbers[key] = (
                [int(players == n) for n in range(MIN_PLAYERS, MAX_PLAYERS + 1)]
                + [copies.get(key) or (1 if key in copies else 0) for key in FAMILY_KEYS]
                + [int(name in chars) for name in CHARACTER_NAMES]
                + [int(has_objectives(variant))])
        return self._game_numbers[key]
