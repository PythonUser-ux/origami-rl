"""Game state: where every card is, and whatever else is needed to continue a game.

This module only *describes* a game in progress and sets one up (RULES.md §2).
The rules for taking turns live in rules.py.
"""

import random
from dataclasses import dataclass, field

from origami_rl.engine.cards import (
    POLAR, RICE_DECK_SIZE, RICE_PAPER, Card, build_deck, chosen_objectives, has_objectives, objectives_count,
)
from origami_rl.engine.objectives import NUM_OBJECTIVES

# Numbers from RULES.md, named so the code says what they mean.
NUM_PLAYERS = 2       # the default; any number from MIN_PLAYERS to MAX_PLAYERS works
MIN_PLAYERS, MAX_PLAYERS = 2, 6  # the base game has 5 families; Legends allows more
STARTING_FOLDS = 10   # §2: deal until each player has at least this many folds
DRAW_LINE_SIZE = 4    # §2: face-up cards next to the deck

# --- Decisions --------------------------------------------------------------------
# A turn is a short sequence of decisions. The kinds of decision a player can face:
MAIN = "main"                # draw, play an origami, or use a Special Action
DRAW = "draw"                # take one more card from the Draw Line, or stop
CHOOSE_PLAY = "choose_play"  # an effect lets you play an origami: which one? (or pass)
PAY = "pay"                  # pay for the card being played, one card at a time
PLACE = "place"              # put the card being played on a collection
TAKE = "take"                # take 1 card from the Draw Line (a filter says which ones)
DISCARD = "discard"          # discard 1 card from your hand (a filter says which ones)
HAND_LIMIT = "hand_limit"    # end of turn with too many cards: discard one
USE_EFFECT = "use_effect"    # an Instant effect is optional: use it or not?
TAKE_OR_PLAY = "take_or_play"  # Pulcino / Pecora: take 1 card of the family OR play 1
TAKE_POOL = "take_pool"      # Gazza: take 1 of the cards the opponents discarded
DISCARD_POOL = "discard_pool"  # Volpe: discard 1 of the 3 cards just drawn
TAKE_BACK = "take_back"      # Maiale: take back 1 card you paid with
TAKE_DISCARD = "take_discard"  # Tricheco: take any card from the discard pile
GIVE = "give"                # Zebra / Volpe a nove code: choose a card to pass
COPY = "copy"                # Pappagallo / Unicorno: choose an Instant effect to use again
PICK = "pick"                # Piranha / Bradipo: choose an origami in a collection
MOVE_TO = "move_to"          # Piranha: where the chosen origami goes
CHOOSE_PLAYER = "choose_player"  # Volpe artica: swap with which player?
WOLF = "wolf"                # Lupo bianco: discard Rice Paper to draw from the deck?
REPLACE_LINE = "replace_line"  # Nobile giallo: replace 1 Draw Line card before drawing?
OBJECTIVE = "objective"      # Objectives expansion: take an Objective you meet, or pass
AUTO = "auto"                # not a decision: something that happens by itself

# Older names, still used by the Sea-family tests.
TAKE_SEA, DISCARD_SEA = TAKE, DISCARD

DECISION_KINDS = [MAIN, DRAW, CHOOSE_PLAY, PAY, PLACE, TAKE, DISCARD, HAND_LIMIT, USE_EFFECT,
                  TAKE_OR_PLAY, TAKE_POOL, DISCARD_POOL, TAKE_BACK, TAKE_DISCARD, GIVE, COPY,
                  PICK, MOVE_TO, CHOOSE_PLAYER, WOLF]
# Only possible with Characters (the RL observation adds it only for those decks):
CHARACTER_DECISION_KINDS = [REPLACE_LINE]
# Only possible with the Objectives expansion:
OBJECTIVE_DECISION_KINDS = [OBJECTIVE]


@dataclass
class Decision:
    """One step still to do. Only the fields its kind needs are used."""

    kind: str
    player: int | None = None   # who decides (None = the player whose turn it is)
    card: Card | None = None    # PAY/PLACE: the card being played. CHOOSE_PLAY: only this card.
                                # USE_EFFECT/COPY: the card whose effect it is
    family: int | None = None   # only cards of this family (None = any)
    discount: int = 0           # CHOOSE_PLAY/PAY: you may pay up to this many folds less
    optional: bool = False      # may the player pass?
    budget: int = 0             # DRAW: folds still allowed
    paid: int = 0               # PAY: folds paid so far
    count: int = 0              # AUTO: how many. COPY/USE_EFFECT: the collection of the card
    free: bool = False          # CHOOSE_PLAY: play without paying
    exact: bool = False         # DRAW: must take EXACTLY the budget (Ragno)
    source: str = "hand"        # CHOOSE_PLAY: play from the "hand" or from the Draw "line"
    cost: int | None = None     # CHOOSE_PLAY: only cards with exactly this cost
    exclude: str | None = None  # CHOOSE_PLAY: not cards with this name (Grillo)
    rule: str = ""              # extra detail: TAKE filter, AUTO job, PICK scope, follow-up...
    direction: int = 0          # GIVE: +1 = to the left (next player), -1 = to the right
    cards: list = field(default_factory=list)  # paid cards (Maiale, Tricheco), etc.
    # (seat, card name) whose effect asks this, when the game's `cause` may have moved on
    # by the time it is answered (Unicorno asks everyone; their effects come in between)
    cause: tuple | None = field(default=None, compare=False)

@dataclass
class PlayerState:
    """Everything that belongs to one player."""

    hand: list[Card] = field(default_factory=list)
    # Two collections. In each list the LAST card is the one on top.
    collections: list[list[Card]] = field(default_factory=lambda: [[], []])
    # Objectives expansion: the one taken (its number in objectives.OBJECTIVES), and the
    # ones passed on while still met (not offered again until met anew).
    objective: int | None = None
    declined: set = field(default_factory=set)

    def hand_folds(self) -> int:
        """Total folds of the cards in hand."""
        return sum(card.folds for card in self.hand)


@dataclass
class GameState:
    """A whole game at one moment."""

    rng: random.Random          # the game's own random generator (reshuffles later)
    deck: list[Card]            # face down; the LAST card is the top of the deck
    draw_line: list[Card]       # up to 4 face-up cards
    discard: list[Card]         # discard pile (public, RULES.md §7)
    players: list[PlayerState]  # one per seat, in clockwise order (0, 1, 2, ...)
    starting_player: int        # fixed for the whole game
    current_player: int         # whose turn it is
    deck_runouts: int = 0       # how many times the deck has run out (§5)
    turns_left: int | None = None  # None until the end is triggered, then a countdown (§5)
    end_triggered_this_turn: bool = False  # the trigger turn itself is not counted down
    # Steps still to do in this turn, like a to-do list: the LAST one is done first.
    pending: list[Decision] = field(default_factory=lambda: [Decision(MAIN)])
    in_play: Card | None = None  # a card being played: paid for, not placed yet
    in_play_paid: list = field(default_factory=list)  # the cards paid for it
    variant: str = "razza_only"  # which deck (cards.deck_contents)
    rice: int = 0                # Rice Paper cards left in their own deck (Polar family)
    pool: list = field(default_factory=list)   # cards set aside by an effect (Gazza, Volpe)
    gives: list = field(default_factory=list)  # (from, to, card) passes waiting (Zebra)
    picked: tuple | None = None  # (owner, collection, index) chosen by Piranha
    # (seat, card name) whose effect the questions now come from (only for the screens:
    # "because of X's Zebra"); None while nothing is being resolved. No effect on play.
    cause: tuple | None = None
    placed_this_turn: set = field(default_factory=set)  # (player, collection) tops new this turn
    specials_used: set = field(default_factory=set)     # (player, collection) used this turn
    characters: list = field(default_factory=list)  # Characters in the middle of the table
    monk_used: bool = False      # Monaco already helped this turn
    # Farfalla ("look at a player's hand"): the player who may look now. Looking does
    # not change the game, so the engine only notes it; the game window shows the hand
    # (and clears this). The AIs do not use hidden cards, so for them it changes nothing.
    look_request: int | None = None
    # MEMORY of seen cards (only kept when an AI that uses it is playing; else None):
    # known[viewer][owner] = the cards in owner's hand that viewer has SEEN go there
    # (taken from the line or the discard pile, received, shown by a Butterfly...).
    # A card from the deck stays unknown to the others. See rules.py "Who knows what".
    known: list | None = None
    # Objectives expansion: the Objectives face up on the table, not taken yet (numbers in
    # objectives.OBJECTIVES). Empty when the expansion is not used.
    objectives: list = field(default_factory=list)

    @property
    def num_players(self) -> int:
        return len(self.players)

    @property
    def decider(self) -> int:
        """Who must decide now: usually the current player, but effects like Gufo
        ("each opponent discards 1 card") ask the other players too."""
        if self.pending and self.pending[-1].player is not None:
            return self.pending[-1].player
        return self.current_player

    @property
    def game_over(self) -> bool:
        return self.turns_left == 0

    def all_cards(self) -> list[Card]:
        """Every card in the game, wherever it is. Used to check nothing is lost."""
        cards = (self.deck + self.draw_line + self.discard + self.pool + self.characters
                 + [RICE_PAPER] * self.rice)
        cards += [card for _, _, card in self.gives]
        if self.in_play is not None:
            cards = cards + [self.in_play]
        for player in self.players:
            cards += player.hand
            for collection in player.collections:
                cards += collection
        return cards


def new_game(seed: int, variant: str = "razza_only", num_players: int = NUM_PLAYERS) -> GameState:
    """Set up a new game (RULES.md §2). The same seed always gives the same game."""
    if not MIN_PLAYERS <= num_players <= MAX_PLAYERS:
        raise ValueError(f"players must be between {MIN_PLAYERS} and {MAX_PLAYERS}")
    rng = random.Random(seed)

    # 1. Shuffle the deck.
    deck = build_deck(variant)
    rng.shuffle(deck)

    # 2. Deal one card at a time, alternating, until everyone has enough folds.
    players = [PlayerState() for _ in range(num_players)]
    player = 0
    while any(p.hand_folds() < STARTING_FOLDS for p in players):
        if players[player].hand_folds() < STARTING_FOLDS:
            if len(deck) <= DRAW_LINE_SIZE:
                raise ValueError(f"the deck {variant!r} is too small for {num_players} players")
            players[player].hand.append(deck.pop())
        player = (player + 1) % num_players

    # 3. Fewest folds starts; ties are broken at random.
    fewest = min(p.hand_folds() for p in players)
    candidates = [i for i, p in enumerate(players) if p.hand_folds() == fewest]
    starting_player = rng.choice(candidates)

    # 4. Turn over the Draw Line.
    draw_line = [deck.pop() for _ in range(DRAW_LINE_SIZE)]

    # 5. Objectives expansion: Objectives at random, face up: as many as the deck name says
    # ("+obj2"), else players + 1. Done last, so a game without it deals exactly the same
    # cards as before.
    objectives = []
    if has_objectives(variant):
        objectives = chosen_objectives(variant) or list(range(NUM_OBJECTIVES))
        rng.shuffle(objectives)
        objectives = sorted(objectives[:objectives_count(variant) or num_players + 1])

    return GameState(
        rng=rng,
        deck=deck,
        draw_line=draw_line,
        discard=[],
        players=players,
        starting_player=starting_player,
        current_player=starting_player,
        variant=variant,
        # The Rice Paper deck is only used when the Polar family is in the game (§11).
        rice=RICE_DECK_SIZE if any(card.family == POLAR for card in build_deck(variant)) else 0,
        objectives=objectives,
    )
