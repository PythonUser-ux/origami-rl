"""Turn rules: which actions are legal, and what each action does (RULES.md).

A turn is a short sequence of small decisions, kept in `state.pending` like a
to-do list (the LAST item is done first). Examples:

    Draw:          MAIN: StartDraw -> DRAW: Take(card) -> DRAW: Pass  (Draw Line refilled)
    Play a card:   MAIN: PlayCard(card) -> PAY: Pay(c) -> PAY: Pay(c) -> PLACE: Place(0)
                   -> (its Instant effect, if any, adds more decisions)

Most decisions belong to the player whose turn it is, but some effects ask the
other players too ("each opponent discards 1 card"): a Decision can name its
player, and `state.decider` says who must answer now.

Two main functions:
- legal_actions(state)        -> every action the deciding player may take now
- apply_action(state, action) -> carries it out; the turn ends when nothing is left to do

apply_action changes the GameState in place.

File layout: actions -> helpers -> legal actions -> the deck -> applying actions
-> Special Actions -> Instant effects -> ongoing effects -> end of turn -> scoring.
"""

from collections import Counter
from dataclasses import dataclass

from origami_rl.engine.cards import (
    CHARACTER, LEGENDARY, POLAR, RICE_PAPER, SAVANNAH, SEA, SKY, FARM, Card, EffectType,
    build_deck, other_version,
)
from origami_rl.engine.state import (
    AUTO, CHOOSE_PLAY, CHOOSE_PLAYER, COPY, DISCARD, DISCARD_POOL, DRAW, DRAW_LINE_SIZE, GIVE,
    HAND_LIMIT, MAIN, MOVE_TO, OBJECTIVE, PAY, PICK, PLACE, REPLACE_LINE, TAKE, TAKE_BACK,
    TAKE_DISCARD,
    TAKE_OR_PLAY, TAKE_POOL, USE_EFFECT, WOLF, Decision, GameState, PlayerState,
)
from functools import lru_cache

from origami_rl.engine.objectives import OBJECTIVES, met

DRAW_LIMIT_FOLDS = 4      # §3 action 1: take cards worth at most this many folds
CALAMARO_FOLDS = 6        # Calamaro: take up to this many folds
RAGNO_FOLDS = 6           # Ragno: take exactly this many folds
PROCIONE_FOLDS = 3        # Procione: take up to this many folds
HAND_SIZE_LIMIT = 8       # §3: at the end of your turn, discard down to this many cards
MAX_PICK_INDEX = 16       # Pick(...) can name the first 16 cards of a collection
NOBILE_FOLDS = 6          # Nobile rosso: the Draw action takes up to 6 folds
MONACO_FOLDS = 3          # Monaco rosso: up to 3 folds when your hand is empty
OVERPAY = 1000            # Geisha rosso: "no upper limit" on payments


# --- Actions -------------------------------------------------------------------------
# Each action is one small choice. Cards are named by value, not by position:
# identical cards are interchangeable. What an action means depends on the decision
# it answers (e.g. Take = from the Draw Line in DRAW, from the pool in TAKE_POOL).


@dataclass(frozen=True)
class StartDraw:
    """MAIN: choose the Draw action (then take cards one at a time)."""


@dataclass(frozen=True)
class PlayCard:
    """MAIN / CHOOSE_PLAY / TAKE_OR_PLAY: play this card (then pay, then place)."""

    card: Card


@dataclass(frozen=True)
class UseSpecial:
    """MAIN: use the Special Action of the top card of collection `source` (0 or 1)."""

    source: int


@dataclass(frozen=True)
class Take:
    """Take this card: from the Draw Line, the pool, the paid cards or the discard pile."""

    card: Card


@dataclass(frozen=True)
class Pay:
    """PAY: discard this card from your hand as (part of) the payment."""

    card: Card


@dataclass(frozen=True)
class Place:
    """PLACE: put the card being played on TOP of collection 0 or 1."""

    collection: int


@dataclass(frozen=True)
class PlaceBottom:
    """PLACE (Serpente only): put it UNDER collection 0 or 1."""

    collection: int


@dataclass(frozen=True)
class Discard:
    """Discard this card (from your hand, or from the pool for DISCARD_POOL)."""

    card: Card


@dataclass(frozen=True)
class Give:
    """GIVE: pass this card from your hand to another player."""

    card: Card


@dataclass(frozen=True)
class UseEffect:
    """USE_EFFECT: yes, use this Instant effect."""


@dataclass(frozen=True)
class CopyEffect:
    """COPY: use the Instant effect of this visible card."""

    card: Card


@dataclass(frozen=True)
class Pick:
    """PICK: the origami at `index` (0 = bottom) of `collection` of the player sitting
    `offset` seats after the deciding player (0 = yourself)."""

    offset: int
    collection: int
    index: int


@dataclass(frozen=True)
class MoveTo:
    """MOVE_TO: put the picked origami on top (bottom=False) or under (bottom=True)
    of `collection`."""

    collection: int
    bottom: bool


@dataclass(frozen=True)
class ChoosePlayer:
    """CHOOSE_PLAYER: the player sitting `offset` seats after you (1, 2, ...)."""

    offset: int


@dataclass(frozen=True)
class PlayDiscard:
    """MAIN (Geisha giallo in play): play the top card of the discard pile as if it
    were in your hand."""


@dataclass(frozen=True)
class FishDraw:
    """MAIN (Pescatore in play), instead of drawing from the Draw Line: yellow = the
    top discard + 1 card from the deck; red = 2 cards from the deck."""


@dataclass(frozen=True)
class TakeTopDiscard:
    """DRAW (Mercante rosso in play): the top discard is part of the Draw Line."""


@dataclass(frozen=True)
class ClaimObjective:
    """OBJECTIVE (Objectives expansion): take this Objective (its number in
    objectives.OBJECTIVES). Pass = not now."""

    objective: int


@dataclass(frozen=True)
class Pass:
    """Stop drawing / finish paying / decline an optional effect."""


Action = (StartDraw | PlayCard | UseSpecial | Take | Pay | Place | PlaceBottom | Discard | Give
          | UseEffect | CopyEffect | Pick | MoveTo | ChoosePlayer | PlayDiscard | FishDraw
          | TakeTopDiscard | ClaimObjective | Pass)


# --- Small helpers -----------------------------------------------------------------


def distinct(cards) -> list[Card]:
    """Each different card once, in the order first seen."""
    return list(dict.fromkeys(cards))


def is_origami(card: Card) -> bool:
    """Rice Paper and Characters are not origami (§11)."""
    return card.family >= 0


def is_character(card: Card) -> bool:
    return card.family == CHARACTER


def active(state: GameState, effect: str) -> bool:
    """Is this Character (e.g. "ninja_giallo") in the middle of the table?"""
    return any(card.effect == effect for card in state.characters)


@lru_cache(maxsize=64)
def families_in_game(variant: str) -> frozenset:
    """The families used by a deck (Attore giallo needs them)."""
    return frozenset(card.family for card in build_deck(variant) if is_origami(card))


def tops(player: PlayerState) -> list[tuple[int, Card]]:
    """(collection, top card) of each non-empty collection: the "visible" cards."""
    return [(i, c[-1]) for i, c in enumerate(player.collections) if c]


def visible(player: PlayerState, effect: str) -> int:
    """How many of the player's top cards have this effect (Ongoing effects, §11)."""
    return sum(1 for _, card in tops(player) if card.effect == effect)


def collection_sizes_ok(a: int, b: int) -> bool:
    """§3: the two collections never differ by more than one card."""
    return abs(a - b) <= 1


def legal_collections(player: PlayerState) -> list[int]:
    """Collections a new card may go on without breaking the balance rule (§3)."""
    sizes = [len(c) for c in player.collections]
    return [i for i in (0, 1) if sizes[i] + 1 - sizes[1 - i] <= 1]


def payment_range(card: Card, discount: int, state: GameState | None = None) -> tuple[int, int]:
    """(least, most) folds you may pay for `card` (§3; discounts §8.1c).
    With the state, the Characters in play count too: Musicista changes the cost of
    origami by -1 (yellow) or +1 (red); Geisha rosso lets you pay more than the cost."""
    cost = card.cost
    if state is not None and is_origami(card):
        cost += active(state, "musicista_rosso") - active(state, "musicista_giallo")
    cost = max(0, cost)
    high = OVERPAY if state is not None and active(state, "geisha_rosso") else cost
    return max(0, cost - discount), high


def _reachable_sums(cards: list[Card]) -> set[int]:
    """Every total of folds that some group of these cards adds up to (including 0)."""
    sums = {0}
    for card in cards:
        sums |= {s + card.folds for s in sums}
    return sums


def _can_finish_paying(paid: int, cards: list[Card], low: int, high: int) -> bool:
    """Can some group of `cards` bring the payment from `paid` into [low, high]?"""
    return any(low <= paid + s <= high for s in _reachable_sums(cards))


def can_play(hand: list[Card], card: Card, discount: int = 0, state: GameState | None = None,
             in_hand: bool = True) -> bool:
    """Could `card` be played, paying with the OTHER cards of the hand?
    (in_hand=False: the card is not in the hand, e.g. the top discard with Geisha.)"""
    others = list(hand)
    if in_hand:
        others.remove(card)
    low, high = payment_range(card, discount, state)
    return _can_finish_paying(0, others, low, high)


def _playable(state: GameState, player: PlayerState, family=None, only=None, discount=0,
              free=False, exclude=None, characters=False) -> list[Card]:
    """Cards in the hand that could be played now, with these restrictions.
    Characters only with characters=True: the main Play action, not "play an origami"."""
    return [
        card for card in distinct(player.hand)
        if (is_origami(card) or (characters and is_character(card)))
        and (family is None or card.family == family)
        and (only is None or card == only)
        and (exclude is None or card.name != exclude)
        and (free or can_play(player.hand, card, discount, state))
    ]


def _discard_playable(state: GameState, player: PlayerState) -> bool:
    """Geisha giallo: can the top discard be played as if it were in the hand?"""
    if not active(state, "geisha_giallo") or not state.discard:
        return False
    top = state.discard[-1]
    return is_origami(top) and can_play(player.hand, top, 0, state, in_hand=False)


def _choose_play_options(state: GameState, player: PlayerState, d: Decision) -> list[Card]:
    if d.source == "line":  # Formichiere, Characters: an origami from the Draw Line, free
        return [c for c in distinct(state.draw_line) if is_origami(c)
                and (d.cost is None or c.cost == d.cost) and (d.family is None or c.family == d.family)]
    return _playable(state, player, family=d.family, only=d.card, discount=d.discount,
                     free=d.free, exclude=d.exclude)


def _pay_options(state: GameState, player: PlayerState, decision: Decision) -> list[Card]:
    """Cards that can be paid next without making an exact payment impossible."""
    low, high = payment_range(decision.card, decision.discount, state)
    options = []
    for card in distinct(player.hand):
        paid = decision.paid + card.folds
        rest = list(player.hand)
        rest.remove(card)
        if paid <= high and _can_finish_paying(paid, rest, low, high):
            options.append(card)
    return options


def _take_filter(state: GameState, d: Decision) -> list[Card]:
    """TAKE: which Draw Line cards match the effect's filter."""
    line = distinct(state.draw_line)
    if d.rule == "folds1":            # Mosca
        return [c for c in line if c.folds == 1]
    if d.rule == "most_folds":        # Aquila
        most = max((c.folds for c in line), default=0)
        return [c for c in line if c.folds == most]
    return [c for c in line if d.family is None or c.family == d.family]


def _exact_possible(cards: list[Card], target: int) -> bool:
    return target in _reachable_sums(cards)


def _special_possible(state: GameState, who: int, top: Card) -> bool:
    """Can this Special Action actually be carried out now?"""
    player = state.players[who]
    e = top.effect
    if e == "razza":       # play 1 Sea origami (paid normally)
        return bool(_playable(state, player, family=SEA))
    if e == "delfino":     # play 1 origami, up to 2 folds cheaper
        return bool(_playable(state, player, discount=2))
    if e == "squalo":      # discard 1 Sea card from hand
        return any(card.family == SEA for card in player.hand)
    if e == "procione":    # up to 3 folds from the line and the top discard
        return bool(state.draw_line or state.discard)
    if e == "volpe":       # draw 3, discard 1 of them
        return bool(state.deck or state.discard)
    if e == "avvoltoio":   # take the top discard, then you MUST play 1 origami:
        if not state.discard:  # only allowed if, with that card in hand, one can be played
            return False
        card = state.discard.pop()          # try it: as if the card were already taken...
        player.hand.append(card)
        try:
            return bool(_playable(state, player))
        finally:                            # ...then put everything back as it was
            player.hand.pop()
            state.discard.append(card)
    if e == "bruco":       # replace this Caterpillar with a Butterfly from your hand
        return any(card.effect == "farfalla" for card in player.hand)
    if e == "grillo":      # take 1 card from the line, play a different one of its family
        return bool(state.draw_line)
    if e == "ragno":       # take exactly 6 folds from the line
        return _exact_possible(state.draw_line, RAGNO_FOLDS)
    return False


def _top_discard_takeable(state: GameState, d: Decision) -> bool:
    """Mercante rosso: while drawing, the top discard counts as a Draw Line card."""
    return (active(state, "mercante_rosso") and not d.exact and bool(state.discard)
            and state.discard[-1].folds <= d.budget)


def _owner_of(state: GameState, decider: int, offset: int) -> int:
    return (decider + offset) % state.num_players


# --- Legal actions -------------------------------------------------------------------


def legal_actions(state: GameState) -> list[Action]:
    """Every action the deciding player may take now (never empty while the game runs)."""
    if state.game_over:
        return []
    who = state.decider
    player = state.players[who]
    d = state.pending[-1]
    actions: list[Action] = []

    if d.kind == MAIN:
        actions.append(StartDraw())  # always allowed (you may take nothing, §7)
        if (active(state, "pescatore_giallo") or active(state, "pescatore_rosso")) and (
                state.deck or state.discard):
            actions.append(FishDraw())
        actions += [PlayCard(c) for c in _playable(state, player, characters=True)]
        if _discard_playable(state, player):
            actions.append(PlayDiscard())
        seen_tops = set()
        for source, top in tops(player):
            if top.effect_type != EffectType.SPECIAL_ACTION or top in seen_tops:
                continue  # two identical tops give identical actions: list them once
            if (who, source) in state.placed_this_turn or (who, source) in state.specials_used:
                continue  # usable from the next turn, and once per turn (p.3)
            seen_tops.add(top)
            if _special_possible(state, who, top):
                actions.append(UseSpecial(source))

    elif d.kind == OBJECTIVE:   # take any Objective met now, or pass
        actions += [ClaimObjective(i) for i in objectives_met(state, who)]
        actions.append(Pass())

    elif d.kind == DRAW:
        for c in distinct(state.draw_line):
            if c.folds > d.budget:
                continue
            if d.exact:  # only cards that still allow an exact total
                rest = list(state.draw_line)
                rest.remove(c)
                if not _exact_possible(rest, d.budget - c.folds):
                    continue
            actions.append(Take(c))
        if _top_discard_takeable(state, d):
            actions.append(TakeTopDiscard())
        if not d.exact or not actions:
            actions.append(Pass())

    elif d.kind == CHOOSE_PLAY:
        actions += [PlayCard(c) for c in _choose_play_options(state, player, d)]
        if d.optional or not actions:
            actions.append(Pass())

    elif d.kind == PAY:
        actions += [Pay(c) for c in _pay_options(state, player, d)]
        low, high = payment_range(d.card, d.discount, state)
        if low <= d.paid <= high:
            actions.append(Pass())  # "finished paying"

    elif d.kind == PLACE:
        actions += [Place(i) for i in legal_collections(player)]
        if d.card is not None and d.card.effect == "serpente":  # "put it under a collection"
            actions += [PlaceBottom(i) for i in legal_collections(player)]

    elif d.kind == TAKE:
        actions += [Take(c) for c in _take_filter(state, d)]
        if d.optional or not actions:
            actions.append(Pass())

    elif d.kind == DISCARD:
        actions += [Discard(c) for c in distinct(player.hand)
                    if d.family is None or c.family == d.family]
        if d.optional or not actions:
            actions.append(Pass())

    elif d.kind == HAND_LIMIT:
        actions += [Discard(c) for c in distinct(player.hand)]

    elif d.kind == USE_EFFECT:
        actions += [UseEffect(), Pass()]

    elif d.kind == TAKE_OR_PLAY:  # Pulcino / Pecora
        actions += [Take(c) for c in distinct(state.draw_line) if c.family == d.family]
        actions += [PlayCard(c) for c in _playable(state, player, family=d.family)]
        actions.append(Pass())

    elif d.kind in (TAKE_POOL, TAKE_BACK, TAKE_DISCARD):
        source = {TAKE_POOL: state.pool, TAKE_BACK: d.cards, TAKE_DISCARD: state.discard}[d.kind]
        actions += [Take(c) for c in distinct(source)]
        if d.optional or not actions:
            actions.append(Pass())

    elif d.kind == DISCARD_POOL:
        actions += [Discard(c) for c in distinct(state.pool)]

    elif d.kind == GIVE:
        actions += [Give(c) for c in distinct(player.hand)]

    elif d.kind == COPY:
        actions += [CopyEffect(c) for c in _copy_options(state, who, d)]
        actions.append(Pass())

    elif d.kind == PICK:
        actions += _pick_options(state, who, d)
        actions.append(Pass())

    elif d.kind == MOVE_TO:
        actions += _move_options(state)

    elif d.kind == CHOOSE_PLAYER:  # Volpe artica: anybody else with cards in hand
        actions += [ChoosePlayer(k) for k in range(1, state.num_players)
                    if state.players[_owner_of(state, who, k)].hand]
        actions.append(Pass())

    elif d.kind == WOLF:  # Lupo bianco
        if RICE_PAPER in player.hand:
            actions.append(Discard(RICE_PAPER))
        actions.append(Pass())

    elif d.kind == REPLACE_LINE:  # Nobile giallo: Discard(c) here means a Draw Line card
        actions += [Discard(c) for c in distinct(state.draw_line)]
        actions.append(Pass())

    return actions or [Pass()]  # safety net: there is always something to do


COPYING = ("pappagallo", "unicorno")   # the effects that use another card's effect


def _copy_options(state: GameState, who: int, d: Decision) -> list[Card]:
    """COPY: Pappagallo copies any visible Instant effect (tops of every collection and
    the Draw Line, p.5); Unicorno only your own visible ones. A copied effect is never
    itself a copying one (Pappagallo, Unicorno): else Pappagallo -> Unicorno ->
    Pappagallo -> ... could go on forever (RULES.md §13)."""
    if d.rule == "own":
        cards = [c for _, c in tops(state.players[who])]
    else:
        cards = [c for p in state.players for _, c in tops(p)] + list(state.draw_line)
    return [c for c in distinct(cards)
            if c.effect_type == EffectType.INSTANT and c.effect not in COPYING]


def _pick_options(state: GameState, who: int, d: Decision) -> list[Pick]:
    """PICK: Piranha picks one of your own origami; Bradipo any origami (not already
    at the bottom, since it moves it to the bottom of its collection)."""
    offsets = [0] if d.rule == "own" else range(state.num_players)
    picks = []
    for offset in offsets:
        owner = state.players[_owner_of(state, who, offset)]
        for col, collection in enumerate(owner.collections):
            first = 0 if d.rule == "own" else 1
            for index in range(first, min(len(collection), MAX_PICK_INDEX)):
                picks.append(Pick(offset, col, index))
    return picks


def _move_options(state: GameState) -> list[MoveTo]:
    """MOVE_TO: top or bottom of either collection, keeping the balance rule (§3)."""
    owner, col, _ = state.picked
    sizes = [len(c) for c in state.players[owner].collections]
    sizes[col] -= 1  # the picked card is lifted out
    options = []
    for dest in (0, 1):
        new = list(sizes)
        new[dest] += 1
        if collection_sizes_ok(*new):
            options += [MoveTo(dest, False), MoveTo(dest, True)]
    return options


# --- The deck, the Draw Line and Rice Paper ------------------------------------------


def draw_from_deck(state: GameState) -> Card | None:
    """Take the top card of the deck, handling run-outs (§3, §5, §7).

    Returns None if there is nothing left to draw anywhere.
    """
    if not state.deck:
        _reshuffle_discard(state)  # "whenever a card must be taken and the deck is empty"
        if not state.deck:
            return None
    card = state.deck.pop()
    if not state.deck:
        # §7: the deck runs out the moment its last card is taken.
        state.deck_runouts += 1
        _reshuffle_discard(state)
        if state.deck_runouts == 2 and state.turns_left is None:
            # §5: finish the round, then one final turn each.
            state.turns_left = turns_after_trigger(state)
            state.end_triggered_this_turn = True
    return card


def turns_after_trigger(state: GameState) -> int:
    """§5: how many turns are still played after the turn that triggers the end.

    The round ends just before the Starting Player's next turn; then everybody plays
    one final turn. With N players, if the trigger happens k seats after the Starting
    Player (k = 0 for the Starting Player), the round still has N - 1 - k turns,
    then N final turns:  2N - 1 - k.
    2 players: 3 if the Starting Player triggers it, 2 if the other player does.
    """
    n = state.num_players
    k = (state.current_player - state.starting_player) % n
    return 2 * n - 1 - k


def _reshuffle_discard(state: GameState) -> None:
    state.deck = state.discard
    state.discard = []
    state.rng.shuffle(state.deck)


def line_size(state: GameState) -> int:
    """4 cards, 5 with Mercante giallo in play (§10.3)."""
    return DRAW_LINE_SIZE + active(state, "mercante_giallo")


def _refill_draw_line(state: GameState) -> None:
    while len(state.draw_line) < line_size(state):
        card = draw_from_deck(state)
        if card is None:
            break
        state.draw_line.append(card)


def _draw_into_hand(state: GameState, player: PlayerState, count: int) -> None:
    for _ in range(count):
        card = draw_from_deck(state)
        if card is not None:
            player.hand.append(card)


def _draw_rice(state: GameState, player: PlayerState, count: int) -> None:
    """Rice Paper comes from its own deck; when that is empty, you get nothing (§11)."""
    n = min(count, state.rice)
    state.rice -= n
    player.hand += [RICE_PAPER] * n
    _learn(state, state.players.index(player), [RICE_PAPER] * n)  # its own deck: public


def _throw_away(state: GameState, card: Card) -> None:
    """A card leaves a hand: to the discard pile, but Rice Paper to its own deck (§11)."""
    if card == RICE_PAPER:
        state.rice += 1
    else:
        state.discard.append(card)


def _take_from_line(state: GameState, player: PlayerState, card: Card) -> None:
    state.draw_line.remove(card)
    player.hand.append(card)
    _learn(state, state.players.index(player), [card])


# --- Who knows what (the memory of seen cards, state.known) -------------------------
#
# A card going INTO a hand is learned by whoever saw it:
#   from the Draw Line, the discard pile, Rice Paper, a face-up pool -> everybody
#   from the deck (also Volpe's 3)                                   -> nobody else
#   passed (Zebra) or stolen (Colomba, Volpe artica)                 -> the other one involved
#   Butterfly                                                        -> the whole hand
# A card LEAVING a hand (played, paid, discarded...) is forgotten by everybody: one
# card of that type. If they had a known Balena and an unseen one and play a Balena,
# nobody can tell which: the known one is assumed gone (never knowing too much).
# A card leaving secretly (passed or stolen face down): the players who did not see it
# cannot tell which card left, so they forget that whole hand.


def start_tracking(state: GameState) -> None:
    """Keep the memory of seen cards from now on (for AIs that use it)."""
    n = len(state.players)
    state.known = [[[] for _ in range(n)] for _ in range(n)]


def _learn(state: GameState, owner: int, cards, viewers=None) -> None:
    """`cards` went into owner's hand, seen by `viewers` (None: everybody)."""
    if state.known is None:
        return
    for viewer in range(len(state.players)) if viewers is None else viewers:
        if viewer != owner:
            state.known[viewer][owner].extend(cards)


def _hide_from_others(state: GameState, owner: int, insiders) -> None:
    """A card left owner's hand face down: only `insiders` know which one."""
    if state.known is None:
        return
    for viewer in range(len(state.players)):
        if viewer != owner and viewer not in insiders:
            state.known[viewer][owner] = []


def _forget_what_left(state: GameState, before: list) -> None:
    for owner, player in enumerate(state.players):
        now = Counter(player.hand)
        left = before[owner] - now           # the cards that left this hand
        for viewer in range(len(state.players)):
            known = state.known[viewer][owner]
            for card, n in left.items():
                for _ in range(n):
                    if card in known:
                        known.remove(card)
            # never more than the hand really has (safety)
            extra = Counter(known) - now
            for card, n in extra.items():
                for _ in range(n):
                    known.remove(card)


def _butterfly_target(state: GameState, who: int) -> int:
    """Whose hand a Butterfly shows: the opponent with the most cards not yet known."""
    others = [(who + k) % state.num_players for k in range(1, state.num_players)]
    unknown = lambda seat: len(state.players[seat].hand) - (
        len(state.known[who][seat]) if state.known else 0)
    return max(others, key=unknown)


# --- Applying an action --------------------------------------------------------------


def apply_action(state: GameState, action: Action) -> None:
    """Carry out one decision for the deciding player."""
    if state.known is None:
        _apply_action(state, action)
        return
    before = [Counter(p.hand) for p in state.players]  # to see which cards left a hand
    _apply_action(state, action)
    _forget_what_left(state, before)


def _apply_action(state: GameState, action: Action) -> None:
    _resolve(state, action)
    if not state.pending or state.pending[-1].kind == MAIN:
        state.cause = None   # nothing being resolved any more


def _resolve(state: GameState, action: Action) -> None:
    if action not in legal_actions(state):
        raise ValueError(f"illegal action: {action}")

    who = state.decider
    player = state.players[who]
    d = state.pending.pop()  # this decision is now being answered
    passed = isinstance(action, Pass)

    if d.kind == MAIN:
        if isinstance(action, StartDraw):
            if active(state, "nobile_giallo") and state.draw_line:  # replace 1 card first?
                state.pending.append(Decision(REPLACE_LINE, player=who,
                                              budget=draw_budget(state, who)))
            else:
                _push_draw(state, who, draw_budget(state, who), is_action=True)
        elif isinstance(action, PlayCard):
            _start_playing(state, who, action.card)
        elif isinstance(action, PlayDiscard):  # Geisha giallo
            _start_playing(state, who, state.discard[-1], from_discard=True)
        elif isinstance(action, FishDraw):     # Pescatore
            if active(state, "pescatore_giallo"):   # top discard (if any) + 1 deck card
                if state.discard:
                    player.hand.append(state.discard.pop())
                    _learn(state, who, [player.hand[-1]])
                _draw_into_hand(state, player, 1)
            else:                                    # rosso: 2 deck cards
                _draw_into_hand(state, player, 2)
        elif isinstance(action, UseSpecial):
            state.specials_used.add((who, action.source))
            _use_special(state, who, action.source)

    elif d.kind == DRAW:
        if isinstance(action, Take):
            _take_from_line(state, player, action.card)
            _push_draw(state, who, d.budget - action.card.folds, exact=d.exact,
                       is_action=d.rule == "action")
        elif isinstance(action, TakeTopDiscard):  # Mercante rosso
            card = state.discard.pop()
            player.hand.append(card)
            _learn(state, who, [card])
            _push_draw(state, who, d.budget - card.folds, is_action=d.rule == "action")
        else:  # Pass: stop drawing
            _finish_draw(state, who, is_action=d.rule == "action")

    elif d.kind == CHOOSE_PLAY:
        if isinstance(action, PlayCard):
            _start_playing(state, who, action.card, discount=d.discount, free=d.free,
                           from_line=d.source == "line")

    elif d.kind == PAY:
        if isinstance(action, Pay):
            player.hand.remove(action.card)
            _throw_away(state, action.card)
            state.in_play_paid.append(action.card)
            d.paid += action.card.folds
            _push_pay_if_needed(state, player, d)
        # Pass: finished paying; PLACE is already waiting underneath

    elif d.kind == PLACE:
        _place(state, who, action)

    elif d.kind == TAKE:
        if isinstance(action, Take):
            _take_from_line(state, player, action.card)
            _refill_draw_line(state)
            if d.rule == "granchio":   # you MAY play it now, paying normally
                state.pending.append(Decision(CHOOSE_PLAY, player=who, card=action.card,
                                              optional=True))
            elif d.rule == "grillo":   # play a DIFFERENT origami of the same family
                state.pending.append(Decision(CHOOSE_PLAY, player=who, optional=True,
                                              family=action.card.family,
                                              exclude=action.card.name))

    elif d.kind in (DISCARD, HAND_LIMIT):
        if isinstance(action, Discard):
            player.hand.remove(action.card)
            if d.rule == "to_pool" and action.card != RICE_PAPER:  # Gazza
                state.pool.append(action.card)
            else:
                _throw_away(state, action.card)
            if d.count:                # "discard 1 to draw N" (Scimmia, Fenice, Squalo)
                _draw_into_hand(state, player, d.count)
        elif d.count and d.rule == "always_draw":  # Fenice with an empty hand
            _draw_into_hand(state, player, d.count)

    elif d.kind == USE_EFFECT:
        if not passed:
            _run_effect(state, who, d.card, d.cards, d.count)

    elif d.kind == TAKE_OR_PLAY:
        if isinstance(action, Take):
            _take_from_line(state, player, action.card)
            _refill_draw_line(state)
        elif isinstance(action, PlayCard):
            _start_playing(state, who, action.card)

    elif d.kind == TAKE_POOL:  # Gazza: take 1, the rest is discarded
        if isinstance(action, Take):
            state.pool.remove(action.card)
            player.hand.append(action.card)
            _learn(state, who, [action.card])  # the opponents' discards were face up
        state.discard += state.pool
        state.pool = []

    elif d.kind == TAKE_BACK:  # Maiale: a paid card comes back from the discard pile
        if isinstance(action, Take):
            _remove_last(state.discard, action.card)
            player.hand.append(action.card)
            _learn(state, who, [action.card])

    elif d.kind == TAKE_DISCARD:  # Tricheco: any card from the discard pile
        if isinstance(action, Take):
            _remove_last(state.discard, action.card)
            player.hand.append(action.card)
            _learn(state, who, [action.card])

    elif d.kind == DISCARD_POOL:  # Volpe: discard 1 of the 3, keep the others
        if isinstance(action, Discard):
            state.pool.remove(action.card)
            state.discard.append(action.card)
        player.hand += state.pool
        state.pool = []

    elif d.kind == GIVE and isinstance(action, Give):  # set the card aside; all passes
        player.hand.remove(action.card)                    # happen together (AUTO "gives")
        receiver = (who + d.direction) % state.num_players
        state.gives.append((who, receiver, action.card))
        _hide_from_others(state, who, insiders=())       # nobody else saw which card

    elif d.kind == COPY:
        if isinstance(action, CopyEffect):
            _run_effect(state, who, action.card, d.cards, d.count)

    elif d.kind == PICK:
        if isinstance(action, Pick):
            owner = _owner_of(state, who, action.offset)
            if d.rule == "own":        # Piranha: then choose where it goes
                state.picked = (owner, action.collection, action.index)
                state.pending.append(Decision(MOVE_TO, player=who))
            else:                      # Bradipo: to the bottom of the same collection
                collection = state.players[owner].collections[action.collection]
                collection.insert(0, collection.pop(action.index))

    elif d.kind == MOVE_TO and isinstance(action, MoveTo):
        owner, col, index = state.picked
        state.picked = None
        collections = state.players[owner].collections
        card = collections[col].pop(index)
        if action.bottom:
            collections[action.collection].insert(0, card)
        else:
            collections[action.collection].append(card)

    elif d.kind == CHOOSE_PLAYER:  # Volpe artica: your Rice Paper for a random card of theirs
        if isinstance(action, ChoosePlayer):
            seat = _owner_of(state, who, action.offset)
            other = state.players[seat]
            taken = other.hand.pop(state.rng.randrange(len(other.hand)))
            player.hand.remove(RICE_PAPER)
            other.hand.append(RICE_PAPER)
            player.hand.append(taken)
            _learn(state, seat, [RICE_PAPER])               # everybody sees the Rice Paper
            _learn(state, who, [taken], viewers=[seat])     # the victim knows what went
            _hide_from_others(state, seat, insiders=(who,))

    elif d.kind == WOLF:  # Lupo bianco: 1 Rice Paper back to its deck -> 1 card from the deck
        if isinstance(action, Discard):
            player.hand.remove(RICE_PAPER)
            state.rice += 1
            _draw_into_hand(state, player, 1)
            state.pending.append(Decision(WOLF, player=who, cause=(who, "Lupo bianco")))

    elif d.kind == OBJECTIVE:     # Objectives expansion
        if isinstance(action, ClaimObjective):
            player.objective = action.objective
            state.objectives.remove(action.objective)
        else:                     # pass: not asked again about these until met anew
            player.declined |= set(objectives_met(state, who))

    elif d.kind == REPLACE_LINE:  # Nobile giallo: maybe replace 1 card, then draw
        if isinstance(action, Discard):
            state.draw_line.remove(action.card)
            state.discard.append(action.card)
            _refill_draw_line(state)
        _push_draw(state, who, d.budget, is_action=True)

    _continue_turn(state)


def _remove_last(cards: list[Card], card: Card) -> None:
    """Remove the most recent copy of `card` (the one nearest the top of the pile)."""
    for i in range(len(cards) - 1, -1, -1):
        if cards[i] == card:
            del cards[i]
            return


def draw_budget(state: GameState, who: int) -> int:
    """Folds allowed by the Draw action: 4, or 3 + your Hand Modifiers with Mesosauro."""
    budget = DRAW_LIMIT_FOLDS
    if visible(state.players[who], "mesosauro"):  # also counts the Ninja (§11, L)
        budget = max(budget, 3 + own_hand_modifiers(state.players[who]) + _ninja(state))
    if active(state, "nobile_rosso"):
        budget = max(budget, NOBILE_FOLDS)
    return budget


def _push_draw(state: GameState, who: int, budget: int, exact: bool = False,
               is_action: bool = False) -> None:
    """Keep drawing while some Draw Line card still fits the budget; else finish."""
    fits = any(c.folds <= budget for c in state.draw_line)
    fits = fits or _top_discard_takeable(state, Decision(DRAW, budget=budget, exact=exact))
    if exact:
        fits = budget > 0 and _exact_possible(state.draw_line, budget)
    if fits:
        state.pending.append(Decision(DRAW, player=who, budget=budget, exact=exact,
                                      rule="action" if is_action else ""))
    else:
        _finish_draw(state, who, is_action)


def _finish_draw(state: GameState, who: int, is_action: bool) -> None:
    """Refill the Draw Line. After the Draw action, Lupo bianco lets you swap Rice Paper."""
    _refill_draw_line(state)
    player = state.players[who]
    if is_action and visible(player, "lupo_bianco") and RICE_PAPER in player.hand:
        state.pending.append(Decision(WOLF, player=who, cause=(who, "Lupo bianco")))


def _start_playing(state: GameState, who: int, card: Card, discount: int = 0,
                   free: bool = False, from_line: bool = False,
                   from_discard: bool = False) -> None:
    """Take the card out of the hand (or the Draw Line, or the discard pile), then pay,
    then place it (an origami) or put it in the middle (a Character)."""
    player = state.players[who]
    if from_line:
        state.draw_line.remove(card)
        _refill_draw_line(state)
    elif from_discard:
        state.discard.pop()
    else:
        player.hand.remove(card)
    state.in_play = card
    state.in_play_paid = []
    if is_character(card):
        state.pending.append(Decision(AUTO, player=who, card=card, rule="character"))
    else:
        state.pending.append(Decision(PLACE, player=who, card=card))
    if not free:
        _push_pay_if_needed(state, player, Decision(PAY, player=who, card=card,
                                                    discount=discount))


def _push_pay_if_needed(state: GameState, player: PlayerState, d: Decision) -> None:
    """Ask for (more) payment unless the payment is complete and nothing more fits."""
    low, high = payment_range(d.card, d.discount, state)
    if d.paid >= low and not _pay_options(state, player, d):
        return  # done: nothing else could be paid
    state.pending.append(d)


def _place(state: GameState, who: int, action: Place | PlaceBottom) -> None:
    """Put the card being played on a collection, then its effects."""
    player = state.players[who]
    card = state.in_play
    paid = state.in_play_paid
    state.in_play = None
    state.in_play_paid = []
    col = action.collection
    if isinstance(action, PlaceBottom):
        player.collections[col].insert(0, card)
    else:
        player.collections[col].append(card)
        state.placed_this_turn.add((who, col))
    # Caimano (Ongoing): playing an origami of cost 4 or 6 gives an extra action.
    # The extra action is pushed first, so it comes AFTER this card's own effect.
    if card.cost in (4, 6) and visible(player, "caimano"):
        _extra_action(state, who)
    if card.effect_type == EffectType.INSTANT:
        _instant_effect(state, who, card, paid, col)


def _extra_action(state: GameState, who: int) -> None:
    """Ghepardo, Rinoceronte, Pterodattilo, Caimano: one more action this turn.
    Only on your own turn (e.g. not when Drago makes you play on someone else's)."""
    if who == state.current_player:
        state.pending.append(Decision(MAIN, player=who))


def _everyone_from(state: GameState, who: int) -> list[int]:
    """Every seat, starting with `who` and going clockwise."""
    return [(who + i) % state.num_players for i in range(state.num_players)]


def _push_for_everyone(state: GameState, who: int, make) -> None:
    """Push one decision per player so that `who` answers first, then clockwise.
    (The to-do list is last-in-first-out, so they are pushed in reverse order.)"""
    for seat in reversed(_everyone_from(state, who)):
        for decision in make(seat):
            decision.cause = state.cause     # (the others' effects may come in between)
            state.pending.append(decision)


# --- Special Actions ------------------------------------------------------------------


def _use_special(state: GameState, who: int, source: int) -> None:
    """Special Actions. Steps are pushed in reverse order (the last pushed runs first)."""
    player = state.players[who]
    top = player.collections[source][-1]
    state.cause = (who, top.name)    # what follows is this card's doing
    e = top.effect
    push = state.pending.append
    if e == "razza":         # play 1 Sea origami, THEN draw 1 card from the deck
        push(Decision(AUTO, player=who, rule="draw", count=1))
        push(Decision(CHOOSE_PLAY, player=who, family=SEA))
    elif e == "delfino":     # play 1 origami paying up to 2 folds less
        push(Decision(CHOOSE_PLAY, player=who, discount=2))
    elif e == "squalo":      # discard 1 Sea card, THEN draw 3 cards from the deck
        push(Decision(DISCARD, player=who, family=SEA, count=3))
    elif e == "procione":    # the top discard, and up to 3 folds from the Draw Line
        if state.discard:
            player.hand.append(state.discard.pop())
            _learn(state, who, [player.hand[-1]])
        _push_draw(state, who, PROCIONE_FOLDS)
    elif e == "volpe":       # draw 3 cards, discard 1 of them, keep the other 2
        for _ in range(3):
            card = draw_from_deck(state)
            if card is not None:
                state.pool.append(card)
        if state.pool:
            push(Decision(DISCARD_POOL, player=who))
    elif e == "avvoltoio":   # take the top discard, then you must play 1 origami (RULES.md §13)
        player.hand.append(state.discard.pop())
        _learn(state, who, [player.hand[-1]])
        push(Decision(CHOOSE_PLAY, player=who))
    elif e == "bruco":       # discard this Caterpillar, a Butterfly from hand takes its place
        caterpillar = player.collections[source].pop()
        state.discard.append(caterpillar)
        butterfly = next(c for c in player.hand if c.effect == "farfalla")
        player.hand.remove(butterfly)
        player.collections[source].append(butterfly)
    elif e == "grillo":      # take 1 card from the line, then play a different one
        push(Decision(TAKE, player=who, rule="grillo"))
    elif e == "ragno":       # take cards worth EXACTLY 6 folds from the line
        _push_draw(state, who, RAGNO_FOLDS, exact=True)


# --- Instant effects -------------------------------------------------------------------

# Effects that change the game without a natural "no" option first ask USE_EFFECT,
# because every Instant effect is optional (p.3). The others already offer Pass.
CONFIRM_FIRST = {
    "gatto", "cane", "gufo", "colomba", "gazza", "ghepardo", "zebra", "rinoceronte", "gorilla",
    "elefante", "pterodattilo", "rana_dorata", "fenice", "leprecauno", "volpe_a_nove_code",
    "unicorno", "drago", "oni", "lepre_artica", "foca", "pinguino", "renna",
}


def _instant_effect(state: GameState, who: int, card: Card, paid: list[Card],
                    col: int) -> None:
    """Right after an Instant card is placed: ask first, or start the effect directly."""
    state.cause = (who, card.name)   # what follows is this card's doing
    if card.effect in CONFIRM_FIRST:
        if card.effect == "pterodattilo" and len(state.players[who].hand) < 4:
            return  # its condition is not met: nothing to use
        state.pending.append(Decision(USE_EFFECT, player=who, card=card, cards=list(paid),
                                      count=col))
    else:
        _run_effect(state, who, card, paid, col)


def _run_effect(state: GameState, who: int, card: Card, paid: list[Card], col: int) -> None:
    """Carry out one Instant effect for player `who`. Also used by Pappagallo and
    Unicorno, which use the effect of ANOTHER card (`card`)."""
    player = state.players[who]
    e = card.effect
    push = state.pending.append
    others = [seat for seat in _everyone_from(state, who) if seat != who]

    # --- Sea
    if e == "pesciolino":        # play 1 origami
        push(Decision(CHOOSE_PLAY, player=who, optional=True))
    elif e == "conchiglia":      # play 1 Sea origami, paying up to 1 fold less
        push(Decision(CHOOSE_PLAY, player=who, family=SEA, discount=1, optional=True))
    elif e == "granchio":        # take 1 Sea card from the Draw Line, may play it
        if any(c.family == SEA for c in state.draw_line):
            push(Decision(TAKE, player=who, family=SEA, optional=True, rule="granchio"))
    elif e == "calamaro":        # if your hand is empty: take up to 6 folds
        if not player.hand:
            _push_draw(state, who, CALAMARO_FOLDS)

    # --- Farm
    elif e == "gatto":           # draw 1 card from the deck
        _draw_into_hand(state, player, 1)
    elif e == "cane":            # draw 1 + 1 per visible Sheep (collections and Draw Line)
        sheep = sum(c.effect == "pecora" for p in state.players for _, c in tops(p))
        sheep += sum(c.effect == "pecora" for c in state.draw_line)
        _draw_into_hand(state, player, 1 + sheep)
    elif e == "pecora":          # take 1 Farm card from the line, or play 1 Farm origami
        push(Decision(TAKE_OR_PLAY, player=who, family=FARM))
    elif e == "maiale":          # take back 1 card you paid with
        back = [c for c in paid if c != RICE_PAPER]
        if back:
            push(Decision(TAKE_BACK, player=who, cards=back, optional=True))

    # --- Sky
    elif e == "pulcino":         # take 1 Sky card from the line, or play 1 Sky origami
        push(Decision(TAKE_OR_PLAY, player=who, family=SKY))
    elif e == "pappagallo":      # use the Instant effect of a visible origami
        push(Decision(COPY, player=who, card=card, cards=list(paid), count=col))
    elif e == "gufo":            # each opponent discards 1 card of their choice
        for seat in reversed(others):
            if state.players[seat].hand:
                push(Decision(DISCARD, player=seat))
    elif e == "colomba":         # take 1 random card from each opponent; they draw 1
        for seat in others:
            other = state.players[seat]
            if other.hand:
                player.hand.append(other.hand.pop(state.rng.randrange(len(other.hand))))
                _learn(state, who, [player.hand[-1]], viewers=[seat])  # the victim knows
                _hide_from_others(state, seat, insiders=(who,))
            _draw_into_hand(state, other, 1)
    elif e == "gazza":           # each opponent discards 1; you take 1 of those
        push(Decision(TAKE_POOL, player=who))
        for seat in reversed(others):
            if state.players[seat].hand:
                push(Decision(DISCARD, player=seat, rule="to_pool"))
    elif e == "aquila":          # take the card with the most folds from the line
        if state.draw_line:
            push(Decision(TAKE, player=who, rule="most_folds", optional=True))

    # --- Savannah
    elif e == "ghepardo":        # an extra action
        _extra_action(state, who)
    elif e == "zebra":           # everyone passes 1 card to the right; then you draw 1
        push(Decision(AUTO, player=who, rule="draw", count=1))
        _push_gives(state, who, directions=[-1])
    elif e == "rinoceronte":     # discard and replace the Draw Line, then an extra action
        state.discard += state.draw_line
        state.draw_line = []
        _refill_draw_line(state)
        _extra_action(state, who)
    elif e == "gorilla":         # take all Savannah cards from the line
        for c in [c for c in state.draw_line if c.family == SAVANNAH]:
            _take_from_line(state, player, c)
        _refill_draw_line(state)
    elif e == "elefante":        # draw 1 card, then play 1 origami
        _draw_into_hand(state, player, 1)
        push(Decision(CHOOSE_PLAY, player=who, optional=True))
    elif e == "scimmia":         # discard 1 card to draw 2
        if player.hand:
            push(Decision(DISCARD, player=who, optional=True, count=2))
    elif e == "leone":           # play 1 Savannah origami for free
        push(Decision(CHOOSE_PLAY, player=who, family=SAVANNAH, free=True, optional=True))

    # --- Lawn
    elif e == "mosca":           # take 1 card worth 1 fold from the line
        if any(c.folds == 1 for c in state.draw_line):
            push(Decision(TAKE, player=who, rule="folds1", optional=True))
    elif e == "farfalla":        # look at a player's hand (shown by the game window)
        state.look_request = who
        if state.known is not None:  # the memory of the AIs: that whole hand is now known
            target = _butterfly_target(state, who)
            state.known[who][target] = list(state.players[target].hand)

    # --- Dinosaurs
    elif e == "pterodattilo":    # with at least 4 cards in hand: an extra action
        if len(player.hand) >= 4:
            _extra_action(state, who)

    # --- Exotic animals
    elif e == "piranha":         # move 1 of your origami (it may change collection)
        if any(player.collections):
            push(Decision(PICK, player=who, rule="own"))
    elif e == "bradipo":         # move 1 origami to the bottom of its collection
        if any(len(c) > 1 for p in state.players for c in p.collections):
            push(Decision(PICK, player=who, rule="any"))
    elif e == "formichiere":     # take a cost-2 origami from the line, play it for free
        if any(c.cost == 2 for c in state.draw_line):
            push(Decision(CHOOSE_PLAY, player=who, source="line", cost=2, free=True,
                          optional=True))
    elif e == "rana_dorata":     # take all cards worth 1 or 2 folds from the line
        for c in [c for c in state.draw_line if c.folds in (1, 2)]:
            _take_from_line(state, player, c)
        _refill_draw_line(state)

    # --- Legendary creatures ("everyone" includes you, starting with you)
    elif e == "fenice":          # everyone discards 1 card and draws 2
        _push_for_everyone(state, who, lambda seat: [Decision(
            DISCARD, player=seat, count=2, rule="always_draw")])
    elif e == "leprecauno":      # everyone draws 1 card
        for seat in _everyone_from(state, who):
            _draw_into_hand(state, state.players[seat], 1)
    elif e == "volpe_a_nove_code":  # everyone passes 1 card left and 1 right, together
        _push_gives(state, who, directions=[+1, -1])
    elif e == "unicorno":        # everyone uses again one of their own visible Instant effects
        _push_for_everyone(state, who, lambda seat: [Decision(
            COPY, player=seat, card=card, rule="own", count=col)])
    elif e == "drago":           # everyone plays 1 origami (optional, paid normally)
        _push_for_everyone(state, who, lambda seat: [Decision(
            CHOOSE_PLAY, player=seat, optional=True)])
    elif e == "oni":             # everyone discards 2 cards
        _push_for_everyone(state, who, lambda seat: [
            Decision(DISCARD, player=seat), Decision(DISCARD, player=seat)])

    # --- Polar animals (Rice Paper)
    elif e == "lepre_artica":    # draw 1 Rice Paper
        _draw_rice(state, player, 1)
    elif e == "foca":            # draw 3 Rice Paper
        _draw_rice(state, player, 3)
    elif e == "renna":           # everyone draws 2 Rice Paper
        for seat in _everyone_from(state, who):
            _draw_rice(state, state.players[seat], 2)
    elif e == "pinguino":        # 1 Rice Paper per origami under the Penguin
        _draw_rice(state, player, max(0, len(player.collections[col]) - 1))
    elif e == "volpe_artica":    # swap 1 Rice Paper for a random card of another player
        if RICE_PAPER in player.hand:
            push(Decision(CHOOSE_PLAYER, player=who))
    elif e == "tricheco":        # if you paid with Rice Paper: any card from the discard pile
        if RICE_PAPER in paid and state.discard:
            push(Decision(TAKE_DISCARD, player=who, optional=True))


def _push_gives(state: GameState, who: int, directions: list[int]) -> None:
    """Everyone chooses cards to pass; then all passes happen at the same time."""
    state.pending.append(Decision(AUTO, player=who, rule="gives"))
    _push_for_everyone(state, who, lambda seat: [
        Decision(GIVE, player=seat, direction=direction) for direction in reversed(directions)
    ] if state.players[seat].hand else [])


# --- Ongoing effects: hand limit --------------------------------------------------------


def own_hand_modifiers(player: PlayerState) -> int:
    """Hand Modifiers from your own visible cards (§11): Stegosauro +1, Brontosauro +3,
    Velociraptor +1 per Velociraptor in your collections, Spettro -1."""
    raptors = sum(c.effect == "velociraptor" for col in player.collections for c in col)
    return (visible(player, "stegosauro") + 3 * visible(player, "brontosauro")
            + raptors * visible(player, "velociraptor") - visible(player, "spettro"))


def hand_limit(state: GameState, who: int) -> int:
    """8, changed by your Hand Modifiers; a visible Spettro anywhere gives everyone -1."""
    player = state.players[who]
    others_spettro = sum(visible(p, "spettro") for i, p in enumerate(state.players) if i != who)
    return max(0, HAND_SIZE_LIMIT + own_hand_modifiers(player) - others_spettro + _ninja(state))


def hand_limit_changes(state: GameState, who: int) -> list[tuple[int | None, str, int]]:
    """The cards that move this player's hand limit away from 8, as (owner seat, card
    name, change): e.g. [(1, "Spettro", -1), (None, "Ninja giallo", -1)]. The owner is
    None for a Character in the middle. hand_limit() is 8 plus these changes."""
    changes: dict[tuple[int | None, str], int] = {}
    def add(seat, name, change):
        changes[(seat, name)] = changes.get((seat, name), 0) + change
    player = state.players[who]
    raptors = sum(c.effect == "velociraptor" for col in player.collections for c in col)
    gives = {"stegosauro": 1, "brontosauro": 3, "velociraptor": raptors, "spettro": -1}
    for _, card in tops(player):
        if card.effect in gives:
            add(who, card.name, gives[card.effect])
    for seat, other in enumerate(state.players):
        if seat != who:
            for _, card in tops(other):
                if card.effect == "spettro":
                    add(seat, card.name, -1)
    for card in state.characters:
        if card.effect in ("ninja_giallo", "ninja_rosso"):
            add(None, card.name, -1 if card.effect == "ninja_giallo" else 1)
    return [(seat, name, change) for (seat, name), change in changes.items() if change]


def _ninja(state: GameState) -> int:
    """Ninja (Character): hand limit -1 (yellow) or +1 (red) for everyone."""
    return active(state, "ninja_rosso") - active(state, "ninja_giallo")


def _put_character(state: GameState, who: int, card: Card) -> None:
    """§11: a Character goes to the middle of the table and its other version, if it
    is there, is discarded. Then you may play 1 origami of the Draw Line for free."""
    state.cause = (who, card.name)
    state.in_play = None
    state.in_play_paid = []
    other = other_version(card)
    if other in state.characters:
        state.characters.remove(other)
        state.discard.append(other)
    state.characters.append(card)
    _refill_draw_line(state)  # Mercante giallo makes the line longer at once
    state.pending.append(Decision(CHOOSE_PLAY, player=who, source="line", free=True,
                                  optional=True))


# --- End of turn ------------------------------------------------------------------------


def _continue_turn(state: GameState) -> None:
    """Do automatic steps; when nothing is left, apply the hand limit and end the turn."""
    while state.pending and state.pending[-1].kind == AUTO:
        job = state.pending.pop()
        if job.rule == "draw":
            _draw_into_hand(state, state.players[job.player], job.count)
        elif job.rule == "gives":  # all chosen cards change hands at the same time
            for giver, receiver, card in state.gives:
                state.players[receiver].hand.append(card)
                _learn(state, receiver, [card], viewers=[giver])
            state.gives = []
        elif job.rule == "character":
            _put_character(state, job.player, job.card)
    if state.pending:
        return  # somebody still has a decision to make
    if state.objectives and _offer_objectives(state):
        return  # somebody may take an Objective first

    current = state.current_player
    if not state.players[current].hand and not state.monk_used and not state.game_over:
        # Monaco: ending the turn with no cards -> yellow: draw 1; red: up to 3 folds.
        if active(state, "monaco_giallo"):
            state.monk_used = True
            _draw_into_hand(state, state.players[current], 1)
        elif active(state, "monaco_rosso"):
            state.monk_used = True
            _push_draw(state, current, MONACO_FOLDS)
            if state.pending:
                return
    if len(state.players[current].hand) > hand_limit(state, current):  # §3 hand limit
        state.pending.append(Decision(HAND_LIMIT, player=current))
        return

    # §5: count down the remaining turns, but not on the turn that triggered the end.
    if state.turns_left is not None and not state.end_triggered_this_turn:
        state.turns_left -= 1
    state.end_triggered_this_turn = False
    state.placed_this_turn = set()
    state.specials_used = set()
    state.monk_used = False

    if not state.game_over:
        state.current_player = (current + 1) % state.num_players  # clockwise
        state.pending.append(Decision(MAIN))


def objectives_met(state: GameState, who: int) -> list[int]:
    """The Objectives on the table that this player's collections meet now."""
    player = state.players[who]
    return [i for i in state.objectives if met(i, player.collections, state.variant)]


def _offer_objectives(state: GameState) -> bool:
    """Objectives expansion: at the end of a turn's steps, ask the first player (from the
    one whose turn it is) who has no Objective and meets one not passed on. True if
    somebody was asked. A passed Objective that is no longer met is forgotten, so it is
    offered again when met anew."""
    for who in _everyone_from(state, state.current_player):
        player = state.players[who]
        if player.objective is not None:
            continue
        now = objectives_met(state, who)
        player.declined &= set(now)
        if any(i not in player.declined for i in now):
            state.pending.append(Decision(OBJECTIVE, player=who, optional=True))
            return True
    return False


# --- Scoring -------------------------------------------------------------------------


def card_score(card: Card, collection: list[Card], player: PlayerState | None = None,
               state: GameState | None = None, index: int | None = None) -> int:
    """Points one card is worth at the end, inside its collection (§5, §10).
    `index` is the card's position in the collection (needed by Ara)."""
    points = card.points
    e = card.effect
    if e == "balena":            # +1 for each OTHER Sea card in the same collection
        points += sum(1 for c in collection if c.family == SEA) - 1
    elif e == "ara" and index is not None:  # +3 if directly above or below another Ara
        neighbours = collection[max(0, index - 1):index] + collection[index + 1:index + 2]
        if any(c.effect == "ara" for c in neighbours):
            points += 3
    if player is None:
        return points
    all_cards = [c for col in player.collections for c in col]
    if e == "coniglio":          # +1 for every 2 cards in your hand
        points += len(player.hand) // 2
    elif e == "gallina":         # +2 for each Chick in your collections
        points += 2 * sum(c.effect == "pulcino" for c in all_cards)
    elif e == "ape":             # +1 for each Lawn origami in your collections (itself too)
        points += sum(c.family == card.family for c in all_cards)
    elif e == "formica":         # with 2 or more Ants, each is worth 5
        if sum(c.effect == "formica" for c in all_cards) >= 2:
            points = 5
    elif e == "tirannosauro":    # +1 for each card in your hand
        points += len(player.hand)
    elif e == "anaconda":        # +1 per point of difference between your collections
        sums = [sum(c.points for c in col) for col in player.collections]
        points += abs(sums[0] - sums[1])
    elif e == "orso_polare":     # +1 for each Rice Paper in your hand
        points += player.hand.count(RICE_PAPER)
    elif e == "triceratopo" and state is not None:  # +2 per player with fewer cards in hand
        points += 2 * sum(len(p.hand) < len(player.hand) for p in state.players)
    return points


def score(player: PlayerState, state: GameState | None = None) -> int:
    """§5: points of every card in both collections, covered or not, plus Scoring effects.
    Pass the state too for effects that compare players (Triceratopo, Kappa)."""
    total = sum(card_score(card, collection, player, state, index)
                for collection in player.collections for index, card in enumerate(collection))
    if player.objective is not None:   # Objectives expansion
        total += OBJECTIVES[player.objective].points
    if state is not None:
        total += _kappa_bonus(state, player) + character_bonus(state, player)
    return total


def character_bonus(state: GameState, player: PlayerState) -> int:
    """End-of-game points from the Characters in the middle (§10.3). "Most" and
    "fewest" include ties: every tied player scores (§11)."""
    if not state.characters:
        return 0
    players = state.players

    def best(measure, most=True) -> bool:
        values = [measure(p) for p in players]
        return measure(player) == (max(values) if most else min(values))

    def origami(p):
        return [c for col in p.collections for c in col]

    bonus = 0
    for card in state.characters:
        e = card.effect
        if e == "attore_giallo":     # >= 2 origami of every family in the game
            families = families_in_game(state.variant)
            mine = origami(player)
            if families and all(sum(c.family == f for c in mine) >= 2 for f in families):
                bonus += 5
        elif e == "attore_rosso" and best(lambda p: len(p.hand), most=False):
            bonus += 3
        elif e == "lottatore_di_sumo_giallo" and best(lambda p: len(p.hand)):
            bonus += 5
        elif e == "lottatore_di_sumo_rosso" and best(lambda p: len(origami(p))):
            bonus += 3
        elif e == "samurai_giallo" and best(lambda p: len({c.name for c in origami(p)})):
            bonus += 5
        elif e == "samurai_rosso" and best(lambda p: len({c.name for c in origami(p)}),
                                           most=False):
            bonus += 5
    return bonus


def _kappa_bonus(state: GameState, player: PlayerState) -> int:
    """Each Kappa in play gives +5 to the player(s) with the most Legendary origami."""
    kappas = sum(c.effect == "kappa" for p in state.players for col in p.collections for c in col)
    if not kappas:
        return 0
    stars = [sum(c.family == LEGENDARY for col in p.collections for c in col)
             for p in state.players]
    mine = sum(c.family == LEGENDARY for col in player.collections for c in col)
    return 5 * kappas if mine == max(stars) else 0


def standing(state: GameState, player: int) -> tuple[int, int]:
    """What decides the ranking (§5): points first, then cards left in hand."""
    p = state.players[player]
    return score(p, state), len(p.hand)


def winners(state: GameState) -> list[int]:
    """§5: every player who wins. More than one means a shared victory."""
    best = max(standing(state, i) for i in range(state.num_players))
    return [i for i in range(state.num_players) if standing(state, i) == best]


def winner(state: GameState) -> int | None:
    """§5: the winning player's index, or None for a shared victory."""
    w = winners(state)
    return w[0] if len(w) == 1 else None
