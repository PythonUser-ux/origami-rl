"""Moving cards on the game table: drawing, discarding and playing are animated.

The table is drawn again from scratch every frame (gui_table.Screen.draw), straight from
the game state. So nothing moves by itself: a card taken from the Draw Line would just
vanish there and appear in a hand. To show the movement (as the web version does, see
web/src/client/animate.ts):

  1. every frame the Screen notes WHERE the cards it drew are: a `Snapshot`
     (the deck, the discard pile, the Draw Line, each player's hand, the card being
     played, every collection, other cards);
  2. `compare(before, now)` finds the cards that ARRIVED in a hand, the Draw Line, the
     discard pile, the "being played" spot or a collection since the previous frame, and
     where each one came FROM (the card that left that place: same card name; or, for a
     card nobody could see go, the deck);
  3. a copy of each card flies from there to its new place (`Flights`), on a small arc,
     in FLY_MS; its new place stays empty until it lands. One card at a time: the next
     leaves PAUSE_MS after the previous one landed, and the game makes its next move
     only when they all landed (`free_at`), so each flight clearly belongs to one move.

Face down: a card from the deck into an opponent's hand stays hidden (a card back).
A card taken from the Draw Line by an opponent flies face up (everybody saw it), and
becomes a back when it lands.
"""

from dataclasses import dataclass, field

import pygame

from origami_rl import prefs

FLY_MS = 500          # how long a card flies
PAUSE_MS = 200        # between two flights, and before the next move after a flight
MAX_FLIGHTS = 12      # more arrivals at once (a new deal, a big jump): no animation
MAX_QUEUE_MS = 2500   # flights waiting longer than this (many fast clicks): skip them


@dataclass
class Snapshot:
    """Where the cards were drawn in one frame (canvas pixels)."""

    deck: pygame.Rect | None = None
    discard: list = field(default_factory=list)   # the pile's cards (bottom .. top)
    discard_rect: pygame.Rect | None = None       # where its top card is
    line: list = field(default_factory=list)      # [(card, rect)] the Draw Line
    hands: dict = field(default_factory=dict)     # seat -> [(card or None, rect)]
    in_play: list = field(default_factory=list)   # [(card, rect)] the card being played
    collections: dict = field(default_factory=dict)   # (seat, 0 or 1) -> [(card, rect)]
    other: list = field(default_factory=list)     # [(card, rect)] set aside, Characters


@dataclass
class Flight:
    card: object            # the card shown flying (None: a card back)
    start: pygame.Rect
    end: pygame.Rect
    began: int              # milliseconds (pygame.time.get_ticks())
    hide: tuple | None      # the landing spot to keep empty until it lands


def _fresh(before: list, now: list) -> list[int]:
    """Positions in `now` holding cards that were not in `before`, counting copies
    (two Gatto before, three now: one is new)."""
    left: dict = {}
    for card in before:
        left[card] = left.get(card, 0) + 1
    out = []
    for i, card in enumerate(now):
        if left.get(card, 0) > 0:
            left[card] -= 1
        else:
            out.append(i)
    return out


def _gone(before: list, now: list) -> list:
    """The (card, rect) of `before` whose card is no longer in `now` (counting copies)."""
    left: dict = {}
    for card, _ in now:
        left[card] = left.get(card, 0) + 1
    out = []
    for card, rect in before:
        if left.get(card, 0) > 0:
            left[card] -= 1
        else:
            out.append((card, rect))
    return out


def _take(pool: list, card) -> pygame.Rect | None:
    """Remove `card` from a list of (card, rect) and return its rect (None: not there)."""
    for i, (c, rect) in enumerate(pool):
        if c == card:
            del pool[i]
            return rect
    return None


def compare(before: Snapshot, now: Snapshot) -> list[tuple]:
    """The moves between two frames: [(card shown flying or None, from rect, to rect,
    landing spot)], for the cards that arrived in a hand, the Draw Line or the pile."""
    if before is None or before.deck is None or now.deck is None:
        return []
    # Where cards LEFT (with the rect they had): each can feed one arrival
    left_line = _gone(before.line, now.line)
    left_other = _gone(before.other, now.other)
    left_other += _gone(before.in_play, now.in_play)
    for key, cards in before.collections.items():   # (cards taken out of a collection)
        left_other += _gone(cards, now.collections.get(key, []))
    left_hand = {seat: _gone([(c, r) for c, r in before.hands.get(seat, []) if c is not None],
                             [(c, r) for c, r in now.hands.get(seat, []) if c is not None])
                 for seat in before.hands}
    hidden_out = {seat: len(before.hands.get(seat, [])) - len(now.hands.get(seat, []))
                  for seat in before.hands
                  if any(c is None for c, _ in before.hands.get(seat, []))}
    backs = {seat: [r for c, r in before.hands.get(seat, []) if c is None] for seat in hidden_out}
    pile_taken = []     # cards taken back off the discard pile (Geisha, Mercante...)
    if len(now.discard) < len(before.discard) and before.discard_rect is not None:
        pile_taken = [(c, before.discard_rect)
                      for c in before.discard[len(now.discard):]]

    def source(card, hidden_ok: bool):
        """Where `card` came from: the place it left, else a hidden hand, else the deck."""
        for pool in (left_line, pile_taken, left_other, *left_hand.values()):
            rect = _take(pool, card)
            if rect is not None:
                return rect, True
        if hidden_ok:
            for seat, n in hidden_out.items():
                if n > 0 and backs[seat]:
                    hidden_out[seat] -= 1
                    return backs[seat][-1], True
        return before.deck, False

    moves = []
    # 1. the discard pile: each new card, from wherever it was
    new_pile = now.discard[len(before.discard):] if len(now.discard) > len(before.discard) else []
    for card in new_pile:
        start, _ = source(card, hidden_ok=True)
        moves.append((card, start, now.discard_rect, tuple(now.discard_rect), 3))
    # 2. the Draw Line: new cards (refilled from the deck, or put back from a hand)
    line_cards = [c for c, _ in now.line]
    for i in _fresh([c for c, _ in before.line], line_cards):
        card, rect = now.line[i]
        start, _ = source(card, hidden_ok=False)
        moves.append((card, start, rect, tuple(rect), 4))
    # 3. hands you can see: new cards, from the line / pile / another hand / the deck
    for seat, cards in now.hands.items():
        if not cards or cards[0][0] is None:
            continue
        for i in _fresh([c for c, _ in before.hands.get(seat, []) if c is not None],
                        [c for c, _ in cards]):
            card, rect = cards[i]
            start, _ = source(card, hidden_ok=True)
            moves.append((card, start, rect, tuple(rect), 0))
    # 4. playing: into the "being played" spot (from a hand, the line...), and from there
    #    (or straight from anywhere) into a collection; also moves between collections
    for card, rect in [now.in_play[i] for i in _fresh([c for c, _ in before.in_play],
                                                       [c for c, _ in now.in_play])]:
        start, _ = source(card, hidden_ok=True)
        moves.append((card, start, rect, tuple(rect), 1))
    for key, cards in now.collections.items():
        for i in _fresh([c for c, _ in before.collections.get(key, [])], [c for c, _ in cards]):
            card, rect = cards[i]
            start, _ = source(card, hidden_ok=True)
            moves.append((card, start, rect, tuple(rect), 2))
    # 5. hidden hands: one more card back each, face up if everybody saw where it was
    for seat, cards in now.hands.items():
        if not cards or cards[0][0] is not None:
            continue
        extra = len(cards) - len(before.hands.get(seat, []))
        seen = left_line + pile_taken + left_other + [x for p in left_hand.values() for x in p]
        for k in range(max(0, extra)):
            rect = cards[len(cards) - extra + k][1]
            if seen:
                card, start = seen.pop(0)
                for pool in (left_line, pile_taken, left_other, *left_hand.values()):
                    if _take(pool, card) is not None:
                        break
                moves.append((card, start, rect, tuple(rect), 0))
            else:
                moves.append((None, before.deck, rect, tuple(rect), 0))
    # in the order things happen: taken into a hand, played, put in a collection,
    # discarded, and the Draw Line refilled last
    moves.sort(key=lambda move: move[4])
    return [move[:4] for move in moves]


class Flights:
    """The cards flying now. The Screen calls update() once per frame with what it drew,
    asks hidden() which landing spots to leave empty, and draw() at the end."""

    def __init__(self):
        self.before: Snapshot | None = None
        self.key = None          # (the game, its state): another one = no animation
        self.active: list[Flight] = []

    def update(self, key, now: Snapshot, ms: int) -> None:
        if key != self.key:      # a new game, Undo, a restored game: just look
            self.key, self.before, self.active = key, now, []
            return
        moves = compare(self.before, now)
        self.before = now
        if not prefs.get("animations"):   # switched off: the cards are simply there
            self.active = []
            return
        self.active = [f for f in self.active if ms - f.began < FLY_MS + PAUSE_MS]
        if len(moves) > MAX_FLIGHTS:
            return
        # one after the other: each leaves when the one before landed, plus a pause
        nxt = max(ms, self.free_at())
        if moves and nxt - ms > MAX_QUEUE_MS:      # too far behind: drop the waiting ones
            self.active = [f for f in self.active if f.began <= ms]
            nxt = ms
        for card, start, end, hide in moves:
            self.active.append(Flight(card, pygame.Rect(start), pygame.Rect(end), nxt, hide))
            nxt += FLY_MS + PAUSE_MS

    def free_at(self) -> int:
        """When the last card will have landed, plus a pause: the next move waits for it
        (0: nothing flying)."""
        return max((f.began + FLY_MS + PAUSE_MS for f in self.active), default=0)

    def hidden(self, ms: int) -> set:
        """The landing spots of the cards still flying (drawn empty until they land)."""
        return {f.hide for f in self.active if f.hide is not None and ms - f.began < FLY_MS}

    def draw(self, surface, images, ms: int) -> None:
        """The flying cards, on top of everything (through `images`, so they stay sharp
        when the canvas is stretched to the window)."""
        for f in self.active:
            p = (ms - f.began) / FLY_MS
            if p < 0 or p >= 1:
                continue
            ease = 1 - (1 - p) ** 3                       # fast start, gentle landing
            x = f.start.x + (f.end.x - f.start.x) * ease
            y = f.start.y + (f.end.y - f.start.y) * ease
            distance = ((f.end.x - f.start.x) ** 2 + (f.end.y - f.start.y) ** 2) ** 0.5
            y -= min(60, distance / 4) * 4 * ease * (1 - ease)   # a small arc, up then down
            w = f.start.w + (f.end.w - f.start.w) * ease
            h = f.start.h + (f.end.h - f.start.h) * ease
            rect = pygame.Rect(round(x), round(y), round(w), round(h))
            pygame.draw.rect(surface, (10, 40, 25), rect.move(4, 6), border_radius=6)
            if f.card is None:
                images.blit_back(surface, rect, named=True)   # the deck's back, all the way
            else:
                images.blit_card(surface, f.card, rect)
