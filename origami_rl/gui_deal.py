"""The opening deal, shown face up (RULES.md §2), before a game in the window starts.

The engine deals the whole starting hands at once (state.new_game). This screen replays
that deal so the players can see the rule at work: one card at a time, seat after seat,
face up, and a seat that already has 10 folds or more gets no more cards. Then it says
who starts (the fewest folds) and waits for a click.

Nothing here changes the game: it only shows the hands that new_game already made.
"""

import pygame

from origami_rl.engine.state import STARTING_FOLDS
from origami_rl.i18n import t
from origami_rl import prefs

CARD_MS = 370          # one card every this many milliseconds
GOLD = (255, 214, 0)
WHITE = (245, 245, 240)
MUTED = (190, 205, 195)


def deal_order(hands):
    """The deal one card at a time, rebuilt from the hands it made: (seat, card) pairs.

    new_game goes round the seats giving one card each, skipping a seat that already has
    10 folds; each hand lists its cards in the order they came. So going round the seats
    again and taking each hand's next card (skipping hands that are used up) gives back
    exactly the same order."""
    given = [0] * len(hands)
    order, seat = [], 0
    while any(given[i] < len(hand) for i, hand in enumerate(hands)):
        if given[seat] < len(hands[seat]):
            order.append((seat, hands[seat][given[seat]]))
            given[seat] += 1
        seat = (seat + 1) % len(hands)
    return order


class Deal:
    """The deal screen of one game. Made when the game starts (its hands are untouched).
    An online game gives the hands as dealt instead (`opening`: (hands, who starts)),
    since its table has already moved on."""

    def __init__(self, game, now: int, sounds=None, opening=None):
        hands, starting = opening or ([list(p.hand) for p in game.state.players],
                                      game.state.starting_player)
        self.order = deal_order(hands)
        self.starting = starting
        self.start = now
        self.sounds = sounds
        self.shown = 0           # cards on screen so far (to play a sound for each new one)
        self.go_rect = pygame.Rect(0, 0, 0, 0)

    def dealt(self, now: int) -> int:
        """How many cards have been dealt by now (animations off: all of them at once)."""
        if not prefs.get("animations"):
            return len(self.order)
        return min(len(self.order), max(0, (now - self.start) // CARD_MS + 1))

    def finished(self, now: int) -> bool:
        return self.dealt(now) >= len(self.order)

    def click(self, pos, now: int) -> bool:
        """A click: while dealing, show the rest at once; afterwards, Play. True = done."""
        if not self.finished(now):
            self.start -= len(self.order) * CARD_MS    # skip to the end of the deal
            return False
        return True

    def draw(self, screen, game, mouse, now: int) -> None:
        surface, images = screen.surface, screen.images
        n = self.dealt(now)
        if n > self.shown and self.sounds is not None:
            self.sounds.play("take")
        self.shown = n

        # A box over the table (the side panel stays visible), as Farfalla's look
        box = pygame.Rect(24, 24, screen.panel_x - 48, 900 - 48)
        images.cover(box)
        pygame.draw.rect(surface, (20, 20, 30), box, border_radius=14)
        pygame.draw.rect(surface, GOLD, box, width=3, border_radius=14)
        screen.text(t("deal_title"), (box.x + 28, box.y + 20), screen.title, GOLD)

        # One row per seat: name, folds so far, and its cards face up
        seats = game.state.num_players
        top, bottom = box.y + 70, box.bottom - 90
        row_h = min(200, (bottom - top) // seats)
        card_h = row_h - 16
        card_w = card_h * 2 // 3
        name_w = 230
        for seat in range(seats):
            y = top + seat * row_h
            cards = [c for s, c in self.order[:n] if s == seat]
            folds = sum(c.folds for c in cards)
            done = folds >= STARTING_FOLDS
            screen.text(screen.fit_text(game.name(seat), name_w - 20, screen.font),
                        (box.x + 28, y + 6), screen.font, WHITE)
            label = t("deal_folds", n=folds, goal=STARTING_FOLDS)   # gold once it is enough
            screen.text(label, (box.x + 28, y + 32), screen.title, GOLD if done else MUTED)
            room = box.right - 28 - (box.x + name_w)
            step = min(card_w + 8, (room - card_w) // max(1, len(cards) - 1)) if cards else 0
            for i, card in enumerate(cards):
                rect = pygame.Rect(box.x + name_w + i * step, y, card_w, card_h)
                pygame.draw.rect(surface, (10, 10, 15), rect.move(3, 3), border_radius=6)
                images.blit_card(surface, card, rect, screen.copies.get(card.name))
                if seat == self.order[n - 1][0] and i == len(cards) - 1 and n < len(self.order):
                    images.ring(surface, GOLD, rect.inflate(6, 6), 3, 8)   # the card just dealt

        # The end: who starts, and the Play button
        if self.finished(now):
            totals = [sum(c.folds for s, c in self.order if s == seat) for seat in range(seats)]
            tie = totals.count(min(totals)) > 1     # then the starting player was drawn at random
            key = ("deal_starts_tie" if tie else "deal_starts") + ("_you" if self.starting == 0 else "")
            screen.text(t(key, name=game.name(self.starting)),   # (seat 0: you, "You start")
                        (box.x + 28, box.bottom - 62), screen.title, GOLD)
            self.go_rect = pygame.Rect(box.right - 200, box.bottom - 70, 172, 46)
            hovered = self.go_rect.collidepoint(mouse)
            pygame.draw.rect(surface, (255, 228, 90) if hovered else GOLD, self.go_rect,
                             border_radius=8)
            label = screen.font.render(t("deal_go"), True, (40, 30, 0))
            surface.blit(label, label.get_rect(center=self.go_rect.center))
        else:
            screen.text(t("deal_skip"), (box.x + 28, box.bottom - 50), screen.small, MUTED)
