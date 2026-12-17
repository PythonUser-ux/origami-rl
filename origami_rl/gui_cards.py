"""The "Show cards" page of the start screen: every card picture, one at a time, big,
to check how good each one is.

A card whose picture should be taken again can be marked ("New photo"): the marks are
kept in assets/retake.txt (one card name per line), so they survive closing the game
and can be worked through later with tools/extract_cards.py.

Keys: Left / Right = previous / next card, R = mark or unmark, Esc = back.
"""

from pathlib import Path

import pygame

from origami_rl.engine.cards import (
    CHARACTER, CHARACTER_PAIRS, FAMILIES, FAMILY_KEYS, NO_FAMILY, RICE_PAPER, Card,
)
from origami_rl.i18n import t

PROJECT = Path(__file__).resolve().parents[1]
CARD_DIR = PROJECT / "assets" / "cards"
RETAKE_FILE = PROJECT / "assets" / "retake.txt"

WHITE = (245, 245, 240)
GREY = (150, 170, 160)
GLOW = (255, 214, 0)
RED = (200, 70, 60)
BUTTON = (40, 60, 90)
BUTTON_HOVER = (70, 100, 150)
BACKGROUND = (24, 92, 60)
BIG = (500, 700)      # the card, twice its file size (250 x 350)


def every_card() -> list[Card]:
    """Every card that has (or should have) a picture: the families in their fixed order,
    the Rice Paper, then each Character in yellow and red."""
    cards = [card for family in FAMILIES.values() for card, _ in family]
    cards.append(RICE_PAPER)
    cards += [card for pair in CHARACTER_PAIRS.values() for card in pair]
    return cards


def source_photos() -> dict[str, str]:
    """Card name -> the photo it was cut from (as tools/extract_cards.py knows it)."""
    try:
        from tools.extract_cards import PHOTOS
    except Exception:   # the tool cannot be loaded: just leave this out
        return {}
    found = {name: photo for photo, (_, boxes) in PHOTOS.items() for name in boxes}
    retaken = PROJECT / "assets" / "source" / "retake"   # photographed again, one by one
    found.update({path.stem: f"retake/{path.name}" for path in retaken.glob("*.jpg")})
    return found


def load_marks(path: Path = RETAKE_FILE) -> set[str]:
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf8").splitlines() if line.strip()}


def save_marks(marks: set[str], cards: list[Card], path: Path = RETAKE_FILE) -> None:
    """Written in the slideshow's order, so the file reads like the deck."""
    order = [card.name for card in cards if card.name in marks]
    order += sorted(marks - set(order))
    if order:
        path.write_text("\n".join(order) + "\n", encoding="utf8")
    elif path.exists():
        path.unlink()


class CardViewer:
    """One card at a time. draw() / click() / key() are called by the start screen."""

    def __init__(self, surface, images, back, marks_file: Path = RETAKE_FILE):
        self.surface = surface
        self.images = images
        self.back = back                  # function: leave the page
        self.cards = every_card()
        self.index = 0
        self.marks_file = marks_file
        self.marks = load_marks(marks_file)
        self.photos = source_photos()
        self.only_marked = False          # go through the marked cards only
        self._sizes: dict[str, tuple[int, int]] = {}   # card name -> its file's size
        self.buttons: list[tuple[pygame.Rect, object]] = []
        self.font = pygame.font.SysFont("arial", 20)
        self.small = pygame.font.SysFont("arial", 16)
        self.title = pygame.font.SysFont("arial", 34, bold=True)

    # --- moving and marking ------------------------------------------------------------

    def shown_cards(self) -> list[int]:
        """The positions the arrows go through."""
        if self.only_marked:
            marked = [i for i, card in enumerate(self.cards) if card.name in self.marks]
            if marked:
                return marked
        return list(range(len(self.cards)))

    def step(self, change: int) -> None:
        order = self.shown_cards()
        here = order.index(self.index) if self.index in order else -1
        if here == -1:   # (the card on screen was just unmarked) the nearest one
            here = next((k for k, i in enumerate(order) if i > self.index), 0) - (change > 0)
        self.index = order[(here + change) % len(order)]

    def toggle_mark(self) -> None:
        self.marks ^= {self.card.name}
        save_marks(self.marks, self.cards, self.marks_file)

    def toggle_only_marked(self) -> None:
        self.only_marked = not self.only_marked and bool(self.marks)
        if self.only_marked and self.card.name not in self.marks:
            self.step(1)

    @property
    def card(self) -> Card:
        return self.cards[self.index]

    # --- events --------------------------------------------------------------------------

    def key(self, event) -> bool:
        """True if the key was used here."""
        if event.type != pygame.KEYDOWN:
            return False
        if event.key in (pygame.K_RIGHT, pygame.K_SPACE, pygame.K_PAGEDOWN):
            self.step(1)
        elif event.key in (pygame.K_LEFT, pygame.K_BACKSPACE, pygame.K_PAGEUP):
            self.step(-1)
        elif event.key == pygame.K_HOME:
            self.index = self.shown_cards()[0]
        elif event.key == pygame.K_END:
            self.index = self.shown_cards()[-1]
        elif event.key == pygame.K_r:
            self.toggle_mark()
        elif event.key == pygame.K_ESCAPE:
            self.back()
        else:
            return False
        return True

    def click(self, pos) -> None:
        for rect, on_click in self.buttons:
            if rect.collidepoint(pos):
                on_click()
                return

    # --- drawing -------------------------------------------------------------------------

    def _button(self, label, rect, on_click, hover_pos, color=None, selected=False):
        rect = pygame.Rect(rect)
        fill = color or (BUTTON_HOVER if rect.collidepoint(hover_pos) else BUTTON)
        pygame.draw.rect(self.surface, fill, rect, border_radius=8)
        if selected:
            pygame.draw.rect(self.surface, GLOW, rect, width=2, border_radius=8)
        img = self.font.render(label, True, WHITE)
        self.surface.blit(img, img.get_rect(center=rect.center))
        self.buttons.append((rect, on_click))

    def _text(self, text, pos, font=None, color=WHITE):
        self.surface.blit((font or self.font).render(text, True, color), pos)

    def _kind(self, card: Card) -> str:
        if card.family == CHARACTER:
            return t("cards_character")
        if card.family == NO_FAMILY:
            return t("cards_no_family")
        return t(f"family_{FAMILY_KEYS[card.family]}")

    def draw(self, hover_pos) -> None:
        from origami_rl.family_symbols import family_icon
        self.buttons = []
        s, card = self.surface, self.card
        s.fill(BACKGROUND)
        marked = card.name in self.marks

        # the card, big (blit_card: drawn again sharp at the window's real size)
        spot = pygame.Rect((150, 100), BIG)
        if marked:
            pygame.draw.rect(s, RED, spot.inflate(16, 16), width=5, border_radius=18)
        self.images.blit_card(s, card, spot)

        # right: name, family, file, the card at its real size, marking
        x = 720
        self._text(card.name, (x, 100), self.title, GLOW)
        y = 152
        if 0 <= card.family < len(FAMILY_KEYS):
            s.blit(family_icon(FAMILY_KEYS[card.family], 26), (x, y))
            self._text(self._kind(card), (x + 36, y + 2))
        else:
            self._text(self._kind(card), (x, y + 2))
        path = CARD_DIR / f"{card.name}.png"
        lines = [t("cards_position", n=self.index + 1, total=len(self.cards))]
        if path.exists():
            if card.name not in self._sizes:   # read each file's size once
                self._sizes[card.name] = pygame.image.load(path).get_size()
            w, h = self._sizes[card.name]
            lines.append(t("cards_file", file=path.name, w=w, h=h))
        else:
            lines.append(t("cards_no_picture"))
        if card.name in self.photos:
            lines.append(t("cards_photo", photo=self.photos[card.name]))
        for i, line in enumerate(lines):
            self._text(line, (x, 196 + i * 26), self.small, GREY)

        self._text(t("cards_real_size"), (x, 290), self.small, GREY)
        self.images.blit_card(s, card, (x, 314, 250, 350))

        mark = t("cards_marked") if marked else t("cards_mark")
        self._button(mark, (x + 290, 314, 330, 50), self.toggle_mark, hover_pos,
                     color=RED if marked else None)
        self._text(t("cards_mark_hint"), (x + 290, 372), self.small, GREY)
        count = len(self.marks)
        self._text(t("cards_marked_count", n=count), (x + 290, 420), self.font)
        if count:
            label = t("cards_only_marked")
            self._button(label, (x + 290, 454, 330, 40), self.toggle_only_marked, hover_pos,
                         selected=self.only_marked)
            self._text(t("cards_saved_in", file="assets/retake.txt"), (x + 290, 502),
                       self.small, GREY)

        # bottom: < previous   next >   Back
        self._button("<", (560, 812, 60, 50), lambda: self.step(-1), hover_pos)
        self._button(">", (820, 812, 60, 50), lambda: self.step(1), hover_pos)
        here = self.shown_cards()
        label = self.font.render(f"{here.index(self.index) + 1 if self.index in here else '-'}"
                                 f" / {len(here)}", True, WHITE)
        s.blit(label, label.get_rect(center=(720, 837)))
        self._button(t("setup_back"), (1180, 812, 160, 50), self.back, hover_pos)
        self._text(t("cards_keys"), (150, 826), self.small, GREY)
