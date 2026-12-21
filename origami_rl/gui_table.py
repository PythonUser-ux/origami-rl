"""The game table: the layout, the card pictures (Images) and the drawing of the whole
table (Screen), plus what a click on it points at (Target). It only draws what the
Controller (gui_controller.py) knows; gui.py runs the window.
"""

import copy
from dataclasses import dataclass
from pathlib import Path

import pygame

from origami_rl.engine.cards import Card, is_character
from origami_rl.engine.objectives import OBJECTIVES
from origami_rl.engine.rules import (
    Action, Discard, Give, Pass, Pay, Pick, Place, PlayCard, PlayDiscard, StartDraw, Take,
    TakeTopDiscard, UseSpecial, objectives_met, draw_budget, active, score, winners,
    hand_limit, hand_limit_changes, HAND_SIZE_LIMIT,
)
from origami_rl.engine.state import (
    CHOOSE_PLAY, DISCARD_POOL, DRAW, MAIN, PAY, PLACE, REPLACE_LINE, TAKE, TAKE_OR_PLAY,
    GameState,
)
from origami_rl.i18n import LANGUAGES, get_language, set_language, t
from origami_rl.gui_text import TextField
from origami_rl.gui_flags import LANGUAGE_NAMES, draw_flag
from origami_rl.play import describe_action, describe_decision
from origami_rl.gui_controller import OPPONENT, UNDO, YOU, Controller, DrawTake, payment_ways
from origami_rl.gui_flights import Flights, Snapshot
from origami_rl import prefs

CARD_DIR = Path("assets/cards")
OBJECTIVE_DIR = Path("assets/objectives")   # photos of the Objective cards: <key>.jpg
OBJ_ROWS = 3   # rows of Objective cards in sight (6 cards); the mouse wheel: the others

# --- Window layout (pixels) --------------------------------------------------------
WIDTH, HEIGHT = 1440, 900
PANEL_X = 1060                      # the right-hand panel starts here (on a 1440 canvas)
PANEL_W = 324                       # ...and its width from there (narrowed twice: -10%, -5%)
LOG_KEEP, LOG_SHOWN = 30, 9         # the moves list: the last 30, 9 in sight (wheel: more)
MAX_GAME_WIDTH = 2560               # the table grows to fill wide screens, up to this
BIG = (106, 159)                    # Draw Line and discard pile
HAND = (106, 159)                   # your hand
HAND_GROW = 1.35                    # the hand card under the mouse grows this much
HAND_SPREAD = 22                    # ...and the others slide this far away from it
SMALL = (85, 127)                   # collections
MINI = (68, 102)                    # opponents' collections with 3+ players
BACK = (64, 95)                     # the opponent's hidden hand
OVERLAP = 30                        # how much of a covered card stays visible
OPP_ROWS = (30, 150)                # y of the opponent's two collections
MY_ROWS = (456, 572)                # y of your two collections
MID_Y = 288                         # y of the deck, discard pile and Draw Line
HAND_Y = 708                        # (a little above the bottom: the taskbar)
COLL_X = 330                        # collections start here

FELT = (24, 92, 60)
FELT_DARK = (16, 70, 45)
WHITE = (245, 245, 240)
GLOW = (255, 214, 0)
SHADOW = (10, 40, 25)
BUTTON = (40, 60, 90)
BUTTON_HOVER = (70, 100, 150)
OFF = (140, 150, 160)                # a switched-off button's picture

OPPONENT_DELAY_MS = 600             # pause between the opponent's moves, so you can follow


# --- Drawing -------------------------------------------------------------------------


@dataclass
class Target:
    """Something on screen you can click or hover."""

    rect: pygame.Rect
    card: Card | None = None      # shown big when hovered
    action: Action | None = None  # chosen when clicked (only if legal)
    on_click: object = None       # or: a function to run when clicked (menu buttons)


class Images:
    """Loads each card picture once, and keeps resized copies.

    Sharpness: every screen is drawn on a 1440 x 900 canvas, which is then stretched to
    the window (x 1.2 in full screen on a 1920 x 1080 monitor). A stretched card would
    be resized TWICE (file -> canvas -> window) and look blurry. So the screens draw
    cards with blit_card / blit_back, which also write down where each card went
    (`drawn`); after the stretch, sharpen() draws every card again straight onto the
    window, resized only once, from the original picture."""

    def __init__(self):
        self._original: dict[str, pygame.Surface] = {}
        self._sized: dict[tuple, pygame.Surface] = {}
        self.canvas_w = WIDTH   # the width of the canvas being shown (a game can be wider)
        self.font = pygame.font.SysFont("arial", 14, bold=True)
        self.drawn: list[tuple] = []  # this frame: ("card", card, rect, copies), ("back",
                                      # rect) and ("overlay", rect): something on top

    def blit_card(self, surface, card: Card, rect, copies=None) -> None:
        rect = pygame.Rect(rect)
        surface.blit(self.card(card, rect.size, copies), rect)
        self.drawn.append(("card", card, rect, copies))

    def blit_back(self, surface, rect, named: bool | None = None) -> None:
        """A card back. named: with "ORIGAMI" on it (default: only big backs; a flying card
        from the deck keeps it at every size, so it stays the deck's back all the way)."""
        rect = pygame.Rect(rect)
        surface.blit(self.back(rect.size, named), rect)
        self.drawn.append(("back", rect, named))

    def ring(self, surface, color, rect, width, radius) -> None:
        """A glowing outline around a card (drawn again, sharp, by sharpen)."""
        rect = pygame.Rect(rect)
        pygame.draw.rect(surface, color, rect, width=width, border_radius=radius)
        self.drawn.append(("ring", rect, color, width, radius))

    def cover(self, rect) -> None:
        """Something was drawn over the cards here (it stays on top after sharpen)."""
        self.drawn.append(("overlay", pygame.Rect(rect)))

    def sharpen(self, window, stretched, area, dx: int = 0) -> None:
        """Draw this frame's cards again on the window, at the window's real size.
        dx: how far right the drawing was moved on the canvas (a centred menu)."""
        sx, sy = area.w / self.canvas_w, area.h / HEIGHT
        for item in self.drawn:
            r = (item[2] if item[0] == "card" else item[1]).move(dx, 0)
            if sx == 1 and sy == 1:
                break  # the window shows the canvas as it is: already sharp
            left, top = area.x + round(r.x * sx), area.y + round(r.y * sy)
            spot = pygame.Rect(left, top, area.x + round(r.right * sx) - left,
                               area.y + round(r.bottom * sy) - top)
            if item[0] == "card":
                window.blit(self.card(item[1], spot.size, item[3]), spot)
            elif item[0] == "back":
                window.blit(self.back(spot.size, item[2]), spot)
            elif item[0] == "ring":
                _, _, color, width, radius = item
                pygame.draw.rect(window, color, spot, width=max(1, round(width * sx)),
                                 border_radius=round(radius * sx))
            else:  # put back what covered the cards (from the stretched canvas)
                window.blit(stretched, spot, area=spot.move(-area.x, -area.y))
        self.drawn = []

    def card(self, card: Card, size: tuple[int, int], copies: int | None = None) -> pygame.Surface:
        """The card's picture at this size. If `copies` is given, a badge with the real
        number covers the corner where the card prints it (always: with 2+ copies of a
        family the printed number is wrong, and on many pictures that corner is cut off)."""
        key = (card.name, size, copies)
        if key not in self._sized:
            if card.name not in self._original:
                path = CARD_DIR / f"{card.name}.png"
                self._original[card.name] = (pygame.image.load(path).convert_alpha()
                                             if path.exists() else self._placeholder(card))
            picture = self._original[card.name]
            if copies is not None:
                picture = self._with_copies(picture, copies)
            self._sized[key] = pygame.transform.smoothscale(picture, size)
        return self._sized[key]

    def _with_copies(self, picture: pygame.Surface, copies: int) -> pygame.Surface:
        """A copy of the picture with `copies` written on its left edge, just above the
        effect's banner: a blank spot on every card (the bottom-left corner, where the
        real cards print it, would cover the effect's text)."""
        picture = picture.copy()  # never draw on the original
        w, h = picture.get_size()
        badge = pygame.Rect(0, 0, w * 9 // 100, w * 9 // 100)   # small: it is only a reminder
        badge.midleft = (w // 50, int(h * 0.585))
        pygame.draw.ellipse(picture, (250, 246, 236), badge)
        pygame.draw.ellipse(picture, (120, 90, 60), badge, width=2)
        font = pygame.font.SysFont("arial", badge.height * 3 // 4, bold=True)
        number = font.render(str(copies), True, (60, 40, 30))
        picture.blit(number, number.get_rect(center=badge.center))
        return picture

    def _placeholder(self, card: Card) -> pygame.Surface:
        """A plain card with text, for cards that have no picture yet."""
        surface = pygame.Surface((200, 300))
        surface.fill((230, 230, 220))
        for i, line in enumerate([card.name, f"cost {card.cost}", f"folds {card.folds}",
                                  f"points {card.points}"]):
            surface.blit(self.font.render(line, True, (20, 20, 20)), (12, 12 + 22 * i))
        return surface

    def back(self, size: tuple[int, int], named: bool | None = None) -> pygame.Surface:
        """The back of a card (the deck, the opponent's hidden hand)."""
        if named is None:
            named = size[0] >= 90   # only big backs get the name, small ones overlap
        key = ("<back>", size, named)
        if key not in self._sized and (CARD_DIR / "_back.png").exists():
            # the real cards' back, from a photo (tools/extract_cards.py --retake _back)
            if "<back>" not in self._original:
                self._original["<back>"] = pygame.image.load(CARD_DIR / "_back.png").convert_alpha()
            self._sized[key] = pygame.transform.smoothscale(self._original["<back>"], size)
        if key not in self._sized:   # (no photo: a drawn stand-in)
            surface = pygame.Surface(size, pygame.SRCALPHA)
            pygame.draw.rect(surface, (35, 60, 120), surface.get_rect(), border_radius=8)
            pygame.draw.rect(surface, (220, 200, 120), surface.get_rect().inflate(-8, -8),
                             width=2, border_radius=6)
            if named:
                label = self.font.render("ORIGAMI", True, (220, 200, 120))
                room = max(1, size[0] - 18)
                if label.get_width() > room:   # a smaller card: the word shrinks with it
                    label = pygame.transform.smoothscale(
                        label, (room, max(1, round(label.get_height() * room / label.get_width()))))
                surface.blit(label, label.get_rect(center=surface.get_rect().center))
            else:
                pygame.draw.circle(surface, (220, 200, 120), (size[0] // 2, size[1] // 2), 8, 2)
            self._sized[key] = surface
        return self._sized[key]


class Screen:
    """Draws the table and remembers what can be clicked."""

    # what is typed in the name box (gui_text.TextField), by its old name
    rename_text = property(lambda self: self.rename_field.text,
                    lambda self, value: self.rename_field.set(value))

    def __init__(self, surface: pygame.Surface):
        self.surface = surface
        self.images = Images()
        self.font = pygame.font.SysFont("arial", 18)
        self.small = pygame.font.SysFont("arial", 15)
        self.objectives_font = pygame.font.SysFont("arial", 18)   # "Objectives": 20% bigger
        self.title = pygame.font.SysFont("arial", 22, bold=True)
        self.huge = pygame.font.SysFont("arial", 44, bold=True)
        self.targets: list[Target] = []
        self.copies: dict[str, int] = {}
        self.log_scroll = 0                    # moves list: how many newest ones scrolled past
        self.log_rect = pygame.Rect(0, 0, 0, 0)
        self.objectives_scroll = 0             # Objectives: how many rows scrolled past
        self.objectives_rect = pygame.Rect(0, 0, 0, 0)
        self.objective_rows = 0
        self._objective_spots: list = []       # (rect, key) of each Objective card shown
        self._objective_pictures: dict = {}    # (key, width) -> picture (None: no file)
        self.renaming: int | None = None       # the opponent seat whose name is being typed
        self.rename_field = TextField(max_len=20)   # ...and what is typed
        self.flights = Flights()               # cards moving (drawn, discarded): gui_flights
        self._hand_motion = {}                 # hand card index -> (shift x, growth): eased
        self._hand_ms = 0                      # ...as of this time
        self.language_open = False             # the language menu is open
        self._language_hover = (0, 0)
        self._language_rows = []               # (rect, language) of the open menu
        self._snap = Snapshot()                # where this frame's cards are (for flights)
        self._hidden: set = set()              # landing spots of cards still flying

    def scroll_objectives(self, steps: int) -> None:
        """The mouse wheel over the Objectives: +1 = one row further down."""
        self.objectives_scroll = max(0, min(self.objectives_scroll + steps,
                                            self.objective_rows - OBJ_ROWS))

    def objective_picture(self, key: str, width: int):
        """The photo of this Objective card, `width` pixels wide (None if not there)."""
        if (key, width) not in self._objective_pictures:
            path = OBJECTIVE_DIR / f"{key}.jpg"
            picture = None
            if path.exists():
                image = pygame.image.load(str(path)).convert()
                height = round(image.get_height() * width / image.get_width())
                picture = pygame.transform.smoothscale(image, (width, height))
            self._objective_pictures[(key, width)] = picture
        return self._objective_pictures[(key, width)]

    def scroll_log(self, steps: int, total: int) -> None:
        """The mouse wheel over the moves list: +1 = one older move, -1 = one newer."""
        self.log_scroll = max(0, min(self.log_scroll + steps,
                                     min(total, LOG_KEEP) - LOG_SHOWN))

    # The table is as wide as the window's shape allows (no black bars on a wide screen):
    # main() gives it a canvas of the right width. The panel on the right keeps its width.
    @property
    def width(self) -> int:
        return self.surface.get_width()

    @property
    def panel_x(self) -> int:
        return self.width - PANEL_W

    def wrap(self, text: str, width: int, font) -> list[str]:
        """Split a text into lines that fit in this many pixels."""
        lines, line = [], ""
        for word in text.split():
            test = f"{line} {word}".strip()
            if line and font.size(test)[0] > width:
                lines.append(line)
                line = word
            else:
                line = test
        return lines + ([line] if line else [])

    def fit_text(self, text: str, width: int, font=None) -> str:
        """Cut a text (with …) so that it fits in this many pixels."""
        font = font or self.small
        if font.size(text)[0] <= width:
            return text
        while text and font.size(text + "…")[0] > width:
            text = text[:-1]
        return text + "…"

    # small helpers
    def text(self, text, pos, font=None, color=WHITE):
        self.surface.blit((font or self.font).render(text, True, color), pos)

    def _hand(self, hand, step, hand_actions, hover_pos, ms) -> None:
        """Your hand in a row. The card under the mouse grows (upwards) and the others
        slide away from it, easing in and out over a few frames."""
        base = [pygame.Rect((20 + i * step, HAND_Y), HAND) for i in range(len(hand))]
        # Which card: the base places (not the moved ones), so the choice stays still
        # while the cards move. The rightmost wins, as it is drawn over the others.
        hovered = next((i for i in reversed(range(len(hand))) if base[i].collidepoint(hover_pos)
                        and tuple(base[i]) not in self._hidden), None)
        if hovered is None and hover_pos[1] < HAND_Y and self._hand_motion:
            # (the grown card reaches above the row: still hovered while the mouse is on it)
            was = max(self._hand_motion, key=lambda i: self._hand_motion[i][1])
            if was < len(hand) and self._hand_motion[was][1] > 0.5:
                grown = self._grown(base[was], self._hand_motion[was])
                if grown.collidepoint(hover_pos):
                    hovered = was
        ease = 1 - 0.5 ** (max(0, ms - self._hand_ms) / 35)   # half the way every 35 ms
        if not prefs.get("animations"):
            ease = 1                                         # (switched off: at once)
        self._hand_ms = ms
        motion = {}
        left_room = min(HAND_SPREAD, base[0].x - 6) if base else 0   # (not off the window)
        for i in range(len(hand)):
            goal = (0.0, 0.0)
            if hovered is not None and i != hovered:
                goal = (-left_room if i < hovered else HAND_SPREAD, 0.0)
            elif i == hovered:
                goal = (0.0, 1.0)
            shift, grow = self._hand_motion.get(i, (0.0, 0.0))
            motion[i] = (shift + (goal[0] - shift) * ease, grow + (goal[1] - grow) * ease)
        self._hand_motion = motion

        self._snap.hands[YOU] = [(card, base[i]) for i, card in enumerate(hand)]
        order = sorted(range(len(hand)), key=lambda i: motion[i][1] > 0.01)  # grown: last
        for i in order:
            card = hand[i]
            action = next((a for a in hand_actions if a.card == card), None)
            if tuple(base[i]) in self._hidden:     # still flying here: drawn as usual
                self.draw_card(card, base[i].topleft, HAND, action, glow=action is not None)
            else:
                rect = self._grown(base[i], motion[i])
                self.draw_card(card, rect.topleft, rect.size, action, glow=action is not None)

    @staticmethod
    def _grown(rect: pygame.Rect, motion) -> pygame.Rect:
        """A hand card's place, slid by motion[0] and grown by motion[1] (0 to 1) of
        HAND_GROW, keeping its bottom edge."""
        shift, grow = motion
        scale = 1 + (HAND_GROW - 1) * grow
        w, h = round(rect.w * scale), round(rect.h * scale)
        return pygame.Rect(round(rect.centerx + shift - w / 2), rect.bottom - h, w, h)

    def draw_card(self, card, pos, size, action=None, glow=False):
        rect = pygame.Rect(pos, size)
        if card is not None and card.name == "?":     # a card you cannot see: its back
            self.images.blit_back(self.surface, rect)
            self.targets.append(Target(rect, None, action if glow else None))
            return rect
        if tuple(rect) in self._hidden:   # still flying here: the spot waits for it
            self.targets.append(Target(rect, card, action if glow else None))
            return rect
        pygame.draw.rect(self.surface, SHADOW, rect.move(3, 3), border_radius=6)
        self.images.blit_card(self.surface, card, rect, self.copies.get(card.name))
        if glow:
            self.images.ring(self.surface, GLOW, rect.inflate(6, 6), 4, 8)
        self.targets.append(Target(rect, card, action if glow else None))
        return rect

    def _characters(self, s: GameState, left: int, right: int) -> int:
        """The Characters in the middle of the table: as cards on the Draw Line's row,
        pushed to the right (ending at `right`). They overlap, and get smaller, when the
        room from `left` is short. Returns where they start (right if there are none)."""
        n = len(s.characters)
        if not n:
            return right
        room = right - left
        size, step = BIG, BIG[0] + 8
        if n * step - 8 > room:            # overlapped, still big
            step = (room - BIG[0]) // max(1, n - 1)
            if step < 34:                  # too tight: smaller cards
                size = SMALL
                step = max(22, (room - SMALL[0]) // max(1, n - 1))
        start = right - (size[0] + (n - 1) * step)
        y = MID_Y + (BIG[1] - size[1])     # level with the bottom of the Draw Line
        for i, card in enumerate(s.characters):
            rect = self.draw_card(card, (start + i * step, y), size)
            self._snap.other.append((card, rect))
        return start

    def draw(self, game: Controller, hover_pos, message: str | None):
        self.targets = []
        self.copies = game.copies  # how many of each card this game's deck has
        s = game.state
        ms = pygame.time.get_ticks()
        self._hidden = self.flights.hidden(ms)
        self._snap = snap = Snapshot(deck=pygame.Rect((20, MID_Y), BIG), discard=list(s.discard),
                                     discard_rect=pygame.Rect((145, MID_Y), BIG))
        legal = game.legal() if game.waiting_for_you() else []
        self.surface.fill(FELT)
        pygame.draw.rect(self.surface, FELT_DARK, (self.panel_x - 10, 0, self.width - self.panel_x + 10, HEIGHT))

        me = s.players[YOU]
        self._opponents(game, legal)

        # Middle: deck, discard pile, Draw Line, card being played
        self.text(t("deck", n=len(s.deck)), (20, MID_Y - 24), self.small)
        self.images.blit_back(self.surface, ((20, MID_Y), BIG), named=True)
        draw = next((a for a in legal if isinstance(a, StartDraw)), None)
        # Drawing = clicking a Draw Line card (below). The deck is clicked only to draw
        # with Nobile giallo's "replace a line card first", which a card click skips.
        if draw is not None and active(s, "nobile_giallo") and s.draw_line:
            deck = pygame.Rect((20, MID_Y), BIG)
            self.images.ring(self.surface, GLOW, deck.inflate(6, 6), 4, 8)
            self.targets.append(Target(deck, None, draw))
        # While drawing: "End turn" is a gold button under the deck (not in the side panel)
        if s.pending and s.pending[-1].kind == DRAW and Pass() in legal:
            stop = pygame.Rect(20, MID_Y + BIG[1] + 8, BIG[0], 30)
            hover = stop.collidepoint(hover_pos)
            pygame.draw.rect(self.surface, (255, 228, 90) if hover else GLOW, stop, border_radius=8)
            label = self.fit_text(describe_action(Pass(), s), stop.width - 10)
            width = self.small.size(label)[0]
            self.text(label, (stop.centerx - width // 2, stop.y + 7), self.small, (40, 32, 0))
            self.targets.append(Target(stop, None, Pass()))
        self.text(t("discard_pile", n=len(s.discard)), (145, MID_Y - 24), self.small)
        # On your turn a Draw Line card can be clicked straight away: Draw, then take it
        # (with Nobile giallo too: clicking a card means keeping the line as it is; the
        # deck's Draw still offers to replace a card first)
        quick_draw = draw_budget(s, YOU) if StartDraw() in legal else 0
        if s.discard:  # Geisha giallo / Mercante rosso make the top discard usable
            action = next((a for a in legal if isinstance(a, (PlayDiscard, TakeTopDiscard))),
                          None)
            if (action is None and quick_draw and active(s, "mercante_rosso")
                    and s.discard[-1].folds <= quick_draw):   # Mercante: also in one click
                action = DrawTake(None)
            self.draw_card(s.discard[-1], (145, MID_Y), BIG, action, glow=action is not None)
        else:
            pygame.draw.rect(self.surface, FELT_DARK, (145, MID_Y, *BIG), border_radius=6)
        if s.rice or any(c.effect_type.value == "rice_paper" for p in s.players for c in p.hand):
            self.text(t("rice_deck", n=s.rice), (145, MID_Y + BIG[1] + 12), self.small)
        kind = s.pending[-1].kind if s.pending else None
        from_line = kind == CHOOSE_PLAY and s.pending[-1].source == "line"  # Formichiere
        # 4 cards, or 5 with Mercante giallo (then a little closer together)
        start, step = (290, 114) if len(s.draw_line) <= 4 else (272, 110)
        for i, card in enumerate(s.draw_line):
            if kind == REPLACE_LINE:   # Nobile giallo: click a card to replace it
                action = Discard(card)
            else:
                action = PlayCard(card) if from_line else Take(card)
            usable = kind in (DRAW, TAKE, TAKE_OR_PLAY, REPLACE_LINE) or from_line
            if quick_draw and card.folds <= quick_draw:   # your turn: draw it in one click
                rect = self.draw_card(card, (start + i * step, MID_Y), BIG, DrawTake(card),
                                      glow=True)
            else:
                rect = self.draw_card(card, (start + i * step, MID_Y), BIG, action,
                                      glow=usable and action in legal)
            snap.line.append((card, rect))
        x = start + (max(4, len(s.draw_line)) - 1) * step + BIG[0] + 24   # right of the line
        # The Characters: on this row, at its right end, a gap after what is in the middle
        middle = ((BIG[0] + 20 if s.in_play is not None else 0)
                  + (BIG[0] + 60 * max(0, len(s.pool) - 1) + 20 if s.pool else 0))
        chars_x = self._characters(s, x + middle + 30, self.panel_x - 20)
        if s.in_play is not None:
            self.text(t("being_played"), (x, MID_Y - 24), self.small)
            snap.in_play.append((s.in_play, self.draw_card(s.in_play, (x, MID_Y), BIG)))
            x += BIG[0] + 20
        if s.pool:  # cards set aside by an effect (Volpe: only its player sees them)
            self.text(t("set_aside"), (x, MID_Y - 24), self.small)
            secret = kind == DISCARD_POOL and s.decider != YOU
            step = min(60, (max(chars_x - 30, x + BIG[0] + 60) - x - BIG[0])
                       // max(1, len(s.pool) - 1))
            for i, card in enumerate(s.pool):
                pos = (x + i * step, MID_Y)
                if secret:
                    self.images.blit_back(self.surface, (pos, BIG))
                    continue
                action = next((a for a in legal if isinstance(a, (Take, Discard))
                               and a.card == card), None)
                snap.other.append((card, self.draw_card(card, pos, BIG, action,
                                                        glow=action is not None)))

        # You: collections and hand
        self.text(t("you_title", score=score(me, s)), (20, MY_ROWS[0] + 44), self.title)
        self._last_turns(game)
        for i, y in enumerate(MY_ROWS):
            self._collection(me.collections[i], y, legal, mine=True, which=i)
        # Big hands (hand modifiers allow 12+ cards) are squeezed to fit before the panel.
        step = min(114, (self.panel_x - 40 - HAND[0]) // max(1, len(me.hand) - 1))
        hand_actions = [a for a in legal if isinstance(a, (Pay, Discard, Give))
                        or (isinstance(a, PlayCard) and not from_line)]
        if kind in (DISCARD_POOL, REPLACE_LINE):
            hand_actions = []  # those Discard actions are about other cards
        self._hand(me.hand, step, hand_actions, hover_pos, ms)

        if legal and kind not in (MAIN, None):
            self._question(game, legal, kind, step, hover_pos)

        self._panel(game, legal, hover_pos)

        # Cards moving: what arrived since the last frame flies in (on top of the table)
        self.flights.update((id(game), id(game.state)), snap, ms)
        if game.peek is None:
            self.flights.draw(self.surface, self.images, ms)

        if game.peek is not None:
            self._look(game, hover_pos)
        if self.language_open:                 # over everything else
            self._language_menu()
        if message:
            self._banner(message)

    def _question(self, game: Controller, legal, kind, step, hover_pos) -> None:
        """Your decision (use an effect? discard which card? paying...) written on the
        table, right of your hand, with the buttons for the choices that are not cards."""
        s, me = game.state, game.state.players[YOU]
        end = 20 + max(0, len(me.hand) - 1) * step + HAND[0] + 24
        above = self.panel_x - 30 - end < 260  # a very big hand (e.g. over the hand limit)
        if above:                             # no room beside it: above it, right of the collections
            end = max(COLL_X + 400, self.panel_x - 420)
        room = self.panel_x - 30 - end
        on_table = {target.action for target in self.targets if target.action is not None}
        buttons = [a for a in legal if a not in on_table]
        if len(buttons) > 4:
            buttons = []                      # a long list stays in the side panel
        why = cause_text(game)
        # an ordinary draw needs no words (the Draw Line glows, "End turn" is under the deck);
        # a card's draw keeps them, with which card it is (Calamaro...), as on the website
        ask = "" if s.pending[-1].kind == DRAW and not why else describe_decision(s) + why
        lines = self.wrap(ask, room, self.title)[:4] if ask else []
        height = 30 * len(lines) + 40 * len(buttons)
        # Beside the hand; or, when the hand fills the row, ending just above its cards
        y = HAND_Y - 12 - height if above else min(HAND_Y + 6, HEIGHT - 12 - height)
        for line in lines:
            self.text(line, (end, y), self.title)
            y += 30
        y += 6
        for action in buttons:
            label_text = self.fit_text(describe_action(action, s), room - 28, self.font)
            label = self.font.render(label_text, True, (40, 30, 0) if kind == PAY else WHITE)
            rect = pygame.Rect(end, y, max(140, label.get_width() + 28), 34)
            if kind == PAY:                   # "Done paying": gold, like Draw
                pygame.draw.rect(self.surface, GLOW, rect, border_radius=8)
            else:
                pygame.draw.rect(self.surface, BUTTON_HOVER if rect.collidepoint(hover_pos)
                                 else BUTTON, rect, border_radius=8)
            self.surface.blit(label, label.get_rect(center=rect.center))
            self.targets.append(Target(rect, getattr(action, "card", None), action))
            y += 40

    def _look(self, game: Controller, hover_pos) -> None:
        """Farfalla: a box over the table. With 3+ players you first choose whose hand
        to see; then that hand is shown, face up, until you press Close."""
        # Clicks outside the box do nothing while it is open
        self.targets.append(Target(pygame.Rect(0, 0, self.width, HEIGHT), None, None,
                                   on_click=lambda: None))
        box = pygame.Rect(30, 250, self.panel_x - 60, 300)
        self.images.cover(box)
        pygame.draw.rect(self.surface, (20, 20, 30), box, border_radius=14)
        pygame.draw.rect(self.surface, GLOW, box, width=3, border_radius=14)
        target = game.peek["target"]
        if target is None:  # choose an opponent
            self.text(t("look_choose"), (box.x + 24, box.y + 20), self.title, GLOW)
            for i, seat in enumerate(range(1, game.state.num_players)):
                rect = pygame.Rect(box.x + 24 + (i % 3) * 330, box.y + 80 + (i // 3) * 60,
                                   310, 44)
                pygame.draw.rect(self.surface, BUTTON_HOVER if rect.collidepoint(hover_pos)
                                 else BUTTON, rect, border_radius=8)
                label = t("look_seat", name=game.name(seat),
                          n=len(game.state.players[seat].hand))
                self.text(label, (rect.x + 14, rect.y + 12), self.small)
                self.targets.append(Target(rect, None, None,
                                           on_click=lambda s=seat: game.look_at(s)))
            return
        hand = game.state.players[target].hand
        self.text(t("look_title", name=game.name(target), n=len(hand)),
                  (box.x + 24, box.y + 18), self.title, GLOW)
        if not hand:
            self.text(t("look_empty"), (box.x + 24, box.y + 120), self.font)
        step = min(HAND[0] + 10, (box.w - 48 - HAND[0]) // max(1, len(hand) - 1))
        for i, card in enumerate(hand):
            self.draw_card(card, (box.x + 24 + i * step, box.y + 62), HAND)
        close = pygame.Rect(box.right - 164, box.bottom - 58, 140, 40)
        pygame.draw.rect(self.surface, BUTTON_HOVER if close.collidepoint(hover_pos) else BUTTON,
                         close, border_radius=8)
        label = self.font.render(t("look_close"), True, WHITE)
        self.surface.blit(label, label.get_rect(center=close.center))
        self.targets.append(Target(close, None, None, on_click=game.stop_looking))

    def _last_turns(self, game: Controller) -> None:
        """The deck ran out for the 2nd time: a banner (as in the web version) under the
        deck saying how many turns are left, and when it is your very last one."""
        s = game.state
        if s.turns_left is None or game.over:
            return
        # turns_left does not count the turn that triggered the end: "left" includes it
        left = s.turns_left + (1 if s.end_triggered_this_turn else 0)
        mine = s.current_player == YOU and left <= s.num_players   # nobody comes back to you
        title = t("last_turn") if left == 1 else t("last_turns", n=left)
        lines = self.wrap(t("your_last_turn") if mine else t("last_turns_why"),
                          COLL_X - 60, self.small)
        box = pygame.Rect(16, MY_ROWS[0] + 84, COLL_X - 30, 38 + 19 * len(lines))
        self.images.cover(box)
        pygame.draw.rect(self.surface, (110, 60, 20), box, border_radius=12)
        pygame.draw.rect(self.surface, GLOW, box, width=2, border_radius=12)
        self.text(title, (box.x + 12, box.y + 8), self.font, GLOW)
        for i, line in enumerate(lines):
            self.text(line, (box.x + 12, box.y + 32 + 19 * i), self.small)

    # --- Renaming an opponent during the game: click its name, type, Enter (Esc: cancel) ---

    def _renamable(self, game, seat: int, rect: pygame.Rect) -> None:
        """This name can be clicked to rename that opponent (hover: underlined)."""
        def start():
            self.renaming = seat
            self.rename_text = game.custom_names.get(seat, "")
        self.targets.append(Target(rect.inflate(6, 4), None, None, on_click=start))

    def _name_box(self, pos, width: int, font) -> None:
        """The text box of the name being typed, with a blinking cursor."""
        box = pygame.Rect(pos, (width, font.get_height() + 8))
        self.images.cover(box)
        pygame.draw.rect(self.surface, (250, 250, 245), box, border_radius=6)
        pygame.draw.rect(self.surface, GLOW, box, width=2, border_radius=6)
        self.rename_field.draw(self.surface, font, box, hint=t("rename_placeholder"),
                               colour=(25, 25, 25), hint_colour=(140, 140, 140), pad=8,
                               hint_while_typing=True)

    def rename_key(self, event):
        """A key while renaming. Returns None (still typing), ("save", seat, name) or
        ("cancel",). Every key is used here, so N, M, L... do not act while typing."""
        used = self.rename_field.handle(event)
        if used == "enter":
            return self.finish_rename()
        if used == "escape":
            self.renaming = None
            return ("cancel",)
        return None

    def finish_rename(self):
        seat, self.renaming = self.renaming, None
        return ("save", seat, self.rename_text.strip())

    def _cards_icon(self, x: int, y: int, height: int) -> None:
        """A tiny symbol for "cards in hand": two card backs, one behind the other."""
        w = height * 5 // 7
        for dx, dy in ((0, 2), (w // 2, 0)):
            rect = pygame.Rect(x + dx, y + dy, w, height - 2)
            pygame.draw.rect(self.surface, (40, 60, 120), rect, border_radius=3)
            pygame.draw.rect(self.surface, WHITE, rect, width=2, border_radius=3)

    def _opponents(self, game: Controller, legal):
        """The opponents at the top: one big area (2 players) or side-by-side panels."""
        s = game.state
        if s.num_players == 2:
            opp = s.players[OPPONENT]
            title = t("opponent_title_named", name=game.name(OPPONENT).upper(),
                      score=score(opp, s), hand=len(opp.hand))
            if self.renaming == OPPONENT:
                self._name_box((20, 6), 320, self.title)
            else:
                self.text(title, (20, 8), self.title)
                self._cards_icon(20 + self.title.size(title)[0] + 6, 10, 22)   # "3 [cards]"
                self._renamable(game, OPPONENT, pygame.Rect(20, 6, *self.title.size(title)))
            step = min(26, 280 // max(1, len(opp.hand)))
            self._snap.hands[OPPONENT] = []
            for i in range(len(opp.hand)):
                rect = pygame.Rect((20 + i * step, 44), BACK)
                if tuple(rect) not in self._hidden:   # (a card still flying in: not yet)
                    self.images.blit_back(self.surface, rect)
                self._snap.hands[OPPONENT].append((None, rect))
            for i, y in enumerate(OPP_ROWS):
                self._collection(opp.collections[i], y, legal, mine=False, which=i, seat=1)
            return
        width = (self.panel_x - 30) // (s.num_players - 1)  # share the width between opponents
        for seat in range(1, s.num_players):
            opp = s.players[seat]
            x0 = 15 + (seat - 1) * width
            if seat == s.current_player:  # show whose turn it is
                pygame.draw.rect(self.surface, FELT_DARK, (x0 - 6, 2, width - 6, 272),
                                 border_radius=10)
            text = t("seat_title_short", label=game.name(seat), score=score(opp, s),
                     hand=len(opp.hand))
            if self.renaming == seat:
                self._name_box((x0, 3), min(260, width - 20), self.small)
            else:
                self.text(text, (x0, 6), self.small)
                self._cards_icon(x0 + self.small.size(text)[0] + 4, 7, 16)
                self._renamable(game, seat, pygame.Rect(x0, 4, *self.small.size(text)))
            # (their hand is not drawn, only counted: cards fly to just under the name)
            self._snap.hands[seat] = [(None, pygame.Rect(x0 + 40, 10, *MINI))] * len(opp.hand)
            for i, y in enumerate((28, 146)):
                self._collection(opp.collections[i], y, legal, mine=False, which=i,
                                 x0=x0, size=MINI, overlap=18, seat=seat)

    def _collection(self, cards, y, legal, mine, which, x0=COLL_X, size=SMALL,
                    overlap=OVERLAP, seat=YOU):
        x = x0
        for i, card in enumerate(cards):
            is_top = i == len(cards) - 1
            # Piranha / Bradipo choose an origami anywhere in a collection. You are seat 0,
            # so "seat offset from you" is just the seat number.
            action = Pick(seat, which, i)
            if action not in legal:
                action = UseSpecial(which) if (mine and is_top) else None
            rect = self.draw_card(card, (x, y), size, action,
                                  glow=action in legal if action else False)
            self._snap.collections.setdefault((seat, which), []).append((card, rect))
            x += overlap if not is_top else size[0] + 10
        if mine and Place(which) in legal:  # an empty glowing slot to drop the new card
            rect = pygame.Rect((x if cards else x0, y), size)
            pygame.draw.rect(self.surface, GLOW, rect, width=3, border_radius=6)
            self.text(t("here"), rect.move(22, 48).topleft, self.small, GLOW)
            self.targets.append(Target(rect, None, Place(which)))

    def _panel(self, game: Controller, legal, hover_pos):
        x, s = self.panel_x + 10, game.state

        if game.over:
            self.text(t("game_over"), (x, 40), self.title, GLOW)
        elif game.waiting_for_you() and s.pending[-1].kind != MAIN:
            pass   # the question is written on the table, next to your hand
        elif game.waiting_for_you():
            self.text(describe_decision(s), (x, 40), self.font, GLOW)
        else:
            self.text(t("you_are_playing") if s.decider == YOU
                      else t("is_playing", name=game.name(s.decider)), (x, 40), self.font)
        self.language_button(hover_pos)

        # One button per legal action (the same choices as the glowing cards). Long lists
        # use two columns. Pick (Piranha/Bradipo) can have dozens of options: when there
        # are many, they are only clickable on the cards themselves.
        log_y = HEIGHT - LOG_SHOWN * 20 - 30   # (clear of the bottom edge)
        # Only the moves that are not on the table: a card is played (taken, paid...) by
        # clicking the card itself, and drawing by clicking a Draw Line card (never a button,
        # as on the web page)
        on_table = {target.action for target in self.targets if target.action is not None}
        buttons = [a for a in legal if a not in on_table and not isinstance(a, StartDraw)]
        if len(buttons) > 16:
            buttons = [a for a in buttons if not isinstance(a, Pick)]
        columns = 1 if len(buttons) <= 12 else 2
        width = (self.width - x - 15) // columns
        row_h = 36 if columns == 1 else 28
        y = 75
        for n, action in enumerate(buttons):
            bx, by = x + (n % columns) * width, 75 + (n // columns) * row_h
            rect = pygame.Rect(bx, by, width - 4, row_h - 6)
            hovered = rect.collidepoint(hover_pos)
            pygame.draw.rect(self.surface, BUTTON_HOVER if hovered else BUTTON, rect,
                             border_radius=6)
            label = self.fit_text(describe_action(action, s), rect.width - 12)
            self.text(label, (bx + 6, by + (6 if columns == 1 else 3)), self.small)
            self.targets.append(Target(rect, getattr(action, "card", None), action))
            y = by + row_h
        if game.can_undo():      # take back your last choice (still your turn, nothing revealed)
            rect = pygame.Rect(x, y + 4, 160, 30)
            pygame.draw.rect(self.surface, BUTTON_HOVER if rect.collidepoint(hover_pos) else BUTTON,
                             rect, border_radius=6)
            pygame.draw.rect(self.surface, GLOW, rect, width=1, border_radius=6)
            self.text("< " + t("undo"), (x + 10, y + 9), self.small)
            self.targets.append(Target(rect, None, UNDO))
            y += 40
        # An online game's admin: the computer plays for someone gone, end the game
        for label, on_click in getattr(game, "admin_buttons", list)():
            rect = pygame.Rect(x, y + 4, min(300, self.width - x - 20), 30)
            pygame.draw.rect(self.surface, BUTTON_HOVER if rect.collidepoint(hover_pos) else BUTTON,
                             rect, border_radius=6)
            self.text(self.fit_text(label, rect.width - 16), (x + 10, y + 9), self.small)
            self.targets.append(Target(rect, None, None, on_click=on_click))
            y += 36

        # What another player's card did to you without asking (Colomba took one of your
        # cards...): a yellow-edged box under the choices, until your next move
        notices = getattr(game, "notices", [])
        if notices:
            width = self.width - x - 20
            lines = [line for notice in notices for line in self.wrap(notice, width - 18, self.small)]
            box = pygame.Rect(x, y + 6, width, 20 * len(lines) + 12)
            pygame.draw.rect(self.surface, (60, 62, 34), box, border_radius=6)
            pygame.draw.rect(self.surface, GLOW, (x, box.y, 4, box.height), border_radius=2)
            for i, line in enumerate(lines):
                self.text(line, (x + 12, box.y + 6 + 20 * i), self.small)
            y = box.bottom + 4

        # Objectives expansion: the list sits just above the log
        objectives_y = self._objectives(game, x, log_y)

        # The big preview of the hovered card (or Objective), as big as the free space
        # allows: the show area, between the choices above and the Objectives below
        hovered_card = next((t.card for t in reversed(self.targets)
                             if t.card is not None and t.rect.collidepoint(hover_pos)), None)
        hovered_objective = next((key for rect, key in self._objective_spots
                                  if rect.collidepoint(hover_pos)), None)
        show_top, show_bottom = y + 10, objectives_y - 10
        if hovered_objective is not None:   # an Objective card (landscape)
            width = min(self.width - x - 20, int((show_bottom - show_top) * 1.62))
            picture = self.objective_picture(hovered_objective, width) if width > 60 else None
            if picture is not None:
                self.surface.blit(picture, (x, show_bottom - picture.get_height()))
        elif hovered_card is not None:      # a card (portrait), its numbers under it
            height = min(300, show_bottom - show_top - 24)
            if height >= 90:
                size = (height * 2 // 3, height)
                top = show_bottom - 24 - height
                self.images.blit_card(self.surface, hovered_card,
                                      ((x + (self.width - x - size[0]) // 2 - 10, top), size),
                                      self.copies.get(hovered_card.name))
                info = t("card_info", name=hovered_card.name, cost=hovered_card.cost,
                         folds=hovered_card.folds, points=hovered_card.points)
                self.text(info, (x, top + height + 4), self.small)

        # The last moves, the newest at the top (as on the web): the last LOG_KEEP, of
        # which LOG_SHOWN are in sight; the mouse wheel over them shows the older ones
        newest_first = game.log[-LOG_KEEP:][::-1]
        self.log_scroll = max(0, min(self.log_scroll, len(newest_first) - LOG_SHOWN))
        self.log_rect = pygame.Rect(x, log_y, self.width - x, LOG_SHOWN * 20)
        shown = newest_first[self.log_scroll:self.log_scroll + LOG_SHOWN]
        for i, line in enumerate(shown):
            color = (235, 245, 235) if i == 0 and self.log_scroll == 0 else (200, 220, 200)
            self.text(self.fit_text(line, self.width - x - 22), (x, log_y + i * 20), self.small,
                      color)
        if len(newest_first) > LOG_SHOWN:   # a thin scroll bar: where in the list we are
            bar = pygame.Rect(self.width - 12, log_y, 4, LOG_SHOWN * 20)
            pygame.draw.rect(self.surface, (40, 70, 55), bar, border_radius=2)
            part = LOG_SHOWN / len(newest_first)
            top = bar.y + bar.h * self.log_scroll / len(newest_first)
            pygame.draw.rect(self.surface, (150, 190, 160),
                             (bar.x, top, bar.w, max(8, bar.h * part)), border_radius=2)

    def _objectives(self, game: Controller, x: int, bottom: int) -> int:
        """Objectives expansion: the cards still on the table (gold edge if you meet one
        now) and the ones taken (dimmed, with who took it), 2 per row, OBJ_ROWS rows in
        sight; the mouse wheel shows the others. Returns where the section starts."""
        self._objective_spots = []
        s = game.state
        taken = [(i, p.objective) for i, p in enumerate(s.players) if p.objective is not None]
        if not s.objectives and not taken:
            self.objectives_rect = pygame.Rect(0, 0, 0, 0)
            return bottom
        rows = [(o, None) for o in s.objectives] + [(o, who) for who, o in taken]
        gap = 8
        width = (self.width - x - 20 - gap) // 2           # 2 cards side by side
        if self.objective_picture(OBJECTIVES[rows[0][0]].key, width) is not None:
            return self._objective_cards(game, rows, x, bottom, width, gap)
        top = bottom - 12 - 20 * (len(rows) + 1)
        self.text(t("objectives_title"), (x, top), self.small, GLOW)
        meeting = set(objectives_met(s, YOU))
        for n, (o, who) in enumerate(rows):
            objective = OBJECTIVES[o]
            text = f"+{objective.points}  {t('objective_' + objective.key)}"
            if who is not None:
                text += "  - " + t("objective_taken", name=game.name(who))
            color = (GLOW if who is None and o in meeting and s.players[YOU].objective is None
                     else (150, 170, 160) if who is not None else WHITE)
            self.text(self.fit_text(text, self.width - x - 10), (x, top + 20 * (n + 1)),
                      self.small, color)
        return top

    def _objective_cards(self, game: Controller, rows, x, bottom, width, gap) -> int:
        """The Objectives as pictures of their cards (see _objectives)."""
        s = game.state
        height = self.objective_picture(OBJECTIVES[rows[0][0]].key, width).get_height()
        step = height + 10                                   # a card + a small gap
        self.objective_rows = (len(rows) + 1) // 2
        self.objectives_scroll = max(0, min(self.objectives_scroll,
                                            self.objective_rows - OBJ_ROWS))
        shown_rows = min(OBJ_ROWS, self.objective_rows)
        top = bottom - 16 - shown_rows * step
        self.text(t("objectives_title"), (x, top - 28), self.objectives_font, GLOW)
        self.objectives_rect = pygame.Rect(x, top - 28, self.width - x, shown_rows * step + 28)
        meeting = set(objectives_met(s, YOU))
        first = self.objectives_scroll * 2
        for n, (o, who) in enumerate(rows[first:first + 2 * shown_rows]):
            objective = OBJECTIVES[o]
            pos = (x + (n % 2) * (width + gap), top + (n // 2) * step)
            picture = self.objective_picture(objective.key, width)
            rect = pygame.Rect(pos, picture.get_size())
            self.surface.blit(picture, rect)
            if who is not None:                              # taken: dimmed, and by whom
                veil = pygame.Surface(rect.size, pygame.SRCALPHA)
                veil.fill((0, 0, 0, 150))
                self.surface.blit(veil, rect)
                label = self.small.render(self.fit_text(t("objective_taken",
                                          name=game.name(who)), width - 8), True, WHITE)
                self.surface.blit(label, label.get_rect(center=rect.center))
            elif o in meeting and s.players[YOU].objective is None:   # you can take it
                pygame.draw.rect(self.surface, GLOW, rect.inflate(6, 6), width=3,
                                 border_radius=6)
            self._objective_spots.append((rect, objective.key))
        if self.objective_rows > OBJ_ROWS:   # a thin scroll bar: where in the list we are
            bar = pygame.Rect(self.width - 10, top, 4, shown_rows * step - 10)
            pygame.draw.rect(self.surface, (40, 70, 55), bar, border_radius=2)
            part = OBJ_ROWS / self.objective_rows
            pygame.draw.rect(self.surface, (150, 190, 160),
                             (bar.x, bar.y + bar.h * self.objectives_scroll / self.objective_rows,
                              bar.w, max(8, bar.h * part)), border_radius=2)
        return top - 28

    def switch_buttons(self, hover_pos):
        """Two small switches left of the language button: music and animations. A red
        slash over the picture: switched off."""
        for i, (key, picture) in enumerate([("music", _music_note), ("animations", _motion)]):
            rect = pygame.Rect(self.width - 74 - 44 * (i + 1), 6, 38, 28)
            on = prefs.get(key)
            pygame.draw.rect(self.surface, BUTTON_HOVER if rect.collidepoint(hover_pos)
                             else BUTTON, rect, border_radius=6)
            picture(self.surface, rect.center, GLOW if on else OFF)
            if not on:
                pygame.draw.line(self.surface, (220, 60, 60), (rect.x + 9, rect.bottom - 5),
                                 (rect.right - 9, rect.y + 5), 3)
            self.targets.append(Target(rect, None, None,
                                       on_click=lambda k=key: prefs.toggle(k)))

    def language_button(self, hover_pos):
        """The flag of the language in use, top right: a click opens the language menu."""
        self.switch_buttons(hover_pos)
        rect = pygame.Rect(self.width - 74, 6, 64, 28)
        self._language_hover = hover_pos
        lit = rect.collidepoint(hover_pos) or self.language_open
        pygame.draw.rect(self.surface, BUTTON_HOVER if lit else BUTTON, rect, border_radius=6)
        draw_flag(self.surface, get_language(), pygame.Rect(rect.x + 8, rect.y + 6, 27, 16))
        x, y = rect.right - 18, rect.centery          # a small ▾
        pygame.draw.polygon(self.surface, GLOW, [(x - 5, y - 2), (x + 5, y - 2), (x, y + 4)])
        self.targets.append(Target(rect, None, None,
                                   on_click=lambda: setattr(self, "language_open",
                                                            not self.language_open)))

    def _language_menu(self):
        """The open language menu, under its button: a flag and a name per language."""
        hover_pos = self._language_hover
        self._language_rows = []
        box = pygame.Rect(self.width - 160, 38, 150, 12 + 36 * len(LANGUAGES))
        pygame.draw.rect(self.surface, SHADOW, box.move(3, 3), border_radius=8)
        pygame.draw.rect(self.surface, (24, 40, 64), box, border_radius=8)
        pygame.draw.rect(self.surface, GLOW, box, width=1, border_radius=8)
        for i, language in enumerate(LANGUAGES):
            row = pygame.Rect(box.x + 6, box.y + 6 + 36 * i, box.w - 12, 34)
            if row.collidepoint(hover_pos) or language == get_language():
                pygame.draw.rect(self.surface, BUTTON_HOVER if row.collidepoint(hover_pos)
                                 else BUTTON, row, border_radius=6)
            draw_flag(self.surface, language, pygame.Rect(row.x + 8, row.y + 8, 27, 18))
            self.text(LANGUAGE_NAMES.get(language, language), (row.x + 46, row.y + 7),
                      self.small, GLOW if language == get_language() else WHITE)
            self._language_rows.append((row, language))
            self.targets.append(Target(row, None, None, on_click=lambda: None))  # (no preview)

    def _banner(self, message):
        rect = pygame.Rect(0, 0, 760, 150)
        rect.center = (self.panel_x // 2, HEIGHT // 2 - 40)
        self.images.cover(rect)  # the banner stays on top of the sharpened cards
        pygame.draw.rect(self.surface, (20, 20, 30), rect, border_radius=14)
        pygame.draw.rect(self.surface, GLOW, rect, width=3, border_radius=14)
        lines = message.split("\n")
        self.surface.blit(self.huge.render(lines[0], True, GLOW), (rect.x + 30, rect.y + 20))
        for i, line in enumerate(lines[1:]):
            self.text(line, (rect.x + 30, rect.y + 85 + 26 * i), self.font)

    def clicked(self, pos) -> Action | None:
        """The action under the mouse, if any (topmost first). Buttons with an on_click
        (like the language button) are run here and return None."""
        if self.language_open:     # the menu is open: a click picks a language, or closes it
            self.language_open = False
            for rect, language in self._language_rows:
                if rect.collidepoint(pos):
                    set_language(language)
            return None
        for target in reversed(self.targets):
            if target.rect.collidepoint(pos):
                if target.on_click is not None:
                    target.on_click()
                    return None
                if target.action is not None:
                    return target.action
        return None


def cause_text(game: Controller) -> str:
    """" (because of Mario's Zebra)": which card, and whose, the question comes from."""
    top = game.state.pending[-1] if game.state.pending else None
    cause = (top.cause if top is not None and top.cause else None) or game.state.cause
    if top is not None and top.kind == "hand_limit":
        return hand_limit_why(game, top.player)
    # (the Objectives come at the end of a turn, not from a card)
    # (placing the card you play is not any card's effect: playing a card always ends so)
    if cause is None or game.state.pending[-1].kind in ("objective", PLACE):
        return ""
    seat, card = cause
    # the question already names that card of yours ("Use Rana dorata's effect?"): nothing to add
    if seat == YOU and card in describe_decision(game.state):
        return ""
    if is_character(card):   # a Character belongs to nobody: its coming into play is the cause
        return " " + t("cause_character", card=card)
    if seat == YOU:
        return " " + t("cause_yours", card=card)
    return " " + t("cause_other", card=card, name=game.name(seat))


def _music_note(surface, center, colour) -> None:
    """A small pair of music notes (♫), drawn: fonts may not have the sign."""
    x, y = center
    for dx in (-6, 5):
        pygame.draw.circle(surface, colour, (x + dx - 2, y + 6), 3)
        pygame.draw.line(surface, colour, (x + dx, y + 6), (x + dx, y - 7), 2)
    pygame.draw.line(surface, colour, (x - 6, y - 7), (x + 5, y - 9), 3)


def _motion(surface, center, colour) -> None:
    """A card moving (speed lines behind it): the animations."""
    x, y = center
    pygame.draw.rect(surface, colour, (x + 1, y - 8, 10, 15), width=2, border_radius=2)
    for dy, length in ((-4, 9), (0, 12), (4, 9)):
        pygame.draw.line(surface, colour, (x - 2 - length, y + dy), (x - 3, y + dy), 2)


def hand_limit_why(game: Controller, seat: int) -> str:
    """" (limit: 8 -1 Mario's Spettro = 7)": the cards that changed your hand limit."""
    changes = hand_limit_changes(game.state, seat)
    if not changes:
        return ""
    parts = []
    for owner, card, change in changes:
        d = f"+{change}" if change > 0 else f"-{-change}"
        if owner is None:
            parts.append(t("hl_middle", d=d, card=card))
        elif owner == seat:
            parts.append(t("hl_yours", d=d, card=card))
        else:
            parts.append(t("hl_other", d=d, card=card, name=game.name(owner)))
    return " " + t("hand_limit_why", base=HAND_SIZE_LIMIT, changes=" ".join(parts),
                   n=hand_limit(game.state, seat))


def tutorial_zones(screen: Screen) -> dict:
    """The parts of the table the tutorial's lessons point at (this window's layout)."""
    return {
        "hand": pygame.Rect(12, HAND_Y - 8, screen.panel_x - 36, HAND[1] + 16),
        "line": pygame.Rect(264, MID_Y - 8, 4 * 114 + 30, BIG[1] + 16),
        "deck": pygame.Rect(12, MID_Y - 8, BIG[0] + 16, BIG[1] + 54),
        "collections": pygame.Rect(COLL_X - 10, MY_ROWS[0] - 8, screen.panel_x - COLL_X - 30,
                                   MY_ROWS[1] + SMALL[1] - MY_ROWS[0] + 16),
    }


def end_message(game: Controller) -> str:
    """Who won, and the scores (with 3+ players: the best opponent's score)."""
    s = game.state
    you = score(s.players[YOU], s)
    best = max(score(s.players[seat], s) for seat in range(1, s.num_players))
    won = winners(s)
    if won == [YOU]:
        result = t("win")
    elif YOU in won:
        result = t("shared")
    elif s.num_players == 2:
        result = t("lose")
    else:
        result = t("player_wins", name=", ".join(game.name(seat) for seat in won))
    return f"{result}\n" + t("final", you=you, opp=best)
