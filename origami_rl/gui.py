"""Origami as a real game window, with the card pictures.

Run it from the project folder with:
    python -m origami_rl.gui                (then choose everything on the start screen)
    python -m origami_rl.gui --lang it      (start in Italian)

Keys: M = sound on/off, L = language (English/Italiano), N = new game with the same
settings (when it's over), Esc = back to the start screen (on the start screen: quit).

How to play: legal choices glow yellow. Click a glowing card, a glowing
collection slot, or one of the buttons on the right. Hover any card to see it big.
"""

import argparse
import copy
import json
import os
import random
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pygame

from origami_rl.engine.cards import ALL_CARDS, RICE_PAPER, Card, deck_contents
from origami_rl.engine.objectives import OBJECTIVES
from origami_rl.engine.rules import (
    Action, Discard, Give, Pass, Pay, Pick, Place, PlayCard, PlayDiscard, StartDraw, Take,
    TakeTopDiscard,
    UseSpecial, apply_action, payment_range,
    legal_actions, objectives_met, draw_budget, active,
    score, winner, winners,
    start_tracking,
)
from origami_rl.engine.state import (
    CHOOSE_PLAY, DISCARD_POOL, DRAW, MAIN, PAY, REPLACE_LINE, TAKE, TAKE_OR_PLAY, GameState,
    new_game,
)
from origami_rl.env.actions import ActionTable
from origami_rl.env.observation import Observer
from origami_rl.i18n import LANGUAGES, as_opponent, get_language, next_language, set_language, t
from origami_rl.play import describe_action, describe_decision
from origami_rl.gui_lab import LabScreen, set_lab_width
from origami_rl.gui_setup import SetupScreen, Settings
from origami_rl import gui_tutorial
from origami_rl import gui_deal
from origami_rl.sounds import Sounds

YOU, OPPONENT = 0, 1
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

OPPONENT_DELAY_MS = 650             # pause between the opponent's moves, so you can follow


# --- The game logic behind the window (no drawing here, so it can be tested) --------


UNDO = "undo"   # the Undo button's "action"


@dataclass(frozen=True)
class DrawTake:
    """A click on a Draw Line card on your turn: Draw, then take this card.
    card None: the top discard (Mercante rosso: it counts as a Draw Line card)."""
    card: Card | None

_NAME_TAG = re.compile("\x01(\\d+)\x02")   # a player's name in a log line (Controller._tag)


def in_every_language(make) -> dict:
    """{language: text} for every language: make() is called once in each one."""
    current = get_language()
    try:
        texts = {}
        for language in LANGUAGES:
            set_language(language)
            texts[language] = make()
        return texts
    finally:
        set_language(current)   # back to the one in use


class Controller:
    """Runs one game: your choices, the opponent's choices, forced moves, and a log."""

    def __init__(self, variant: str, seed: int, opponent, on_action=None,
                 num_players: int = 2, names=None):
        """`opponent`: one kind for every other seat ("random", "greedy" or "ai:<id>"),
        or a list with one kind per seat (seats 1, 2, ...). `names`: the names you gave
        the opponents, one per seat ("" = the usual "Opponent 2 (Greedy)")."""
        self.custom_names = {seat: name.strip() for seat, name in enumerate(names or [], start=1)
                             if name and name.strip()}
        self.on_action = on_action  # called as on_action(action, who) after every move
        self.variant = variant
        self.seed = seed
        self.state: GameState = new_game(seed, variant, num_players)  # may raise ValueError
        self.table = ActionTable(variant)
        self.copies = {card.name: n for card, n in deck_contents(variant)}  # for the badges
        self.observer = Observer(variant, num_players)  # what trained AIs look at
        self.rng = np.random.default_rng(seed + 1)  # the opponents' dice
        kinds = opponent if isinstance(opponent, (list, tuple)) else [opponent] * (num_players - 1)
        if len(kinds) != num_players - 1:
            raise ValueError(f"{num_players} players need {num_players - 1} opponents")
        self.kinds = {seat: kind for seat, kind in enumerate(kinds, start=1)}
        self.opponents = {seat: make_opponent(kind, variant, num_players)
                          for seat, kind in self.kinds.items()}
        # (each saved AI brings its own observer; if one remembers seen cards, the
        # engine keeps that memory for this game)
        if any(getattr(getattr(a, "observer", None), "memory", False)
               for a in self.opponents.values()):
            start_tracking(self.state)
        # AI names are read once; "Random"/"Greedy" are translated when shown (language switch)
        self.ai_names = {seat: opponent_label(kind) for seat, kind in self.kinds.items()
                         if kind.startswith("ai:")}
        self.legal_before: list[Action] = []  # the options just before the last move
        # Undo: the game before each of YOUR choices this turn. Emptied as soon as something
        # hidden comes out (a card from the deck, another hand) or another player moves.
        self.undo_stack: list[tuple] = []
        # Farfalla played by you: None, or {"target": the seat whose hand you see (None
        # while you choose, with 3+ players)}. The game waits while it is open.
        self.peek: dict | None = None
        # The moves list: each line written in EVERY language when it happens, so that
        # switching language (L) also changes the lines already written. self.log gives
        # them in the language in use now.
        # Player names go in as tags (_tag), filled in when the log is read: a name changed
        # later shows in the lines already written too.
        self._log: list[dict] = [in_every_language(
            lambda: t("new_game", seed=seed) + " " + (
                t("you_start") if self.state.starting_player == YOU
                else t("player_starts", name=self._tag(self.state.starting_player))))]

    @staticmethod
    def _tag(seat: int) -> str:
        """A player's name in a log line: replaced by the name in use when it is shown."""
        return f"\x01{seat}\x02"

    @property
    def log(self) -> list[str]:
        language = get_language()
        return [_NAME_TAG.sub(lambda m: self.name(int(m.group(1))), line[language])
                for line in self._log]

    @log.setter
    def log(self, lines: list[str]) -> None:   # plain texts: the same in every language
        self._log = [dict.fromkeys(LANGUAGES, line) for line in lines]

    @property
    def over(self) -> bool:
        return self.state.game_over

    def legal(self) -> list[Action]:
        return legal_actions(self.state)

    def waiting_for_you(self) -> bool:
        """True when YOU have a real choice to make (more than one option). A payment
        that can be completed in only one way is not a choice: it is made for you."""
        return (not self.over and self.state.decider == YOU and len(self.legal()) > 1
                and self.only_payment() is None)

    def only_payment(self) -> Action | None:
        """While YOU are paying: if there is exactly ONE way to finish the payment (one
        group of cards), the next step of it (a Pay, or Pass when it is complete)."""
        s = self.state
        if self.over or s.decider != YOU or s.pending[-1].kind != PAY:
            return None
        d = s.pending[-1]
        low, high = payment_range(d.card, d.discount, s)
        ways = payment_ways(s.players[YOU].hand, low - d.paid, high - d.paid, limit=2)
        if len(ways) != 1:
            return None
        [way] = ways
        return Pay(way[0]) if way else Pass()

    def _hidden(self):
        """What a player must not be able to see and then take back: the deck (and its
        order, through the dice), the other hands, a hand being looked at."""
        s = self.state
        return (len(s.deck), s.rng.getstate(), s.current_player, s.look_request,
                [[c.name for c in p.hand] for i, p in enumerate(s.players) if i != YOU])

    def _apply(self, action: Action, who: int) -> bool:
        """Make a move. True if it can still be undone (yours, and nothing hidden came out)."""
        def line():
            text = describe_action(action, self.state)
            return f"{self._tag(who)}: {as_opponent(text) if who != YOU else text}"
        self._log.append(in_every_language(line))
        before = self._hidden()
        apply_action(self.state, action)
        private = who == YOU and self._hidden() == before and not self.state.game_over
        self._check_look()
        if not private:
            self.undo_stack.clear()
        if self.on_action is not None:
            self.on_action(action, who)
        return private

    def _copy_state(self):
        memo = {id(c): c for c in ALL_CARDS.values()}   # the cards themselves stay shared
        memo[id(RICE_PAPER)] = RICE_PAPER
        return copy.deepcopy(self.state, memo)

    def can_undo(self) -> bool:
        return bool(self.undo_stack) and not self.over and self.peek is None

    def undo(self) -> None:
        """Back to just before your last choice (and the forced moves after it)."""
        if not self.can_undo():
            return
        self.state, log = self.undo_stack.pop()
        self._log = log + [in_every_language(lambda: t("undo_log"))]

    def _check_look(self) -> None:
        """After a move: did a Farfalla let YOU look at a hand? (2 players: the only
        opponent's, at once; more: you choose.) An opponent's Farfalla shows nothing."""
        if self.state.look_request is None:
            return
        if self.state.look_request == YOU:
            self.peek = {"target": None}
            if self.state.num_players == 2:
                self.look_at(1)
        self.state.look_request = None

    def look_at(self, seat: int) -> None:
        """Farfalla: show this opponent's hand (until you close it)."""
        self.peek = {"target": seat}
        self._log.append(in_every_language(
            lambda: f"{t('you')}: {t('look_log', name=self._tag(seat))}"))

    def stop_looking(self) -> None:
        self.peek = None

    def name(self, seat: int) -> str:
        """'You', the name you gave, or else the AI's own name ('Greedy', a Lab AI's name),
        numbered when two seats would have the same one ('Greedy 1', 'Greedy 2')."""
        if seat == YOU:
            return t("you")
        if seat in self.custom_names:
            return self.custom_names[seat]
        label = self.ai_label(seat)
        same = [s for s in self.kinds if s not in self.custom_names and self.ai_label(s) == label]
        return label if len(same) == 1 else f"{label} {same.index(seat) + 1}"

    def ai_label(self, seat: int) -> str:
        """The AI at this seat: a Lab AI's name, or 'Random' / 'Greedy' (translated)."""
        return self.ai_names.get(seat) or t(f"opponent_{self.kinds[seat]}")

    def choose(self, action: Action) -> None:
        """You picked an action (must be legal)."""
        saved = (self._copy_state(), list(self._log))
        if self._apply(action, YOU):
            self.undo_stack.append(saved)
            del self.undo_stack[:-30]

    def advance_one(self) -> bool:
        """Do ONE automatic move (forced, or the opponent's). Returns False if it's your turn."""
        if self.over or self.waiting_for_you() or self.peek is not None:
            return False  # (while you look at a hand, the game waits)
        actions = self.legal()
        mover = self.state.decider  # usually the current player; effects may ask others
        if len(actions) == 1:
            action = actions[0]
        elif mover == YOU:           # your payment, when only one is possible
            action = self.only_payment()
        else:  # the opponent in this seat decides
            from origami_rl.env.origami_env import own_table
            agent = self.opponents[mover]
            observer = getattr(agent, "observer", None) or self.observer
            obs = observer.observe(self.state, mover)
            table = own_table(agent, self.table)   # a general AI brings its own menu
            action = table.decode(agent.act(obs, table.mask(self.state), self.rng))
        self._apply(action, mover)
        return True


def make_opponent(kind: str, variant: str, num_players: int):
    """"random", "greedy", or "ai:<id>": an AI trained in the Lab for these conditions."""
    from origami_rl.agents.greedy_agent import GreedyAgent
    from origami_rl.agents.random_agent import RandomAgent
    if kind == "greedy":
        return GreedyAgent(variant)
    if kind.startswith("ai:"):
        from origami_rl.training.lab import Conditions, find_model, load_agent
        meta = find_model(kind[3:])
        if meta is None or not Conditions.of(variant, num_players).matches(meta):
            raise ValueError(f"{kind} was not trained for this deck and number of players")
        return load_agent(meta)
    return RandomAgent()


def opponent_label(kind: str) -> str:
    """'Random', 'Greedy' or the AI's name, in the current language."""
    if kind.startswith("ai:"):
        from origami_rl.training.lab import find_model
        meta = find_model(kind[3:])
        return meta["name"] if meta else kind
    return t(f"opponent_{kind}")


# --- Drawing -------------------------------------------------------------------------


def payment_ways(hand: list[Card], low: int, high: int, limit: int = 2) -> list[tuple]:
    """The different groups of hand cards whose folds add up to low..high (a group is
    a tuple of cards; the empty group means "pay nothing more"). Stops after `limit`
    groups: the window only needs to know whether there is exactly one."""
    kinds = list(dict.fromkeys(hand))            # each card type once
    counts = [hand.count(card) for card in kinds]
    ways: list[tuple] = []

    def pick(i: int, total: int, chosen: list) -> None:
        if len(ways) >= limit or total > high:
            return
        if i == len(kinds):
            if total >= low:
                ways.append(tuple(chosen))
            return
        for n in range(counts[i] + 1):           # 0, 1, 2... copies of this card type
            pick(i + 1, total + n * kinds[i].folds, chosen + [kinds[i]] * n)

    pick(0, 0, [])
    return ways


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

    def blit_back(self, surface, rect) -> None:
        rect = pygame.Rect(rect)
        surface.blit(self.back(rect.size), rect)
        self.drawn.append(("back", rect))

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
                window.blit(self.back(spot.size), spot)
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

    def back(self, size: tuple[int, int]) -> pygame.Surface:
        """The back of a card (the deck, the opponent's hidden hand)."""
        key = ("<back>", size)
        if key not in self._sized:
            surface = pygame.Surface(size, pygame.SRCALPHA)
            pygame.draw.rect(surface, (35, 60, 120), surface.get_rect(), border_radius=8)
            pygame.draw.rect(surface, (220, 200, 120), surface.get_rect().inflate(-8, -8),
                             width=2, border_radius=6)
            if size[0] >= 90:  # only big backs get the name, small ones overlap
                label = self.font.render("ORIGAMI", True, (220, 200, 120))
                surface.blit(label, label.get_rect(center=surface.get_rect().center))
            else:
                pygame.draw.circle(surface, (220, 200, 120), (size[0] // 2, size[1] // 2), 8, 2)
            self._sized[key] = surface
        return self._sized[key]


class Screen:
    """Draws the table and remembers what can be clicked."""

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
        self.rename_text = ""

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

    def draw_card(self, card, pos, size, action=None, glow=False):
        rect = pygame.Rect(pos, size)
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
        self.text(t("characters_middle"), (start, MID_Y - 24), self.small, GLOW)
        y = MID_Y + (BIG[1] - size[1])     # level with the bottom of the Draw Line
        for i, card in enumerate(s.characters):
            self.draw_card(card, (start + i * step, y), size)
        return start

    def draw(self, game: Controller, hover_pos, message: str | None):
        self.targets = []
        self.copies = game.copies  # how many of each card this game's deck has
        s = game.state
        legal = game.legal() if game.waiting_for_you() else []
        self.surface.fill(FELT)
        pygame.draw.rect(self.surface, FELT_DARK, (self.panel_x - 10, 0, self.width - self.panel_x + 10, HEIGHT))

        me = s.players[YOU]
        self._opponents(game, legal)

        # Middle: deck, discard pile, Draw Line, card being played
        self.text(t("deck", n=len(s.deck)), (20, MID_Y - 24), self.small)
        self.images.blit_back(self.surface, ((20, MID_Y), BIG))
        draw = next((a for a in legal if isinstance(a, StartDraw)), None)
        if draw is not None:     # no Draw button: the deck itself glows and is clicked
            deck = pygame.Rect((20, MID_Y), BIG)
            self.images.ring(self.surface, GLOW, deck.inflate(6, 6), 4, 8)
            self.targets.append(Target(deck, None, draw))
        self.text(t("discard_pile", n=len(s.discard)), (145, MID_Y - 24), self.small)
        # On your turn a Draw Line card can be clicked straight away: Draw, then take it
        # (not with Nobile giallo, whose Draw first asks which card to replace)
        quick_draw = (draw_budget(s, YOU) if StartDraw() in legal and not (
            active(s, "nobile_giallo") and s.draw_line) else 0)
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
                self.draw_card(card, (start + i * step, MID_Y), BIG, DrawTake(card), glow=True)
                continue
            self.draw_card(card, (start + i * step, MID_Y), BIG, action,
                           glow=usable and action in legal)
        x = start + (max(4, len(s.draw_line)) - 1) * step + BIG[0] + 24   # right of the line
        # The Characters: on this row, at its right end, a gap after what is in the middle
        middle = ((BIG[0] + 20 if s.in_play is not None else 0)
                  + (BIG[0] + 60 * max(0, len(s.pool) - 1) + 20 if s.pool else 0))
        chars_x = self._characters(s, x + middle + 30, self.panel_x - 20)
        if s.in_play is not None:
            self.text(t("being_played"), (x, MID_Y - 24), self.small)
            self.draw_card(s.in_play, (x, MID_Y), BIG)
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
                self.draw_card(card, pos, BIG, action, glow=action is not None)

        # You: collections and hand
        self.text(t("you_title", score=score(me, s)), (20, MY_ROWS[0] + 44), self.title)
        self._last_turns(game)
        for i, y in enumerate(MY_ROWS):
            self._collection(me.collections[i], y, legal, mine=True, which=i)
        self.text(t("your_hand"), (20, HAND_Y - 24), self.small)
        # Big hands (hand modifiers allow 12+ cards) are squeezed to fit before the panel.
        step = min(114, (self.panel_x - 40 - HAND[0]) // max(1, len(me.hand) - 1))
        hand_actions = [a for a in legal if isinstance(a, (Pay, Discard, Give))
                        or (isinstance(a, PlayCard) and not from_line)]
        if kind in (DISCARD_POOL, REPLACE_LINE):
            hand_actions = []  # those Discard actions are about other cards
        for i, card in enumerate(me.hand):
            action = next((a for a in hand_actions if a.card == card), None)
            self.draw_card(card, (20 + i * step, HAND_Y), HAND, action, glow=action is not None)

        if legal and kind not in (MAIN, None):
            self._question(game, legal, kind, step, hover_pos)

        self._panel(game, legal, hover_pos)

        if game.peek is not None:
            self._look(game, hover_pos)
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
        lines = self.wrap(describe_decision(s) + cause_text(game), room, self.title)[:4]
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
        shown = self.rename_text or t("rename_placeholder")
        img = font.render(shown, True, (25, 25, 25) if self.rename_text else (140, 140, 140))
        self.surface.blit(img, (box.x + 8, box.y + 4))
        if self.rename_text and pygame.time.get_ticks() // 500 % 2 == 0:
            cx = box.x + 9 + img.get_width()
            pygame.draw.line(self.surface, (25, 25, 25), (cx, box.y + 5), (cx, box.bottom - 5), 2)

    def rename_key(self, event):
        """A key while renaming. Returns None (still typing), ("save", seat, name) or
        ("cancel",). Every key is used here, so N, M, L... do not act while typing."""
        if event.type == pygame.TEXTINPUT:
            self.rename_text = (self.rename_text + event.text)[:20]
            return None
        if event.key == pygame.K_BACKSPACE:
            self.rename_text = self.rename_text[:-1]
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            return self.finish_rename()
        elif event.key == pygame.K_ESCAPE:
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
            for i in range(len(opp.hand)):
                self.images.blit_back(self.surface, ((20 + i * step, 44), BACK))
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
            self.draw_card(card, (x, y), size, action, glow=action in legal if action else False)
            x += overlap if not is_top else size[0] + 10
        if mine and Place(which) in legal:  # an empty glowing slot to drop the new card
            rect = pygame.Rect((x if cards else x0, y), size)
            pygame.draw.rect(self.surface, GLOW, rect, width=3, border_radius=6)
            self.text(t("here"), rect.move(22, 48).topleft, self.small, GLOW)
            self.targets.append(Target(rect, None, Place(which)))

    def _panel(self, game: Controller, legal, hover_pos):
        x, s = self.panel_x + 10, game.state
        end = t("end_no") if s.turns_left is None else t("end_turns", n=s.turns_left)
        self.text(t("status", n=s.deck_runouts, end=end), (x, 10), self.small)

        if game.over:
            self.text(t("game_over"), (x, 40), self.title, GLOW)
        elif game.waiting_for_you() and s.pending[-1].kind != MAIN:
            pass   # the question is written on the table, next to your hand
        elif game.waiting_for_you():
            self.text(describe_decision(s), (x, 40), self.font, GLOW)
        else:
            self.text(t("is_playing", name=game.name(s.decider)), (x, 40), self.font)
        self.language_button(hover_pos)

        # One button per legal action (the same choices as the glowing cards). Long lists
        # use two columns. Pick (Piranha/Bradipo) can have dozens of options: when there
        # are many, they are only clickable on the cards themselves.
        log_y = HEIGHT - LOG_SHOWN * 20 - 30   # (clear of the bottom edge)
        # Only the moves that are not on the table: a card is played (taken, paid...) by
        # clicking the card itself, and drawing has its gold button under the deck.
        on_table = {target.action for target in self.targets if target.action is not None}
        buttons = [a for a in legal if a not in on_table]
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

    def language_button(self, hover_pos):
        """A small 'EN | IT' button in the top-right corner: click it to switch language."""
        rect = pygame.Rect(self.width - 100, 6, 90, 26)
        pygame.draw.rect(self.surface, BUTTON_HOVER if rect.collidepoint(hover_pos) else BUTTON,
                         rect, border_radius=6)
        label = "EN | it" if get_language() == "en" else "en | IT"
        self.text(label, (rect.x + 16, rect.y + 4), self.small, GLOW)
        self.targets.append(Target(rect, None, None, on_click=next_language))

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
    cause = game.state.cause
    # (the hand limit and the Objectives come at the end of a turn, not from a card)
    if cause is None or game.state.pending[-1].kind in ("hand_limit", "objective"):
        return ""
    seat, card = cause
    if seat == YOU:
        return " " + t("cause_yours", card=card)
    return " " + t("cause_other", card=card, name=game.name(seat))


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


# --- Fitting the game into any window size ---------------------------------------------
# The game is always drawn on a CANVAS of WIDTH x HEIGHT pixels (in memory). Each frame the
# canvas is shrunk (or grown) to fit the real window, keeping its shape; any leftover
# space becomes black bars. Mouse positions are converted back the other way.


# --- Refresh: restart the program with the newest code, keeping your choices ------------

PROJECT = Path(__file__).resolve().parents[1]
RESTORE_FILE = PROJECT / ".refresh_state.json"   # written just before a refresh, then deleted


def save_for_refresh(mode: str, settings: Settings, lab: LabScreen, sounds: Sounds,
                     window_size, fullscreen: bool = False) -> None:
    """Write down everything needed to come back to the same place after a restart."""
    state = {
        "mode": "lab" if mode == "lab" else "setup",  # a game in progress is not kept
        "language": get_language(),
        "muted": not sounds.enabled,
        "window": list(window_size),
        "fullscreen": fullscreen,
        "settings": settings_dict(settings),
        "lab_conditions": settings_dict(lab.game_settings),
        "lab": asdict(lab.train),
    }
    RESTORE_FILE.write_text(json.dumps(state))


def load_after_refresh() -> dict | None:
    """The state saved by the refresh that started this program (read once, then deleted)."""
    if not RESTORE_FILE.exists():
        return None
    try:
        return json.loads(RESTORE_FILE.read_text())
    except ValueError:
        return None
    finally:
        RESTORE_FILE.unlink(missing_ok=True)


def settings_dict(settings: Settings) -> dict:
    return {"players": settings.players, "opponents": settings.opponents,
            "copies": settings.copies, "card_copies": settings.card_copies,
            "characters": sorted(settings.characters), "objectives": settings.objectives,
            "names": list(settings.names)}


def apply_settings(settings: Settings, s: dict) -> None:
    settings.players = s["players"]
    settings.opponents = list(s["opponents"])
    settings.copies = dict(s["copies"])
    settings.card_copies.update(s["card_copies"])
    settings.characters = set(s["characters"])
    settings.objectives = bool(s.get("objectives", False))
    settings.names = list(s.get("names", []))


def apply_restored(state: dict, settings: Settings, lab: LabScreen) -> None:
    apply_settings(settings, state["settings"])
    lab.enter()  # the Lab's conditions: the start screen's, or its own if it had changed them
    if "lab_conditions" in state:
        apply_settings(lab.game_settings, state["lab_conditions"])
    apply_train(lab, state["lab"])


def apply_train(lab: LabScreen, saved: dict) -> None:
    """The Lab's training settings, from a dict written by asdict(lab.train)."""
    lab_settings = dict(saved)
    lab_settings["tests"] = tuple(lab_settings.get("tests", ()))
    if "network" in lab_settings:  # JSON has lists, the settings use tuples
        lab_settings["network"] = tuple(lab_settings["network"])
    known = set(vars(lab.train))
    lab.train = type(lab.train)(**{k: v for k, v in lab_settings.items() if k in known})


# The Lab's last training settings, kept from one time the game is opened to the next
LAB_SETTINGS_FILE = PROJECT / ".lab_settings.json"


def save_lab_settings(lab: LabScreen) -> None:
    try:
        LAB_SETTINGS_FILE.write_text(json.dumps(asdict(lab.train)))
    except OSError:
        pass  # not being able to remember them must not stop the game from closing


def load_lab_settings(lab: LabScreen) -> None:
    """The training settings saved when the game was last closed (if any). Opponents that
    are saved AIs deleted since then are left out."""
    from origami_rl.training.lab import find_model
    try:
        saved = json.loads(LAB_SETTINGS_FILE.read_text())
    except (OSError, ValueError):
        return
    exists = lambda kind: not kind.startswith("ai:") or find_model(kind[3:]) is not None
    saved["tests"] = [k for k in saved.get("tests", ()) if exists(k)]
    if not exists(saved.get("practice", "random")):
        saved.pop("practice")
    try:
        apply_train(lab, saved)
    except (TypeError, ValueError):
        pass  # an old or damaged file: keep the defaults


def start_new_copy() -> None:
    """Start the game again in a new process (it loads the code as it is now on disk)."""
    subprocess.Popen([sys.executable, "-m", "origami_rl.gui", "--restore"], cwd=PROJECT)


def starting_window_size() -> tuple[int, int]:
    """The biggest window with the game's shape that fits comfortably on the screen."""
    screen_w, screen_h = pygame.display.get_desktop_sizes()[0]
    scale = min(1.0, screen_w * 0.95 / WIDTH, screen_h * 0.85 / HEIGHT)  # room for taskbar
    return int(WIDTH * scale), int(HEIGHT * scale)


def game_width(window_size: tuple[int, int]) -> int:
    """The width of the game's canvas for a window of this shape (no black bars)."""
    w, h = window_size
    return max(WIDTH, min(MAX_GAME_WIDTH, round(HEIGHT * w / max(1, h))))


def fit(window_size: tuple[int, int], width: int = WIDTH) -> pygame.Rect:
    """Where the canvas (width x HEIGHT) goes inside a window of this size."""
    scale = min(window_size[0] / width, window_size[1] / HEIGHT)
    rect = pygame.Rect(0, 0, int(width * scale), int(HEIGHT * scale))
    rect.center = (window_size[0] // 2, window_size[1] // 2)
    return rect


def to_canvas(pos, area: pygame.Rect, width: int = WIDTH) -> tuple[int, int]:
    """A mouse position in the window -> the same spot on the canvas."""
    return (int((pos[0] - area.x) * width / area.width),
            int((pos[1] - area.y) * HEIGHT / area.height))


# --- The main loop -------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Origami in a game window.")
    parser.add_argument("--lang", default="en", choices=["en", "it"], help="first language")
    parser.add_argument("--seed", type=int, default=None, help="same seed = same game")
    parser.add_argument("--mute", action="store_true", help="start without sound (M toggles)")
    parser.add_argument("--windowed", action="store_true",
                        help="start in a window instead of full screen (F11 switches)")
    parser.add_argument("--restore", action="store_true",
                        help="(used by Refresh) come back to the saved choices")
    args = parser.parse_args()
    set_language(args.lang)
    restored = load_after_refresh() if args.restore else None
    if restored:
        set_language(restored["language"])
        args.mute = args.mute or restored["muted"]

    # Tell Windows we handle screen scaling ourselves, so the picture stays sharp.
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    window_size = tuple(restored["window"]) if restored else starting_window_size()
    fullscreen = restored.get("fullscreen", True) if restored else not args.windowed

    def show_window(full: bool) -> None:
        """Full screen (the whole monitor; the picture keeps its shape, black bands fill
        the rest) or a normal window that can be resized. F11 switches."""
        nonlocal fullscreen
        fullscreen = full
        if full:
            pygame.display.set_mode((0, 0), pygame.FULLSCREEN)  # (0, 0) = the monitor's size
        else:
            pygame.display.set_mode(window_size, pygame.RESIZABLE)

    show_window(fullscreen)
    pygame.display.set_caption("Origami")
    clock = pygame.time.Clock()
    canvas = pygame.Surface((WIDTH, HEIGHT))
    wide = pygame.Surface((WIDTH, HEIGHT))   # the game's canvas, as wide as the window
    screen = Screen(canvas)
    sounds = Sounds(enabled=not args.mute)
    settings = Settings()

    # The window is always in one of three modes: the start screen, the Lab, or a game.
    mode = "setup"
    game = None
    tutorial = None         # the interactive tutorial, while one is being played
    deal = None             # the opening deal shown face up (gui_deal.py), until Play
    next_auto_move = 0
    was_your_turn = False   # to play a "ding" when your turn starts
    end_sound_played = False

    def on_action(action, who):
        if len(game.legal_before) > 1:  # forced moves stay silent, only real choices click
            sounds.action(action, by_opponent=who != YOU)

    def start_game():
        nonlocal game, mode, end_sound_played, tutorial, deal  # "nonlocal": main()'s variables
        tutorial = None
        seed = args.seed if args.seed is not None else random.randrange(1_000_000)
        try:
            game = Controller(settings.deck(), seed, settings.seat_opponents(), on_action,
                              num_players=settings.players, names=settings.seat_names())
        except (ValueError, SystemExit) as problem:  # e.g. deck too small, no trained file
            setup.error = str(problem)
            return
        deal = gui_deal.Deal(game, pygame.time.get_ticks(), sounds)   # first: the deal, face up
        mode = "game"
        end_sound_played = False

    setup = SetupScreen(canvas, settings, start_game, screen.images)
    setup.sounds = sounds

    def start_tutorial():
        """The Tutorial button: a fixed, explained game (gui_tutorial.py)."""
        nonlocal game, mode, end_sound_played, tutorial, deal
        deal = None
        game = Controller(gui_tutorial.DECK, gui_tutorial.SEED, gui_tutorial.OPPONENT,
                          on_action)
        tutorial = gui_tutorial.Tutorial()
        screen.log_scroll = 0
        mode = "game"
        end_sound_played = False

    setup.start_tutorial = start_tutorial

    def save_name(result):
        """An opponent renamed during the game (empty: back to the usual name). Kept
        for the next games too, as if typed on the start screen (not in the tutorial)."""
        if not result or result[0] != "save":
            return
        _, seat, name = result
        if name:
            game.custom_names[seat] = name
        else:
            game.custom_names.pop(seat, None)
        if tutorial is None:
            names = settings.seat_names()
            names[seat - 1] = name
            settings.names = names

    def set_mode(new_mode):
        nonlocal mode
        mode = new_mode

    lab = LabScreen(canvas, settings, back=lambda: set_mode("setup"), images=screen.images)

    def open_lab():
        lab.enter()  # the Lab starts from the start screen's choices
        set_mode("lab")

    setup.open_lab = open_lab
    if restored:
        apply_restored(restored, settings, lab)
        mode = restored["mode"]
    else:
        load_lab_settings(lab)

    refresh_now = False

    def refresh():
        """Refresh button / F5: save the choices, start a new copy, close this one."""
        nonlocal refresh_now
        if lab.run is not None and lab.run.active and not lab.confirm_refresh:
            lab.confirm_refresh = True   # first click: "Sure? Training stops"
            return
        size = window_size if fullscreen else pygame.display.get_surface().get_size()
        save_for_refresh(mode, settings, lab, sounds, size, fullscreen)
        start_new_copy()
        refresh_now = True

    setup.refresh = refresh
    lab.refresh = refresh
    # Refresh during a training: the first click asks (on whichever screen it was clicked)
    setup.refresh_sure = lambda: (lab.confirm_refresh and lab.run is not None
                                  and lab.run.active)

    def switch_window():
        """The window button / F11: full screen <-> a window."""
        nonlocal window_size
        if not fullscreen:  # remember the window's size for coming back
            window_size = pygame.display.get_surface().get_size()
        show_window(not fullscreen)

    setup.window_switch = lab.window_switch = (switch_window, lambda: fullscreen)

    menu_x = 0   # where the menus' 1440-wide layout starts inside a wider canvas

    def place_screens(canvas_w):
        """(Lab main page?, menu_x) for the page shown now; the Lab draws on the wide
        canvas (its own layout widens), its sub-pages and the menus on the 1440 one."""
        lab_page = mode == "lab" and not lab.editing_conditions and not lab.builder.active
        set_lab_width(canvas_w)
        lab.surface = wide if lab_page else canvas
        return lab_page, 0 if mode == "game" or lab_page else (canvas_w - WIDTH) // 2

    def in_menu(pos):
        """A point on the canvas -> the same point in a menu's own 1440-wide layout."""
        return (pos[0] - menu_x, pos[1])

    while True:
        now = pygame.time.get_ticks()
        window = pygame.display.get_surface()  # it changes when you resize the window
        # Every screen fills the window's width: the game and the Lab use the extra room
        # (the Lab: a wider chart); the menus keep their 1440 x 900 layout, centred, with
        # their background on both sides (menu_x: where that layout starts).
        canvas_w = game_width(window.get_size())
        if wide.get_width() != canvas_w:
            wide = pygame.Surface((canvas_w, HEIGHT))
        lab_page, menu_x = place_screens(canvas_w)
        screen.surface = wide if mode == "game" else canvas
        screen.images.canvas_w = canvas_w
        area = fit(window.get_size(), canvas_w)
        if refresh_now:
            save_lab_settings(lab)
            pygame.quit()
            return
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                save_lab_settings(lab)
                pygame.quit()
                return
            if mode == "lab" and lab.key(event):
                continue  # the key was typed into an AI's name
            if mode == "setup" and setup.key(event):
                continue  # arrows, R or Esc on the "Show cards" page
            if (mode == "game" and screen.renaming is not None
                    and event.type in (pygame.KEYDOWN, pygame.TEXTINPUT)):
                save_name(screen.rename_key(event))   # typing an opponent's new name
                continue
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if mode in ("game", "lab"):  # Esc in a game or the Lab: start screen
                        mode = "setup"
                    elif setup.picking_ai or setup.editing is not None:
                        setup.picking_ai, setup.editing = False, None  # a page back
                    else:                   # Esc on the start screen: quit
                        save_lab_settings(lab)
                        pygame.quit()
                        return
                if event.key == pygame.K_n and mode == "game" and game.over:
                    start_game()            # same settings, new cards
                if event.key == pygame.K_F11:
                    switch_window()
                if event.key == pygame.K_F5 and mode in ("setup", "lab"):
                    refresh()
                if event.key == pygame.K_m:
                    sounds.toggle()
                if event.key == pygame.K_l:
                    next_language()
            if event.type == pygame.MOUSEWHEEL and mode == "game":   # the moves list
                if screen.log_rect.collidepoint(to_canvas(pygame.mouse.get_pos(), area,
                                                          canvas_w)):
                    screen.scroll_log(-event.y, len(game.log))
                elif screen.objectives_rect.collidepoint(to_canvas(pygame.mouse.get_pos(), area,
                                                                   canvas_w)):
                    screen.scroll_objectives(-event.y)
            if event.type == pygame.MOUSEWHEEL and mode == "lab":    # the saved AIs list
                lab.wheel(in_menu(to_canvas(pygame.mouse.get_pos(), area, canvas_w)), -event.y)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = in_menu(to_canvas(event.pos, area, canvas_w))
                if mode == "setup":
                    setup.click(pos)
                    continue
                if mode == "lab":
                    lab.click(pos)
                    continue
                if screen.renaming is not None:   # a click anywhere ends the renaming (saved)
                    save_name(screen.finish_rename())
                if deal is not None:        # the opening deal: skip it, or Play
                    if deal.click(pos, now):
                        deal = None
                        next_auto_move = now + 300
                    continue
                action = screen.clicked(pos)
                if action == UNDO:
                    game.undo()
                    next_auto_move = now + 250
                elif isinstance(action, DrawTake) and game.waiting_for_you():
                    game.legal_before = game.legal()
                    game.choose(StartDraw())
                    take = Take(action.card) if action.card is not None else TakeTopDiscard()
                    if game.waiting_for_you() and take in game.legal():
                        game.choose(take)
                    next_auto_move = now + 250
                elif action is not None and game.waiting_for_you() and action in game.legal():
                    game.legal_before = game.legal()
                    game.choose(action)
                    next_auto_move = now + 250

        lab_page, menu_x = place_screens(canvas_w)   # (a click may have changed the page)
        mouse = in_menu(to_canvas(pygame.mouse.get_pos(), area, canvas_w))
        if mode == "setup":
            setup.draw(mouse)
        elif mode == "lab":
            lab.draw(mouse)
        else:
            if tutorial is not None:   # a new situation to explain? (the game then waits)
                tutorial.update(game)
            paused = (tutorial is not None and tutorial.blocking()) or deal is not None
            # Forced moves and the opponents' moves happen by themselves, one at a time.
            if (not game.over and not game.waiting_for_you() and game.peek is None
                    and now >= next_auto_move and not paused):
                mover = game.state.decider
                game.legal_before = game.legal()
                game.advance_one()
                # Your forced moves go fast; the opponents' are slower so you can follow.
                next_auto_move = now + (150 if mover == YOU else OPPONENT_DELAY_MS)

            # A "ding" when a new turn of yours starts, and music when the game ends.
            your_turn = game.waiting_for_you() and game.state.pending[-1].kind == MAIN
            if your_turn and not was_your_turn:
                sounds.play("turn")
            was_your_turn = your_turn
            if game.over and not end_sound_played:
                sounds.play("win" if YOU in winners(game.state) else "lose")
                end_sound_played = True
            screen.draw(game, mouse, end_message(game) if game.over else None)
            if deal is not None:
                deal.draw(screen, game, mouse, now)
            if tutorial is not None:
                tutorial.draw(screen, mouse, Target, tutorial_zones(screen))

        if menu_x:   # a menu: its 1440 layout in the middle, its background on both sides
            wide.fill(canvas.get_at((1, HEIGHT - 2)))
            wide.blit(canvas, (menu_x, 0))
        shown = wide if mode == "game" or lab_page or menu_x else canvas
        window.fill((0, 0, 0))
        stretched = pygame.transform.smoothscale(shown, area.size)
        window.blit(stretched, area)
        screen.images.sharpen(window, stretched, area, menu_x)  # cards: resized once, sharp
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
