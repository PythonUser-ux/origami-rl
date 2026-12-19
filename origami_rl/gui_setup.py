"""The start screen of the game window: choose the settings, then press Start.

Settings: language, number of players, the opponent in each seat, how many copies
of each family go in the deck, and which Character pairs to add.

An opponent can be Random, Greedy, or an AI trained in the Lab: an AI is only
offered when it was trained for exactly the deck and number of players chosen here.

Every family and every Character can be played. A Character pair adds both its
versions (yellow and red) to the deck.
"""

from dataclasses import dataclass, field

import time

import pygame

from origami_rl.engine.cards import CHARACTER_NAMES, FAMILIES as FAMILY_CARDS, custom_deck_name
from origami_rl.engine.state import MAX_PLAYERS, MIN_PLAYERS
from origami_rl.i18n import LANGUAGES, get_language, set_language, t
from origami_rl.gui_text import TextField


def _chars_of(variant: str) -> tuple:
    """The Characters named in a deck name ("...+chars:Ninja,Nobile"), sorted."""
    from origami_rl.training.lab import Conditions
    return Conditions.of(variant, 2).characters


def draw_window_icon(surface, center, fullscreen: bool, color=(240, 240, 240)) -> None:
    """The window button's sign. In full screen: two overlapping windows ("make it a
    window"). In a window: four corners pointing out ("make it full screen")."""
    cx, cy = center
    if fullscreen:
        background = surface.get_at(center)  # the button's colour, read before drawing
        pygame.draw.rect(surface, color, (cx - 5, cy - 9, 14, 11), width=2)  # back window
        front = pygame.Rect(cx - 9, cy - 3, 14, 11)
        pygame.draw.rect(surface, background, front)         # hides the back one's corner
        pygame.draw.rect(surface, color, front, width=2)
    else:
        for sx in (-1, 1):
            for sy in (-1, 1):
                corner = (cx + 9 * sx, cy + 9 * sy)
                pygame.draw.line(surface, color, corner, (corner[0] - 6 * sx, corner[1]), 2)
                pygame.draw.line(surface, color, corner, (corner[0], corner[1] - 6 * sy), 2)


def draw_refresh_icon(surface, center, color=(240, 240, 240), radius=10) -> None:
    """A bent arrow going round (the usual "reload" sign): an open circle, about 3/4
    of a turn, with an arrowhead at its end."""
    import math
    cx, cy = center
    start, end = math.radians(40), math.radians(320)   # the gap is on the right, up
    steps = 24
    points = [(cx + radius * math.cos(start + (end - start) * i / steps),
               cy - radius * math.sin(start + (end - start) * i / steps))
              for i in range(steps + 1)]
    pygame.draw.lines(surface, color, False, points, 3)
    # the arrowhead at the start of the arc (top right), pointing along the turn
    tip_angle = start
    x, y = cx + radius * math.cos(tip_angle), cy - radius * math.sin(tip_angle)
    along = (math.sin(tip_angle), math.cos(tip_angle))     # direction of travel there
    out = (math.cos(tip_angle), -math.sin(tip_angle))       # away from the centre
    size = 6
    head = [(x + along[0] * size, y + along[1] * size),
            (x - out[0] * size, y - out[1] * size),
            (x + out[0] * size, y + out[1] * size)]
    pygame.draw.polygon(surface, color, head)

# (key, playable in the engine?)
FAMILIES = [(key, True) for key in FAMILY_CARDS]
CHARACTERS = CHARACTER_NAMES
OPPONENT_KINDS = ["random", "greedy"]  # plus "ai:<id>" for AIs trained in the Lab
MAX_COPIES = 5          # copies of a whole family
MAX_CARD_COPIES = 20    # copies of one single card
CARDS_PER_FAMILY = 18

WHITE = (245, 245, 240)
GREY = (120, 140, 130)
GLOW = (255, 214, 0)
BUTTON = (40, 60, 90)
BUTTON_ON = (60, 120, 80)
BUTTON_OFF = (45, 60, 55)
CHOSEN_GREEN = (46, 140, 70)     # a Character in the game
LEFT_OUT_RED = (150, 50, 45)     # ...or left out
BUTTON_HOVER = (70, 100, 150)
BACKGROUND = (24, 92, 60)


MAX_OPPONENT_NAME = 20   # like the multiplayer version

@dataclass
class Settings:
    """Everything chosen on the start screen."""

    players: int = 2
    opponents: list = field(default_factory=lambda: ["random"])  # one kind per opponent seat
    names: list = field(default_factory=list)   # the opponents' names you typed (per seat)
    copies: dict = field(default_factory=lambda: {"sea": 3})  # family -> copies of the family
    # How many of each single card: starts as (printed copies x family copies) and can then
    # be changed card by card on the "Single cards" page.
    card_copies: dict = field(default_factory=lambda: {
        card.name: n * (3 if key == "sea" else 0)
        for key, family in FAMILY_CARDS.items() for card, n in family})
    characters: set = field(default_factory=set)               # chosen Character pairs
    objectives: bool = False   # the Objectives expansion (the deck name ends in "+obj")
    # ...and which of the 10 may come out (all = "+obj", some = "+obj:0,3,7")
    objective_pool: set = field(default_factory=lambda: set(range(10)))
    # ...and how many a game deals: None = players + 1 (the rules), else that many ("+obj2")
    objective_count: int | None = None

    def set_family_copies(self, family: str, n: int) -> None:
        """Copies of a whole family: every card of it gets (printed copies x n)."""
        self.copies[family] = n
        for card, printed in FAMILY_CARDS.get(family, []):
            self.card_copies[card.name] = printed * n

    def customised(self, family: str) -> bool:
        """True if some single card no longer follows the family's copies."""
        n = self.copies.get(family, 0)
        return any(self.card_copies[card.name] != printed * n
                   for card, printed in FAMILY_CARDS.get(family, []))

    def deck(self) -> str:
        """The deck name the engine understands (cards.deck_contents), with the chosen
        Character pairs at the end ("...+chars:Ninja,Geisha") and then "+obj" if the
        Objectives expansion is on."""
        from origami_rl.engine.cards import objectives_suffix
        name = self._family_deck()
        if self.characters:
            name += "+chars:" + ",".join(n for n in CHARACTERS if n in self.characters)
        if not self.objectives:
            return name
        count = self.objective_count and min(self.objective_count, len(self.objective_pool))
        return name + objectives_suffix(self.objective_pool, count=count)

    def objectives_dealt(self) -> int:
        """How many Objectives a game deals (never more than may come out)."""
        return min(self.objective_count or self.players + 1, len(self.objective_pool))

    def change_objective_count(self, step: int) -> None:
        """< and >: one fewer or one more, between 1 and how many may come out."""
        n = max(1, min(len(self.objective_pool), self.objectives_dealt() + step))
        self.objective_count = None if n == self.players + 1 else n

    def toggle_character(self, name: str) -> None:
        self.characters ^= {name}  # add it if missing, remove it if there

    def _family_deck(self) -> str:
        used = [key for key in FAMILY_CARDS if self.copies.get(key, 0) or self.customised(key)]
        if not any(self.customised(key) for key in used):
            if used == ["sea"]:
                return f"sea_x{self.copies['sea']}"  # the same name as the training decks
            if not used:
                return "sea_x0"  # an empty deck: new_game refuses it with a clear error
            return "families:" + ",".join(f"{key}={self.copies[key]}" for key in used)
        return custom_deck_name({name: n for name, n in self.card_copies.items() if n > 0})

    def seat_names(self) -> list:
        """The name you gave each opponent seat ("" = none: "Opponent 2 (Greedy)")."""
        names = self.names[:self.players - 1]
        return names + [""] * (self.players - 1 - len(names))

    def seat_opponents(self) -> list:
        """One opponent kind per seat (seats 1 .. players-1); new seats start Random."""
        kinds = self.opponents[:self.players - 1]
        return kinds + ["random"] * (self.players - 1 - len(kinds))

    def conditions(self):
        """The game these settings describe, as the Lab sees it."""
        from origami_rl.training.lab import Conditions
        return Conditions(self.deck(), self.players, tuple(sorted(self.characters)))

    def deck_size(self) -> int:
        return sum(self.card_copies.values()) + 2 * len(self.characters)

    def load_conditions(self, variant: str, players: int, characters=()) -> bool:
        """Set the deck, players and Characters to those of a saved AI. False (and
        nothing changed) if that deck cannot be made on this screen (old test decks)."""
        from origami_rl.engine.cards import (
            chosen_objectives, deck_contents, has_objectives, objectives_count, without_objectives,
        )
        objectives = has_objectives(variant)
        pool = set(chosen_objectives(variant) or range(10))
        base = without_objectives(variant).split("+chars:")[0]
        try:
            counts = {card.name: n for card, n in deck_contents(base)}
        except (ValueError, KeyError):
            return False
        new = self.copy()
        new.card_copies = {name: counts.get(name, 0) for name in self.card_copies}
        new.copies = {}
        for family, cards in FAMILY_CARDS.items():
            # n copies of the whole family if every card has printed x n; else "customised"
            ratios = {new.card_copies[card.name] / printed for card, printed in cards}
            n = ratios.pop() if len(ratios) == 1 else 1
            if n == int(n) and (n or family in self.copies):
                new.copies[family] = int(n)
            elif n != int(n):
                new.copies[family] = 1
        new.characters = set(characters)
        new.players = players
        if new._family_deck() != base:
            return False
        self.card_copies, self.copies = new.card_copies, new.copies
        self.characters, self.players = new.characters, new.players
        self.objectives = objectives
        if objectives:
            self.objective_pool = pool
            self.objective_count = objectives_count(variant)
        return True

    def copy(self) -> "Settings":
        """An independent copy (changing it does not change this one)."""
        import copy
        return copy.deepcopy(self)


@dataclass
class AiFilter:
    """What the "any saved AI" page shows: only the AIs trained with EVERY family and
    EVERY Character chosen here, for one of the chosen numbers of players. Nothing
    chosen in a group = no limit from that group."""

    families: set = field(default_factory=set)
    characters: set = field(default_factory=set)
    players: set = field(default_factory=set)
    family_counts: set = field(default_factory=set)   # how many families the deck has
    objectives: set = field(default_factory=set)      # {"with"}: only with Objectives

    def active(self) -> bool:
        return bool(self.families or self.characters or self.players or self.family_counts
                    or self.objectives)

    def keeps(self, meta: dict) -> bool:
        from origami_rl.engine.cards import deck_families
        if meta.get("universal"):   # a general AI: if any of the conditions it learned fits
            from origami_rl.training.lab import trained_on
            return any(self.keeps({"variant": v, "players": p,
                                   "characters": _chars_of(v)})
                       for v, p in trained_on(meta))
        families = deck_families(meta["variant"])
        return (self.families <= set(families)
                and self.characters <= set(meta.get("characters", ()))
                and (not self.players or meta["players"] in self.players)
                and (not self.family_counts or len(families) in self.family_counts)
                and self._objectives_fit(meta["variant"]))

    def _objectives_fit(self, variant: str) -> bool:
        from origami_rl.engine.cards import has_objectives
        return not self.objectives or has_objectives(variant)

    def toggle(self, group: str, value) -> None:
        getattr(self, group).symmetric_difference_update({value})

    def clear(self) -> None:
        self.families, self.characters, self.players = set(), set(), set()
        self.family_counts, self.objectives = set(), set()


@dataclass
class Button:
    rect: pygame.Rect
    on_click: object  # a function with no arguments



def draw_potion_icon(surface, center) -> None:
    """A chemistry flask with green potion in it (the Lab button)."""
    cx, cy = center
    liquid = [(cx - 12, cy + 13), (cx + 12, cy + 13), (cx + 4, cy + 1), (cx - 4, cy + 1)]
    pygame.draw.polygon(surface, (110, 220, 120), liquid)
    pygame.draw.circle(surface, (200, 255, 200), (cx - 3, cy + 7), 2)   # bubbles
    pygame.draw.circle(surface, (200, 255, 200), (cx + 4, cy + 4), 1)
    outline = [(cx - 4, cy - 12), (cx - 4, cy - 3), (cx - 13, cy + 14), (cx + 13, cy + 14),
               (cx + 4, cy - 3), (cx + 4, cy - 12)]
    pygame.draw.lines(surface, WHITE, False, outline, 2)
    pygame.draw.line(surface, WHITE, (cx - 7, cy - 13), (cx + 7, cy - 13), 3)   # the rim

class SetupScreen:
    """Draws the start screen and reacts to clicks. start() is called by Start."""

    # what is typed in the name box (gui_text.TextField), by its old name
    new_name = property(lambda self: self.name_field.text,
                    lambda self, value: self.name_field.set(value))

    def __init__(self, surface: pygame.Surface, settings: Settings, start, images=None):
        self.surface = surface
        self.images = images        # the game's card pictures (for the "Single cards" page)
        self.editing = None         # a family whose single cards are being edited, or None
        self.settings = settings
        self.start = start          # function: called when the Start button is pressed
        self.error = ""             # shown in red under the Start button
        self.buttons: list[Button] = []
        self.font = pygame.font.SysFont("arial", 20)
        self.small = pygame.font.SysFont("arial", 16)
        self.heading = pygame.font.SysFont("arial", 24, bold=True)
        self.huge = pygame.font.SysFont("arial", 56, bold=True)
        self.open_lab = None        # function: called by the Lab button (set by the window)
        self.start_tutorial = None  # function: the Tutorial button (set by the window)
        self.open_online = None     # function: the Multiplayer button (set by the window)
        # An online room's admin choosing its game here: a Done button (back to the room)
        # takes the place of Start, Lab, Tutorial and Multiplayer
        self.online_done = None
        self.online_people = None   # function: (id, name) of the room's people (opponents)
        self.refresh = None         # function: called by the Refresh button (set by the window)
        self.window_switch = None   # (function, is_fullscreen function): the window button
        # The Lab uses this screen too, for ITS conditions: then only the deck, the players
        # and the Characters are shown, and a Done button calls this function.
        self.conditions_only = None
        self.refresh_sure = None    # function: True when Refresh must first ask "Sure?"
        self.picking_ai = False     # the "any saved AI" page is open
        self.pick_page = 0          # ...and shows this page of the list
        self.pick_filter = AiFilter()  # ...keeping only the AIs that fit these filters
        self.viewer = None          # the "Show cards" (or "Sounds") page, while it is open
        self.naming: int | None = None  # the opponent seat whose name is being typed
        self.name_field = TextField(max_len=MAX_OPPONENT_NAME)   # ...and what is typed
        self.sounds = None          # set by gui.main: the game's sounds, for the "Sounds" page
        self._models = (None, 0.0, [])  # cache: (conditions, when read, matching AIs)
        self.objectives_menu = False    # the "which Objectives" drop-down is open
        self.objectives_menu_rect = pygame.Rect(0, 0, 0, 0)

    # --- small drawing helpers -----------------------------------------------------------

    def text(self, text, pos, font=None, color=WHITE):
        self.surface.blit((font or self.font).render(text, True, color), pos)

    def button(self, label, rect, on_click, hover_pos, selected=False, enabled=True):
        rect = pygame.Rect(rect)
        if not enabled:
            color = BUTTON_OFF
        elif selected:
            color = BUTTON_ON
        else:
            color = BUTTON_HOVER if rect.collidepoint(hover_pos) else BUTTON
        pygame.draw.rect(self.surface, color, rect, border_radius=8)
        if selected:
            pygame.draw.rect(self.surface, GLOW, rect, width=2, border_radius=8)
        img = self.font.render(label, True, WHITE if enabled else GREY)
        self.surface.blit(img, img.get_rect(center=rect.center))
        if enabled:
            self.buttons.append(Button(rect, on_click))

    def counter(self, value, pos, on_minus, on_plus, hover_pos, enabled=True, low=0,
                high=None, prefix=""):
        """[-] value [+]; a button is grayed when it cannot go further (value at low/high).
        prefix: written before the number ("x 3": copies of a family)."""
        x, y = pos
        self.button("-", (x, y, 36, 32), on_minus, hover_pos, enabled=enabled and value > low)
        img = self.font.render(prefix + str(value), True, WHITE if enabled else GREY)
        self.surface.blit(img, img.get_rect(center=(x + 62, y + 16)))
        self.button("+", (x + 88, y, 36, 32), on_plus, hover_pos,
                    enabled=enabled and (high is None or value < high))

    def card_button(self, rect, on_click, hover_pos, selected=False):
        """A button with a little card drawn on it (no text): the family's single cards."""
        self.button("", rect, on_click, hover_pos, selected=selected)
        card = pygame.Rect(0, 0, 14, 20)
        card.center = pygame.Rect(rect).center
        pygame.draw.rect(self.surface, WHITE, card, width=2, border_radius=3)
        for dy in (6, 10, 14):
            pygame.draw.line(self.surface, WHITE, (card.x + 4, card.y + dy), (card.right - 5, card.y + dy))

    # --- changing the settings -----------------------------------------------------------

    def _players(self, change):
        self.settings.players = min(MAX_PLAYERS, max(MIN_PLAYERS, self.settings.players + change))
        self.error = ""

    def _copies(self, family, change):
        n = min(MAX_COPIES, max(0, self.settings.copies.get(family, 0) + change))
        self.settings.set_family_copies(family, n)
        self.error = ""

    def _card_copies(self, name, change):
        copies = self.settings.card_copies
        copies[name] = min(MAX_CARD_COPIES, max(0, copies[name] + change))
        self.error = ""

    def _objective_chips(self, pool: set, x0: int, y: int, right: int, hover_pos,
                         on_click=None) -> int:
        """A chip per Objective ("+6 all fam. x2"), lit if in `pool`; a click adds or removes
        it (or calls on_click(i)). Wraps at `right`; returns the y of the last row."""
        from origami_rl.engine.objectives import OBJECTIVES
        x = x0
        for i, objective in enumerate(OBJECTIVES):
            label = f"+{objective.points} " + t(f"objective_short_{objective.key}")
            if x + self.small.size(label)[0] + 20 > right:
                x, y = x0, y + 34
            click = (lambda i=i: on_click(i)) if on_click else (lambda i=i: pool.symmetric_difference_update({i}))
            x = self._chip(label, x, y, click, hover_pos, i in pool)
        return y

    def _toggle_objectives(self):
        self.settings.objectives = not self.settings.objectives
        if self.settings.objectives:   # all may come out; players + 1 of them dealt
            self.settings.objective_pool = set(range(10))
            self.settings.objective_count = None
        self.objectives_menu = False
        self.error = ""

    def _toggle_objective_menu(self):
        self.objectives_menu = not self.objectives_menu

    def _objectives_row(self, x: int, y: int, hover_pos) -> None:
        """How many Objectives (< n >) and which may come out (a drop-down list of checks)."""
        s = self.settings
        self.text(t("setup_objectives_count"), (x, y + 5), self.font)
        lx = x + self.font.size(t("setup_objectives_count"))[0] + 12
        self.button("<", (lx, y, 34, 32), lambda: s.change_objective_count(-1), hover_pos)
        img = self.font.render(str(s.objectives_dealt()), True, WHITE)
        self.surface.blit(img, img.get_rect(center=(lx + 34 + 22, y + 16)))
        self.button(">", (lx + 78, y, 34, 32), lambda: s.change_objective_count(+1), hover_pos)
        label = t("setup_objectives_which", n=len(s.objective_pool), total=10)
        self.objectives_menu_rect = pygame.Rect(x + 250, y, 260, 32)
        box = self.objectives_menu_rect
        self.button(label, box, self._toggle_objective_menu, hover_pos, selected=self.objectives_menu)
        # the arrow, drawn (the font has no ▾): down when closed, up when open
        cx, cy, d = box.right - 15, box.centery, -1 if self.objectives_menu else 1
        pygame.draw.polygon(self.surface, WHITE, [(cx - 6, cy - 3 * d), (cx + 6, cy - 3 * d), (cx, cy + 4 * d)])

    def _draw_objectives_menu(self, hover_pos) -> None:
        """The open drop-down: one row per Objective with a check, drawn over everything.
        Its clicks come first; a click anywhere else closes it."""
        from origami_rl.engine.objectives import OBJECTIVES
        s, top = self.settings, self.objectives_menu_rect
        rows = []
        panel = pygame.Rect(top.x, top.bottom + 4, 330, len(OBJECTIVES) * 32 + 8)
        if panel.bottom > self.surface.get_height() - 10:   # no room below: open upwards
            panel.bottom = top.y - 4
        pygame.draw.rect(self.surface, (24, 34, 50), panel, border_radius=8)
        pygame.draw.rect(self.surface, GLOW, panel, width=1, border_radius=8)
        for i, objective in enumerate(OBJECTIVES):
            row = pygame.Rect(panel.x + 4, panel.y + 4 + i * 32, panel.width - 8, 30)
            if row.collidepoint(hover_pos):
                pygame.draw.rect(self.surface, BUTTON_HOVER, row, border_radius=6)
            on = i in s.objective_pool
            check = pygame.Rect(row.x + 6, row.y + 5, 20, 20)
            pygame.draw.rect(self.surface, BUTTON_ON if on else BUTTON_OFF, check, border_radius=4)
            if on:
                pygame.draw.lines(self.surface, WHITE, False, [(check.x + 4, check.y + 10),
                                  (check.x + 8, check.y + 15), (check.x + 16, check.y + 5)], 3)
            label = f"+{objective.points}  " + t(f"objective_short_{objective.key}")
            self.text(label, (row.x + 36, row.y + 5), self.small)
            rows.append(Button(row, lambda i=i: s.objective_pool.symmetric_difference_update({i})))
        rows.append(Button(panel, lambda: None))   # the panel's edges: nothing
        rows.append(Button(self.surface.get_rect(), self._toggle_objective_menu))
        self.buttons[:0] = rows

    def _edit(self, family):
        self.editing = family

    def matching_ais(self) -> list[dict]:
        """The Lab AIs trained for the current settings (re-read every 2 seconds at most,
        so a training that just finished shows up without reading files every frame)."""
        from origami_rl.training.lab import matching_models
        conditions = self.settings.conditions()
        cached, when, models = self._models
        if cached != conditions or time.time() - when > 2:
            models = matching_models(conditions)
            self._models = (conditions, time.time(), models)
        return models

    def opponent_options(self) -> list[tuple[str, str]]:
        """(kind, label) of every opponent that can sit at the table now."""
        options = [(kind, t(f"opponent_{kind}")) for kind in OPPONENT_KINDS]
        for meta in self.matching_ais():  # a saved AI: just its name
            options.append((f"ai:{meta['id']}", meta["name"]))
        if self.online_done is not None and self.online_people is not None:
            # choosing an online room's game: its people too (one without a seat watches)
            options = [(f"human:{pub}", name) for pub, name in self.online_people()] + options
        return options

    def _next_opponent(self, seat):
        """Clicking a seat's button moves to the next option (and back to the first)."""
        kinds = self.settings.seat_opponents()
        taken = {k for i, k in enumerate(kinds) if i != seat and k.startswith("human:")}
        options = [kind for kind, _ in self.opponent_options() if kind not in taken]
        current = options.index(kinds[seat]) if kinds[seat] in options else -1
        kinds[seat] = options[(current + 1) % len(options)]
        self.settings.opponents = kinds
        self.error = ""

    def _press_start(self):
        if sum(self.settings.card_copies.values()) == 0:  # Characters alone are not enough
            self.error = t("setup_need_cards")
            return
        if self.settings.objectives and not self.settings.objective_pool:
            self.error = t("objectives_none_chosen")
            return
        self.start()

    # --- drawing -------------------------------------------------------------------------

    def draw(self, hover_pos):
        self.buttons = []
        if self.editing is not None:
            self._draw_single_cards(hover_pos)
            return
        if self.picking_ai:
            self._draw_ai_picker(hover_pos)
            return
        if self.viewer is not None:
            self.viewer.draw(hover_pos)
            return
        s = self.settings
        self.surface.fill(BACKGROUND)
        lab = self.conditions_only is not None
        title = self.huge.render(t("lab_conditions_title") if lab else "ORIGAMI", True, GLOW)
        self.surface.blit(title, title.get_rect(center=(720, 50)))

        # Left column: language, players, opponents, families
        x = 110
        if lab:
            self.text(t("lab_conditions_page_hint"), (x, 112), self.small, GREY)
        else:
            self.text(t("setup_language"), (x, 110), self.heading)
            for i, (code, name) in enumerate(zip(LANGUAGES, ("English", "Italiano"))):
                self.button(name, (x + 250 + i * 150, 106, 140, 36),
                            lambda c=code: set_language(c), hover_pos,
                            selected=get_language() == code)

        self.text(t("setup_players"), (x, 170), self.heading)
        self.counter(s.players, (x + 250, 166), lambda: self._players(-1), lambda: self._players(1),
                     hover_pos, low=MIN_PLAYERS, high=MAX_PLAYERS)

        self.text(t("setup_families"), (x, 240), self.heading)
        self.text(t("setup_families_hint"), (x, 272), self.small, GREY)
        for i, (family, playable) in enumerate(FAMILIES):
            y = 302 + i * 40
            self.text(t(f"family_{family}"), (x + 20, y + 5), self.font,
                      WHITE if playable else GREY)
            self.counter(s.copies.get(family, 0), (x + 250, y),
                         lambda f=family: self._copies(f, -1), lambda f=family: self._copies(f, 1),
                         hover_pos, enabled=playable, prefix="x ")
            if not playable:
                self.text(t("setup_not_yet"), (x + 390, y + 6), self.small, GREY)
            else:
                self.card_button((x + 390, y, 44, 32), lambda f=family: self._edit(f),
                                 hover_pos, selected=s.customised(family))

        # Right column: Characters (two columns of names), then one opponent per seat
        x = 820
        self.text(t("setup_characters"), (x, 110), self.heading)
        self.text(t("setup_characters_hint"), (x, 142), self.small, GREY)
        for i, name in enumerate(CHARACTERS):
            cx, cy = x + 20 + (i // 5) * 260, 176 + (i % 5) * 34
            chosen = name in s.characters
            # the name is the button: green = in the game, red = left out
            box = pygame.Rect(cx, cy, 240, 30)
            color = CHOSEN_GREEN if chosen else LEFT_OUT_RED
            if box.collidepoint(hover_pos):
                color = tuple(min(255, c + 30) for c in color)
            pygame.draw.rect(self.surface, color, box, border_radius=8)
            label = self.font.render(name, True, WHITE)
            self.surface.blit(label, label.get_rect(center=box.center))
            self.buttons.append(Button(box, lambda n=name: s.toggle_character(n)))

        # The Objectives expansion: on or off (it is part of the deck name: "+obj")
        oy = 176 + 5 * 34 + 8
        box = pygame.Rect(x + 20, oy, 510, 28)
        if box.collidepoint(hover_pos):
            pygame.draw.rect(self.surface, BUTTON, box, border_radius=6)
        pygame.draw.rect(self.surface, BUTTON_ON if s.objectives else BUTTON_OFF,
                         (box.x + 2, box.y + 2, 24, 24), border_radius=4)
        if s.objectives:
            pygame.draw.lines(self.surface, WHITE, False,
                              [(box.x + 7, oy + 14), (box.x + 12, oy + 20), (box.x + 21, oy + 8)], 3)
        self.text(t("setup_objectives"), (box.x + 36, oy + 3), self.font)
        self.buttons.append(Button(box, self._toggle_objectives))
        if s.objectives:   # how many, and which may come out (a drop-down list)
            self._objectives_row(x + 20, oy + 34, hover_pos)
            extra = max(0, oy + 34 + 32 + 16 - 434)   # the Opponents go under it
        else:
            self.text(t("setup_objectives_hint"), (x + 20, oy + 32), self.small, GREY)
            extra = 0

        if lab:  # the Lab's conditions: no opponents, no Start; Done goes back
            summary = t("setup_summary", cards=s.deck_size(), players=s.players)
            img = self.font.render(summary, True, WHITE)
            self.surface.blit(img, img.get_rect(center=(720, 760)))
            self.button(t("lab_done"), (620, 790, 200, 50), self.conditions_only, hover_pos)
            if s.objectives and self.objectives_menu:
                self._draw_objectives_menu(hover_pos)
            return
        top = 434 + extra   # (lower when the Objectives' chips take some room)
        self.text(t("setup_opponents"), (x, top), self.heading)
        labels = dict(self.opponent_options())
        kinds = s.seat_opponents()
        for seat, kind in enumerate(kinds):
            if kind not in labels:   # an AI for other conditions: back to Random
                kinds[seat] = kind = "random"
            y = top + 36 + seat * 42
            if not kind.startswith("human:"):   # (a person keeps their own name)
                self._name_box(seat, pygame.Rect(x + 12, y, 150, 34), hover_pos)
            self.button(labels[kind] + "   >", (x + 170, y, 330, 34),
                        lambda k=seat: self._next_opponent(k), hover_pos,
                        selected=kind.startswith(("ai:", "human:")))
        s.opponents = kinds
        self.button(t("setup_any_ai"), (x + 20, top + 36 + len(kinds) * 42 + 14, 480, 38),
                    self._open_ai_picker, hover_pos)

        # Bottom: summary, Start, Lab, error
        summary = t("setup_summary", cards=s.deck_size(), players=s.players)
        img = self.font.render(summary, True, WHITE)
        self.surface.blit(img, img.get_rect(center=(720, 760)))
        if self.online_done is not None:
            self.button(t("online_done"), (620, 790, 200, 50), self.online_done, hover_pos,
                        selected=True)
        else:
            self.button(t("setup_start"), (620, 790, 200, 50), self._press_start, hover_pos)
        if self.open_lab is not None and self.online_done is None:
            self.button("", (860, 790, 60, 50), self.open_lab, hover_pos)   # the Lab: a potion
            draw_potion_icon(self.surface, (890, 815))
        if self.start_tutorial is not None and self.online_done is None:
            self.button(t("setup_tutorial"), (1100, 790, 200, 50), self.start_tutorial, hover_pos)
        if self.open_online is not None and self.online_done is None:     # play in the website's room (gui_online.py)
            self.button(t("setup_online"), (935, 790, 150, 50), self.open_online, hover_pos)
        if self.images is not None:
            self.button(t("setup_show_cards"), (380, 790, 200, 50), self.open_cards, hover_pos)
        self.button(t("setup_sounds"), (140, 790, 200, 50), self.open_sounds, hover_pos)
        if self.refresh is not None and self.refresh_sure is not None and self.refresh_sure():
            label = t("refresh_sure")   # a training is running: say what a click would do
            width = self.font.size(label)[0] + 30
            rect = pygame.Rect(1420 - width, 20, width, 40)
            pygame.draw.rect(self.surface, (150, 50, 50), rect, border_radius=8)
            img = self.font.render(label, True, WHITE)
            self.surface.blit(img, img.get_rect(center=rect.center))
            self.buttons.append(Button(rect, self.refresh))
        elif self.refresh is not None:  # restart with the newest code, keeping these choices
            rect = (1380, 20, 40, 40)   # just the arrow (F5 does the same)
            self.button("", rect, self.refresh, hover_pos)
            draw_refresh_icon(self.surface, pygame.Rect(rect).center)
        if self.window_switch is not None:  # window <-> full screen (F11 does the same)
            switch, is_full = self.window_switch
            rect = (1330, 20, 40, 40)
            self.button("", rect, switch, hover_pos)
            draw_window_icon(self.surface, pygame.Rect(rect).center, is_full())
        if self.error:
            img = self.font.render(self.error, True, (255, 120, 110))
            self.surface.blit(img, img.get_rect(center=(720, 866)))
        if s.objectives and self.objectives_menu:   # last: over everything else
            self._draw_objectives_menu(hover_pos)

    # --- "Play against any saved AI": its conditions become the game's -------------------

    PER_PAGE = 9

    def _open_ai_picker(self):
        self.picking_ai, self.pick_page = True, 0   # the filters stay as they were
        self._pick_cache = (0.0, [], {})

    def _toggle_filter(self, group, value):
        self.pick_filter.toggle(group, value)
        self.pick_page = 0

    def _clear_filter(self):
        self.pick_filter.clear()
        self.pick_page = 0

    def _chip(self, label, x, y, on_click, hover_pos, selected, font=None):
        """A small on/off button for a filter; returns where the next one goes."""
        font = font or self.small
        width = font.size(label)[0] + 20
        rect = pygame.Rect(x, y, width, 30)
        hovered = rect.collidepoint(hover_pos)
        pygame.draw.rect(self.surface, BUTTON_ON if selected else
                         (BUTTON_HOVER if hovered else BUTTON), rect, border_radius=15)
        if selected:
            pygame.draw.rect(self.surface, GLOW, rect, width=2, border_radius=15)
        img = font.render(label, True, WHITE)
        self.surface.blit(img, img.get_rect(center=rect.center))
        self.buttons.append(Button(rect, on_click))
        return rect.right + 6

    def _draw_filters(self, hover_pos, shown, total, counts=()):
        """Two rows of filters: family symbols, players and how many families (the
        numbers some saved AI has), then Characters."""
        from origami_rl.family_symbols import family_icon
        f = self.pick_filter
        x, y = 90, 122
        self.text(t("pick_filter_families"), (x, y + 6), self.small, GREY)
        x += self.small.size(t("pick_filter_families"))[0] + 12
        for key, _ in FAMILIES:
            rect = pygame.Rect(x, y, 30, 30)
            chosen = key in f.families
            icon = family_icon(key, 30)
            if f.families and not chosen:        # some chosen: the others are dimmed
                icon = icon.copy()
                icon.set_alpha(90)
            if rect.collidepoint(hover_pos) or chosen:
                pygame.draw.rect(self.surface, GLOW if chosen else WHITE, rect.inflate(6, 6),
                                 width=2, border_radius=9)
            self.surface.blit(icon, rect)
            self.buttons.append(Button(rect, lambda k=key: self._toggle_filter("families", k)))
            x += 38
        x += 30
        self.text(t("pick_filter_players"), (x, y + 6), self.small, GREY)
        x += self.small.size(t("pick_filter_players"))[0] + 12
        for n in range(MIN_PLAYERS, MAX_PLAYERS + 1):
            x = self._chip(str(n), x, y, lambda n=n: self._toggle_filter("players", n),
                           hover_pos, n in f.players, self.font)
        if len(counts) > 1:   # only worth a filter when the AIs differ
            x += 30
            self.text(t("pick_filter_n_families"), (x, y + 6), self.small, GREY)
            x += self.small.size(t("pick_filter_n_families"))[0] + 12
            for n in counts:
                x = self._chip(str(n), x, y,
                               lambda n=n: self._toggle_filter("family_counts", n),
                               hover_pos, n in f.family_counts, self.font)
        count = t("pick_filter_count", shown=shown, total=total)
        if f.active():   # how many are left, and a way back to all of them
            width = self.small.size(t("pick_filter_clear"))[0] + 20
            self._chip(t("pick_filter_clear"), 1350 - width, y, self._clear_filter, hover_pos,
                       False)
            img = self.small.render(count, True, WHITE)
            self.surface.blit(img, img.get_rect(topright=(1350 - width - 12, y + 7)))
        x, y = 90, 160
        self.text(t("pick_filter_characters"), (x, y + 6), self.small, GREY)
        x += self.small.size(t("pick_filter_characters"))[0] + 12
        for name in CHARACTERS:
            x = self._chip(name, x, y, lambda n=name: self._toggle_filter("characters", n),
                           hover_pos, name in f.characters)
        # one switch: only AIs trained with the Objectives expansion
        self._chip(t("filter_objectives"), x + 30, y,
                   lambda: self._toggle_filter("objectives", "with"), hover_pos,
                   "with" in f.objectives)

    def _draw_deck(self, meta, pos) -> int:
        """An AI's deck as family symbols (x copies); returns where the text goes on."""
        from origami_rl.engine.cards import deck_contents, deck_families
        from origami_rl.family_symbols import family_icon
        x, y = pos
        families = deck_families(meta["variant"])
        if not families:     # an old test deck: its size, in words
            from origami_rl.gui_lab import describe_deck
            img = self.small.render(describe_deck(meta["variant"]), True, GREY)
            self.surface.blit(img, (x, y))
            return x + img.get_width()
        for key, n in families.items():
            self.surface.blit(family_icon(key, 20), (x, y - 1))
            x += 22
            label = f"×{n}" if n is not None else "*"
            img = self.small.render(label, True, GREY)
            self.surface.blit(img, (x, y))
            x += img.get_width() + 8
        if any(n is None for n in families.values()):   # single cards changed: say its size
            base = meta["variant"].split("+chars:")[0]
            img = self.small.render(t("pick_deck_cards", n=sum(n for _, n in deck_contents(base))),
                                    True, GREY)
            self.surface.blit(img, (x, y))
            x += img.get_width() + 8
        return x - 8

    def _all_ais(self):
        """(every saved AI, newest first; {id: can its deck be made here}), re-read
        every 2 seconds at most (not 60 times a second)."""
        from origami_rl.training.lab import list_models, trained_on
        when, models, playable = getattr(self, "_pick_cache", (0.0, [], {}))
        if time.time() - when > 2:
            models = sorted(list_models(), key=lambda m: m["id"], reverse=True)
            playable = {m["id"]: any(Settings().load_conditions(v, p, _chars_of(v))
                                     for v, p in trained_on(m))
                        for m in models}
            self._pick_cache = (time.time(), models, playable)
        return models, playable

    def _play_against(self, meta) -> None:
        """Take this AI's conditions (deck, players, Characters) and put it in every seat."""
        s = self.settings
        if meta.get("universal"):   # keep the chosen conditions if it learned them, else its first
            from origami_rl.training.lab import trained_on
            pool = trained_on(meta)
            if s.conditions().matches(meta) or any(
                    s.load_conditions(v, p, _chars_of(v)) for v, p in pool[:1]):
                s.opponents = [f"ai:{meta['id']}"] * (s.players - 1)
                self.picking_ai = False
                self.error = ""
        elif s.load_conditions(meta["variant"], meta["players"], meta.get("characters", ())):
            s.opponents = [f"ai:{meta['id']}"] * (s.players - 1)
            self.picking_ai = False
            self.error = ""

    def _draw_ai_picker(self, hover_pos):
        from origami_rl.gui_lab import network_label, results_text
        from origami_rl.training.lab import architecture
        s = self.settings
        self.surface.fill(BACKGROUND)
        title = self.huge.render(t("setup_pick_title"), True, GLOW)
        self.surface.blit(title, title.get_rect(center=(720, 50)))
        from origami_rl.engine.cards import has_objectives
        everything, playable_ids = self._all_ais()
        models = [m for m in everything if self.pick_filter.keeps(m)]
        if everything:
            from origami_rl.engine.cards import deck_families
            counts = sorted({len(deck_families(m["variant"])) for m in everything} - {0})
            self._draw_filters(hover_pos, len(models), len(everything), counts)
        pages = max(1, -(-len(models) // self.PER_PAGE))
        self.pick_page = min(self.pick_page, pages - 1)
        shown = models[self.pick_page * self.PER_PAGE:(self.pick_page + 1) * self.PER_PAGE]
        if not everything:
            self.text(t("setup_pick_none"), (110, 150), self.font, GREY)
        elif not models:
            self.text(t("pick_filter_none"), (110, 220), self.font, GREY)
        current = s.conditions()
        for i, meta in enumerate(shown):
            y = 204 + i * 62
            row = pygame.Rect(90, y, 1260, 56)
            # The whole row is the "play against it" button (when this AI can be played)
            playable = bool(playable_ids.get(meta["id"]))
            hovered = playable and row.collidepoint(hover_pos)
            pygame.draw.rect(self.surface, BUTTON_HOVER if hovered else BUTTON if playable
                             else (24, 70, 50), row, border_radius=8)
            if hovered:
                pygame.draw.rect(self.surface, GLOW, row, width=2, border_radius=8)
            if playable:
                self.buttons.append(Button(row, lambda m=meta: self._play_against(m)))
            name = meta["name"] + ("   " + t("setup_pick_current")
                                   if current.matches(meta) else "")
            self.text(name, (row.x + 16, y + 5), self.font)
            names = [n for n in CHARACTERS if n in meta.get("characters", ())]
            if meta.get("universal"):   # no deck of its own: the conditions it learned
                from origami_rl.training.lab import trained_on
                self.text(t("setup_pick_general", n=len(trained_on(meta))) + " · "
                          + network_label(architecture(meta)),
                          (row.x + 16, y + 31), self.small, GREY)
                x = None
            else:
                x = self._draw_deck(meta, (row.x + 16, y + 31))
            details = " · " + t("setup_pick_details", players=meta["players"],
                                chars=", ".join(names) or "-",
                                network=network_label(architecture(meta)))
            if has_objectives(meta["variant"]):
                details += " · " + t("lab_series_objectives")
            if x is not None:
                self.text(details, (x, y + 31), self.small, GREY)
            best = meta.get("best") or {}
            if best:
                result = self.small.render(results_text(best, meta.get("best_margins")), True,
                                           WHITE)
                self.surface.blit(result, result.get_rect(topright=(row.right - 20, y + 8)))
            if not playable:   # under the results, at the right end of the row
                note = self.small.render(t("setup_pick_unavailable"), True, GREY)
                self.surface.blit(note, note.get_rect(topright=(row.right - 20, y + 31)))
        if pages > 1:  # more than one page: < page n of N >
            self.button("<", (560, 772, 50, 40),
                        lambda: setattr(self, "pick_page", max(0, self.pick_page - 1)),
                        hover_pos, enabled=self.pick_page > 0)
            label = self.font.render(t("setup_pick_page", n=self.pick_page + 1, total=pages),
                                     True, WHITE)
            self.surface.blit(label, label.get_rect(center=(720, 792)))
            self.button(">", (830, 772, 50, 40),
                        lambda: setattr(self, "pick_page", self.pick_page + 1), hover_pos,
                        enabled=self.pick_page < pages - 1)
        self.button(t("setup_back"), (620, 830, 200, 50),
                    lambda: setattr(self, "picking_ai", False), hover_pos)

    def _draw_single_cards(self, hover_pos):
        """The page for one family: every card with its own [-] copies [+]."""
        s, family = self.settings, self.editing
        self.surface.fill(BACKGROUND)
        title = self.heading.render(t("setup_cards_title", family=t(f"family_{family}")), True,
                                    GLOW)
        self.surface.blit(title, title.get_rect(center=(720, 40)))
        size = (180, 252)
        for i, (card, printed) in enumerate(FAMILY_CARDS[family]):
            col, row = i % 4, i // 4
            x, y = 180 + col * 280, 80 + row * 330
            n = s.card_copies[card.name]
            if self.images is not None:
                self.images.blit_card(self.surface, card, ((x, y), size), n)
            self.counter(n, (x + 28, y + size[1] + 12), lambda c=card.name: self._card_copies(c, -1),
                         lambda c=card.name: self._card_copies(c, 1), hover_pos)
        self.text(t("setup_summary", cards=s.deck_size(), players=s.players), (180, 770))
        self.button(t("setup_back"), (620, 790, 200, 50), lambda: self._edit(None), hover_pos)

    def open_cards(self):
        from origami_rl.gui_cards import CardViewer
        self.viewer = CardViewer(self.surface, self.images, back=self.close_cards)

    def open_sounds(self):
        from origami_rl.gui_sounds import SoundsPage
        self.viewer = SoundsPage(self.surface, self.sounds, back=self.close_cards)

    def close_cards(self):
        self.viewer = None

    def key(self, event) -> bool:
        """True if a key was used by the page that is open (the "Show cards" page), or
        typed into an opponent's name."""
        if self.naming is not None:
            if event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
                self._save_opponent_name()
                return True
            used = self.name_field.handle(event)
            if used == "enter":
                self._save_opponent_name()
            elif used == "escape":
                self.naming = None                # cancel: the old name stays
            return bool(used) or event.type == pygame.KEYDOWN
        return self.viewer is not None and self.viewer.key(event)

    def _name_box(self, seat: int, rect, hover_pos) -> None:
        """An opponent's name: click it to type one (Enter = keep, Esc = cancel)."""
        typing = self.naming == seat
        name = self.settings.seat_names()[seat]
        fill = BUTTON if typing or rect.collidepoint(hover_pos) else None
        if fill:
            pygame.draw.rect(self.surface, fill, rect, border_radius=6)
        if typing:
            pygame.draw.rect(self.surface, (255, 214, 0), rect, width=2, border_radius=6)
            self.name_field.draw(self.surface, self.font, rect, colour=WHITE, pad=8)
            self.buttons.append(Button(rect, lambda: None))
            return
        else:
            # no name typed: the AI's own name, in gray (the game uses it)
            kind = self.settings.seat_opponents()[seat]
            shown = name or dict(self.opponent_options()).get(kind, t("seat_n", n=seat + 1))
            color = WHITE if name else GREY
        img = self.font.render(shown, True, color)
        while img.get_width() > rect.width - 12 and len(shown) > 2:
            shown = shown[:-2] + "…"
            img = self.font.render(shown, True, color)
        self.surface.blit(img, (rect.x + 8, rect.y + 6))
        self.buttons.append(Button(rect, lambda: self._start_naming(seat)))

    def _start_naming(self, seat: int) -> None:
        self._save_opponent_name()
        self.naming, self.new_name = seat, self.settings.seat_names()[seat]

    def _save_opponent_name(self) -> None:
        if self.naming is None:
            return
        names = self.settings.seat_names()
        names[self.naming] = self.new_name.strip()
        self.settings.names, self.naming = names, None

    def click(self, pos) -> None:
        if self.viewer is not None:
            self.viewer.click(pos)
            return
        if self.naming is not None:   # a click anywhere keeps the name being typed
            self._save_opponent_name()
        for button in self.buttons:
            if button.rect.collidepoint(pos):
                button.on_click()
                return
