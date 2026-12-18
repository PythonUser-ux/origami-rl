"""The Lab screen of the game window: run RL experiments and study the results.

    Left:   the CONDITIONS (deck, players, Characters: chosen on the start screen)
            and the training SETTINGS (hyperparameters), each with a one-line
            explanation. Train / Stop.
    Right:  the learning curve of the running experiment (or of a saved AI), and the
            list of saved AIs for these conditions: show their curve, test them again
            with more games, or delete them.

All the real work is in origami_rl/training/lab.py; this file only draws and
reacts to clicks. Training and testing run in the background, so the window
keeps responding (and you may go back and play while an AI trains).
"""

import datetime
import functools
import threading
from dataclasses import fields, replace

import time

import pygame

from origami_rl.engine.cards import CHARACTER_NAMES

from origami_rl.engine.cards import FAMILY_KEYS, deck_contents
from origami_rl.gui_setup import SetupScreen, draw_refresh_icon, draw_window_icon
from origami_rl.agents.policy import count_weights, layer_kind, layer_value, normalize
from origami_rl.gui_network import NetworkBuilder
from origami_rl.env.origami_env import OrigamiEnv
from origami_rl.i18n import get_language, set_language, t
from origami_rl.training.lab import (
    TrainingSeries, count_series, series_conditions, series_settings, trained_conditions,
    architecture, remembers,
    BASELINES, MAX_NAME, MAX_TEST_AIS, SPECIALISTS, START, Mixed, Settings as TrainSettings,
    TrainingRun, pool_ais, pool_of, time_left, trained_on,
    clone_model, delete_model, evaluate_model, find_model, is_universal, matching_models,
    rename_model,
)

# Colours: a dark, neutral "lab" look. The three series use the first three slots of
# the validated dark categorical palette (dataviz skill), in fixed order.
SURFACE = (25, 25, 25)         # #191919: the chart surface
PANEL = (34, 34, 34)
GRID = (52, 52, 52)            # recessive grid lines
TEXT = (239, 239, 239)         # #efefef
TEXT_2 = (156, 156, 156)       # #9c9c9c: secondary text
BLUE = (0x33, 0x8c, 0xed)      # slot 1: test vs random
ORANGE = (0xe7, 0x66, 0x24)    # slot 2: test vs greedy
AQUA = (0x00, 0xa8, 0x88)      # slot 3: practice games won
# slots 4-7: tests against saved AIs, in the order they were added to the test set
START_GREY = (205, 205, 205)   # test vs itself at the start of the session
SPECIALIST_RED = (0xff, 0x5c, 0x5c)   # a general AI's test vs the specialists
# (8: the tests can change when an AI is continued, so one chart may show more than 4 AIs)
AI_SLOTS = [(0xd2, 0x8e, 0x05), (0xe2, 0x4d, 0x8b), (0x0a, 0xac, 0x23), (0x98, 0x87, 0xef),
            (0xb4, 0xd2, 0x3c), (0x6e, 0xd2, 0xff), (0xf5, 0xa0, 0xdc), (0xc8, 0xa0, 0x6e)]
BUTTON = (48, 58, 78)
BUTTON_HOVER = (70, 90, 130)
BUTTON_ON = (40, 110, 80)
DANGER = (150, 50, 50)

# The values each setting can take (clicking - / + moves along the list).
CHOICES = {
    "updates": list(range(50, 1050, 50)),      # 50, 100 ... 1000
    "games_per_update": [4, 8, 16, 32, 64, 128, 256, 512],
    "learning_rate": [round(0.001 * i, 3) for i in range(1, 31)],   # 0.001, 0.002 ... 0.03
    "margin_bonus": [round(0.01 * i, 2) for i in range(11)],   # 0, 0.01, 0.02 ... 0.10
    "practice": ["random", "greedy", "self"],
    "eval_every": list(range(5, 105, 5)),      # 5, 10 ... 100 updates
    "eval_games": list(range(20, 420, 20)),    # 20, 40 ... 400 games
    "seed": list(range(100)),
    "memory": [False, True],
    "lr_decay": [False, True],
    # in the "Learning rule" panel
    "algorithm": ["reinforce", "actor_critic", "ppo"],
    "normalise": [False, True],
    "entropy_bonus": [0.0, 0.001, 0.003, 0.01, 0.03],
    "past_versions": [False, True],
}
# The "Learning rule" panel: its knobs, in order (rate decay moved there too)
LEARNING_ROWS = ("algorithm", "normalise", "entropy_bonus", "past_versions", "lr_decay")
ROWS = [("updates", "lab_updates"), ("games_per_update", "lab_games"),
        ("learning_rate", "lab_rate"), ("learning", "lab_learning"),
        ("margin_bonus", "lab_margin"),
        ("practice", "lab_practice"), ("eval_every", "lab_eval_every"),
        ("eval_games", "lab_eval_games"), ("seed", "lab_seed"), ("network", "lab_network"),
        ("memory", "lab_memory")]
ROW_STEP = 48  # pixels between two settings rows
SERIES_LIMITS = {"series_n": (1, 9), "series_k": (1, 3), "series_m": (0, 10), "series_z": (2, 6),
                 "series_z_to": (2, 6),
                 "series_skip_f": (0, 95), "series_skip_c": (0, 95), "series_skip": (0, 95)}
SERIES_STEP = {"series_skip_f": 5, "series_skip_c": 5, "series_skip": 5}  # 0, 5 ... 95 %
RETEST_CHOICES = (20, 50, 100, 200, 500, 1000)  # games against each opponent
CHART = pygame.Rect(600, 41, 765, 405)  # the plot area (axes labels go around it)
# ...and its panel: from the top (the corner buttons are in the strip on its right), the
# title close to its top, room under the plot for the readout lines
CHART_PANEL = pygame.Rect(CHART.x - 45, 24, CHART.w + 70, 515)
CORNER_X = CHART_PANEL.right + 9   # the Back, window and Refresh buttons: one column


def set_lab_width(width: int) -> None:
    """A wider window: the Lab's canvas is `width` wide (1440 or more) and the extra
    room goes to the chart and the list of AIs under it (the left panel keeps its size)."""
    global CORNER_X
    CHART.w = 765 + max(0, width - 1440)
    CHART_PANEL.w = CHART.w + 70
    CORNER_X = CHART_PANEL.right + 9


def wrap_text(text: str, font, width: int) -> list[str]:
    """The words of `text` in lines no wider than `width` pixels."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and font.size(trial)[0] > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])


def learning_summary(s) -> str:
    """The learning rule in a few words: "PPO · normalised · entropy 0.003 · ..."."""
    parts = [t("lab_algo_" + s.algorithm)]
    if s.normalise:
        parts.append(t("lab_sum_normalise"))
    if s.entropy_bonus:
        parts.append(t("lab_sum_entropy", value=f"{s.entropy_bonus:g}"))
    if s.past_versions:
        parts.append(t("lab_sum_past"))
    if s.lr_decay:
        parts.append(t("lab_sum_decay"))
    return "  ·  ".join(parts) + "   " + t("lab_learning_click")


def session_who(s: dict) -> str:
    """Who a training session practised against: "vs Series 1 #64 + past versions"."""
    who = t("lab_session_vs", name=practice_label(s.get("practice", "random")))
    return who + (" " + t("lab_session_past") if s.get("past_versions") else "")


def session_where(s: dict) -> str:
    """A general AI's session: the conditions its games were dealt from ("" if not one)."""
    pool = s.get("pool")
    if not pool:
        return ""
    if len(pool) == 1:
        variant, players = pool[0]
        return f"{describe_deck(variant)}, {players}p"
    return t("lab_session_pool", n=len(pool))


def session_label(s: dict) -> str:
    """One session, in the band above the chart: "vs Itself + past versions · PPO"
    (a general AI: also on which conditions)."""
    where = session_where(s)
    return (session_who(s) + "  ·  " + t("lab_algo_" + s.get("algorithm", "reinforce"))
            + ("  ·  " + where if where else ""))


def session_details(s: dict) -> str:
    """The same with more numbers, for the readout under the pointer."""
    rule = learning_summary(TrainSettings(**{
        k: s[k] for k in ("algorithm", "normalise", "entropy_bonus", "past_versions",
                          "lr_decay") if k in s})).rsplit("   ", 1)[0]
    where = session_where(s)
    return t("lab_hover_session", who=session_who(s), rule=rule,
             games=s.get("games_per_update", "?"), rate=s.get("learning_rate", "?")) + (
        "  ·  " + where if where else "")


def network_label(spec) -> str:
    """A short name for an architecture: its Dense sizes and how many layers in all.
    ("dense:128", "relu", "dense:128", "relu") -> "128-128 (4 layers)"."""
    layers = normalize(spec)
    dense = [str(int(layer_value(l))) for l in layers if layer_kind(l) == "dense"]
    return t("network_label", dense="-".join(dense) or "0", n=len(layers))


def describe_deck(variant: str) -> str:
    """'sea_x3' -> 'Sea x3'; 'families:sea=1,farm=2' -> 'Sea x1 + Farm x2'; else the size.
    Characters are shown on their own line, so they are left out here."""
    from origami_rl.engine.cards import without_objectives
    variant = without_objectives(variant).split("+chars:")[0]
    if variant.startswith("sea_x"):
        return f"{t('family_sea')} x{variant[5:]}"
    if variant.startswith("families:"):
        parts = [p.split("=") for p in variant[len("families:"):].split(",")]
        return " + ".join(f"{t('family_' + k)} x{n}" for k, n in parts)
    cards = sum(n for _, n in deck_contents(variant))
    families = sorted({c.family for c, n in deck_contents(variant) if n and c.family >= 0})
    names = ", ".join(t(f"family_{FAMILY_KEYS[f]}") for f in families)
    return f"{cards} cards ({names})"


def practice_label(value: str) -> str:
    """'random' -> 'Random'; 'ai:<id>' -> that AI's name (if it still exists)."""
    if value.startswith("ai:"):
        meta = find_model(value[3:])
        return meta["name"] if meta else t("lab_deleted_ai")
    return t(f"opponent_{value}")


def _in_english(method):
    """The Lab is always in English, whatever the game's language: its screen (and
    the texts its clicks and keys make) switch to English, then back."""
    @functools.wraps(method)
    def in_english(self, *args, **kwargs):
        current = get_language()
        set_language("en")
        try:
            return method(self, *args, **kwargs)
        finally:
            set_language(current)
    return in_english


def draw_clock_icon(surface, center) -> None:
    """A clock (the button that schedules a training for later)."""
    cx, cy = center
    pygame.draw.circle(surface, TEXT, (cx, cy), 13, 2)
    pygame.draw.line(surface, TEXT, (cx, cy), (cx, cy - 8), 2)
    pygame.draw.line(surface, TEXT, (cx, cy), (cx + 6, cy + 3), 2)


def opponent_label(kind: str) -> str:
    """The name of a test or practice opponent, for texts and the legend."""
    return practice_label(kind)


def series_colors(kinds) -> dict:
    """Colour per test opponent. It follows the opponent, never its position: Random is
    always blue and Greedy always orange; saved AIs take slots 4-7 in their order."""
    ais = [k for k in kinds if k.startswith("ai:")]
    fixed = {"random": BLUE, "greedy": ORANGE, START: START_GREY, SPECIALISTS: SPECIALIST_RED}
    return {k: fixed.get(k) or AI_SLOTS[ais.index(k) % len(AI_SLOTS)] for k in kinds}


def results_text(result: dict, margins: dict | None = None) -> str:
    """{"random": 0.93, "greedy": 0.4} -> "Random 93% / Greedy 40%"; with the margins
    too: "Random 93% (+8.2) / Greedy 40% (-1.5)"."""
    margins = margins or {}
    return " / ".join(f"{opponent_label(k)} {round(100 * v)}%"
                      + (f" ({margins[k]:+.1f})" if k in margins else "")
                      for k, v in result.items())


def nice_limit(value: float) -> float:
    """The smallest "round" number at least this big (for the margin chart's scale)."""
    for limit in (5, 10, 20, 30, 40, 60, 80, 100, 150, 200, 300, 500):
        if value <= limit:
            return limit
    return value


def settings_of(meta: dict, current: TrainSettings) -> TrainSettings:
    """The settings of a saved AI's last training ("Updates" stays yours: for Continue it
    means how many MORE)."""
    names = {f.name for f in fields(TrainSettings)} - {"updates"}
    old = {k: v for k, v in meta["settings"].items() if k in names}
    old["tests"] = tuple(old.get("tests", BASELINES))
    old["network"], old["memory"] = architecture(meta), remembers(meta)
    return replace(current, **old)


def draw_copy_icon(surface, center, color=TEXT) -> None:
    """The usual "copy" sign: two overlapping sheets."""
    cx, cy = center
    pygame.draw.rect(surface, color, (cx - 3, cy - 8, 11, 13), width=2, border_radius=2)
    front = pygame.Rect(cx - 8, cy - 4, 11, 13)
    pygame.draw.rect(surface, surface.get_at(center), front)   # hides the back sheet's corner
    pygame.draw.rect(surface, color, front, width=2, border_radius=2)


def draw_back_icon(surface, center, color=TEXT) -> None:
    """An arrow pointing left."""
    cx, cy = center
    pygame.draw.line(surface, color, (cx - 7, cy), (cx + 7, cy), 2)
    pygame.draw.line(surface, color, (cx - 7, cy), (cx - 2, cy - 5), 2)
    pygame.draw.line(surface, color, (cx - 7, cy), (cx - 2, cy + 5), 2)


def duration(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}m{seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


CHOSEN_GREEN = (46, 140, 70)    # an on/off choice that is on (as on the start screen)
LEFT_OUT_RED = (150, 50, 45)    # ...or off

MODELS_SHOWN = 6   # saved AIs in sight at once; the mouse wheel shows the others


class LabScreen:
    """Draws the Lab and reacts to clicks. back() returns to the start screen."""

    def __init__(self, surface: pygame.Surface, settings, back, images=None):
        self.surface = surface
        # The conditions: the Lab's OWN copy of the start screen's choices (deck, players,
        # Characters). It starts as the start screen's each time the Lab is opened, and
        # can then be changed here without changing the start screen.
        self.main_settings = settings
        self.game_settings = settings.copy()
        self.conditions_page = SetupScreen(surface, self.game_settings, start=lambda: None,
                                           images=images)
        self.conditions_page.conditions_only = self._close_conditions
        self.editing_conditions = False
        self.back = back
        self.train = TrainSettings()     # the hyperparameters being edited
        self.run: TrainingRun | None = None
        self.shown: dict | None = None   # a saved AI whose curve is shown (None = the run)
        self.hover_info = ""            # the hovered test's training session, under the chart
        # A training that starts later by itself (the clock next to Train): when, and what
        # ("new" = Train, "continue" = continue the AI in schedule_ai). Kept while the Lab
        # (the program) stays open.
        self.schedule_panel = False
        self.schedule_at: datetime.datetime | None = None
        self.schedule_kind = "new"
        self.schedule_ai: dict | None = None
        soon = datetime.datetime.now() + datetime.timedelta(hours=1)
        self.schedule_hour, self.schedule_minute = soon.hour, 0   # proposed: the next hour
        self.testing: set[str] = set()   # ids of saved AIs being re-tested
        self.confirm_delete: str | None = None
        self.choosing_tests = False        # the "Test against" checklist is open
        self.series_panel = False          # the "Series" panel is open
        self.learning_panel = False        # the "Learning rule" panel is open
        self.series_n, self.series_m, self.series_z = 2, 0, 2  # families, Characters, players
        self.series_z_to = 2               # players: from series_z to series_z_to
        self.series_k = 1                                      # copies of each family: 1 .. k
        # the families and Characters the series chooses its n families / m Characters from
        self.series_fams = set(FAMILY_KEYS)
        self.series_chars = set(CHARACTER_NAMES)
        self.series_objectives = False     # every game of the series with the Objectives
        self.series_obj_pool = set(range(10))   # ...and which of them may come out
        # % left out at random: of the family sets, of the Character sets, of the rest
        self.series_skip_f = self.series_skip_c = self.series_skip = 0
        self._combos = {}                  # (n, m, z) -> (combinations, decks too small)
        self._trained = (0.0, frozenset())  # (when read, conditions with a saved AI)
        self.series: TrainingSeries | None = None  # the series going on (or the last one)
        self.metric = "wins"               # the chart shows "wins" (%) or "margin" (points)
        # Chart axes chosen by hand (None = automatic): updates shown, and per metric
        # the values shown on the y axis. self.auto_axes: the automatic ones, last drawn.
        self.axes_panel = False
        self.x_range: tuple | None = None
        self.y_range: dict = {"wins": None, "margin": None}
        self.auto_axes = (0, 1, 0.0, 1.0)
        self._sizes = {}                   # (deck, players) -> (inputs, actions) of the network
        self.test_panel = None             # the saved AI whose "Test" panel is open
        self.test_view = None              # the saved AI whose test result the chart shows
        self.builder = NetworkBuilder(self)  # the Network page (closed until opened)
        self.partial = {}                  # AI id -> (games, kinds, results so far) of a test
        self.bars = {}                     # bar -> the value drawn now (it glides to the real one)
        self.retest_kinds = BASELINES      # ...the opponents ticked in it
        self.retest_games = 200            # ...and the games against each one
        self.refresh = None                # function: the Refresh button (set by the window)
        self.window_switch = None          # (function, is_fullscreen function): window button
        self.confirm_refresh = False       # Refresh during training asks "Sure?" first
        self.renaming: dict | None = None  # the saved AI whose name is being typed
        self.new_name = ""                 # what has been typed so far
        self.name_box = pygame.Rect(0, 0, 0, 0)
        self.buttons: list[tuple[pygame.Rect, object]] = []
        self.font = pygame.font.SysFont("arial", 18)
        self.small = pygame.font.SysFont("arial", 15)
        self.heading = pygame.font.SysFont("arial", 22, bold=True)
        self.title = pygame.font.SysFont("arial", 34, bold=True)
        self._models = (None, 0, [])
        # Your own settings, while those of a saved AI are shown for Continue (None: none)
        self._own_tests: TrainSettings | None = None
        self._gray_after: list = []   # (first button, rect) of rows to gray out

    # --- helpers --------------------------------------------------------------------------

    def text(self, text, pos, font=None, color=TEXT):
        self.surface.blit((font or self.font).render(text, True, color), pos)

    def button(self, label, rect, on_click, hover, color=None):
        rect = pygame.Rect(rect)
        fill = color or (BUTTON_HOVER if rect.collidepoint(hover) else BUTTON)
        pygame.draw.rect(self.surface, fill, rect, border_radius=6)
        img = self.font.render(label, True, TEXT)
        self.surface.blit(img, img.get_rect(center=rect.center))
        self.buttons.append((rect, on_click))

    @_in_english
    def click(self, pos) -> None:
        if self.editing_conditions:
            self.conditions_page.click(pos)
            return
        if self.renaming is not None and not self.name_box.collidepoint(pos):
            on_save = self._find_button(pos) == self._save_name
            self._save_name()  # clicking somewhere else also saves the name
            if on_save:
                return
        target = self._find_button(pos)
        if self.confirm_delete is not None and not getattr(target, "deletes", False):
            self.confirm_delete = None  # clicked away from "Sure?": back to the bin
        if target is not None:
            target()

    def _find_button(self, pos):
        return next((c for r, c in reversed(self.buttons) if r.collidepoint(pos)), None)

    @_in_english
    def key(self, event) -> bool:
        """Typing a name. True if the event was used (so Esc, L, M... do nothing else)."""
        if (self.editing_conditions and event.type == pygame.KEYDOWN
                and event.key == pygame.K_ESCAPE):  # Esc: one page back
            if self.conditions_page.editing is not None:
                self.conditions_page.editing = None  # single cards -> the families
            else:
                self._close_conditions()
            return True
        if (self.builder.active and event.type == pygame.KEYDOWN
                and event.key == pygame.K_ESCAPE):
            self.builder.close()             # Esc on the Network page: back to the Lab
            return True
        if self.renaming is None:
            return False
        if event.type == pygame.TEXTINPUT:   # a typed character (accents included)
            self.new_name = (self.new_name + event.text)[:MAX_NAME]
            return True
        if event.type != pygame.KEYDOWN:
            return False
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self._save_name()
        elif event.key == pygame.K_ESCAPE:
            self.renaming = None             # cancel: the old name stays
        elif event.key == pygame.K_BACKSPACE:
            self.new_name = self.new_name[:-1]
        return True                          # every other key is part of the typing

    def _rename(self, meta):
        self.renaming, self.new_name = meta, meta["name"]

    def _save_name(self):
        meta, self.renaming = self.renaming, None
        if meta is None:
            return
        name = rename_model(meta, self.new_name)
        if self.run is not None and self.run.meta and self.run.meta["id"] == meta["id"]:
            self.run.meta["name"] = name     # the AI still training
        self._forget_models()

    def models(self) -> list[dict]:
        """Saved AIs for the current conditions (re-read when something may have changed)."""
        conditions = self.game_settings.conditions()
        key = (conditions, len(self.run.tests) if self.run else 0, self.run and self.run.status,
               len(self.testing))
        if self._models[0] != key:
            self._models = (key, 0, matching_models(conditions))
        return self._models[2]

    def _forget_models(self):
        self._models = (None, 0, [])

    # --- actions --------------------------------------------------------------------------

    def _choices(self, name) -> list:
        """The values a setting can take. "Practice against" also lists every saved AI
        trained for the current conditions."""
        if name == "practice":
            return CHOICES["practice"] + [f"ai:{m['id']}" for m in self.models()]
        return CHOICES[name]

    def _step(self, name, change):
        values, current = self._choices(name), getattr(self.train, name)
        if current in values:
            new = values[min(len(values) - 1, max(0, values.index(current) + change))]
        elif not isinstance(current, (int, float)):
            new = values[0]
        else:  # a value that is not in the list: go to the nearest listed one that way
            ahead = [v for v in values if (v > current if change > 0 else v < current)]
            new = (min(ahead) if change > 0 else max(ahead)) if ahead else current
        self.train = replace(self.train, **{name: new})

    def _train_or_stop(self):
        if self.series is not None and self.series.active:
            self.series.stop()                # stops the whole series
            return
        if self.run is not None and self.run.active:
            self.run.stop()
            return
        self._restore_own_tests()   # a NEW AI: your tests, not those of the AI shown
        self.run = TrainingRun(self.game_settings.conditions(), self._tests_for(general=False))
        self.series = None
        self.shown = self.test_view = None
        self.run.start()

    # --- Series: one training for every combination of n families, m Characters ------

    def _open_series(self) -> None:
        if self._busy():
            return
        self.series_panel = not self.series_panel
        self.choosing_tests, self.test_panel, self.learning_panel = False, None, False

    # --- Learning rule: how the AI learns from its practice games -------------------------

    def _open_learning(self) -> None:
        self.learning_panel = not self.learning_panel
        self.choosing_tests, self.test_panel, self.series_panel = False, None, False

    def _learning_value(self, name) -> str:
        value = getattr(self.train, name)
        if name == "algorithm":
            return t("lab_algo_" + value)
        if name == "entropy_bonus":
            return t("lab_off") if not value else f"{value:g}"
        if name == "lr_decay":
            return t("lab_lr_decay_on" if value else "lab_lr_decay_off")
        return t("lab_on" if value else "lab_off")

    def _draw_learning_panel(self, hover) -> None:
        """Over the chart: the knobs of the learning rule, each with what it does, and
        a short guide to using them."""
        box = self._overlay(extra=336)   # down to the bottom: over the saved AIs too
        self.buttons.append((box, lambda: None))   # clicks on it never reach what is under it
        x, y = box.x + 30, box.y + 18
        self.text(t("lab_learning"), (x, y), self.heading)
        self.text(self._fit(t("lab_learning_hint"), box.width - 60), (x, y + 30),
                  self.small, TEXT_2)
        y += 62
        for name in LEARNING_ROWS:
            self.text(t("lab_" + name), (x, y + 2), self.font)
            less, more = ("-", "+") if name == "entropy_bonus" else ("<", ">")  # number or not
            self.button(less, (x + 200, y, 34, 26), lambda n=name: self._step(n, -1), hover)
            img = self.small.render(self._learning_value(name), True, TEXT)
            self.surface.blit(img, img.get_rect(center=(x + 290, y + 13)))
            self.button(more, (x + 346, y, 34, 26), lambda n=name: self._step(n, 1), hover)
            lines = wrap_text(t("lab_" + name + "_help"), self.small, box.right - 30 - (x + 400))
            for j, line in enumerate(lines):
                self.text(line, (x + 400, y + 2 + j * 18), self.small, TEXT_2)
            y += max(44, 18 * len(lines) + 12)
        y += 4
        pygame.draw.line(self.surface, GRID, (x, y), (box.right - 30, y))
        self.text(t("lab_learning_guide_title"), (x, y + 10), self.font)
        y += 38
        for tip in t("lab_learning_guide").split("\n"):
            for j, line in enumerate(wrap_text(tip, self.small, box.width - 80)):
                self.text(("•  " if j == 0 else "    ") + line, (x, y), self.small, TEXT)
                y += 19
            y += 3
        self.button(t("lab_done"), (box.right - 150, box.bottom - 50, 120, 36),
                    lambda: setattr(self, "learning_panel", False), hover, color=BUTTON_ON)

    def _busy(self) -> bool:
        return (self.run is not None and self.run.active) or (
            self.series is not None and self.series.active)

    def _change_series(self, name, step) -> None:
        low, high = SERIES_LIMITS[name]
        if name == "series_n":    # no more families than there are to choose from
            high = min(high, max(low, len(self.series_fams)))
        if name == "series_m":
            high = min(high, len(self.series_chars))
        value = getattr(self, name) + step * SERIES_STEP.get(name, 1)
        setattr(self, name, max(low, min(value, high)))
        if name == "series_z":       # players from .. to: "from" pushes "to" up...
            self.series_z_to = max(self.series_z_to, self.series_z)
        if name == "series_z_to":    # ...and "to" pushes "from" down
            self.series_z = min(self.series_z, self.series_z_to)

    def _series_players(self) -> tuple:
        """The numbers of players of a series / general AI: 2, 3, 4 for "2 to 4"."""
        return tuple(range(self.series_z, self.series_z_to + 1))

    def _use_character(self, name: str) -> None:
        """Characters (m) was 0 (every name red): a name clicked turns green, and the
        decks get 1 Character."""
        self.series_chars.add(name)
        self.series_m = 1
        self._combos.clear()

    def _toggle_pool(self, pool: set, item) -> None:
        """Put a family / Character in the series' choice, or take it out; n and m follow
        if they no longer fit."""
        pool ^= {item}
        self._change_series("series_n", 0)
        self._change_series("series_m", 0)

    def _all_or_none(self, pool: set, every) -> None:
        """All chosen -> none; otherwise -> all."""
        if pool >= set(every):
            pool.clear()
        else:
            pool.update(every)
        self._change_series("series_n", 0)
        self._change_series("series_m", 0)

    def _series_plan(self) -> tuple:
        """(the trainings to do, all combinations, decks too small), remembered so the
        panel does not recompute them on every frame."""
        n, m, z, k = self.series_n, self.series_m, self._series_players(), self.series_k
        f, c, rest, seed = self.series_skip_f, self.series_skip_c, self.series_skip, self.train.seed
        fp, cp = frozenset(self.series_fams), frozenset(self.series_chars)
        op = frozenset(self.series_obj_pool)
        pools = {"family_pool": fp, "character_pool": cp, "objectives": self.series_objectives,
                 "objective_pool": op}
        key = (n, m, z, k, f, c, rest, seed, fp, cp, self.series_objectives, op)
        if time.time() - self._trained[0] > 2:   # re-read the saved AIs every 2 s at most
            self._trained = (time.time(), trained_conditions())
        trained = self._trained[1]
        key = key + (trained,)
        if key not in self._combos:
            # Step by step, to show how many each skip takes away:
            every, small = series_conditions(n, m, z, k, **pools)
            after_f, _ = series_conditions(n, m, z, k, skip_families=f, seed=seed, **pools)
            after_c, _ = series_conditions(n, m, z, k, skip_families=f, skip_characters=c,
                                           seed=seed, **pools)
            new, _ = series_conditions(n, m, z, k, skip_families=f, skip_characters=c,
                                       seed=seed, trained=trained, **pools)
            plan, _ = series_conditions(n, m, z, k, skip=rest, skip_families=f,
                                        skip_characters=c, seed=seed, trained=trained, **pools)
            total = count_series(n, m, z, k, **pools)
            steps = [("lab_series_small", total - len(every), 0),
                     ("lab_series_skip_f_left", len(every) - len(after_f), f),
                     ("lab_series_skip_c_left", len(after_f) - len(after_c), c),
                     ("lab_series_trained", len(after_c) - len(new), 0),
                     ("lab_series_skip_left", len(new) - len(plan), rest)]
            self._combos[key] = plan, total, steps
        return self._combos[key]

    def _mixed_pool(self) -> list:
        """The conditions of "One AI for all": the Series panel's combinations (with its
        skips), including those that already have an AI (one general AI learns them all)."""
        n, m, z, k = self.series_n, self.series_m, self._series_players(), self.series_k
        pools = {"family_pool": frozenset(self.series_fams),
                 "character_pool": frozenset(self.series_chars),
                 "objectives": self.series_objectives,
                 "objective_pool": frozenset(self.series_obj_pool)}
        key = ("mixed", n, m, z, k, self.series_skip_f, self.series_skip_c, self.series_skip,
               self.train.seed, *pools.values())
        if key not in self._combos:
            self._combos[key] = series_conditions(
                n, m, z, k, skip=self.series_skip, skip_families=self.series_skip_f,
                skip_characters=self.series_skip_c, seed=self.train.seed, **pools)[0]
        return self._combos[key]

    def _start_mixed(self) -> None:
        """Train ONE general AI on all those conditions (or continue the general AI shown)."""
        pool = self._mixed_pool()
        if not pool or self._busy():
            return
        self.series_panel, self.series = False, None
        resume = self.shown if is_universal(self.shown) else None
        if resume is None:
            self._restore_own_tests()
        self.run = TrainingRun(Mixed(tuple(pool)), self._tests_for(mixed=pool),
                               resume=resume)
        self.shown = self.test_view = None
        self._own_tests = None
        self.run.start()

    def _start_series(self) -> None:
        found = self._series_plan()[0]
        if not found or self._busy():
            return
        self.series_panel = False
        self._restore_own_tests()   # new AIs: your tests, not those of the AI shown
        self.series = TrainingSeries(found, self.train)
        self.run = None
        self.shown = self.test_view = None
        self.series.start()

    def _draw_series_panel(self, hover) -> None:
        # (taller with the Objectives' choices: it then covers the Back button; Cancel stays)
        box = self._overlay(extra=46 if self.series_objectives else 0)
        x, y = box.x + 30, box.y + 20
        self.text(t("lab_series_title"), (x, y), self.heading)
        rows = [("series_n", "lab_series_families"), ("series_k", "lab_series_copies"),
                ("series_m", "lab_series_characters"),
                ("series_z", "lab_series_players"), ("series_skip_f", "lab_series_skip_f"),
                ("series_skip_c", "lab_series_skip_c"), ("series_skip", "lab_series_skip")]
        for i, (name, key) in enumerate(rows):
            ry = y + 60 + i * 34
            self.text(t(key), (x, ry + 5), self.font)
            if name == "series_z":   # players: a range, "2 to 4"
                for sx, part in ((x + 150, "series_z"), (x + 310, "series_z_to")):
                    self.button("-", (sx, ry, 34, 30),
                                lambda n=part: self._change_series(n, -1), hover)
                    value = self.font.render(str(getattr(self, part)), True, TEXT)
                    self.surface.blit(value, value.get_rect(center=(sx + 52, ry + 15)))
                    self.button("+", (sx + 86, ry, 34, 30),
                                lambda n=part: self._change_series(n, 1), hover)
                to = self.font.render(t("lab_series_players_to"), True, TEXT_2)
                self.surface.blit(to, to.get_rect(center=(x + 288, ry + 15)))
                continue
            self.button("-", (x + 260, ry, 34, 30), lambda n=name: self._change_series(n, -1),
                        hover)
            shown = getattr(self, name)
            if name.startswith("series_skip"):
                shown = f"{shown}%"
            value = self.font.render(str(shown), True, TEXT)
            self.surface.blit(value, value.get_rect(center=(x + 345, ry + 15)))
            self.button("+", (x + 396, ry, 34, 30), lambda n=name: self._change_series(n, 1),
                        hover)
        plan, combos, steps = self._series_plan()
        rx = x + 480                       # the result, right of the rows
        self.text(t("lab_series_count", n=f"{len(plan):,}"), (rx, y + 60), self.heading)
        parts = [t("lab_series_combos", n=f"{combos:,}")]
        for key, gone, percent in steps:     # what each step takes away (if anything)
            if gone:
                parts.append("− " + t(key, n=f"{gone:,}", p=percent))
        for i, part in enumerate(parts):
            self.text(self._fit(part, box.right - rx - 30), (rx, y + 96 + i * 22),
                      self.small, TEXT)
        mixed = len(self._mixed_pool())
        self._draw_pools(x, y + 352, hover)
        gy = y + 248                       # under the counts (6 lines at most)
        self.button(t("lab_cancel"), (rx, gy, 110, 36),
                    lambda: setattr(self, "series_panel", False), hover)
        self.button(t("lab_series_start"), (rx + 118, gy, 150, 36), self._start_series,
                    hover, color=BUTTON_ON)
        clock = pygame.Rect(rx + 276, gy, 44, 36)   # ...or later: the schedule panel
        self.button("", clock, self._open_schedule, hover)
        draw_clock_icon(self.surface, clock.center)
        # ...or ONE general AI for all of them (or continue the general AI shown)
        label = (t("lab_mixed_continue", name=self._fit(self.shown["name"], 90), n=f"{mixed:,}")
                 if is_universal(self.shown) else t("lab_mixed_new", n=f"{mixed:,}"))
        self.button(self._fit(label, 240), (box.right - 330, y - 4, 250, 34),
                    self._start_mixed, hover, color=BUTTON_ON)
        clock = pygame.Rect(box.right - 74, y - 4, 44, 34)   # ...or later
        self.button("", clock, self._open_schedule, hover)
        draw_clock_icon(self.surface, clock.center)

    def _continue(self):
        """More updates for the AI being shown (the "Updates" setting = how many more)."""
        if self.shown is None or self._busy():
            return
        self.series = None
        self.run = TrainingRun(self.game_settings.conditions(),
                               self._tests_for(general=is_universal(self.shown)),
                               resume=self.shown)
        self.shown = self.test_view = None
        self._own_tests = None   # the tests shown now are the ones it trains with
        self.run.start()

    def _show(self, meta):
        self.shown = None if self.shown and self.shown["id"] == meta["id"] else meta
        self.test_view = None
        self.x_range = None   # another AI: another number of updates
        if self.shown is not None:   # the settings of its last training (for Continue)
            if self._own_tests is None:   # ...yours come back when it is no longer shown
                self._own_tests = self.train
            self.train = settings_of(meta, self.train)
        else:
            self._restore_own_tests()

    def _showing_training(self) -> bool:
        """Is the chart on the training going on, with its conditions on the left?"""
        run = self.run
        return (self.shown is None and self.test_view is None
                and getattr(run.conditions, "variant", None) in (None, self.game_settings.deck())
                and getattr(run.conditions, "players", self.game_settings.players)
                == self.game_settings.players)

    def _show_training(self) -> None:
        """Show the AI being trained: its curve, and on the left its conditions and its
        settings (as Show does for a saved AI)."""
        run = self.run
        if run is None:
            return
        self.shown = self.test_view = None
        self.x_range = None
        self._restore_own_tests()
        self.train = run.settings
        conditions = run.conditions        # (a general AI's mix of games: nothing to set)
        if hasattr(conditions, "variant"):
            self.game_settings.load_conditions(conditions.variant, conditions.players,
                                               conditions.characters)

    def _restore_own_tests(self) -> None:
        """Your settings again, in place of those of the saved AI that was shown."""
        if self._own_tests is not None:
            self.train = self._own_tests
            self._own_tests = None

    def _clone(self, meta):
        """A copy of this AI under a new name, to continue it another way."""
        training = self.run is not None and self.run.active and self.run.meta \
            and self.run.meta.get("id") == meta["id"]
        if meta["id"] in self.testing or training:
            return   # its files are being written: wait until it has finished
        copy = clone_model(meta, t("lab_copy_name", name=meta["name"]))
        self._forget_models()
        self.shown, self.test_view = None, None
        self._show(copy)

    def _open_test_chooser(self):
        self.choosing_tests, self.test_panel = not self.choosing_tests, None

    def _retest(self, meta, kinds, games):
        """Test a saved AI in the background (it does not learn: it is only measured)."""
        if meta["id"] in self.testing:
            return
        self.testing.add(meta["id"])
        self.test_view = meta["id"]  # the chart area shows this test (running, then done)
        self.partial[meta["id"]] = (games, list(kinds), {})

        def work():
            def progress(so_far):  # after each batch: the chart grows
                self.partial[meta["id"]] = (games, list(kinds), so_far)
            try:
                evaluate_model(meta, games, kinds=list(kinds), progress=progress,
                               conditions=self.game_settings.conditions()
                               if is_universal(meta) else None)
            except (OSError, ValueError, RuntimeError):
                pass  # e.g. its files disappeared: nothing to show
            finally:
                self.testing.discard(meta["id"])
                self._forget_models()
        threading.Thread(target=work, daemon=True).start()

    def _delete(self, meta):
        if meta["id"] in self.testing:
            return  # wait until its test has finished
        if self.confirm_delete != meta["id"]:
            self.confirm_delete = meta["id"]  # first click asks "Sure?"
            return
        delete_model(meta)
        self.confirm_delete = None
        if self.test_panel is not None and self.test_panel["id"] == meta["id"]:
            self.test_panel = None
        if self.shown and self.shown["id"] == meta["id"]:
            self.shown = None
            self._restore_own_tests()
        if self.test_view == meta["id"]:
            self.test_view = None
        self._forget_models()

    # --- drawing --------------------------------------------------------------------------

    def enter(self) -> None:
        """Opening the Lab from the start screen: take its choices as the conditions."""
        self.use_conditions(self.main_settings.copy())

    def use_conditions(self, settings) -> None:
        self.game_settings = self.conditions_page.settings = settings
        self._forget_models()        # the saved AIs listed are those for these conditions

    def _open_conditions(self) -> None:
        self.editing_conditions = True

    def _close_conditions(self) -> None:
        self.editing_conditions = False
        self.conditions_page.editing = None
        self.shown = None if self.shown is None or not self.game_settings.conditions().matches(
            self.shown) else self.shown
        if self.shown is None:
            self._restore_own_tests()
        self._forget_models()

    @_in_english
    def draw(self, hover):
        self.buttons = []
        if self.editing_conditions:  # the conditions page takes the whole window
            self.conditions_page.draw(hover)
            return
        if self.builder.active:  # the Network page takes the whole window
            self.builder.draw(hover)
            return
        if self.series is not None and self.series.run is not None:
            self.run = self.series.run       # the chart follows the training going on
        self.surface.fill(SURFACE)
        self._draw_left(hover)
        self._draw_chart(hover)
        if self.series_panel:
            self._draw_series_panel(hover)
        elif self.choosing_tests:
            self._draw_test_chooser(hover)
        elif self.test_panel is not None:
            self._draw_test_panel(hover)
        self._draw_models(hover)
        self._check_schedule()
        if self.schedule_panel and not self._busy():   # over the Train button
            self._draw_schedule_panel(hover)
        if self.learning_panel:   # tall: over the saved AIs too, so drawn after them
            self._draw_learning_panel(hover)
        elif self.axes_panel and self.test_view is None:
            self._draw_axes_panel(hover)
        if self.refresh is not None:
            if self.confirm_refresh and not self._busy():
                self.confirm_refresh = False  # the training ended: no need to ask any more
        # The corner buttons, one under the other in the strip right of the panels:
        # Back, window <-> full screen, Refresh
        back = pygame.Rect(CORNER_X, 24, 32, 27)
        self.button("", back, self.back, hover)          # back: an arrow pointing left
        draw_back_icon(self.surface, back.center)
        if self.window_switch is not None:  # window <-> full screen (F11 does the same)
            switch, is_full = self.window_switch
            rect = back.move(0, 35)
            self.button("", rect, switch, hover)
            draw_window_icon(self.surface, rect.center, is_full())
        if self.refresh is not None:
            rect = back.move(0, 70 if self.window_switch is not None else 35)
            if self.confirm_refresh:  # during training: a warning in words first (it
                label = t("refresh_sure")   # sticks out to the left, over the panel)
                width = self.font.size(label)[0] + 30
                self.button(label, (rect.right - width, rect.y, width, 27), self.refresh,
                            hover, color=DANGER)
            else:                     # just the arrow (F5 does the same)
                self.button("", rect, self.refresh, hover)
                draw_refresh_icon(self.surface, rect.center, radius=7)

    def _draw_left(self, hover):
        g = self.game_settings
        x = 40
        pygame.draw.rect(self.surface, PANEL, (x - 15, 24, 510, 850), border_radius=10)
        self.text(t("lab_conditions"), (x, 36), self.heading)
        self.button(t("lab_series"), (x + 330, 32, 150, 30), self._open_series, hover)
        self.text(t("lab_deck", deck=describe_deck(g.deck())), (x, 70), self.small)
        self.text(t("lab_players", n=g.players, others=g.players - 1), (x, 92), self.small)
        names = ", ".join(n for n in CHARACTER_NAMES if n in g.characters) or t("lab_none")
        objectives = "  ·  " + t("lab_series_objectives") if g.objectives else ""
        self.text(t("lab_characters", names=names) + objectives, (x, 114), self.small)

        self.text(t("lab_settings"), (x, 154), self.heading)
        running = self._busy()
        for i, (name, key) in enumerate(ROWS):
            y = 190 + i * ROW_STEP
            first_button = len(self.buttons)
            # Grayed out (shown, not clickable): everything while it trains; for a saved AI
            # shown, what Continue cannot change (its network, its memory)
            if name != "network" and (running or (self.shown is not None and name == "memory")):
                self._gray_after.append((first_button, (x - 6, y - 4, 482, ROW_STEP)))
            if name == "learning":   # one button: it opens the Learning rule panel
                self.text(t(key), (x, y + 2), self.font)
                rect = pygame.Rect(x + 250, y, 174, 26)
                color = BUTTON_ON if self.learning_panel else (
                    BUTTON_HOVER if rect.collidepoint(hover) else BUTTON)
                pygame.draw.rect(self.surface, color, rect, border_radius=6)
                img = self.font.render(t("lab_algo_" + self.train.algorithm), True, TEXT)
                self.surface.blit(img, img.get_rect(center=rect.center))
                self.buttons.append((rect, self._open_learning))
                self.text(self._fit(learning_summary(self.train), 470), (x, y + 26),
                          self.small, TEXT_2)
                continue
            value = getattr(self.train, name)
            font = self.font
            if name == "practice":
                if value not in self._choices("practice"):  # deleted, or other conditions
                    self.train = replace(self.train, practice="random")
                    value = "random"
                shown, font = self._fit(practice_label(value), 100), self.small
            elif name == "memory":
                shown, font = t("lab_memory_on" if value else "lab_memory_off"), self.small
            elif name == "lr_decay":
                shown, font = t("lab_lr_decay_on" if value else "lab_lr_decay_off"), self.small
            else:
                shown = str(value)
            self.text(t(key), (x, y + 2), self.font)
            if name == "network":  # one button: the Network builder (to change it), or
                if self.shown is not None:        # the network of the AI shown, or of the
                    open_it = lambda: self.builder.open_ai(self.shown)   # one training,
                elif running and self.run is not None and self.run.network is not None:
                    open_it = self.builder.open_run                       # with its weights
                else:
                    open_it = self.builder.open_edit
                self.button(self._fit(network_label(value), 160), (x + 250, y, 174, 26),
                            open_it, hover)
            else:
                # a number: - and +; a choice among names (who it practises against,
                # opponents' cards): < and >
                less, more = ("<", ">") if name in ("practice", "memory", "lr_decay") else ("-", "+")
                self.button(less, (x + 250, y, 34, 26), lambda n=name: self._step(n, -1), hover)
                img = font.render(shown, True, TEXT)
                self.surface.blit(img, img.get_rect(center=(x + 337, y + 13)))
                self.button(more, (x + 390, y, 34, 26), lambda n=name: self._step(n, 1), hover)
            help_text = t(key + "_help") if name != "network" else ""
            if name == "practice" and value.startswith("ai:"):  # the full name of that AI
                help_text = t("lab_practice_ai", name=practice_label(value))
            if name == "network":
                help_text = t("lab_network_help", weights=f"{self._weights(value):,}")
            self.text(self._fit(help_text, 470), (x, y + 26), self.small, TEXT_2)

        first_button = len(self.buttons)
        self._draw_tests_row(x, 190 + len(ROWS) * ROW_STEP, hover)
        if running:
            self._gray_after.append((first_button, (x - 6, 186 + len(ROWS) * ROW_STEP, 482, 60)))
        self._gray_out()

        if running:
            self.button(t("lab_stop"), (x, 790, 200, 50), self._train_or_stop, hover, color=DANGER)
        elif self.schedule_at is not None:   # waiting for its time: say when; x cancels it
            label = t("lab_scheduled", time=self._schedule_text(self.schedule_at))
            self.button(label, (x, 790, 150, 50), self._open_schedule, hover, color=BUTTON_ON)
            self.button("X", (x + 155, 790, 50, 50), self._cancel_schedule, hover, color=DANGER)
        else:
            self.button(t("lab_train"), (x, 790, 150, 50), self._train_or_stop, hover,
                        color=BUTTON_ON)
            clock = pygame.Rect(x + 155, 790, 50, 50)   # schedule it for later
            self.button("", clock, self._open_schedule, hover,
                        color=BUTTON_ON if self.schedule_panel else None)
            draw_clock_icon(self.surface, clock.center)
        if self.shown is not None and not running:  # prolong the training of this AI
            label = t("lab_continue", name=self._fit(self.shown["name"], 110),
                      n=self.train.updates)
            self.button(label, (x + 215, 790, 270, 50), self._continue, hover,
                        color=BUTTON_ON)

    # --- Scheduled training: it starts by itself at the chosen time -----------------------

    def _open_schedule(self) -> None:
        self.schedule_panel = not self.schedule_panel

    def _cancel_schedule(self) -> None:
        self.schedule_at, self.schedule_ai, self.schedule_panel = None, None, False

    def _next_time(self) -> datetime.datetime:
        """The chosen hour:minute, today, or tomorrow if that time has passed already."""
        now = datetime.datetime.now()
        when = now.replace(hour=self.schedule_hour, minute=self.schedule_minute, second=0,
                           microsecond=0)
        return when if when > now else when + datetime.timedelta(days=1)

    @staticmethod
    def _schedule_text(when: datetime.datetime) -> str:
        """'22:30', or '22:30 (tomorrow)' when it is not today."""
        text = when.strftime("%H:%M")
        return text if when.date() == datetime.date.today() else text + " " + t("lab_tomorrow")

    def _step_schedule(self, minutes: int) -> None:
        total = (self.schedule_hour * 60 + self.schedule_minute + minutes) % (24 * 60)
        self.schedule_hour, self.schedule_minute = divmod(total, 60)

    def _schedule(self, kind: str) -> None:
        """kind: "new" (Train), "continue" (the AI shown), "series" (the Series panel's
        trainings) or "mixed" (one general AI for them, or continue the general AI shown).
        They start with the settings as they are THEN (they can still be changed)."""
        self.schedule_at, self.schedule_kind = self._next_time(), kind
        keeps_ai = kind == "continue" or (kind == "mixed" and is_universal(self.shown))
        self.schedule_ai = self.shown if keeps_ai else None
        self.schedule_panel = False

    def _check_schedule(self) -> None:
        """Called every frame: the time has come (and nothing else is training): start."""
        if self.schedule_at is None or datetime.datetime.now() < self.schedule_at or self._busy():
            return
        kind, ai = self.schedule_kind, self.schedule_ai
        self._cancel_schedule()
        if ai is not None:   # the AI to continue: shown again, as when it was scheduled
            self.shown = ai
        if kind == "continue" and ai is not None:
            self._continue()
        elif kind == "series":
            self._start_series()
        elif kind == "mixed":
            self._start_mixed()
        else:
            self._train_or_stop()

    def _schedule_choices(self) -> list:
        """(label key, kind) of what can be started later, as things are now."""
        choices = [("lab_schedule_train", "new")]
        if self.shown is not None and not is_universal(self.shown):
            choices.append(("lab_schedule_continue", "continue"))
        if self._series_plan()[0]:
            choices.append(("lab_schedule_series", "series"))
        if self._mixed_pool():
            choices.append(("lab_schedule_mixed_continue" if is_universal(self.shown)
                            else "lab_schedule_mixed", "mixed"))
        return choices

    def _draw_schedule_panel(self, hover) -> None:
        """Over the Train button: the time (< hour > : < minute >) and what to start then."""
        choices = self._schedule_choices()
        rows = (len(choices) + 1) // 2           # two buttons per row
        x, y = 40, 610 - 46 * (rows - 1)          # (taller upwards: its bottom stays put)
        panel = pygame.Rect(x - 6, y, 482, 172 + 46 * (rows - 1))
        pygame.draw.rect(self.surface, SURFACE, panel, border_radius=8)
        pygame.draw.rect(self.surface, BUTTON_ON, panel, width=2, border_radius=8)
        self.buttons.append((panel, lambda: None))   # clicks on the panel stay on it
        self.text(t("lab_schedule_title"), (x + 8, y + 10), self.font)
        row = y + 46
        self.text(t("lab_schedule_time"), (x + 8, row + 4), self.font)
        self.button("<", (x + 110, row, 34, 30), lambda: self._step_schedule(-60), hover)
        self.text(f"{self.schedule_hour:02d}", (x + 152, row + 4), self.font)
        self.button(">", (x + 182, row, 34, 30), lambda: self._step_schedule(60), hover)
        self.text(":", (x + 226, row + 4), self.font)
        self.button("<", (x + 242, row, 34, 30), lambda: self._step_schedule(-5), hover)
        self.text(f"{self.schedule_minute:02d}", (x + 284, row + 4), self.font)
        self.button(">", (x + 314, row, 34, 30), lambda: self._step_schedule(5), hover)
        when = self._schedule_text(self._next_time())
        for i, (key, kind) in enumerate(choices):
            bx, by = x + 8 + (i % 2) * 230, y + 96 + (i // 2) * 46
            self.button(self._fit(t(key, time=when), 210), (bx, by, 220, 40),
                        lambda k=kind: self._schedule(k), hover, color=BUTTON_ON)
        self.text(t("lab_schedule_hint"), (x + 8, panel.bottom - 28), self.small, TEXT_2)

    def _gray_out(self) -> None:
        """Veil the rows put in self._gray_after (and drop their buttons): shown, but they
        cannot be changed."""
        for first_button, rect in reversed(self._gray_after):   # (later buttons first)
            rect = pygame.Rect(rect)
            self.buttons[first_button:] = [b for b in self.buttons[first_button:]
                                           if not rect.colliderect(b[0])]
            veil = pygame.Surface(rect.size, pygame.SRCALPHA)
            veil.fill((*PANEL[:3], 170))
            self.surface.blit(veil, rect.topleft)
        self._gray_after = []

    def _curve_data(self):
        """(practice curve, tests, settings, title) of the run or of the shown saved AI,
        as win rates or as point margins (self.metric)."""
        margin = self.metric == "margin"
        if self.shown is not None:
            m = self.shown
            curve = m.get("curve_margin", []) if margin else m["curve"]
            tests = m.get("margins", []) if margin else m["tests"]
            return curve, [(u, r) for u, r in tests], m["settings"], m["name"]
        if self.run is not None:
            r = self.run
            return (list(r.curve_margin if margin else r.curve),
                    list(r.margins if margin else r.tests),
                    dict(vars(r.settings), updates=r.target), None)
        return [], [], None, None

    def _sessions(self) -> list[dict]:
        """The training sessions of what the chart shows (the first training, then each
        Continue), each with the settings it used and its first update."""
        meta = self.shown
        if meta is None and self.run is not None:
            meta = self.run.meta or {}
            if not meta.get("sessions"):
                return [dict(vars(self.run.settings), first_update=1)]
        if not meta:
            return []
        return meta.get("sessions") or [dict(meta["settings"], first_update=1)]

    @staticmethod
    def _session_at(sessions, update) -> dict | None:
        """The session that played this update (update 0, the first test: the first)."""
        found = None
        for s in sessions:
            if s.get("first_update", 1) <= max(update, 1):
                found = s
        return found

    def _scale(self, curve, tests):
        """(lowest, highest, grid values, number format) of the y axis. One axis at a
        time: win rate 0-100%, or point margin from -M to +M (M a round number)."""
        if self.metric == "wins":
            return 0.0, 1.0, [0, 0.25, 0.5, 0.75, 1.0], lambda v: f"{v:.0%}"
        biggest = max([abs(v) for _, v in curve]
                      + [abs(v) for _, r in tests for v in r.values()] + [0])
        top = nice_limit(biggest)
        return -top, top, [-top, -top / 2, 0, top / 2, top], (
            lambda v: f"{v:+.1f}" if round(v, 1) else "0")

    def _draw_test_result(self, meta, hover) -> None:
        """The chart area during / after a Test: one bar per opponent (win % or margin)."""
        area = CHART
        pygame.draw.rect(self.surface, PANEL, CHART_PANEL, border_radius=10)
        self._draw_metric_switch(hover)
        self.button(t("lab_close"), (area.right - 385, area.y - 12, 110, 30),
                    lambda: setattr(self, "test_view", None), hover)
        title = self._fit(t("lab_test_title", name=meta["name"]), 380)
        self.text(title, (area.x, area.y - 6), self.heading)
        margin = self.metric == "margin"
        running = meta["id"] in self.testing and meta["id"] in self.partial
        if running:  # still playing: the results so far
            games, kinds, so_far = self.partial[meta["id"]]
            rates = {k: so_far[k][0] if k in so_far else 0.0 for k in kinds}
            margins = {k: so_far[k][1] for k in kinds if k in so_far}
            played = min((so_far[k][2] for k in kinds if k in so_far), default=0)
            subtitle = t("lab_test_playing", n=played, games=games)
        else:
            last = (meta.get("evaluations") or [None])[-1]
            if last is None:
                self.text(t("lab_test_failed"), (area.x + 40, area.centery - 10), self.font,
                          TEXT_2)
                return
            rates = {k: v for k, v in last.items() if k not in ("games", "margins")}
            margins = last.get("margins", {})
            subtitle = t("lab_test_subtitle", games=last["games"])
        values = margins if margin else rates
        self.text(subtitle, (area.x, area.y + 28), self.small, TEXT_2)
        if running:  # a thin progress bar under the subtitle
            track = pygame.Rect(area.x + 330, area.y + 34, 200, 6)
            pygame.draw.rect(self.surface, GRID, track, border_radius=3)
            done = track.copy()
            done.w = max(1, int(track.w * played / max(games, 1)))
            pygame.draw.rect(self.surface, AQUA, done, border_radius=3)
        if not values and not running:
            self.text(t("lab_no_margins_test"), (area.x + 40, area.centery - 10), self.font,
                      TEXT_2)
            return
        kinds = list(rates)
        colors = series_colors(kinds)
        if margin:
            top = nice_limit(max([abs(v) for v in values.values()] + [1]))
            low, high = -top, top
            grid = [-top, -top / 2, 0, top / 2, top]
            fmt = lambda v: f"{v:+.1f}" if round(v, 1) else "0"
            tick = lambda v: f"{v:+.0f}" if v else "0"
            reference = 0
        else:
            low, high, grid = 0.0, 1.0, [0, 0.25, 0.5, 0.75, 1.0]
            fmt = tick = lambda v: f"{v:.0%}"
            reference = 1 / self._players_of(meta)  # chance: 1 game in N
        # horizontal bars: opponents down the side, the value along the x axis
        plot = pygame.Rect(area.x + 190, area.y + 70, area.w - 260, area.h - 100)
        x_of = lambda v: plot.x + plot.w * (v - low) / (high - low)
        for value in grid:
            x = x_of(value)
            pygame.draw.line(self.surface, GRID, (x, plot.y), (x, plot.bottom), 1)
            label = self.small.render(tick(value), True, TEXT_2)
            self.surface.blit(label, label.get_rect(midtop=(x, plot.bottom + 6)))
        rx = x_of(reference)  # chance (win %) or level (margin): dashed
        for y in range(plot.y, plot.bottom, 12):
            pygame.draw.line(self.surface, TEXT_2, (rx, y), (rx, min(y + 6, plot.bottom)), 1)
        row = plot.h / max(len(kinds), 1)
        bar_h = min(36, row * 0.6)
        for i, kind in enumerate(kinds):
            cy = plot.y + row * (i + 0.5)
            self.text(self._fit(opponent_label(kind), 175),
                      (area.x, cy - 10), self.small, TEXT)
            if kind not in values:
                continue
            # the bar glides to its value (a few frames), so new results grow smoothly
            key = (meta["id"], self.metric, kind)
            shown = self.bars.get(key, 0.0 if not margin else 0.0)
            shown += (values[kind] - shown) * 0.15
            if abs(values[kind] - shown) < (high - low) / 1000:
                shown = values[kind]
            self.bars[key] = shown
            value = shown
            start, end = x_of(max(low, min(0, high))), x_of(value)
            bar = pygame.Rect(min(start, end), cy - bar_h / 2, max(abs(end - start), 2), bar_h)
            pygame.draw.rect(self.surface, colors[kind], bar, border_radius=4)
            text = self.small.render(fmt(value), True, TEXT)
            if value >= 0:
                self.surface.blit(text, text.get_rect(midleft=(bar.right + 8, cy)))
            else:
                self.surface.blit(text, text.get_rect(midright=(bar.x - 8, cy)))
        self.text(t("lab_caption_margin") if margin else t("lab_test_caption",
                  n=self._players_of(meta)), (area.x, plot.bottom + 34), self.small, TEXT_2)

    def _chart_players(self) -> int:
        """The players of the games the chart's AI was trained and tested on: the AI
        shown, or the one training. Not the Lab's conditions, which may have changed
        meanwhile (they follow the start screen)."""
        if self.shown is not None:
            counts = {n for _, n in trained_on(self.shown)}
        elif self.run is not None:
            pool = self.run.pool or [(None, self.run.conditions.players)]
            counts = {n for _, n in pool}
        else:
            counts = set()
        return counts.pop() if len(counts) == 1 else self.game_settings.players

    def _players_of(self, meta) -> int:
        """The players of an AI's games: a general AI is tested on the Lab's conditions."""
        return self.game_settings.players if is_universal(meta) else meta["players"]

    # --- "Axes...": the ranges of the chart's axes, chosen by hand -------------------------

    def _open_axes(self) -> None:
        self.axes_panel = not self.axes_panel

    def _x_step(self) -> int:
        """The step of the updates axis: about a tenth of the whole, a round number."""
        span = self.auto_axes[1]
        return next((s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000)
                     if s >= span / 10), 1000)

    def _y_step(self) -> float:
        if self.metric == "wins":
            return 0.05
        return 0.5 if self.auto_axes[3] <= 10 else 1.0 if self.auto_axes[3] <= 20 else 5.0

    def _change_axis(self, which: str, step: int) -> None:
        """which: x0, x1, y0 or y1; step +1 or -1. Starts from what is shown now."""
        x_low, x_high, y_low, y_high = self.auto_axes
        if which.startswith("x"):
            x0, x1 = self.x_range or (x_low, x_high)
            d = self._x_step() * step
            if which == "x0":
                x0 = max(x_low, min(x0 + d, x1 - self._x_step()))
            else:
                x1 = min(x_high, max(x1 + d, x0 + self._x_step()))
            self.x_range = None if (x0, x1) == (x_low, x_high) else (x0, x1)
        else:
            y0, y1 = self.y_range[self.metric] or (y_low, y_high)
            d = self._y_step() * step
            if which == "y0":
                y0 = round(min(y0 + d, y1 - self._y_step()), 3)
            else:
                y1 = round(max(y1 + d, y0 + self._y_step()), 3)
            if self.metric == "wins":
                y0, y1 = max(0.0, y0), min(1.0, y1)
            self.y_range[self.metric] = None if (y0, y1) == (y_low, y_high) else (y0, y1)

    def _auto_axes(self) -> None:
        self.x_range = None
        self.y_range[self.metric] = None

    def _draw_axes_panel(self, hover) -> None:
        """A small panel over the settings (the chart stays in sight while it changes)."""
        box = pygame.Rect(150, 250, 400, 300)
        pygame.draw.rect(self.surface, PANEL, box, border_radius=10)
        pygame.draw.rect(self.surface, GRID, box, width=1, border_radius=10)
        self.buttons.append((box, lambda: None))   # clicks never go through it
        x, y = box.x + 20, box.y + 16
        self.text(t("lab_axes_title"), (x, y), self.heading)
        for i, line in enumerate(wrap_text(t("lab_axes_help"), self.small, box.w - 40)):
            self.text(line, (x, y + 30 + i * 18), self.small, TEXT_2)
        x_low, x_high, y_low, y_high = self.auto_axes
        x0, x1 = self.x_range or (x_low, x_high)
        y0, y1 = self.y_range[self.metric] or (y_low, y_high)
        what = t(f"lab_metric_{self.metric}")
        show = (lambda v: f"{v:.0%}") if self.metric == "wins" else (
            lambda v: f"{v:+.1f}" if round(v, 1) else "0")
        rows = [("x0", t("lab_axes_x_from"), str(x0)), ("x1", t("lab_axes_x_to"), str(x1)),
                ("y0", t("lab_axes_y_from", what=what), show(y0)),
                ("y1", t("lab_axes_y_to", what=what), show(y1))]
        for i, (which, label, value) in enumerate(rows):
            ry = y + 76 + i * 40
            self.text(self._fit(label, 190), (x, ry + 4), self.font)
            self.button("-", (x + 200, ry, 34, 28), lambda w=which: self._change_axis(w, -1),
                        hover)
            img = self.font.render(value, True, TEXT)
            self.surface.blit(img, img.get_rect(center=(x + 272, ry + 14)))
            self.button("+", (x + 310, ry, 34, 28), lambda w=which: self._change_axis(w, 1),
                        hover)
        self.button(t("lab_axes_auto"), (x, box.bottom - 50, 150, 36), self._auto_axes, hover)
        self.button(t("lab_done"), (box.right - 140, box.bottom - 50, 120, 36),
                    lambda: setattr(self, "axes_panel", False), hover, color=BUTTON_ON)

    def _draw_metric_switch(self, hover):
        """Two buttons above the chart: show win % or point margin."""
        for i, metric in enumerate(("wins", "margin")):
            rect = (CHART.right - 260 + i * 135, CHART.y - 12, 125, 30)
            self.button(t(f"lab_metric_{metric}"), rect,
                        lambda m=metric: setattr(self, "metric", m), hover,
                        color=BUTTON_ON if self.metric == metric else None)

    def _draw_chart(self, hover):
        if self.test_view is not None:
            meta = find_model(self.test_view)
            if meta is not None:
                return self._draw_test_result(meta, hover)
            self.test_view = None
        curve, tests, settings, name = self._curve_data()
        area = CHART
        self.hover_info = ""   # set by _hover_readout while the pointer is on the chart
        pygame.draw.rect(self.surface, PANEL, CHART_PANEL, border_radius=10)
        self.text(t(f"lab_chart_title_{self.metric}"), (area.x, area.y - 6), self.heading)  # fits
        self._draw_metric_switch(hover)
        low, high, grid, fmt = self._scale(curve, tests)
        margin = self.metric == "margin"
        auto_low, auto_high = low, high
        if self.y_range[self.metric] is not None:   # chosen by hand (Axes...)
            low, high = self.y_range[self.metric]
            grid = [low + (high - low) * i / 4 for i in range(5)]
        kinds = self._test_kinds(tests, settings)
        colors = series_colors(kinds)
        legend = [(colors[k], t("lab_vs", name=self._fit(opponent_label(k), 150))) for k in kinds]
        legend += [(AQUA, t("lab_practice_margin" if margin else "lab_practice_won"))]
        rows = self._legend_rows(legend, area.w)
        top = 56 + 20 * (len(rows) - 1)  # a second legend row pushes the plot down
        sessions = self._sessions()
        plot = pygame.Rect(area.x + 40, area.y + top, area.w - 60, area.h - 34 - top)

        # Recessive grid and the y axis (one axis: win rate 0-100%, or point margin)
        for value in grid:
            y = plot.bottom - plot.h * (value - low) / (high - low)
            pygame.draw.line(self.surface, GRID, (plot.x, y), (plot.right, y), 1)
            if not margin:
                tick = f"{value:.0%}"
            elif high - low < 8:
                tick = f"{value:+.1f}" if round(value, 1) else "0"
            else:
                tick = f"{value:+.0f}" if round(value) else "0"
            label = self.small.render(tick, True, TEXT_2)
            self.surface.blit(label, label.get_rect(topright=(plot.x - 6, y - 9)))

        last = max([u for u, _ in curve] + [u for u, _ in tests] + [1])
        total = settings["updates"] if settings else last
        span = max(total, last)
        self.auto_axes = (0, span, auto_low, auto_high)
        x0, x1 = self.x_range or (0, span)
        x1 = min(x1, span)
        if x0 >= x1:
            x0, x1 = 0, span
        in_view = lambda u: x0 <= u <= x1

        def point(update, value):
            return (plot.x + plot.w * (update - x0) / (x1 - x0),
                    plot.bottom - plot.h * (value - low) / (high - low))

        for u in range(x0, x1 + 1, max(1, (x1 - x0) // 5)):  # x axis labels
            self.text(str(u), (point(u, 0)[0] - 8, plot.bottom + 6), self.small, TEXT_2)
        self._draw_sessions(sessions, plot, point, x0, x1)
        self.button(t("lab_axes"), (area.right - 95, plot.bottom + 28, 95, 28),
                    self._open_axes, hover,
                    color=BUTTON_ON if self.axes_panel
                    or self.x_range or self.y_range[self.metric] else None)
        if self._busy() and self.run is not None:   # back to the AI being trained
            self.button(t("lab_show"), (area.right - 200, plot.bottom + 28, 95, 28),
                        self._show_training, hover,
                        color=BUTTON_ON if self._showing_training() else None)

        # Legend (top) - identity never by colour alone: names next to the marks
        players = self._chart_players()   # (for the chance line: that AI's games)
        for r, row in enumerate(rows):
            lx, ly = area.x, area.y + 34 + 20 * r
            for color, label in row:
                pygame.draw.line(self.surface, color, (lx, ly), (lx + 18, ly), 2)
                self.text(label, (lx + 24, ly - 9), self.small, TEXT)
                lx += 34 + self.small.size(label)[0] + 16

        # Reference line. Win %: chance, a random player wins about 1 game in N.
        # Margin: 0, level with the best opponent (above = ahead of everybody).
        chance_y = point(0, 0 if margin else 1 / players)[1]
        for x in range(plot.x, plot.right, 12) if plot.y <= chance_y <= plot.bottom else ():
            pygame.draw.line(self.surface, TEXT_2, (x, chance_y), (min(x + 6, plot.right), chance_y), 1)

        if not curve and not tests:
            old = margin and self.shown is not None and self.shown.get("tests")
            self.text(t("lab_no_margins" if old else "lab_empty"),
                      (plot.x + 20, plot.centery - 40), self.font, TEXT_2)
        else:
            # Only what is inside the axes is drawn (they may be zoomed in: Axes...)
            self.surface.set_clip(plot.inflate(12, 12))
            # Practice games won: noisy, so a moving average over 5 updates
            if len(curve) >= 2:
                smooth = []
                for i in range(len(curve)):
                    window = [w for _, w in curve[max(0, i - 4):i + 1]]
                    if in_view(curve[i][0]):
                        smooth.append(point(curve[i][0], sum(window) / len(window)))
                if len(smooth) >= 2:
                    pygame.draw.lines(self.surface, AQUA, False, smooth, 2)
            ends = []
            for kind in kinds:
                color = colors[kind]
                runs = self._test_runs(tests, kind, sessions, in_view)
                for done in runs:
                    points = [point(u, r[kind]) for u, r in done]
                    if len(points) >= 2:
                        pygame.draw.lines(self.surface, color, False, points, 2)
                    for p in points:  # 8 px markers with a 2 px surface ring
                        pygame.draw.circle(self.surface, PANEL, p, 6)
                        pygame.draw.circle(self.surface, color, p, 4)
                if runs:
                    last = point(runs[-1][-1][0], runs[-1][-1][1][kind])
                    if plot.y - 2 <= last[1] <= plot.bottom + 2:
                        ends.append((fmt(runs[-1][-1][1][kind]), last))
            self.surface.set_clip(None)
            for value, p in ends:  # direct label at the line end
                self.text(value, (p[0] + 8, p[1] - 9), self.small, TEXT)
            self._hover_readout(hover, plot, [(u, r) for u, r in tests if in_view(u)],
                                point, kinds, fmt, sessions)

        # Under the chart: how the hovered test's session trained (an empty line when the
        # pointer is not on the chart), what is shown, and how the run is going
        # (two lines, left of the Axes / Show buttons; while pointing at the chart it takes
        # the place of the margin's caption)
        if self.hover_info:
            room = area.right - (210 if self._busy() else 110) - area.x
            for i, line in enumerate(self._wrap(self.hover_info, room, 2)):
                self.text(line, (area.x, plot.bottom + 30 + i * 22), self.small, TEXT_2)
        elif margin:  # what the margin means (the win % needs no explaining)
            self.text(t("lab_caption_margin"), (area.x, plot.bottom + 30), self.small, TEXT_2)
        status = self._status_line(name, settings).split("\n")
        for i, line in enumerate(status):
            self.text(self._fit(line, CHART.right - 135 - area.x), (area.x, plot.bottom + 74 + i * 22),
                      self.small, TEXT)
        if self.shown is not None:  # the conditions this saved AI was trained for
            self.text(self._fit(self._conditions_line(self.shown), CHART.right - 135 - area.x),
                      (area.x, plot.bottom + 74 + len(status) * 22), self.small, TEXT)

    # --- "Test against": which opponents measure the AI during training ------------------

    def _test_options(self) -> list:
        """Everything that can be in the test set now: Random, Greedy, itself at the
        start, the AIs for these conditions; and for "One AI for all" (the Series panel's
        combinations) the Specialists and every AI trained in that range."""
        here = [f"ai:{m['id']}" for m in self.models()]
        series = [f"ai:{m['id']}" for m in self._pool_ais()]
        extra = [SPECIALISTS] if series else []
        return list(BASELINES) + [START] + extra + here + [k for k in series if k not in here]

    def _pool_ais(self) -> list:
        """The saved ordinary AIs trained for the Series panel's combinations."""
        key = ("pool_ais", len(self.models()), tuple(pool_of(Mixed(tuple(self._mixed_pool())))
                                                     if self._mixed_pool() else ()))
        if key not in self._combos:
            self._combos[key] = pool_ais(key[2]) if key[2] else []
        return self._combos[key]

    def _tests_for(self, general: bool = False, mixed=None):
        """The settings to train with, keeping only the test opponents that training can
        use: a mixed one (pool `mixed`) any; else only the AIs for these conditions (and
        the Specialists if it is a general AI)."""
        if mixed is not None:
            return self.train
        here = {f"ai:{m['id']}" for m in self.models()}
        keep = tuple(k for k in self.train.tests if k in here or k in BASELINES or k == START
                     or (k == SPECIALISTS and general)) or BASELINES
        return replace(self.train, tests=keep)

    def _check_tests(self) -> None:
        """Drop test AIs that were deleted or are for other conditions; never leave it empty."""
        options = self._test_options()
        kept = tuple(k for k in self.train.tests if k in options) or BASELINES
        if kept != tuple(self.train.tests):
            self.train = replace(self.train, tests=kept)

    def _toggled(self, chosen, kind, options) -> tuple:
        """`chosen` with `kind` ticked or unticked: at least 1 opponent, at most
        MAX_TEST_AIS saved AIs; Random and Greedy first, then the AIs."""
        chosen = list(chosen)
        if kind in chosen:
            if len(chosen) > 1:        # at least one opponent is needed
                chosen.remove(kind)
        elif not kind.startswith("ai:") or sum(k.startswith("ai:") for k in chosen) < MAX_TEST_AIS:
            chosen.append(kind)
        fixed = [k for k in options if k in chosen and not k.startswith("ai:")]
        return tuple(fixed + [k for k in chosen if k.startswith("ai:")])

    def _toggle_test(self, kind) -> None:
        self.train = replace(self.train, tests=self._toggled(self.train.tests, kind,
                                                             self._test_options()))

    def _draw_tests_row(self, x, y, hover) -> None:
        self._check_tests()
        names = ", ".join(opponent_label(k) for k in self.train.tests)
        self.text(t("lab_tests"), (x, y + 4), self.font)
        rect = pygame.Rect(x + 250, y, 174, 30)
        color = BUTTON_ON if self.choosing_tests else (
            BUTTON_HOVER if rect.collidepoint(hover) else BUTTON)
        pygame.draw.rect(self.surface, color, rect, border_radius=6)
        label = self.small.render(self._fit(t("lab_tests_button", n=len(self.train.tests)), 160),
                                  True, TEXT)
        self.surface.blit(label, label.get_rect(center=rect.center))
        self.buttons.append((rect, self._open_test_chooser))
        self.text(self._fit(names, 470), (x, y + 36), self.small, TEXT_2)

    def _draw_test_chooser(self, hover) -> None:
        """A checklist over the chart: tick the opponents every test plays against."""
        box = self._overlay()
        x, y = box.x + 30, box.y + 20
        self.text(t("lab_tests_title"), (x, y), self.heading)
        self.text(t("lab_tests_hint", n=MAX_TEST_AIS), (x, y + 32), self.small, TEXT_2)
        options = self._test_options()
        per_page = 14   # 2 columns of 7: more than that in pages, with arrows
        pages = max(1, -(-len(options) // per_page))
        self.tests_page = min(getattr(self, "tests_page", 0), pages - 1)
        page = options[self.tests_page * per_page:(self.tests_page + 1) * per_page]
        self._draw_checklist(page, self.train.tests, self._toggle_test, x, y + 66, 7, hover,
                             every=options)
        if pages > 1:
            ay = y + 66 + 7 * 40 + 2
            self.button("<", (x, ay, 40, 28),
                        lambda: setattr(self, "tests_page", max(0, self.tests_page - 1)), hover)
            self.text(f"{self.tests_page + 1} / {pages}", (x + 52, ay + 5), self.small, TEXT)
            self.button(">", (x + 100, ay, 40, 28),
                        lambda: setattr(self, "tests_page",
                                        min(pages - 1, self.tests_page + 1)), hover)
        if len(options) == 3:
            self.text(t("lab_tests_no_ais"), (x, y + 66 + 3 * 40 + 8), self.small, TEXT_2)
        hints = [t("lab_tests_start_hint")]
        if SPECIALISTS in options:
            hints.append(t("lab_tests_series"))
        lines = [line for hint in hints for line in wrap_text(hint, self.small, box.width - 230)]
        for i, line in enumerate(lines):
            self.text(line, (x, box.bottom - 20 - 18 * len(lines) + i * 18), self.small,
                      TEXT_2)
        self.button(t("lab_done"), (box.right - 150, box.bottom - 54, 120, 36),
                    lambda: setattr(self, "choosing_tests", False), hover, color=BUTTON_ON)

    def _draw_pools(self, x, y, hover) -> None:
        """Two rows: the families (as symbols) and the Characters the series chooses from.
        Chosen = lit up; a click takes one out or puts it back."""
        from origami_rl.family_symbols import family_icon
        for row, (label, pool, every) in enumerate(
                [(t("lab_series_family_pool"), self.series_fams, FAMILY_KEYS),
                 (t("lab_series_character_pool"), self.series_chars, CHARACTER_NAMES)]):
            if row == 0:   # families: the label, then the symbols on the same line
                ry, cx = y, x + 150
                self.text(label, (x, ry + 6), self.small, TEXT)
            else:          # Characters: the label above, the names on a whole line
                self.text(label, (x, y + 40), self.small, TEXT)
                ry, cx = y + 60, x
            unused = row == 1 and self.series_m == 0   # no Characters in the decks
            for item in every:
                chosen = item in pool and not unused   # (with m = 0 they all show red)
                if row == 0:     # a family: its symbol on green (in) or red (left out)
                    rect = pygame.Rect(cx, ry, 32, 32)
                    back = rect.inflate(8, 8)
                    color = CHOSEN_GREEN if chosen else LEFT_OUT_RED
                    if back.collidepoint(hover):
                        color = tuple(min(255, c + 30) for c in color)
                    pygame.draw.rect(self.surface, color, back, border_radius=9)
                    self.surface.blit(family_icon(item, 32), rect)
                    rect = back
                    cx += 44
                else:            # a Character: its name on a small button
                    width = self.small.size(item)[0] + 14
                    rect = pygame.Rect(cx, ry, width, 28)
                    fill = CHOSEN_GREEN if chosen else LEFT_OUT_RED   # green = in, red = out
                    if rect.collidepoint(hover):
                        fill = tuple(min(255, c + 30) for c in fill)
                    pygame.draw.rect(self.surface, fill, rect, border_radius=14)
                    img = self.small.render(item, True, TEXT)
                    self.surface.blit(img, img.get_rect(center=rect.center))
                    cx += width + 5
                if unused:   # a click with m = 0: this Character, 1 per deck
                    self.buttons.append((rect, lambda i=item: self._use_character(i)))
                else:
                    self.buttons.append((rect, lambda p=pool, i=item: self._toggle_pool(p, i)))
            label = t("lab_series_none") if pool >= set(every) else t("lab_series_all")
            self.button(label, (cx + 4, ry + (2 if row == 0 else 0), 80, 28),
                        lambda p=pool, e=every: self._all_or_none(p, e), hover)
            if row == 0:   # the Objectives switch, at the end of the families' line
                rect = pygame.Rect(cx + 110, ry + 2, 150, 28)
                on = self.series_objectives
                pygame.draw.rect(self.surface, BUTTON_ON if on else (
                    BUTTON_HOVER if rect.collidepoint(hover) else PANEL), rect, border_radius=14)
                pygame.draw.rect(self.surface, BUTTON_ON if on else GRID, rect, width=1,
                                 border_radius=14)
                img = self.small.render(t("lab_series_objectives"),
                                        True, TEXT if on else TEXT_2)
                self.surface.blit(img, img.get_rect(center=rect.center))
                self.buttons.append((rect, lambda: setattr(self, "series_objectives",
                                                           not self.series_objectives)))
        if self.series_objectives:   # which Objectives may come out (none chosen = all)
            self._draw_objective_pool(x, y + 98, hover)

    def _draw_objective_pool(self, x, y, hover) -> None:
        from origami_rl.engine.objectives import OBJECTIVES
        self.text(t("objectives_which"), (x, y + 6), self.small, TEXT)
        cx = x + self.small.size(t("objectives_which"))[0] + 12
        for i, objective in enumerate(OBJECTIVES):
            label = f"+{objective.points} " + t(f"objective_short_{objective.key}")
            width = self.small.size(label)[0] + 14
            if cx + width > x + 830:
                cx, y = x, y + 32
            rect = pygame.Rect(cx, y, width, 28)
            chosen = i in self.series_obj_pool
            fill = BUTTON_ON if chosen else (BUTTON_HOVER if rect.collidepoint(hover) else PANEL)
            pygame.draw.rect(self.surface, fill, rect, border_radius=14)
            pygame.draw.rect(self.surface, BUTTON_ON if chosen else GRID, rect, width=1,
                             border_radius=14)
            img = self.small.render(label, True, TEXT if chosen else TEXT_2)
            self.surface.blit(img, img.get_rect(center=rect.center))
            self.buttons.append((rect, lambda i=i: self._toggle_objective(i)))
            cx += width + 5

    def _toggle_objective(self, i: int) -> None:
        """Take an Objective out of the series, or put it back (one always stays)."""
        if i in self.series_obj_pool and len(self.series_obj_pool) == 1:
            return
        self.series_obj_pool ^= {i}

    def _overlay(self, extra: int = 0) -> pygame.Rect:
        """A panel drawn over the chart (for the checklists); `extra` pixels taller."""
        box = CHART_PANEL.copy()
        box.height += extra
        pygame.draw.rect(self.surface, PANEL, box, border_radius=10)
        pygame.draw.rect(self.surface, GRID, box, width=1, border_radius=10)
        return box

    def _draw_checklist(self, options, chosen, toggle, x, y, per_column, hover,
                        every=None) -> None:
        """Opponents with a tick box each, in columns of `per_column` rows. `every`: all
        the options when these are one page of them (the colours follow all of them)."""
        colors = series_colors([k for k in (every or options) if k in chosen])
        for i, kind in enumerate(options[:2 * per_column]):
            col, row = divmod(i, per_column)
            rect = pygame.Rect(x + col * 400, y + row * 40, 380, 32)
            if rect.collidepoint(hover):
                pygame.draw.rect(self.surface, BUTTON, rect, border_radius=6)
            on = kind in chosen
            tick = pygame.Rect(rect.x + 6, rect.y + 5, 22, 22)
            pygame.draw.rect(self.surface, colors.get(kind, GRID) if on else GRID, tick,
                             border_radius=4)
            if on:
                pygame.draw.lines(self.surface, TEXT, False, [(tick.x + 5, tick.y + 11),
                                  (tick.x + 9, tick.y + 16), (tick.x + 17, tick.y + 6)], 3)
            label = opponent_label(kind)
            if kind == SPECIALISTS:   # how much of the range they cover
                pool = self._mixed_pool()
                covered = {(m["variant"], m["players"]) for m in self._pool_ais()}
                label = t("lab_specialists_cover", n=len(covered), total=len(pool))
            here = {m["id"] for m in self.models()}
            if kind.startswith("ai:") and kind[3:] not in here:   # an AI of the series' range
                meta = find_model(kind[3:])
                if meta:
                    label += (t("lab_tests_series_mark") + "  (" + describe_deck(meta["variant"])
                              + f", {meta['players']}p)")
            elif kind.startswith("ai:"):
                meta = find_model(kind[3:])
                if meta and meta.get("best"):
                    label += "  (" + results_text(meta["best"], meta.get("best_margins")) + ")"
            self.text(self._fit(label, 330), (rect.x + 40, rect.y + 6), self.small, TEXT)
            self.buttons.append((rect, lambda k=kind: toggle(k)))

    # --- "Test": measure a saved AI against opponents of your choice --------------------

    def _open_test_panel(self, meta) -> None:
        if self.test_panel is not None and self.test_panel["id"] == meta["id"]:
            self.test_panel = None    # its button again: close
            return
        self.choosing_tests, self.test_panel = False, meta
        options = self._retest_options(meta)
        kinds = [k for k in meta["settings"].get("tests", BASELINES) if k in options]
        self.retest_kinds = tuple(kinds) or BASELINES

    def _retest_options(self, meta) -> list:
        """Random, Greedy and the other saved AIs for these conditions (not itself)."""
        return list(BASELINES) + [f"ai:{m['id']}" for m in self.models() if m["id"] != meta["id"]]

    def _toggle_retest(self, kind) -> None:
        self.retest_kinds = self._toggled(self.retest_kinds, kind,
                                          self._retest_options(self.test_panel))

    def _change_retest_games(self, step) -> None:
        i = RETEST_CHOICES.index(self.retest_games) + step
        self.retest_games = RETEST_CHOICES[max(0, min(i, len(RETEST_CHOICES) - 1))]

    def _view_test(self, meta) -> None:
        self.test_panel, self.test_view = None, meta["id"]

    def _start_retest(self) -> None:
        meta, self.test_panel = self.test_panel, None
        self._retest(meta, self.retest_kinds, self.retest_games)

    def _draw_test_panel(self, hover) -> None:
        meta = self.test_panel
        box = self._overlay()
        x, y = box.x + 30, box.y + 20
        self.text(self._fit(t("lab_test_title", name=meta["name"]), box.w - 60), (x, y),
                  self.heading)
        self.text(t("lab_test_hint", n=MAX_TEST_AIS), (x, y + 32), self.small, TEXT_2)
        if meta.get("evaluations"):  # its previous test, in the chart area
            self.button(t("lab_last_result"), (box.right - 200, y - 4, 170, 32),
                        lambda: self._view_test(meta), hover)
        options = self._retest_options(meta)
        self._draw_checklist(options, self.retest_kinds, self._toggle_retest, x, y + 66, 5,
                             hover)
        if len(options) == 2:
            self.text(t("lab_tests_no_ais"), (x, y + 66 + 2 * 40 + 8), self.small, TEXT_2)
        # How many games against each opponent: more = more precise, slower
        gy = box.bottom - 54
        self.text(t("lab_test_games"), (x, gy + 6), self.font)
        gx = x + self.font.size(t("lab_test_games"))[0] + 20
        self.button("-", (gx, gy + 2, 34, 32), lambda: self._change_retest_games(-1), hover)
        value = self.font.render(str(self.retest_games), True, TEXT)
        self.surface.blit(value, value.get_rect(center=(gx + 82, gy + 18)))
        self.button("+", (gx + 130, gy + 2, 34, 32), lambda: self._change_retest_games(1), hover)
        total = self.retest_games * len(self.retest_kinds)
        self.text(t("lab_test_total", n=total), (gx + 180, gy + 9), self.small, TEXT_2)
        self.button(t("lab_cancel"), (box.right - 300, gy, 130, 36),
                    lambda: setattr(self, "test_panel", None), hover)
        self.button(t("lab_test_start"), (box.right - 160, gy, 130, 36), self._start_retest,
                    hover, color=BUTTON_ON)

    def _test_kinds(self, tests, settings) -> list:
        """The test opponents of what is shown: from the results, else the settings."""
        kinds = list(dict.fromkeys(k for _, r in tests for k in r))
        if not kinds and settings:
            kinds = list(settings.get("tests", BASELINES))
        return kinds

    def _legend_rows(self, legend, width) -> list:
        rows, row, used = [], [], 0
        for color, label in legend:
            w = 34 + self.small.size(label)[0] + 16
            if row and used + w > width:
                rows.append(row)
                row, used = [], 0
            row.append((color, label))
            used += w
        return rows + [row]

    def _test_runs(self, tests, kind, sessions, in_view) -> list[list]:
        """The tests against `kind`, in pieces that are joined by a line: a piece ends
        where a session did not test against it (the tests may change when an AI is
        continued). "Itself at the start" is another AI in every session: a piece each."""
        runs, current, before = [], [], None
        for update, result in tests:
            if not in_view(update):
                continue
            session = self._session_at(sessions, update) if kind == START else None
            if kind not in result or (current and session is not before):
                if current:
                    runs.append(current)
                current = []
                if kind not in result:
                    continue
            current.append((update, result))
            before = session
        if current:
            runs.append(current)
        return runs

    def _draw_sessions(self, sessions, plot, point, x0, x1) -> None:
        """A dashed line in the plot where a new training session (a Continue) begins."""
        for i, s in enumerate(sessions):
            first = s.get("first_update", 1) - 1        # its updates: first .. end
            end = sessions[i + 1].get("first_update", 1) - 1 if i + 1 < len(sessions) else x1
            start, stop = max(first, x0), min(end, x1)
            if stop <= start:
                continue                                # outside the axes (or empty)
            left = point(start, 0)[0]
            if first > x0:                               # where it began, across the plot
                for dy in range(plot.y, plot.bottom, 10):
                    pygame.draw.line(self.surface, TEXT_2, (left, dy),
                                     (left, min(dy + 5, plot.bottom)), 1)

    def _hover_readout(self, hover, plot, tests, point, kinds, fmt, sessions=()):
        """Point at the chart: the nearest test's numbers appear (no colour needed to read),
        with what that session practised against and how."""
        if not tests or not plot.collidepoint(hover):
            return
        update, result = min(tests, key=lambda ur: abs(point(ur[0], 0)[0] - hover[0]))
        x = point(update, 0)[0]
        pygame.draw.line(self.surface, TEXT_2, (x, plot.y), (x, plot.bottom), 1)
        lines = [t("lab_hover", u=update)] + [
            f"{t('lab_session_vs', name=self._fit(opponent_label(k), 150))}: {fmt(result[k])}"
            for k in kinds if k in result]
        session = self._session_at(sessions, update)
        if session is not None:   # how it trained then: in its own line under the chart
            self.hover_info = session_details(session)
        width = max(self.small.size(line)[0] for line in lines) + 20
        box = pygame.Rect(min(x + 10, plot.right - width), plot.y + 8, width,
                          10 + 20 * len(lines))
        pygame.draw.rect(self.surface, PANEL, box, border_radius=6)
        pygame.draw.rect(self.surface, GRID, box, width=1, border_radius=6)
        for i, line in enumerate(lines):
            self.text(line, (box.x + 10, box.y + 6 + i * 20), self.small, TEXT)

    def _status_line(self, name, settings) -> str:
        if name is not None:
            return t("lab_showing", name=name, settings=self._settings_line(settings))
        series = self.series
        if series is not None and not series.active:   # the series is over
            return t(f"lab_series_{series.status}", number=series.number,
                     saved=len(series.saved), time=duration(series.elapsed))
        line = self._run_line()
        if series is not None and series.run is not None:  # which one of the series
            c = series.run.conditions
            what = " + ".join([describe_deck(c.variant), *c.characters])
            return t("lab_series_status", k=series.index + 1, total=len(series.conditions),
                     time=duration(self._series_time_left(series)),
                     deck=what, n=c.players) + "\n" + line  # 2 lines: series, training
        return line

    def _series_time_left(self, series) -> float:
        """Seconds until the whole series ends (a guess): the rest of the training going
        on, plus the trainings after it at the average time each one takes so far."""
        run = series.run
        done = max(run.update - run.start_update, 0)
        if run.status != "running" or done == 0:
            this_one = this_left = 0.0
        else:
            this_one = run.elapsed / done * run.target   # this training from start to end
            this_left = this_one - run.elapsed
        finished = series.index                          # trainings already over
        if finished:   # their real average (they include the tests and the saving)
            each = (series.elapsed - run.elapsed) / finished
        else:          # none over yet: as long as this one will take
            each = this_one
        return this_left + each * (len(series.conditions) - series.index - 1)

    def _run_line(self) -> str:
        run = self.run
        if run is None:
            return ""
        saved = run.meta["name"] if run.meta else "-"
        if run.status == "running":
            # Time left: from the updates finished so far (the one being played not
            # counted), outliers left out (lab.time_left). Changes only when one ends.
            seconds = time_left(run) if getattr(run, "update_seconds", None) else None
            if seconds is not None:   # (outliers left out: see lab.typical_mean)
                minutes = max(1, round(seconds / 60))
                hours, minutes = divmod(minutes, 60)     # 188 min -> 3 h 8 min
                left = (t("lab_hours_minutes", h=hours, n=minutes) if hours
                        else t("lab_minutes", n=minutes))
                line = t("lab_status_running", u=run.update, total=run.target,
                         time=duration(run.elapsed), left=left)
            else:                               # no update finished yet: nothing to go by
                line = t("lab_status_running_start", u=run.update, total=run.target,
                         time=duration(run.elapsed))
            games = getattr(run, "games", None)
            if getattr(run, "testing", False):  # a test, not this update's games
                line += "\n" + t("lab_status_testing")
            elif games is not None:             # this update's practice games so far
                line += "\n" + t("lab_status_games", m=min(games.games_done,
                                  run.settings.games_per_update),
                                  total=run.settings.games_per_update)
            return line
        if run.status == "stopping":
            return t("lab_status_stopping")
        if run.status in ("done", "stopped"):
            return t(f"lab_status_{run.status}", u=run.update, time=duration(run.elapsed),
                     name=saved, best=run.best_update)
        if run.status.startswith("error"):
            return t("lab_status_error", error=run.status[7:])
        return ""

    def _conditions_line(self, meta) -> str:
        if is_universal(meta):
            pools = {tuple(c) for s in meta.get("sessions", []) for c in s.get("pool", [])}
            return t("lab_general_for", n=f"{len(pools):,}",
                     network=network_label(architecture(meta))
                     + (" · " + t("lab_memory_short") if remembers(meta) else ""))
        names = [n for n in CHARACTER_NAMES if n in meta.get("characters", ())]
        return t("lab_trained_for", deck=describe_deck(meta["variant"]), n=meta["players"],
                 chars=", ".join(names) or t("lab_none"),
                 network=network_label(architecture(meta))
                 + (" · " + t("lab_memory_short") if remembers(meta) else ""))

    def io_sizes(self) -> tuple[int, int]:
        """(numbers the AI sees, actions it can choose) for the current conditions."""
        key = (self.game_settings.deck(), self.game_settings.players)
        if key not in self._sizes:  # the sizes need an environment: make it only once
            env = OrigamiEnv(key[0], num_players=key[1])
            self._sizes[key] = (env.observer.size, len(env.table))
        return self._sizes[key]

    def _weights(self, hidden) -> int:
        """How many numbers a network of this shape learns, for the current conditions."""
        return count_weights(*self.io_sizes(), hidden)

    def _wrap(self, text, room, lines) -> list:
        """The text in at most `lines` lines of `room` pixels (broken between words; the
        last one shortened with "..." if it still does not fit)."""
        out, words = [], text.split(" ")
        while words and len(out) < lines - 1:
            line = words.pop(0)
            while words and self.small.size(line + " " + words[0])[0] <= room:
                line += " " + words.pop(0)
            out.append(line)
        if words:
            out.append(self._fit(" ".join(words), room))
        return out

    def _fit(self, text, room) -> str:
        """Shorten a text with "..." until it is at most `room` pixels wide."""
        while self.small.size(text)[0] > room and len(text) > 4:
            text = text[:-4] + "..."
        return text

    def _settings_line(self, s) -> str:
        line = t("lab_settings_line", updates=s["updates"], games=s["games_per_update"],
                 rate=s["learning_rate"], margin=s["margin_bonus"],
                 practice=practice_label(s["practice"]), seed=s["seed"])
        rule = TrainSettings(**{k: s[k] for k in ("algorithm", "normalise", "entropy_bonus",
                                                  "past_versions", "lr_decay") if k in s})
        if rule != TrainSettings():   # not plain REINFORCE: say which learning rule
            line += "  ·  " + learning_summary(rule).rsplit("   ", 1)[0]
        return line

    # The saved AIs list: newest first, MODELS_SHOWN in sight, the mouse wheel scrolls it
    models_scroll = 0                        # how many of the newest are scrolled past
    models_rect = pygame.Rect(0, 0, 0, 0)    # where the list is (for the wheel)

    @_in_english
    def wheel(self, pos, steps: int) -> None:
        """The mouse wheel at `pos`: over the saved AIs, +1 = further down the list."""
        if self.models_rect.collidepoint(pos):
            self.models_scroll += steps      # kept within the list when it is drawn

    def _draw_models(self, hover):
        models = self.models()
        x, y0 = CHART.x - 10, 560   # (right under the chart: no Back button between)
        # as wide as the chart's panel above it (the extra room goes to the numbers)
        self.models_rect = pygame.Rect(CHART_PANEL.x, y0 - 12, CHART_PANEL.w, 326)
        right = self.models_rect.right   # the buttons keep to the right edge
        pygame.draw.rect(self.surface, PANEL, self.models_rect, border_radius=10)
        self.text(t("lab_saved", n=len(models)), (x, y0), self.heading)
        if self.renaming is not None:
            hint = self.small.render(t("lab_rename_hint"), True, TEXT_2)
            self.surface.blit(hint, hint.get_rect(topright=(right - 10, y0 + 6)))
        if not models:
            self.text(t("lab_none_saved"), (x, y0 + 40), self.font, TEXT_2)
        newest_first = models[::-1]
        self.models_scroll = max(0, min(self.models_scroll, len(models) - MODELS_SHOWN))
        if len(models) > MODELS_SHOWN:      # a thin scroll bar: where in the list we are
            bar = pygame.Rect(right - 13, y0 + 38, 5, MODELS_SHOWN * 46 - 12)
            pygame.draw.rect(self.surface, BUTTON, bar, border_radius=2)
            top = bar.y + bar.h * self.models_scroll / len(models)
            pygame.draw.rect(self.surface, TEXT_2, (bar.x, top, bar.w,
                             max(10, bar.h * MODELS_SHOWN / len(models))), border_radius=2)
        shown_now = newest_first[self.models_scroll:self.models_scroll + MODELS_SHOWN]
        for i, meta in enumerate(shown_now):
            y = y0 + 38 + i * 46
            best = meta.get("best") or {}
            if self.renaming is not None and self.renaming["id"] == meta["id"]:
                self._draw_name_box(x, y)
            else:
                self._draw_row_text(meta, best, x, y, hover, right - 335)
            shown = self.shown is not None and self.shown["id"] == meta["id"]
            self.button(t("lab_show"), (right - 325, y, 84, 34), lambda m=meta: self._show(m),
                        hover, color=BUTTON_ON if shown else None)
            testing = meta["id"] in self.testing
            panel = self.test_panel is not None and self.test_panel["id"] == meta["id"]
            self.button(t("lab_testing") if testing else t("lab_test"), (right - 235, y, 100, 34),
                        (lambda: None) if testing else (lambda m=meta: self._open_test_panel(m)),
                        hover, color=BUTTON_ON if panel else None)
            self.button("", (right - 129, y, 40, 34), lambda m=meta: self._clone(m), hover)
            draw_copy_icon(self.surface, (right - 109, y + 17))
            self._trash_button(meta, (right - 83, y), hover)

    def _draw_row_text(self, meta, best, x, y, hover, end) -> None:
        """The AI's name (click it to rename) and, after it, its numbers."""
        name = self.font.render(self._fit_font(meta["name"], 200, self.font), True, TEXT)
        rect = name.get_rect(topleft=(x, y))
        if rect.collidepoint(hover):  # looks clickable: underlined, with a soft box
            pygame.draw.rect(self.surface, BUTTON, rect.inflate(8, 4), border_radius=4)
            pygame.draw.line(self.surface, TEXT, (rect.x, rect.bottom), (rect.right, rect.bottom))
        self.surface.blit(name, rect)
        self.buttons.append((rect.inflate(8, 4), lambda m=meta: self._rename(m)))
        details = t("lab_row", updates=meta.get("updates_done", 0),
                    results=results_text(best, meta.get("best_margins")))
        if is_universal(meta):
            details = t("lab_general_tag") + " · " + details
        left = rect.right + 12
        self.text(self._fit(details, end - left), (left, y + 3), self.small)

    def _fit_font(self, text, room, font) -> str:
        while font.size(text)[0] > room and len(text) > 4:
            text = text.rstrip(".")[:-1] + "..."
        return text

    def _trash_button(self, meta, pos, hover) -> None:
        """Delete: a red trash bin. The first click asks "Sure?", the second deletes."""
        sure = self.confirm_delete == meta["id"]
        rect = pygame.Rect(pos, (74 if sure else 40, 34))
        red = (205, 70, 70) if rect.collidepoint(hover) else DANGER
        pygame.draw.rect(self.surface, red, rect, border_radius=6)
        if sure:
            img = self.font.render(t("lab_sure"), True, TEXT)
            self.surface.blit(img, img.get_rect(center=rect.center))
        else:  # the bin, drawn with lines: lid, handle, body with 2 grooves
            cx, top = rect.centerx, rect.y + 8
            pygame.draw.line(self.surface, TEXT, (cx - 8, top + 3), (cx + 8, top + 3), 2)
            pygame.draw.rect(self.surface, TEXT, (cx - 3, top, 7, 3), width=1)
            body = [(cx - 6, top + 6), (cx + 6, top + 6), (cx + 5, top + 19), (cx - 5, top + 19)]
            pygame.draw.polygon(self.surface, TEXT, body, width=2)
            for gx in (cx - 2, cx + 2):
                pygame.draw.line(self.surface, TEXT, (gx, top + 9), (gx, top + 16), 1)
        delete = lambda m=meta: self._delete(m)
        delete.deletes = True  # click() knows this is a bin, not "somewhere else"
        self.buttons.append((rect, delete))

    def _draw_name_box(self, x, y):
        """A text box with the name being typed and a blinking cursor."""
        self.name_box = pygame.Rect(x, y, 480, 34)
        pygame.draw.rect(self.surface, (250, 250, 245), self.name_box, border_radius=6)
        pygame.draw.rect(self.surface, BLUE, self.name_box, width=2, border_radius=6)
        img = self.font.render(self.new_name, True, (25, 25, 25))
        self.surface.blit(img, (x + 10, y + 7))
        if pygame.time.get_ticks() // 500 % 2 == 0:  # the cursor blinks twice a second
            cx = x + 12 + img.get_width()
            pygame.draw.line(self.surface, (25, 25, 25), (cx, y + 7), (cx, y + 27), 2)
