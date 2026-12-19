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
import time
from dataclasses import replace

import pygame

from origami_rl.engine.cards import CHARACTER_NAMES, FAMILY_KEYS
from origami_rl.gui_setup import SetupScreen, draw_refresh_icon, draw_window_icon
from origami_rl.agents.policy import count_weights
from origami_rl.gui_network import NetworkBuilder
from origami_rl.env.origami_env import OrigamiEnv
from origami_rl.i18n import t
from origami_rl.training.lab import (
    TrainingSeries, architecture, remembers, BASELINES, MAX_NAME,
    Settings as TrainSettings, TrainingRun, time_left, time_to_next_test, clone_model,
    delete_model,
    is_universal, rename_model, Mixed, list_models, pool_of, trained_on,
    can_play,
)
from origami_rl.gui_lab_common import (
    BLUE, BUTTON, BUTTON_HOVER, BUTTON_ON, CHART, CHART_PANEL, CHOICES, DANGER,
    MODELS_SHOWN, PANEL, ROWS, ROW_STEP, SURFACE, TEXT, TEXT_2, _in_english, corner_x,
    describe_deck, draw_back_icon, draw_clock_icon, draw_copy_icon, duration,
    learning_summary, network_label, practice_label, results_text, settings_of,
)
from origami_rl.gui_lab_chart import ChartMixin
from origami_rl.gui_lab_series import SeriesMixin
from origami_rl.gui_lab_tests import TestsMixin

# The Lab's pieces live in their own files (gui_lab_*.py); names other code imported
# from here are imported again, so `from origami_rl.gui_lab import ...` keeps working.
from origami_rl.gui_lab_common import (  # noqa: F401
    AI_SLOTS, CHART, CHART_PANEL, LEFT_OUT_RED, corner_x, describe_deck, network_label,
    results_text, series_colors, session_details, session_label, set_lab_width,
)


class LabScreen(ChartMixin, SeriesMixin, TestsMixin):
    """Draws the Lab and reacts to clicks. back() returns to the start screen."""

    models_scroll = 0                        # how many of the newest are scrolled past
    models_rect = pygame.Rect(0, 0, 0, 0)    # where the list is (for the wheel)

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
        self.series_repeat = False   # the same family more than once (n = family decks put together)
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
        self._followed = None            # the training conditions last copied to the screens
        self._conditions_then = None     # the Lab's conditions when that happened
        # Your own settings, while those of a saved AI are shown for Continue (None: none)
        self._own_tests: TrainSettings | None = None
        self._gray_after: list = []   # (first button, rect) of rows to gray out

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
        """Saved AIs for the current conditions (re-read when something may have changed).
        A training sets the Lab's conditions to its own (follow_training). A mix of
        conditions (one AI for all) cannot be set there: until you choose other conditions
        the list shows every AI trained on at least one of the mix's."""
        conditions = self.game_settings.conditions()
        training = self.training_conditions()
        if isinstance(training, Mixed) and conditions == self._conditions_then:
            conditions = training
        key = (conditions, len(self.run.tests) if self.run else 0, self.run and self.run.status,
               len(self.testing))
        if self._models[0] != key:
            if isinstance(conditions, Mixed):
                pool = set(pool_of(conditions))
                found = [m for m in list_models() if pool & set(trained_on(m))]
            else:   # ...and every general AI: it can play any deck (marked if untrained)
                found = [m for m in list_models() if can_play(conditions, m)]
            self._models = (key, 0, found)
        return self._models[2]

    def training_conditions(self):
        """The conditions of the training going on (a series: its current one), or None."""
        series = self.series
        run = series.run if series is not None and series.run is not None else self.run
        return run.conditions if run is not None and run.active else None

    def follow_training(self) -> None:
        """Called every frame. When a training starts (or a series moves on to its next
        conditions), the start screen and the Lab are set to its conditions, so they show
        the game it learns and "AI for these conditions" the AIs trained like it. Set once
        per training: you can still change them afterwards. A mix of conditions (one AI for
        all) has no single deck to set: there only the list follows it (see models)."""
        conditions = self.training_conditions()
        if conditions == self._followed:
            return
        self._followed = conditions
        if conditions is not None and not isinstance(conditions, Mixed):
            for settings in {id(s): s for s in (self.main_settings, self.game_settings)}.values():
                settings.load_conditions(conditions.variant, conditions.players,
                                         conditions.characters)
        self._conditions_then = self.game_settings.conditions()   # changed later: yours win
        self._forget_models()

    def _forget_models(self):
        self._models = (None, 0, [])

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

    def _busy(self) -> bool:
        return (self.run is not None and self.run.active) or (
            self.series is not None and self.series.active)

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
        self.shown = None if self.shown is None or not can_play(
            self.game_settings.conditions(), self.shown) else self.shown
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
        back = pygame.Rect(corner_x(), 24, 32, 27)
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
            if name == "practice" and value == "league":
                help_text = t("lab_practice_league")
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

    @staticmethod
    def _about(seconds: float) -> str:
        """A rough time: "8 min", or "3 h 8 min" (at least 1 min)."""
        minutes = max(1, round(seconds / 60))
        hours, minutes = divmod(minutes, 60)     # 188 min -> 3 h 8 min
        return (t("lab_hours_minutes", h=hours, n=minutes) if hours
                else t("lab_minutes", n=minutes))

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
                line = t("lab_status_running", u=run.update, total=run.target,
                         left=self._about(seconds))   # (the time so far: bottom right)
                if not getattr(run, "testing", False):   # (during a test: "Testing...")
                    line += t("lab_next_test", left=self._about(time_to_next_test(run)))
            else:                               # no update finished yet: nothing to go by
                line = t("lab_status_running_start", u=run.update, total=run.target)
            games = getattr(run, "games", None)
            if getattr(run, "testing", False):  # a test, not this update's games
                line += "\n" + t("lab_status_testing")
            elif games is not None:             # this update's practice games so far
                line += "\n" + t("lab_status_games", m=min(games.games_done,
                                  run.settings.games_per_update),
                                  total=run.settings.games_per_update)
                if getattr(run, "league", None) is not None:   # how it does against each
                    line += "  ·  " + self._league_text(run.league)
            return line
        if run.status == "stopping":
            return t("lab_status_stopping")
        if run.status in ("done", "stopped"):
            return t(f"lab_status_{run.status}", u=run.update, time=duration(run.elapsed),
                     name=saved, best=run.best_update)
        if run.status.startswith("error"):
            return t("lab_status_error", error=run.status[7:])
        return ""

    @staticmethod
    def _league_text(league) -> str:
        """"league: Greedy 92% · Itself 51% · @20 80%": the AI's win rate against each
        member, hardest first (those get most of the games)."""
        names = {"self": t("opponent_self"), "greedy": t("opponent_greedy"),
                 "random": t("opponent_random")}
        rows = sorted(league.summary(), key=lambda row: row[1])
        return t("lab_league", rows=" · ".join(f"{names.get(key, key)} {win:.0%}"
                                                for key, win, _ in rows))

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
            if not self.game_settings.conditions().matches(meta):   # never practised it
                details = t("lab_not_practised") + " · " + details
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
