"""The Lab's panels to plan trainings: a series of AIs (one per family or deck), the
general AI ("mixed"), the learning rule's options, and the scheduled start.
A mixin: its methods become part of LabScreen (gui_lab.py), where `self` is the Lab."""

import datetime
import time

import pygame

from origami_rl.i18n import t
from origami_rl.training.lab import (
    TrainingSeries, count_series, series_conditions, trained_conditions, Mixed,
    TrainingRun, is_universal,
)
from origami_rl.gui_lab_common import (
    BUTTON_HOVER, PANEL, BUTTON_ON, GRID, LEARNING_ROWS, SERIES_LIMITS, SERIES_STEP, SURFACE, TEXT, TEXT_2,
    draw_clock_icon, wrap_text,
)


class SeriesMixin:
    """The planning panels' part of LabScreen: series, general AI, learning rule, schedule."""

    def _open_series(self) -> None:
        if self._busy():
            return
        self.series_panel = not self.series_panel
        self.choosing_tests, self.test_panel, self.learning_panel = False, None, False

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

    def _change_series(self, name, step) -> None:
        low, high = SERIES_LIMITS[name]
        if name == "series_n":    # no more families than there are to choose from...
            room = len(self.series_fams) * self._series_copies()
            high = min(high, max(low, room))   # (...each up to k times, with repetitions)
        if name == "series_m":
            high = min(high, len(self.series_chars))
        value = getattr(self, name) + step * SERIES_STEP.get(name, 1)
        setattr(self, name, max(low, min(value, high)))
        if name == "series_k" and self.series_repeat:   # fewer copies: n may no longer fit
            self._change_series("series_n", 0)
        if name == "series_z":       # players from .. to: "from" pushes "to" up...
            self.series_z_to = max(self.series_z_to, self.series_z)
        if name == "series_z_to":    # ...and "to" pushes "from" down
            self.series_z = min(self.series_z, self.series_z_to)

    def _series_copies(self) -> int:
        """How many times one family may be in a deck: with Repeat families, "Same
        family: at most"; without, once (n different families, one copy each)."""
        return self.series_k if self.series_repeat else 1

    def _series_players(self) -> tuple:
        """The numbers of players of a series / general AI: 2, 3, 4 for "2 to 4"."""
        return tuple(range(self.series_z, self.series_z_to + 1))

    def _toggle_repeat(self) -> None:
        """Repetitions on/off: n now counts family decks (or different families again)."""
        self.series_repeat = not self.series_repeat
        self._change_series("series_n", 0)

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
        n, m, z, k = self.series_n, self.series_m, self._series_players(), self._series_copies()
        f, c, rest, seed = self.series_skip_f, self.series_skip_c, self.series_skip, self.train.seed
        fp, cp = frozenset(self.series_fams), frozenset(self.series_chars)
        op = frozenset(self.series_obj_pool)
        pools = {"family_pool": fp, "character_pool": cp, "objectives": self.series_objectives,
                 "objective_pool": op, "repeat": self.series_repeat}
        key = (n, m, z, k, f, c, rest, seed, fp, cp, self.series_objectives, op,
               self.series_repeat)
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
        n, m, z, k = self.series_n, self.series_m, self._series_players(), self._series_copies()
        pools = {"family_pool": frozenset(self.series_fams),
                 "character_pool": frozenset(self.series_chars),
                 "objectives": self.series_objectives,
                 "objective_pool": frozenset(self.series_obj_pool),
                 "repeat": self.series_repeat}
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
        rows = [("series_n", "lab_series_families")]
        if self.series_repeat:   # (without repetitions: every family once, nothing to set)
            rows.append(("series_k", "lab_series_copies"))
        rows += [("series_m", "lab_series_characters"),
                ("series_z", "lab_series_players"), ("series_skip_f", "lab_series_skip_f"),
                ("series_skip_c", "lab_series_skip_c"), ("series_skip", "lab_series_skip")]
        for i, (name, key) in enumerate(rows):
            ry = y + 60 + i * 34
            if self.series_repeat and name in ("series_n", "series_k"):   # n, k mean a bit else
                key += "_repeat"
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
        # the repetitions switch, under the rows: the same family more than once in a deck
        rect = pygame.Rect(x, y + 60 + len(rows) * 34 + 6, 190, 28)
        on = self.series_repeat
        pygame.draw.rect(self.surface, BUTTON_ON if on else (
            BUTTON_HOVER if rect.collidepoint(hover) else PANEL), rect, border_radius=14)
        pygame.draw.rect(self.surface, BUTTON_ON if on else GRID, rect, width=1, border_radius=14)
        img = self.small.render(t("lab_series_repeat"), True,
                                TEXT if on else TEXT_2)
        self.surface.blit(img, img.get_rect(center=rect.center))
        self.buttons.append((rect, self._toggle_repeat))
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
