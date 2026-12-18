"""The Lab's tests: which opponents an AI is tested against (the test chooser, the
pools of saved AIs), testing a saved AI again, and the results panel.
A mixin: its methods become part of LabScreen (gui_lab.py), where `self` is the Lab."""

import threading
from dataclasses import replace

import pygame

from origami_rl.engine.cards import CHARACTER_NAMES, FAMILY_KEYS
from origami_rl.i18n import t
from origami_rl.training.lab import (
    BASELINES, MAX_TEST_AIS, SPECIALISTS, START, Mixed, pool_ais, pool_of, evaluate_model,
    find_model, is_universal,
)
from origami_rl.gui_lab_common import (
    BUTTON, BUTTON_HOVER, BUTTON_ON, CHART_PANEL, CHOSEN_GREEN, GRID, LEFT_OUT_RED, PANEL,
    RETEST_CHOICES, TEXT, TEXT_2, describe_deck, opponent_label, results_text,
    series_colors, wrap_text,
)


class TestsMixin:
    """The tests' part of LabScreen: test chooser, AI pools, testing a saved AI again."""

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
