"""The Lab's learning curve: the chart of a training or of a saved AI (tests against
each opponent, practice games, sessions), its axes, legend and hover readout.
A mixin: its methods become part of LabScreen (gui_lab.py), where `self` is the Lab."""

import time

import pygame

from origami_rl.i18n import t
from origami_rl.training.lab import (
    BASELINES, SPECIALISTS, START, trained_on, find_model, is_universal,
)
from origami_rl.gui_lab_common import (
    AQUA, BUTTON_ON, CHART, CHART_PANEL, GRID, PANEL, TEXT, TEXT_2, nice_limit,
    duration, opponent_label, series_colors, session_details, wrap_text,
)


class ChartMixin:
    """The learning curve's part of LabScreen: chart, axes, legend, hover readout."""

    split_specialists = False   # the Specialists test: one line, or one per specialist

    def _curve_data(self):
        """(practice curve, tests, settings, title) of the run or of the shown saved AI,
        as win rates or as point margins (self.metric)."""
        margin = self.metric == "margin"
        if self.shown is not None:
            m = self.shown
            curve = m.get("curve_margin", []) if margin else m["curve"]
            tests = m.get("margins", []) if margin else m["tests"]
            split = m.get("specialist_margins" if margin else "specialist_tests", [])
            return (curve, self._apart([(u, r) for u, r in tests], split), m["settings"],
                    m["name"])
        if self.run is not None:
            r = self.run
            split = getattr(r, "specialist_margins" if margin else "specialist_tests", [])
            return (list(r.curve_margin if margin else r.curve),
                    self._apart(list(r.margins if margin else r.tests), split),
                    dict(vars(r.settings), updates=r.target), None)
        return [], [], None, None

    def _apart(self, tests, split) -> list:
        """With "Split Specialists" on: each test's Specialists result replaced by one
        result per specialist ("specialist:<id>"), where the test recorded them (tests
        made before this was recorded keep their single line)."""
        self.has_specialists = any(SPECIALISTS in r for _, r in tests)
        if not self.split_specialists or not split:
            return tests
        each = {u: parts for u, parts in split}
        out = []
        for u, r in tests:
            if SPECIALISTS in r and each.get(u):
                r = {k: v for k, v in r.items() if k != SPECIALISTS}
                r.update({f"specialist:{i}": v for i, v in each[u].items()})
            out.append((u, r))
        return out

    def _toggle_split(self) -> None:
        self.split_specialists = not self.split_specialists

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
        busy = self._busy() and self.run is not None
        if busy:   # back to the AI being trained
            self.button(t("lab_show"), (area.right - 200, plot.bottom + 28, 95, 28),
                        self._show_training, hover,
                        color=BUTTON_ON if self._showing_training() else None)
        if getattr(self, "has_specialists", False):   # one line, or one per specialist
            right = area.right - (210 if busy else 105)
            self.button(t("lab_split_specialists"), (right - 150, plot.bottom + 28, 150, 28),
                        self._toggle_split, hover,
                        color=BUTTON_ON if self.split_specialists else None)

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
            room = (area.right - (210 if self._busy() else 110) - area.x
                    - (160 if getattr(self, "has_specialists", False) else 0))
            for i, line in enumerate(self._wrap(self.hover_info, room, 2)):
                self.text(line, (area.x, plot.bottom + 30 + i * 22), self.small, TEXT_2)
        elif margin:  # what the margin means (the win % needs no explaining)
            self.text(t("lab_caption_margin"), (area.x, plot.bottom + 30), self.small, TEXT_2)
        status = self._status_line(name, settings).split("\n")
        for i, line in enumerate(status):
            self.text(self._fit(line, CHART.right - 175 - area.x), (area.x, plot.bottom + 74 + i * 22),
                      self.small, TEXT)
        run = self.run
        if run is not None and run.status == "running":   # the time so far: bottom right
            label = self.small.render(t("lab_elapsed", time=duration(run.elapsed)), True, TEXT_2)
            self.surface.blit(label, label.get_rect(topright=(area.right, plot.bottom + 74)))
        if self.shown is not None:  # the conditions this saved AI was trained for
            self.text(self._fit(self._conditions_line(self.shown), CHART.right - 135 - area.x),
                      (area.x, plot.bottom + 74 + len(status) * 22), self.small, TEXT)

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
        shown = [k for k in kinds if k in result]
        colors = series_colors(kinds)
        lines = [t("lab_hover", u=update)] + [
            f"{t('lab_session_vs', name=self._fit(opponent_label(k), 150))}: {fmt(result[k])}"
            for k in shown]
        session = self._session_at(sessions, update)
        if session is not None:   # how it trained then: in its own line under the chart
            self.hover_info = session_details(session)
        mark = 26   # room for a short stroke of each opponent's colour, as in the legend
        width = max(self.small.size(line)[0] for line in lines) + 20 + mark
        box = pygame.Rect(min(x + 10, plot.right - width), plot.y + 8, width,
                          10 + 20 * len(lines))
        pygame.draw.rect(self.surface, PANEL, box, border_radius=6)
        pygame.draw.rect(self.surface, GRID, box, width=1, border_radius=6)
        for i, line in enumerate(lines):
            y = box.y + 6 + i * 20
            if i:   # (the first line is the update: no colour)
                pygame.draw.line(self.surface, colors[shown[i - 1]], (box.x + 10, y + 9),
                                 (box.x + 28, y + 9), 3)
            self.text(line, (box.x + 10 + mark, y), self.small, TEXT)
