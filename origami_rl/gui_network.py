"""The Network builder: a page of the Lab to design the AI's network layer by layer,
and to SEE a network: its neurons, its connections and (for a trained one) the weights
it learned.

Three ways to open it:
  edit - the network of the NEXT training (the Lab's "Network" setting): add, remove,
         move and change layers; the picture shows the shape (grey: nothing learned yet)
  ai   - a saved AI's network (read only), coloured by the weights it learned
  run  - the network being trained right now, coloured live as it learns

How the picture works. The network is a chain: input -> layers -> output. A Dense layer
makes a new column of numbers ("neurons"); every neuron is connected to every number of
the column before, each connection with its own weight. Other layers (activations,
Dropout, LayerNorm) do not change how many numbers there are: they transform each
number, so they are drawn as a band the connections pass through. Big columns are
drawn with at most SHOWN neurons (evenly picked), so that the picture stays readable.
"""

import math
import time
from dataclasses import replace

import pygame
import torch
from torch import nn

from origami_rl.agents.policy import (DEFAULT_HIDDEN, DENSE_SIZES, DROPOUT_RATES, LAYER_TYPES,
                                      count_weights, layer_kind, layer_value, normalize)
from origami_rl.i18n import t

MAX_LAYERS = 10    # cards that fit on the page
SHOWN = 14         # neurons drawn per column, at most

# The Lab's colours (repeated here: gui_lab imports this module)
SURFACE = (25, 25, 25)
PANEL = (34, 34, 34)
GRID = (52, 52, 52)
TEXT = (239, 239, 239)
TEXT_2 = (156, 156, 156)
BUTTON = (48, 58, 78)
BUTTON_ON = (40, 110, 80)
DANGER = (150, 50, 50)
SELECTED = (0xd2, 0x8e, 0x05)  # the selected layer: a gold outline
WARNING = (0xe7, 0xb4, 0x50)
# Weights: a diverging pair (dataviz skill): blue = positive, orange = negative
POSITIVE = (0x33, 0x8c, 0xed)
NEGATIVE = (0xe7, 0x66, 0x24)
UNTRAINED = (60, 60, 60)
BAND = (52, 62, 86)            # the band of a layer that does not change the size

VIZ = pygame.Rect(25, 92, 1390, 425)      # the picture
CARDS = pygame.Rect(25, 530, 1390, 190)   # the layer cards
TOOLS = pygame.Rect(25, 733, 1390, 145)   # add buttons, explanations, totals


def mix(a, b, amount: float) -> tuple:
    """A colour between a (amount 0) and b (amount 1)."""
    return tuple(round(x + (y - x) * amount) for x, y in zip(a, b))


def activation_curve(kind: str):
    """The function an activation layer applies to every number (for the little plots)."""
    return {
        "relu": lambda x: max(0.0, x),
        "leakyrelu": lambda x: x if x > 0 else 0.15 * x,   # the real slope is 0.01: too flat to see
        "tanh": math.tanh,
        "sigmoid": lambda x: 1 / (1 + math.exp(-x)),
        "gelu": lambda x: 0.5 * x * (1 + math.erf(x / math.sqrt(2))),
    }.get(kind)


def spread(count: int, shown: int) -> list[int]:
    """`shown` neuron numbers picked evenly out of `count` (all of them if few)."""
    if count <= shown:
        return list(range(count))
    return [round(i * (count - 1) / (shown - 1)) for i in range(shown)]


class NetworkBuilder:
    def __init__(self, lab):
        self.lab = lab              # the Lab page: fonts, buttons, the training settings
        self.source = None          # None (closed), "edit", "ai" or "run"
        self.meta = None            # the saved AI shown (source "ai")
        self.selected = None        # the selected layer (index in the list), or None
        self.pointed = None         # the layer type the mouse is on (for the explanation)
        self._cache = (None, 0.0, None)  # (what, when, weights) of the picture
        self._ai_network = (None, None)  # (AI id, its loaded network)

    # --- open / close -------------------------------------------------------------------

    @property
    def active(self) -> bool:
        return self.source is not None

    def open_edit(self):
        self.source, self.selected = "edit", None

    def open_ai(self, meta):
        self.source, self.meta, self.selected = "ai", meta, None

    def open_run(self):
        self.source, self.selected = "run", None

    def close(self):
        self.source = None

    # --- the layers -----------------------------------------------------------------------

    def spec(self) -> list[str]:
        from origami_rl.training.lab import architecture
        if self.source == "ai":
            return list(architecture(self.meta))
        if self.source == "run" and self.lab.run is not None:
            return list(normalize(self.lab.run.settings.network))
        return list(normalize(self.lab.train.network))

    def io_sizes(self) -> tuple[int, int]:
        """(numbers in, actions out) of the network."""
        if self.source == "ai":
            return self.meta["obs_size"], self.meta["n_actions"]
        return self.lab.io_sizes()

    def _set(self, layers) -> None:
        self.lab.train = replace(self.lab.train, network=tuple(layers))

    def add(self, kind: str) -> None:
        layers = self.spec()
        if len(layers) >= MAX_LAYERS:
            return
        new = {"dense": "dense:64", "dropout": "dropout:0.2"}.get(kind, kind)
        at = len(layers) if self.selected is None else self.selected + 1
        layers.insert(at, new)
        self._set(layers)
        self.selected = at

    def remove(self, i: int) -> None:
        if not 0 <= i < len(self.spec()):
            return  # (a button of a layer that is gone)
        layers = self.spec()
        del layers[i]
        self._set(layers)
        self.selected = None

    def move(self, i: int, step: int) -> None:
        if not 0 <= i < len(self.spec()):
            return  # (a button of a layer that is gone)
        layers, j = self.spec(), i + step
        if 0 <= j < len(layers):
            layers[i], layers[j] = layers[j], layers[i]
            self._set(layers)
            self.selected = j

    def change(self, i: int, step: int) -> None:
        """Dense: more/fewer neurons. Dropout: a bigger/smaller share switched off."""
        if not 0 <= i < len(self.spec()):
            return  # (a button of a layer that is gone)
        layers = self.spec()
        kind, value = layer_kind(layers[i]), layer_value(layers[i])
        values = DENSE_SIZES if kind == "dense" else DROPOUT_RATES
        k = min(range(len(values)), key=lambda n: abs(values[n] - value))
        new = values[max(0, min(len(values) - 1, k + step))]
        layers[i] = f"dense:{new}" if kind == "dense" else f"dropout:{new:g}"
        self._set(layers)

    def reset(self) -> None:
        self._set(DEFAULT_HIDDEN)
        self.selected = None

    def use_this(self) -> None:
        """Copy the shown network into the next training's settings, and edit it."""
        self._set(self.spec())
        self.open_edit()

    def warnings(self, layers) -> list[str]:
        kinds = [layer_kind(l) for l in layers]
        found = []
        if not any(k in ("relu", "leakyrelu", "tanh", "sigmoid", "gelu") for k in kinds):
            found.append(t("net_warn_linear"))
        dense_at = [i for i, k in enumerate(kinds) if k == "dense"]
        for a, b in zip(dense_at, dense_at[1:]):
            if all(kinds[j] in ("dropout", "layernorm") for j in range(a + 1, b)):
                found.append(t("net_warn_double"))
                break
        return found

    # --- the learned weights --------------------------------------------------------------

    def _network(self):
        """The trained network to colour the picture with (None while editing)."""
        if self.source == "ai":
            if self._ai_network[0] != self.meta["id"]:
                from origami_rl.training.lab import load_agent
                try:
                    self._ai_network = (self.meta["id"], load_agent(self.meta).network)
                except (OSError, RuntimeError):
                    self._ai_network = (self.meta["id"], None)
            return self._ai_network[1]
        if self.source == "run" and self.lab.run is not None:
            return self.lab.run.network
        return None

    def _weights(self, picks):
        """For each pair of neighbour columns: the weights between the drawn neurons,
        as rows (one per neuron of the right column) of numbers (one per neuron left)."""
        network = self._network()
        if network is None:
            return None
        what = (self.source, id(network), tuple(map(tuple, picks)))
        when = time.monotonic()
        if self._cache[0] == what and (self.source != "run" or when - self._cache[1] < 0.5):
            return self._cache[2]          # live training: read again twice a second
        linears = [m for m in network.layers if isinstance(m, nn.Linear)]
        if len(linears) != len(picks) - 1:
            return None                    # (a different shape: never expected)
        with torch.no_grad():
            weights = [lin.weight[picks[j + 1]][:, picks[j]].tolist()
                       for j, lin in enumerate(linears)]
        self._cache = (what, when, weights)
        return weights

    # --- drawing --------------------------------------------------------------------------

    def draw(self, hover) -> None:
        lab, surface = self.lab, self.lab.surface
        surface.fill(SURFACE)
        layers = self.spec()
        if self.selected is not None and self.selected >= len(layers):
            self.selected = None
        self.pointed = None
        lab.text(t("net_title"), (40, 22), lab.title)
        if self.source == "edit":
            subtitle = t("net_sub_edit")
        elif self.source == "ai":
            subtitle = t("net_sub_ai", name=self.meta["name"])
        else:
            run = lab.run
            subtitle = t("net_sub_run", u=run.update, total=run.target) if run else ""
        lab.text(subtitle, (42, 66), lab.small, TEXT_2)

        lab.button(t("net_done"), (1250, 26, 160, 40), self.close, hover, color=BUTTON_ON)
        if self.source == "edit":
            lab.button(t("net_reset"), (1050, 26, 190, 40), self.reset, hover)
        else:
            lab.button(t("net_use"), (990, 26, 250, 40), self.use_this, hover)

        self._draw_picture(layers, hover)
        self._draw_cards(layers, hover)
        self._draw_tools(layers, hover)

    def _draw_picture(self, layers, hover) -> None:
        lab, surface = self.lab, self.lab.surface
        pygame.draw.rect(surface, PANEL, VIZ, border_radius=10)
        n_in, n_out = self.io_sizes()
        items = ["input"] + layers + ["output"]
        left, right = VIZ.x + 90, VIZ.right - 90
        xs = [left + (right - left) * i / (len(items) - 1) for i in range(len(items))]
        top, bottom = VIZ.y + 30, VIZ.bottom - 70

        # The node columns: input, every Dense, output
        columns = []  # (item index, width)
        width = n_in
        for i, item in enumerate(items):
            if item == "input":
                columns.append((i, n_in))
            elif item == "output":
                columns.append((i, n_out))
            elif layer_kind(item) == "dense":
                width = int(layer_value(item))
                columns.append((i, width))
        picks = [spread(w, SHOWN) for _, w in columns]

        def ys(count):
            step = (bottom - top) / max(count - 1, 1)
            middle = (top + bottom) / 2
            return [middle + (k - (count - 1) / 2) * min(step, 26) for k in range(count)]

        # Connections, weakest first so the strong ones are on top
        weights = self._weights(picks)
        for j in range(len(columns) - 1):
            (a, _), (b, _) = columns[j], columns[j + 1]
            ya, yb = ys(len(picks[j])), ys(len(picks[j + 1]))
            if weights is None:  # not trained (yet): the shape only
                for y1 in ya:
                    for y2 in yb:
                        pygame.draw.line(surface, UNTRAINED, (xs[a], y1), (xs[b], y2), 1)
                continue
            matrix = weights[j]
            biggest = max((abs(w) for row in matrix for w in row), default=1) or 1
            lines = [(abs(w) / biggest, w, ya[c], yb[r])
                     for r, row in enumerate(matrix) for c, w in enumerate(row)]
            for strength, w, y1, y2 in sorted(lines):
                # squared: the big weights stand out, the many small ones fade
                color = mix(PANEL, POSITIVE if w > 0 else NEGATIVE, 0.06 + 0.94 * strength ** 2)
                pygame.draw.line(surface, color, (xs[a], y1), (xs[b], y2),
                                 2 if strength > 0.7 else 1)

        # Bands: the layers that transform the numbers without changing how many
        for i, item in enumerate(items):
            if item in ("input", "output") or layer_kind(item) == "dense":
                continue
            band = pygame.Rect(0, 0, 66, bottom - top + 30)
            band.center = (xs[i], (top + bottom) / 2)
            shade = pygame.Surface(band.size, pygame.SRCALPHA)
            shade.fill((*BAND, 215))
            surface.blit(shade, band)
            if self.selected == i - 1:
                pygame.draw.rect(surface, SELECTED, band, width=2, border_radius=8)
            label = lab.small.render(self._short(item), True, TEXT)
            surface.blit(label, label.get_rect(midtop=(band.centerx, band.y + 8)))
            curve = activation_curve(layer_kind(item))
            if curve:
                self._plot(curve, pygame.Rect(band.x + 9, band.centery - 24, 48, 48))
            self._pointable(band, item, i - 1, hover)

        # Neurons, and what each column is
        for j, (i, count) in enumerate(columns):
            column_ys = ys(len(picks[j]))
            for y in column_ys:
                pygame.draw.circle(surface, PANEL, (xs[i], y), 8)
                pygame.draw.circle(surface, TEXT_2 if 0 < j < len(columns) - 1 else TEXT,
                                   (xs[i], y), 6)
            hit = pygame.Rect(0, 0, 40, column_ys[-1] - column_ys[0] + 24)
            hit.center = (xs[i], (column_ys[0] + column_ys[-1]) / 2)
            if 0 < j < len(columns) - 1 and self.selected == i - 1:
                pygame.draw.rect(surface, SELECTED, hit.inflate(10, 10), width=2,
                                 border_radius=8)
            name = items[i]
            title = t("net_name_" + layer_kind(name))
            for k, line in enumerate((title, f"{count}")):
                img = lab.small.render(line, True, TEXT if k else TEXT_2)
                surface.blit(img, img.get_rect(midtop=(xs[i], bottom + 16 + k * 18)))
            self._pointable(hit, name, i - 1 if 0 < j < len(columns) - 1 else None, hover)
        if any(w > SHOWN for _, w in columns):
            lab.text(t("net_some_shown", n=SHOWN), (VIZ.x + 16, VIZ.y + 8), lab.small, TEXT_2)

    def _pointable(self, rect, item, index, hover) -> None:
        """A part of the picture: pointing explains it; clicking selects the layer."""
        if rect.collidepoint(hover):
            self.pointed = layer_kind(item)
        if index is not None and self.source == "edit":
            self.lab.buttons.append((rect, lambda: setattr(self, "selected", index)))

    def _plot(self, curve, box, color=TEXT) -> None:
        """A tiny plot of an activation function, x from -3 to 3."""
        xs = [-3 + 6 * k / 24 for k in range(25)]
        values = [curve(x) for x in xs]
        low, high = min(min(values), -0.3), max(values)
        y_of = lambda v: box.bottom - box.h * (v - low) / (high - low or 1)
        surface = self.lab.surface
        pygame.draw.line(surface, TEXT_2, (box.x, y_of(0)), (box.right, y_of(0)), 1)  # y = 0
        points = [(box.x + box.w * k / 24, y_of(v)) for k, v in enumerate(values)]
        pygame.draw.lines(surface, color, False, points, 2)

    def _short(self, layer) -> str:
        kind = layer_kind(layer)
        if kind == "dropout":
            return f"{t('net_name_dropout')} {layer_value(layer):.0%}"
        return t("net_name_" + kind)

    def _draw_cards(self, layers, hover) -> None:
        lab, surface = self.lab, self.lab.surface
        pygame.draw.rect(surface, PANEL, CARDS, border_radius=10)
        lab.text(t("net_layers", n=len(layers), max=MAX_LAYERS), (CARDS.x + 20, CARDS.y + 10),
                 lab.font)
        n_in, n_out = self.io_sizes()
        cards = [("input", None)] + [(l, i) for i, l in enumerate(layers)] + [("output", None)]
        step = 112
        x0 = CARDS.centerx - step * len(cards) / 2 + 4
        edit = self.source == "edit"
        for c, (layer, index) in enumerate(cards):
            card = pygame.Rect(x0 + c * step, CARDS.y + 44, 104, 132)
            fixed = index is None
            selected = index is not None and index == self.selected
            pygame.draw.rect(surface, GRID if fixed else BUTTON, card, border_radius=8)
            if selected:
                pygame.draw.rect(surface, SELECTED, card, width=2, border_radius=8)
            if c:  # an arrow from the previous card: the order the numbers go through
                pygame.draw.polygon(surface, TEXT_2, [(card.x - 7, card.centery - 5),
                                                      (card.x - 2, card.centery),
                                                      (card.x - 7, card.centery + 5)])
            if card.collidepoint(hover):
                self.pointed = layer_kind(layer)
            if edit and not fixed:  # first: the whole card selects (buttons on it win)
                lab.buttons.append((card, lambda i=index: setattr(self, "selected", i)))
            kind = layer_kind(layer)
            name = lab.small.render(t("net_name_" + kind), True, TEXT)
            surface.blit(name, name.get_rect(midtop=(card.centerx, card.y + 8)))
            middle = card.y + 52
            if kind in ("input", "output"):
                value = lab.heading.render(str(n_in if kind == "input" else n_out), True, TEXT)
                surface.blit(value, value.get_rect(center=(card.centerx, middle)))
            elif kind in ("dense", "dropout"):
                shown = (str(int(layer_value(layer))) if kind == "dense"
                         else f"{layer_value(layer):.0%}")
                value = lab.heading.render(shown, True, TEXT)
                surface.blit(value, value.get_rect(center=(card.centerx, middle)))
                if edit:
                    lab.button("-", (card.x + 6, middle - 13, 24, 26),
                               lambda i=index: self.change(i, -1), hover)
                    lab.button("+", (card.right - 30, middle - 13, 24, 26),
                               lambda i=index: self.change(i, 1), hover)
            elif kind == "layernorm":
                value = lab.small.render(t("net_norm_card"), True, TEXT_2)
                surface.blit(value, value.get_rect(center=(card.centerx, middle)))
            else:
                self._plot(activation_curve(kind), pygame.Rect(card.x + 27, middle - 22, 50, 44))
            if edit and not fixed:  # move left / right, delete
                y = card.bottom - 34
                lab.button("<", (card.x + 6, y, 28, 28), lambda i=index: self.move(i, -1), hover)
                lab.button(">", (card.x + 38, y, 28, 28), lambda i=index: self.move(i, 1), hover)
                lab.button("x", (card.right - 34, y, 28, 28), lambda i=index: self.remove(i),
                           hover, color=DANGER)

    def _draw_tools(self, layers, hover) -> None:
        lab, surface = self.lab, self.lab.surface
        pygame.draw.rect(surface, PANEL, TOOLS, border_radius=10)
        x, y = TOOLS.x + 20, TOOLS.y + 12
        n_in, n_out = self.io_sizes()
        total = count_weights(n_in, n_out, layers)
        info = lab.font.render(t("net_weights", n=f"{total:,}"), True, TEXT)
        surface.blit(info, info.get_rect(topright=(TOOLS.right - 20, y + 2)))
        if self.source == "edit":
            full = len(layers) >= MAX_LAYERS
            where = (t("net_add_after", name=self._short(layers[self.selected]))
                     if self.selected is not None else t("net_add_end"))
            lab.text(t("net_full", n=MAX_LAYERS) if full else where, (x, y + 4), lab.font)
            for k, kind in enumerate(LAYER_TYPES):
                rect = pygame.Rect(x + k * 160, y + 36, 150, 34)
                if rect.collidepoint(hover):
                    self.pointed = kind
                lab.button("+ " + t("net_name_" + kind), rect,
                           (lambda: None) if full else (lambda k=kind: self.add(k)), hover)
            text_y = y + 82
        else:  # the colours of the picture
            if self._network() is not None:
                for k, (color, key) in enumerate(((POSITIVE, "net_positive"),
                                                  (NEGATIVE, "net_negative"))):
                    lx = x + k * 260
                    pygame.draw.line(surface, color, (lx, y + 14), (lx + 26, y + 14), 3)
                    lab.text(t(key), (lx + 34, y + 4), lab.small)
                lab.text(t("net_strength"), (x + 520, y + 4), lab.small, TEXT_2)
            text_y = y + 40
        # What the pointed layer does (or the selected one, or how to use the page)
        kind = self.pointed or (layer_kind(layers[self.selected])
                                if self.selected is not None else None)
        if kind is not None:
            lines = [t("net_name_" + kind) + ": " + t("net_help_" + kind,
                                                      n=n_in if kind == "input" else n_out)]
        else:
            lines = [t("net_hint_edit" if self.source == "edit" else "net_hint_view")]
        lines += self.warnings(layers)
        for k, line in enumerate(lines[:3]):
            color = WARNING if k and line in self.warnings(layers) else TEXT_2 if k else TEXT
            lab.text(lab._fit(line, TOOLS.w - 40), (x, text_y + k * 20), lab.small, color)
