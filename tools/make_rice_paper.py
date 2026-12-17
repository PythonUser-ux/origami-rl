"""Draw the Rice Paper card picture (assets/cards/Carta di riso.png).

There is no photo of the Rice Paper card itself, but every Polar card prints its
symbol (e.g. "Pesca 3 [symbol]" on the Foca): a small sheet of paper with a red
brush circle on it. In the photo that symbol is only about 19 x 29 pixels, too small
to enlarge, so this script redraws it at full size, with the colours measured on
the photo (made brighter the same way extract_cards.py brightens the card photos).

Run once from the project folder:   python -m tools.make_rice_paper
"""

import math
import random

import numpy as np
import pygame

from tools.extract_cards import CARD_SIZE, OUT, rounded_alpha

PAPER = (246, 238, 226)      # the symbol's paper (photo: 201, 179, 162, brightened)
FIBRES = (226, 214, 196)     # darker fibres in the paper
RED = (196, 44, 34)          # the brush circle (photo: 161, 96, 78, brightened)
INK = (70, 52, 44)           # the thin outline and the writing (photo: 104, 59, 42)


def brush_circle(surface, center, radius, rng):
    """A circle painted with one brush stroke: it starts thick at the top right,
    goes round anticlockwise, gets thinner, and stops before closing (a gap)."""
    start, length = math.radians(-50), math.radians(320)
    steps = 400
    for i in range(steps):
        f = i / steps
        angle = start - f * length               # y grows downwards: minus = anticlockwise
        width = 15 * (1 - 0.55 * f) + rng.uniform(-1, 1)
        wobble = radius + 3 * math.sin(f * 9) + rng.uniform(-0.8, 0.8)
        x = center[0] + wobble * math.cos(angle)
        y = center[1] + wobble * math.sin(angle)
        pygame.draw.circle(surface, RED, (x, y), max(2, width / 2))


def main() -> None:
    pygame.init()
    rng = random.Random(7)  # fixed: the same picture every time
    w, h = CARD_SIZE
    card = pygame.Surface(CARD_SIZE, pygame.SRCALPHA)
    card.fill(PAPER)
    for _ in range(140):  # paper fibres: short faint strokes
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        a = rng.uniform(0, math.pi)
        n = rng.uniform(6, 22)
        pygame.draw.line(card, FIBRES, (x, y), (x + n * math.cos(a), y + n * math.sin(a)), 1)
    pygame.draw.rect(card, INK, (14, 14, w - 28, h - 28), width=2, border_radius=6)
    brush_circle(card, (w // 2, h // 2 + 10), 62, rng)

    title = pygame.font.SysFont("georgia", 26, italic=True, bold=True)
    small = pygame.font.SysFont("georgia", 17)
    name = title.render("Carta di riso", True, INK)
    card.blit(name, name.get_rect(center=(w // 2, 52)))
    note = small.render("1 piega - solo per pagare", True, INK)
    card.blit(note, note.get_rect(center=(w // 2, h - 48)))

    pygame.surfarray.pixels_alpha(card)[:] = rounded_alpha()
    path = OUT / "Carta di riso.png"
    pygame.image.save(card, path)
    print("saved", path)


if __name__ == "__main__":
    main()
