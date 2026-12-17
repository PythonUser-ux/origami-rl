"""The family symbols printed on the cards (waves for Sea, a barn for Farm...), as small
icons: white drawings on the family's coloured strip.

The drawings are shared with the web version: both read
web/src/client/family-symbols.json, so the two always show the same symbols.
"""

import io
import json
from functools import cache
from pathlib import Path

import pygame

SYMBOLS_FILE = Path(__file__).resolve().parents[1] / "web" / "src" / "client" / "family-symbols.json"


@cache
def _symbols() -> dict:
    return json.loads(SYMBOLS_FILE.read_text(encoding="utf8"))


def family_svg(key: str) -> str:
    """The icon of a family as an SVG picture: a rounded square of its colour with the
    symbol drawn on it in white."""
    symbols = _symbols()
    parts = []
    for d in symbols["drawings"].get(key, []):
        if d.startswith("s:"):   # a line
            parts.append(f'<path d="{d[2:]}" fill="none" stroke="white" stroke-width="2" '
                         'stroke-linecap="round" stroke-linejoin="round"/>')
        else:                    # a filled shape
            parts.append(f'<path d="{d}" fill="white"/>')
    color = symbols["colors"].get(key, "#777777")
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="-2 -2 28 28">'
            f'<rect x="-2" y="-2" width="28" height="28" rx="6" fill="{color}"/>'
            + "".join(parts) + "</svg>")


@cache
def family_icon(key: str, size: int) -> pygame.Surface:
    """The icon of a family, size x size pixels (drawn once per size, then reused)."""
    picture = io.BytesIO(family_svg(key).encode())
    return pygame.image.load_sized_svg(picture, (size, size)).convert_alpha()
