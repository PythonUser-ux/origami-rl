"""Small flags for the language menu, drawn with shapes (pictures of flags as emoji do not
show on Windows: they come out as the letters "GB", "IT").

    draw_flag(surface, "en", pygame.Rect(10, 10, 30, 18))
"""

import pygame

LANGUAGE_NAMES = {"en": "English", "it": "Italiano"}


def draw_flag(surface: pygame.Surface, language: str, rect: pygame.Rect) -> None:
    """The flag of a language ("en": the United Kingdom's, "it": Italy's) filling rect."""
    clip = surface.get_clip()
    surface.set_clip(rect)                 # (the diagonals must not go past the edges)
    if language == "it":
        third = rect.w / 3
        for i, colour in enumerate([(0, 146, 70), (244, 245, 240), (206, 43, 55)]):
            pygame.draw.rect(surface, colour, (round(rect.x + i * third), rect.y,
                                               round(third) + 1, rect.h))
    else:
        _union_jack(surface, rect)
    surface.set_clip(clip)
    pygame.draw.rect(surface, (0, 0, 0), rect, width=1)    # a thin edge, on any background


def _union_jack(surface: pygame.Surface, rect: pygame.Rect) -> None:
    blue, white, red = (1, 33, 105), (255, 255, 255), (200, 16, 46)
    surface.fill(blue, rect)
    h = rect.h
    corners = [(rect.topleft, rect.bottomright), (rect.bottomleft, rect.topright)]
    for a, b in corners:                   # the white X, then the red X inside it
        pygame.draw.line(surface, white, a, b, max(2, round(h / 5)))
    for a, b in corners:
        pygame.draw.line(surface, red, a, b, max(1, round(h / 15)))
    band, stripe = max(3, round(h / 3)), max(2, round(h / 5))   # the white +, the red +
    pygame.draw.rect(surface, white, (rect.x, rect.centery - band // 2, rect.w, band))
    pygame.draw.rect(surface, white, (rect.centerx - band // 2, rect.y, band, rect.h))
    pygame.draw.rect(surface, red, (rect.x, rect.centery - stripe // 2, rect.w, stripe))
    pygame.draw.rect(surface, red, (rect.centerx - stripe // 2, rect.y, stripe, rect.h))
