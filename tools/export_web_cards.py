"""Copy card pictures to the web version: assets/cards/<Name>.png ->
frontend/origami/cards/<Name>.jpg (200 x 280, for the table) and
frontend/origami/cards/large/<Name>.jpg (250 x 350, for zooming).

JPEG has no transparency, so the rounded corners are filled with white (the page
rounds the corners itself).

Run from the origami folder:   python -m tools.export_web_cards [Name ...]
(no names = every card)
"""

import sys
from pathlib import Path

import pygame

CARDS = Path("assets/cards")
WEB = Path(__file__).resolve().parents[2] / "frontend" / "origami" / "cards"
SIZES = {WEB: (200, 280), WEB / "large": (250, 350)}
PAPER = (253, 252, 248)


def export(name: str) -> None:
    picture = pygame.image.load(CARDS / f"{name}.png")
    flat = pygame.Surface(picture.get_size())
    flat.fill(PAPER)
    flat.blit(picture, (0, 0))
    for folder, size in SIZES.items():
        folder.mkdir(parents=True, exist_ok=True)
        pygame.image.save(pygame.transform.smoothscale(flat, size), folder / f"{name}.jpg")
    print(f"exported {name}")


def main(names=None) -> None:
    pygame.init()
    for name in names or sorted(p.stem for p in CARDS.glob("*.png")):
        export(name)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
