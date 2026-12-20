"""Make the game's icon: the bee of the Ape card, cut out of its paper (no card around it).

    .venv/Scripts/python tools/make_icon.py

Reads the photo of the card (assets/source/retake/Ape.jpg, not in the repository) and
writes assets/icon/bee.png (the cut-out bee, transparent around it) and assets/icon/bee.ico
(the same at the sizes Windows uses: the taskbar, the shortcut, the window's corner).

How the bee is told apart from the paper, pixel by pixel (numbers from 0 to 255):
- its body: a strong colour (yellow, brown): the biggest minus the smallest of R, G, B > 45;
- its legs: dark (all of R, G, B under 128), but not its pinkish grey shadow;
- its wings: almost the paper's colour, only a little bluer (B above the average of R, G).
Then only the pieces touching the body are kept (the paper's specks are not), the small
holes are filled, and the edge is softened.
"""

from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets" / "source" / "retake" / "Ape.jpg"
OUT = ROOT / "assets" / "icon"
CROP = (160, 430, 510, 760)   # the bee in the photo (left, top, right, bottom)


def grow(mask: np.ndarray, steps: int) -> np.ndarray:
    """Each True pixel also makes its 8 neighbours True, `steps` times (dilation)."""
    for _ in range(steps):
        m = mask.copy()
        m[1:] |= mask[:-1]; m[:-1] |= mask[1:]; m[:, 1:] |= mask[:, :-1]; m[:, :-1] |= mask[:, 1:]
        m[1:, 1:] |= mask[:-1, :-1]; m[:-1, :-1] |= mask[1:, 1:]
        m[1:, :-1] |= mask[:-1, 1:]; m[:-1, 1:] |= mask[1:, :-1]
        mask = m
    return mask


def shrink(mask: np.ndarray, steps: int) -> np.ndarray:
    return ~grow(~mask, steps)


def pieces(mask: np.ndarray) -> np.ndarray:
    """A number for each connected piece of True pixels (0: not part of any)."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    h, w = mask.shape
    n = 0
    for y, x in zip(*np.nonzero(mask)):
        if labels[y, x]:
            continue
        n += 1
        labels[y, x] = n
        todo = deque([(y, x)])
        while todo:
            cy, cx = todo.popleft()
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = n
                    todo.append((ny, nx))
    return labels


# Where the wings are (in the crop): the paper is checked for "a little bluer" only there,
# because elsewhere the photo's grain makes blue-ish specks too
WING_AREAS = [
    [(28, 28), (78, 32), (148, 102), (152, 142), (40, 134), (22, 96)],             # the two on the left
    [(172, 138), (262, 148), (342, 184), (332, 212), (250, 232), (198, 218), (172, 176)],  # the right
]


def bee_mask(rgb: np.ndarray) -> np.ndarray:
    from PIL import ImageDraw
    strong = rgb.max(axis=2).astype(int) - rgb.min(axis=2).astype(int) > 45
    dark = rgb.max(axis=2) < 128
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    shadow = (r - b > 6) & (r - g > 8) & (rgb.max(axis=2) > 118) & ~strong   # pinkish grey
    body = shrink(grow((strong | dark) & ~shadow, 2), 2)
    # the body: only the pieces touching its biggest strong-coloured piece (not specks)
    labels, core = pieces(body), pieces(strong)
    biggest = np.argmax(np.bincount(core[core > 0]))
    body = np.isin(labels, list(set(np.unique(labels[grow(core == biggest, 3)])) - {0}))
    # the wings: a little bluer than the paper, smoothed, inside their areas
    soft = np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(2))).astype(int)
    blueness = soft[..., 2] - (soft[..., 0] + soft[..., 1]) / 2
    areas = Image.new("L", (rgb.shape[1], rgb.shape[0]), 0)
    for polygon in WING_AREAS:
        ImageDraw.Draw(areas).polygon(polygon, fill=255)
    wings = (blueness > 5.5) & (np.asarray(areas) > 0)
    wings = shrink(grow(wings, 3), 4)              # close the gaps, drop the specks
    labels = pieces(wings)
    sizes = np.bincount(labels.ravel())
    wings = np.isin(labels, [i for i in range(1, len(sizes)) if sizes[i] > 400])
    # smooth outlines: blur the shape and keep what is more than half inside
    wings = np.asarray(Image.fromarray((wings * 255).astype(np.uint8))
                       .filter(ImageFilter.GaussianBlur(4))) > 120
    mask = body | wings
    # fill the holes: whatever is not reachable from the border is inside the bee
    outside = pieces(~mask)
    border = set(np.unique(np.concatenate([outside[0], outside[-1], outside[:, 0], outside[:, -1]]))) - {0}
    return mask | ~np.isin(outside, list(border))


def main() -> None:
    photo = Image.open(SOURCE).convert("RGB").crop(CROP)
    rgb = np.asarray(photo)
    mask = bee_mask(rgb)
    alpha = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    bee = photo.convert("RGBA")
    bee.putalpha(alpha)
    bee = bee.crop(bee.getbbox())                     # no empty border
    side = max(bee.size) + 8                          # a square, the bee in the middle
    icon = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    icon.paste(bee, ((side - bee.width) // 2, (side - bee.height) // 2), bee)
    OUT.mkdir(parents=True, exist_ok=True)
    icon.save(OUT / "bee.png")
    icon.save(OUT / "bee.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("wrote", OUT / "bee.png", "and", OUT / "bee.ico", icon.size)


if __name__ == "__main__":
    main()
