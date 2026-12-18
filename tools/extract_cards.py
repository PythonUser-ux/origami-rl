"""Cut every card out of the family photos: straight, clean, with rounded corners.

Run once from the project folder:   python -m tools.extract_cards
Cards photographed one at a time:   python -m tools.extract_cards --retake [Name ...]
Input:  assets/source/<family>.jpg   (one photo per family, see PHOTOS)
Output: assets/cards/<Name>.png      (upright cards, transparent corners)

How it works, for each card:
  1. Look inside a rough box around the card (PHOTOS below).
  2. Find the card's pixels: the cards are light, the table is dark green.
     First an "opening" (shrink the light area a few pixels, then grow it back)
     cuts thin light bridges: table streaks, or a neighbouring card that touches.
     Then, starting from the middle of the box, grow a region over light pixels
     only, so light areas that don't touch the card are ignored.
  3. Find the card's 4 corners: the region's most extreme points along the diagonals.
  4. "Straighten" the card: map those 4 corners onto a perfect rectangle
     (a perspective transform, the same maths as a phone's document scanner).
  5. Cut a few pixels off every edge and make the corners round and transparent,
     so no table can show.
  6. Make it crisper: stretch the contrast (darkest ink -> black, paper -> white)
     and "sharpen" (an unsharp mask: exaggerate the difference between each pixel
     and a blurred copy, which makes edges and text stand out). This cannot add
     detail the photo does not have; a sharper photo is the real fix.
"""

from pathlib import Path

import numpy as np
import pygame

SOURCE = Path("assets/source")
OUT = Path("assets/cards")
CARD_SIZE = (250, 350)   # width, height of every output card (real cards are 63 x 88 mm)
LIGHT = 135              # brightness (0-255) above which a pixel may belong to a card
# The newer photos have darker coloured strips along the card edge: a lower threshold.
LIGHT_FOR = {"farm.jpg": 105, "sky.jpg": 105, "lawn.jpg": 105, "dinosaurs.jpg": 105,
             "exotic.jpg": 105, "legendary.jpg": 105, "savannah.jpg": 105, "polar.jpg": 105,
             "characters_1.jpg": 105, "characters_2.jpg": 105, "characters_3.jpg": 105}
# Single cards whose bottom text sits on a darker grey scroll: with the photo's threshold
# that scroll looked like table, so the card was cut too short. A lower threshold keeps it.
LIGHT_CARD = {"Geisha rosso": 90, "Lottatore di sumo rosso": 90, "Pescatore rosso": 90,
              "Monaco rosso": 75, "Nobile rosso": 75, "Tricheco": 75, "Velociraptor": 75}
MARGIN = 4               # pixels cut off every edge after straightening
CORNER_RADIUS = 14       # roundness of the corners, in output pixels

OPENING = 4              # pixels: light bridges thinner than about twice this are cut

# For each photo: are the cards lying sideways (top edge on the RIGHT)? And a rough box
# around each card: (left, top, width, height), in pixels. A box only has to contain
# the whole card and not much of the neighbouring cards.
PHOTOS = {
    "sea_family_photo.jpg": (True, {
        "Conchiglia": (4, 228, 310, 214), "Pesciolino": (6, 438, 310, 208),
        "Balena": (6, 644, 310, 206), "Razza": (10, 842, 310, 208),
        "Calamaro": (312, 244, 282, 202), "Squalo": (314, 450, 280, 200),
        "Granchio": (316, 642, 278, 202), "Delfino": (316, 822, 278, 192),
    }),
    "farm.jpg": (True, {
        "Procione": (0, 295, 296, 200), "Gatto": (298, 320, 285, 192),
        "Maiale": (0, 499, 296, 190), "Cane": (298, 517, 285, 180),
        "Pecora": (0, 693, 300, 193), "Coniglio": (298, 702, 285, 185),
        "Volpe": (0, 889, 300, 200),
    }),
    "sky.jpg": (True, {
        "Pulcino": (0, 245, 305, 200), "Avvoltoio": (303, 255, 288, 193),
        "Gazza": (0, 447, 305, 195), "Colomba": (305, 450, 286, 195),
        "Pappagallo": (0, 643, 306, 197), "Gallina": (306, 645, 285, 187),
        "Aquila": (0, 841, 308, 205), "Gufo": (306, 833, 285, 192),
    }),
    "lawn.jpg": (True, {
        "Farfalla": (10, 270, 300, 205), "Mosca": (312, 290, 279, 197),
        "Formica": (10, 477, 300, 190), "Ape": (312, 488, 279, 190),
        "Grillo": (10, 670, 300, 203), "Ragno": (312, 678, 279, 192),
        "Bruco": (10, 875, 310, 210),
    }),
    "dinosaurs.jpg": (True, {
        "Velociraptor": (5, 280, 312, 215), "Mesosauro": (306, 305, 285, 190),
        "Triceratopo": (15, 485, 292, 186), "Pterodattilo": (306, 495, 285, 170),
        "Stegosauro": (15, 671, 292, 184), "Brontosauro": (306, 666, 285, 182),
        "Tirannosauro": (15, 856, 300, 200),
    }),
    "exotic.jpg": (True, {
        "Piranha": (20, 250, 305, 205), "Bradipo": (327, 268, 264, 192),
        "Ara": (20, 457, 305, 192), "Caimano": (325, 462, 266, 188),
        "Formichiere": (10, 651, 302, 190), "Rana dorata": (313, 650, 278, 190),
        "Anaconda": (0, 841, 300, 200),
    }),
    "legendary.jpg": (True, {
        "Drago": (0, 250, 304, 200), "Fenice": (305, 285, 286, 200),
        "Oni": (0, 455, 304, 200), "Volpe a nove code": (305, 487, 286, 185),
        "Spettro": (0, 657, 304, 200), "Unicorno": (305, 673, 286, 183),
        "Leprecauno": (0, 862, 304, 210), "Kappa": (305, 858, 286, 195),
    }),
    "savannah.jpg": (False, {
        "Serpente": (290, 0, 185, 275), "Ghepardo": (477, 0, 183, 275),
        "Zebra": (662, 0, 190, 280), "Rinoceronte": (855, 0, 190, 280),
        "Gorilla": (250, 280, 222, 311), "Elefante": (470, 280, 190, 311),
        "Scimmia": (665, 285, 190, 306), "Leone": (860, 285, 215, 306),
    }),
    "polar.jpg": (False, {
        "Renna": (290, 0, 195, 285), "Pinguino": (486, 0, 188, 285),
        "Orso polare": (676, 0, 186, 285), "Volpe artica": (862, 10, 190, 290),
        "Lupo bianco": (270, 283, 210, 308), "Tricheco": (468, 278, 208, 323),
        "Lepre artica": (666, 293, 192, 298), "Foca": (860, 298, 195, 293),
    }),

    # Characters: "<name> giallo" has the yellow brush stroke, "<name> rosso" the red one
    "characters_1.jpg": (True, {
        "Ninja giallo": (18, 262, 292, 192), "Attore rosso": (312, 285, 270, 185),
        "Attore giallo": (15, 455, 292, 190), "Geisha giallo": (314, 470, 270, 180),
        "Monaco rosso": (2, 645, 315, 210), "Monaco giallo": (314, 655, 270, 180),
        "Ninja rosso": (10, 848, 295, 200), "Geisha rosso": (302, 830, 292, 205),
    }),
    "characters_2.jpg": (True, {
        "Nobile rosso": (2, 365, 320, 215), "Lottatore di sumo giallo": (310, 385, 275, 190),
        "Musicista giallo": (15, 565, 300, 190), "Nobile giallo": (310, 568, 275, 185),
        "Pescatore rosso": (0, 745, 320, 215), "Lottatore di sumo rosso": (295, 745, 300, 210),
    }),
    "characters_3.jpg": (True, {
        "Samurai giallo": (5, 380, 298, 190), "Mercante giallo": (300, 385, 270, 185),
        "Pescatore giallo": (5, 567, 298, 195), "Mercante rosso": (300, 572, 270, 180),
        "Samurai rosso": (5, 757, 298, 210), "Musicista rosso": (300, 750, 275, 190),
    }),}


def _shift_all(mask: np.ndarray, combine) -> np.ndarray:
    """Combine each pixel with its 4 neighbours (AND = shrink, OR = grow)."""
    out = mask.copy()
    out[1:, :] = combine(out[1:, :], mask[:-1, :])
    out[:-1, :] = combine(out[:-1, :], mask[1:, :])
    out[:, 1:] = combine(out[:, 1:], mask[:, :-1])
    out[:, :-1] = combine(out[:, :-1], mask[:, 1:])
    return out


def opening(light: np.ndarray, steps: int) -> np.ndarray:
    """Shrink the light area `steps` pixels, then grow it back (but never beyond the
    original light pixels). Anything thinner than about 2 x steps disappears."""
    mask = light
    for _ in range(steps):
        mask = _shift_all(mask, np.logical_and)
    for _ in range(steps):
        mask = _shift_all(mask, np.logical_or) & light
    return mask


def closing(mask: np.ndarray, steps: int) -> np.ndarray:
    """The opposite of opening: grow the area `steps` pixels, then shrink it back. Gaps
    thinner than about 2 x steps are filled (a dark printed line across the card), and
    the outer edges come back where they were."""
    for _ in range(steps):
        mask = _shift_all(mask, np.logical_or)
    for _ in range(steps):
        mask = _shift_all(mask, np.logical_and)
    return mask


CLOSING = 5   # pixels: dark lines inside the card thinner than about twice this are filled


def card_region(light: np.ndarray) -> np.ndarray:
    """The light pixels connected to the middle of the box (grown step by step).

    It starts from every light pixel in the central part of the box (which is surely
    card), not one single point: the very middle might be a dark picture."""
    region = np.zeros_like(light)
    w, h = light.shape
    inner = (slice(w // 4, 3 * w // 4), slice(h // 4, 3 * h // 4))
    region[inner] = light[inner]
    while True:
        grown = region.copy()  # each step: also take the light neighbours of the region
        grown[1:, :] |= region[:-1, :]
        grown[:-1, :] |= region[1:, :]
        grown[:, 1:] |= region[:, :-1]
        grown[:, :-1] |= region[:, 1:]
        grown &= light
        if (grown == region).all():
            return region
        region = grown


def corners(region: np.ndarray) -> np.ndarray:
    """The 4 corners as (x, y), ordered as they appear in the photo:
    top-left, top-right, bottom-right, bottom-left."""
    xs, ys = np.nonzero(region)
    return np.array([
        (xs[np.argmin(xs + ys)], ys[np.argmin(xs + ys)]),   # top-left: smallest x + y
        (xs[np.argmax(xs - ys)], ys[np.argmax(xs - ys)]),   # top-right: biggest x - y
        (xs[np.argmax(xs + ys)], ys[np.argmax(xs + ys)]),   # bottom-right: biggest x + y
        (xs[np.argmin(xs - ys)], ys[np.argmin(xs - ys)]),   # bottom-left: smallest x - y
    ], dtype=float)


# --- Better corners: fit each side with a straight line -------------------------------
# corners() above takes the most extreme pixel towards each diagonal. Real cards have
# ROUNDED corners, so that pixel lies inside the true corner and the card comes out a
# little too small on every side. Here each side gets a straight line, fitted through the
# middle 60% of that side only (away from the round corners); two neighbouring lines
# meet at the true, sharp corner.

def table_colour(photo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The table's typical colour and how much it varies, from the photo's border (the
    marble all round the cards). The median: a few light veins or a card do not count."""
    border = np.concatenate([photo[:8].reshape(-1, 3), photo[-8:].reshape(-1, 3),
                             photo[:, :8].reshape(-1, 3), photo[:, -8:].reshape(-1, 3)])
    colour = np.median(border, axis=0)
    return colour, np.median(np.abs(border - colour), axis=0) + 1


# Cards cut the older way (light pixels, extreme corners): in their family photo the
# coloured strip touches the neighbouring card, and the fitted sides lost it.
OLD_WAY = {"Conchiglia", "Granchio", "Razza"}
# Cards whose corners are given by hand (photo pixels: top-left, top-right, bottom-right,
# bottom-left as they appear in the photo), measured on the photo: the card touches the
# photo's edge or its neighbours, and no way of finding it gets every side right.
MANUAL_CORNERS = {
    "Lepre artica": [(668, 296), (855, 295), (857, 590), (667, 590)],    # polar.jpg
    "Attore giallo": [(20, 460), (305, 458), (306, 643), (20, 645)],     # characters_1.jpg
}

TABLE_DISTANCE = 6   # a pixel this many "typical variations" away from the table: card...
TABLE_MAX = 80       # ...but never needing more than this (0-255): a marble with bright
                     # veins varies a lot, and pale card areas (a grey shadow) would be lost


def not_table(pixels: np.ndarray, table) -> np.ndarray:
    """Every pixel clearly unlike the table: light paper, but also the dark coloured
    strips and scrolls a brightness threshold would mistake for table."""
    colour, spread = table
    return (np.abs(pixels - colour) > np.minimum(TABLE_DISTANCE * spread, TABLE_MAX)).any(axis=2)


def _side_points(region: np.ndarray) -> dict:
    """The region's edge on each side, from the middle 60% of that side."""
    xs, ys = np.nonzero(region)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    points = {"top": [], "bottom": [], "left": [], "right": []}
    for x in range(int(x0 + 0.2 * (x1 - x0)), int(x0 + 0.8 * (x1 - x0))):
        column = np.nonzero(region[x])[0]
        if len(column):
            points["top"].append((x, column.min()))
            points["bottom"].append((x, column.max()))
    for y in range(int(y0 + 0.2 * (y1 - y0)), int(y0 + 0.8 * (y1 - y0))):
        row = np.nonzero(region[:, y])[0]
        if len(row):
            points["left"].append((row.min(), y))
            points["right"].append((row.max(), y))
    return {side: np.array(p, dtype=float) for side, p in points.items()}


def _fit_line(points: np.ndarray, horizontal: bool) -> tuple[float, float]:
    """A straight line through the points: y = a x + b for the top and bottom, x = a y + b
    for the sides. Points far from it (a notch, a bump) are dropped and it is fitted again."""
    u, v = (points[:, 0], points[:, 1]) if horizontal else (points[:, 1], points[:, 0])
    keep = np.ones(len(u), dtype=bool)
    for _ in range(3):
        a, b = np.polyfit(u[keep], v[keep], 1)    # least squares: the best straight line
        error = np.abs(v - (a * u + b))
        keep = error < max(2.0, 2.5 * np.median(error[keep]))
    return a, b


def fitted_corners(region: np.ndarray) -> np.ndarray:
    """The 4 true corners (top-left, top-right, bottom-right, bottom-left) where the
    fitted sides meet. Falls back on corners() if a side has too few points."""
    points = _side_points(region)
    if min(len(p) for p in points.values()) < 20:
        return corners(region)
    top, bottom = _fit_line(points["top"], True), _fit_line(points["bottom"], True)
    left, right = _fit_line(points["left"], False), _fit_line(points["right"], False)

    def meet(h, v):   # where y = h0 x + h1 crosses x = v0 y + v1
        y = (h[0] * v[1] + h[1]) / (1 - h[0] * v[0])
        return (v[0] * y + v[1], y)
    return np.array([meet(top, left), meet(top, right), meet(bottom, right),
                     meet(bottom, left)], dtype=float)


def card_shaped(quad: np.ndarray) -> bool:
    """About 1.4 times as long as wide (standing up, or lying sideways)."""
    ratio = card_ratio(quad)
    return 1.2 < max(ratio, 1 / ratio) < 1.7


def find_quad(pixels: np.ndarray, light: int, table=None) -> np.ndarray:
    """The card's 4 corners in these pixels. With the table's colour: the new way
    (anything unlike the table, sides fitted with lines); but if that finds nothing, or
    nearly everything (the border was not table: the card fills the photo), or it is
    not a card's shape, the older way (light pixels, extreme corners)."""
    if table is not None:
        region = card_region(opening(closing(not_table(pixels, table), CLOSING), OPENING))
        share = region.sum() / region.size
        # touching the box's edge: it ran into the neighbouring cards (family photos)
        touches = region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any()
        if 0.1 < share < 0.9 and not touches:
            quad = fitted_corners(region)
            if card_shaped(quad):
                return quad
    region = card_region(opening(pixels.mean(axis=2) > light, OPENING))
    quad = fitted_corners(region)                 # light pixels, but the sides fitted
    return quad if card_shaped(quad) else corners(region)


def perspective(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The 3x3 matrix that moves the 4 points dst onto the 4 points src."""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(dst, src):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); rhs.append(u)
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y]); rhs.append(v)
    h = np.linalg.solve(np.array(rows), np.array(rhs))
    return np.append(h, 1).reshape(3, 3)


def straighten(photo: np.ndarray, quad: np.ndarray, sideways: bool) -> np.ndarray:
    """Copy the card inside quad (4 photo points) into an upright CARD_SIZE image."""
    w, h = CARD_SIZE
    tl, tr, br, bl = quad
    # In most photos the cards lie sideways with their top edge on the RIGHT, so the
    # card's top-left corner is the photo's top-right corner, and so on round.
    card_corners = np.array([tr, br, bl, tl]) if sideways else np.array([tl, tr, br, bl])
    m = MARGIN
    target = np.array([(-m, -m), (w - 1 + m, -m), (w - 1 + m, h - 1 + m), (-m, h - 1 + m)],
                      dtype=float)
    matrix = perspective(card_corners, target)
    # For every output pixel, find where it comes from in the photo (bilinear blend).
    x, y = np.meshgrid(np.arange(w), np.arange(h), indexing="ij")
    p = matrix @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    px, py = p[0] / p[2], p[1] / p[2]
    x0 = np.clip(np.floor(px).astype(int), 0, photo.shape[0] - 2)
    y0 = np.clip(np.floor(py).astype(int), 0, photo.shape[1] - 2)
    fx, fy = (px - x0)[:, None], (py - y0)[:, None]
    out = (photo[x0, y0] * (1 - fx) * (1 - fy) + photo[x0 + 1, y0] * fx * (1 - fy)
           + photo[x0, y0 + 1] * (1 - fx) * fy + photo[x0 + 1, y0 + 1] * fx * fy)
    return out.reshape(w, h, 3)


SHARPEN = 1.2    # how strongly edges are exaggerated (0 = off)


def blur(image: np.ndarray) -> np.ndarray:
    """A soft blur: average each pixel with its neighbours (weights 1 4 6 4 1), twice."""
    kernel = np.array([1, 4, 6, 4, 1], dtype=float) / 16
    out = image
    for _ in range(2):
        for axis in (0, 1):  # first along x, then along y
            out = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"),
                                      axis, out)
    return out


def enhance(card: np.ndarray) -> np.ndarray:
    """Stretch the contrast, then sharpen (see step 6 above). Values stay 0..255."""
    brightness = card.mean(axis=2)
    low, high = np.percentile(brightness, 1), np.percentile(brightness, 99.5)
    card = (card - low) * 255 / max(high - low, 1)          # contrast stretch
    blurred = np.stack([blur(card[:, :, c]) for c in range(3)], axis=2)
    card = card + SHARPEN * (card - blurred)                 # unsharp mask
    return np.clip(card, 0, 255)


def rounded_alpha() -> np.ndarray:
    """255 inside the card, 0 outside its rounded corners (soft 1-pixel edge)."""
    w, h, r = *CARD_SIZE, CORNER_RADIUS
    x, y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5, indexing="ij")
    dx = np.maximum(0, np.maximum(r - x, x - (w - r)))   # distance into a corner area
    dy = np.maximum(0, np.maximum(r - y, y - (h - r)))
    outside = np.hypot(dx, dy) - r                        # > 0 means outside the curve
    return (np.clip(0.5 - outside, 0, 1) * 255).astype(np.uint8)


def main(only=None, names=None) -> None:
    """Cut every card (or only the photos named in `only`, or only the cards named in `names`)."""
    pygame.init()
    OUT.mkdir(parents=True, exist_ok=True)
    alpha = rounded_alpha()
    for file, (sideways, boxes) in PHOTOS.items():
        if only and file not in only:
            continue
        photo = pygame.surfarray.array3d(pygame.image.load(SOURCE / file)).astype(float)
        table = table_colour(photo)
        for name, box in boxes.items():
            if names and name not in names:
                continue
            save_card(photo, name, box, sideways, alpha,
                      LIGHT_CARD.get(name, LIGHT_FOR.get(file, LIGHT)), table=table)


def bottom_from_top(quad: np.ndarray, ratio: float) -> np.ndarray:
    """Rebuild the two bottom corners from the top edge: for a card whose bottom corners
    are too dark to be found (red brush strokes). Down = the top edge turned a quarter
    turn (photo y grows downwards), `ratio` times as long: the card's height / width as
    it looks in these photos (phone pictures may be squashed, so it is measured on the
    other cards of the same batch, not taken from the real card)."""
    tl, tr = quad[0], quad[1]
    along = tr - tl
    down = np.array([-along[1], along[0]]) * ratio
    return np.array([tl, tr, tr + down, tl + down])


def card_ratio(quad: np.ndarray) -> float:
    """Height / width of a found card: the mean of its two sides over its two ends."""
    tl, tr, br, bl = quad
    sides = np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)
    ends = np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)
    return sides / ends


def save_card(photo, name, box, sideways, alpha, light=LIGHT, from_top=None, table=None):
    """Find one card inside its box, straighten it, clean it, save it. Returns the 4
    corners found. from_top: a height / width ratio = only trust the top edge (see
    bottom_from_top). table: the table's colour (table_colour): then "card" is anything
    unlike the table and the sides are fitted with straight lines (fitted_corners);
    without, the older way (light pixels, extreme corners)."""
    left, top, width, height = box
    width = min(width, photo.shape[0] - left)    # boxes may reach past the photo's edge
    height = min(height, photo.shape[1] - top)
    pixels_in_box = photo[left:left + width, top:top + height]
    if name in MANUAL_CORNERS:                    # (already in photo coordinates)
        quad = np.array(MANUAL_CORNERS[name], dtype=float)
    else:
        if name in OLD_WAY:
            quad = corners(card_region(opening(pixels_in_box.mean(axis=2) > light, OPENING)))
        else:
            quad = find_quad(pixels_in_box, light, table)
        quad = quad + (left, top)                 # back to photo coordinates
    if from_top:
        quad = bottom_from_top(quad, from_top)
    pixels = enhance(straighten(photo, quad, sideways))
    card = pygame.Surface(CARD_SIZE, pygame.SRCALPHA)
    pygame.surfarray.blit_array(card, pixels.astype(np.uint8))
    pygame.surfarray.pixels_alpha(card)[:] = alpha
    pygame.image.save(card, OUT / f"{name}.png")
    print(f"saved {OUT / name}.png   corners {quad.astype(int).tolist()}")
    return quad

RETAKE = SOURCE / "retake"   # one photo per card, named after it: retake/Gatto.jpg
RETAKE_LIGHT = 135           # the green marble is dark, the card is light
# The red Characters have dark red brush strokes on their bottom corners, which look like
# table: the card would be cut short. Their bottom corners come from the top edge instead.
RETAKE_FROM_TOP = {"Lottatore di sumo rosso", "Nobile rosso", "Pescatore rosso",
                   "Attore rosso", "Samurai rosso", "Mercante rosso"}


def retake(names=None) -> None:
    """Cut the cards photographed one at a time (assets/source/retake/<Name>.jpg).
    The card may lie sideways with its top edge on the LEFT (a landscape photo): it is
    turned upright first. The whole photo is the box to look in."""
    pygame.init()
    OUT.mkdir(parents=True, exist_ok=True)
    alpha = rounded_alpha()
    def load(path):
        image = pygame.image.load(path)
        if image.get_width() > image.get_height():          # sideways: turn it clockwise
            image = pygame.transform.rotate(image, -90)
        return pygame.surfarray.array3d(image).astype(float)

    paths = sorted(RETAKE.glob("*.jpg"))
    ratios = []   # how tall the cards look in these photos (for the red Characters)
    for path in paths:
        if path.stem in RETAKE_FROM_TOP:
            continue
        photo = load(path)
        box = (0, 0, photo.shape[0], photo.shape[1])
        if names and path.stem not in names:   # not re-cut: only measured
            ratios.append(card_ratio(find_quad(photo, RETAKE_LIGHT, table_colour(photo))))
            continue
        ratios.append(card_ratio(save_card(photo, path.stem, box, False, alpha, RETAKE_LIGHT,
                                           table=table_colour(photo))))
    ratio = float(np.median(ratios)) if ratios else CARD_SIZE[1] / CARD_SIZE[0]
    for path in paths:
        if path.stem in RETAKE_FROM_TOP and (not names or path.stem in names):
            photo = load(path)
            box = (0, 0, photo.shape[0], photo.shape[1])
            save_card(photo, path.stem, box, False, alpha, RETAKE_LIGHT, from_top=ratio,
                      table=table_colour(photo))


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--retake"]:   # python -m tools.extract_cards --retake [Name ...]
        retake(sys.argv[2:] or None)
    else:
        main()
