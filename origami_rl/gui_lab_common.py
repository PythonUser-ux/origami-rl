"""The Lab's shared pieces: its colours, layout, the choices of each setting, and small
helpers (labels, icons, text) used by the Lab screen and its parts (gui_lab*.py)."""

import functools
from dataclasses import fields, replace

import pygame

from origami_rl.engine.cards import FAMILY_KEYS, deck_contents
from origami_rl.agents.policy import layer_kind, layer_value, normalize
from origami_rl.i18n import get_language, set_language, t
from origami_rl.training.lab import (
    architecture, remembers, BASELINES, SPECIALISTS, START, Settings as TrainSettings,
    find_model,
)


# Colours: a dark, neutral "lab" look. The three series use the first three slots of
# the validated dark categorical palette (dataviz skill), in fixed order.
SURFACE = (25, 25, 25)         # #191919: the chart surface
PANEL = (34, 34, 34)
GRID = (52, 52, 52)            # recessive grid lines
TEXT = (239, 239, 239)         # #efefef
TEXT_2 = (156, 156, 156)       # #9c9c9c: secondary text
BLUE = (0x33, 0x8c, 0xed)      # slot 1: test vs random
ORANGE = (0xe7, 0x66, 0x24)    # slot 2: test vs greedy
AQUA = (0x00, 0xa8, 0x88)      # slot 3: practice games won
# slots 4-7: tests against saved AIs, in the order they were added to the test set
START_GREY = (205, 205, 205)   # test vs itself at the start of the session
SPECIALIST_RED = (0xff, 0x5c, 0x5c)   # a general AI's test vs the specialists
# (8: the tests can change when an AI is continued, so one chart may show more than 4 AIs)
AI_SLOTS = [(0xd2, 0x8e, 0x05), (0xe2, 0x4d, 0x8b), (0x0a, 0xac, 0x23), (0x98, 0x87, 0xef),
            (0xb4, 0xd2, 0x3c), (0x6e, 0xd2, 0xff), (0xf5, 0xa0, 0xdc), (0xc8, 0xa0, 0x6e)]
BUTTON = (48, 58, 78)
BUTTON_HOVER = (70, 90, 130)
BUTTON_ON = (40, 110, 80)
DANGER = (150, 50, 50)

# The values each setting can take (clicking - / + moves along the list).
CHOICES = {
    "updates": list(range(50, 1050, 50)),      # 50, 100 ... 1000
    "games_per_update": [4, 8, 16, 32, 64, 128, 256, 512],
    "learning_rate": [round(0.001 * i, 3) for i in range(1, 31)],   # 0.001, 0.002 ... 0.03
    "margin_bonus": [round(0.01 * i, 2) for i in range(11)],   # 0, 0.01, 0.02 ... 0.10
    "practice": ["random", "greedy", "self", "league"],
    "eval_every": list(range(5, 105, 5)),      # 5, 10 ... 100 updates
    "eval_games": list(range(20, 420, 20)),    # 20, 40 ... 400 games
    "seed": list(range(100)),
    "memory": [False, True],
    "lr_decay": [False, True],
    # in the "Learning rule" panel
    "algorithm": ["reinforce", "actor_critic", "ppo"],
    "normalise": [False, True],
    "entropy_bonus": [0.0, 0.001, 0.003, 0.01, 0.03],
    "past_versions": [False, True],
}
# The "Learning rule" panel: its knobs, in order (rate decay moved there too)
LEARNING_ROWS = ("algorithm", "normalise", "entropy_bonus", "past_versions", "lr_decay")
ROWS = [("updates", "lab_updates"), ("games_per_update", "lab_games"),
        ("learning_rate", "lab_rate"), ("learning", "lab_learning"),
        ("margin_bonus", "lab_margin"),
        ("practice", "lab_practice"), ("eval_every", "lab_eval_every"),
        ("eval_games", "lab_eval_games"), ("seed", "lab_seed"), ("network", "lab_network"),
        ("memory", "lab_memory")]
ROW_STEP = 48  # pixels between two settings rows
SERIES_LIMITS = {"series_n": (1, 9), "series_k": (1, 3), "series_m": (0, 10), "series_z": (2, 6),
                 "series_z_to": (2, 6),
                 "series_skip_f": (0, 95), "series_skip_c": (0, 95), "series_skip": (0, 95)}
SERIES_STEP = {"series_skip_f": 5, "series_skip_c": 5, "series_skip": 5}  # 0, 5 ... 95 %
RETEST_CHOICES = (20, 50, 100, 200, 500, 1000)  # games against each opponent
CHART = pygame.Rect(600, 41, 765, 405)  # the plot area (axes labels go around it)
# ...and its panel: from the top (the corner buttons are in the strip on its right), the
# title close to its top, room under the plot for the readout lines
CHART_PANEL = pygame.Rect(CHART.x - 45, 24, CHART.w + 70, 515)
def corner_x() -> int:
    """Where the Back, window and Refresh buttons stand (one column, right of the chart)."""
    return CHART_PANEL.right + 9


def set_lab_width(width: int) -> None:
    """A wider window: the Lab's canvas is `width` wide (1440 or more) and the extra
    room goes to the chart and the list of AIs under it (the left panel keeps its size)."""
    CHART.w = 765 + max(0, width - 1440)   # (changed in place: every file sees it)
    CHART_PANEL.w = CHART.w + 70


def wrap_text(text: str, font, width: int) -> list[str]:
    """The words of `text` in lines no wider than `width` pixels."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and font.size(trial)[0] > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])


def learning_summary(s) -> str:
    """The learning rule in a few words: "PPO · normalised · entropy 0.003 · ..."."""
    parts = [t("lab_algo_" + s.algorithm)]
    if s.normalise:
        parts.append(t("lab_sum_normalise"))
    if s.entropy_bonus:
        parts.append(t("lab_sum_entropy", value=f"{s.entropy_bonus:g}"))
    if s.past_versions:
        parts.append(t("lab_sum_past"))
    if s.lr_decay:
        parts.append(t("lab_sum_decay"))
    return "  ·  ".join(parts) + "   " + t("lab_learning_click")


def session_who(s: dict) -> str:
    """Who a training session practised against: "vs Series 1 #64 + past versions"."""
    who = t("lab_session_vs", name=practice_label(s.get("practice", "random")))
    return who + (" " + t("lab_session_past") if s.get("past_versions") else "")


def session_where(s: dict) -> str:
    """A general AI's session: the conditions its games were dealt from ("" if not one)."""
    pool = s.get("pool")
    if not pool:
        return ""
    if len(pool) == 1:
        variant, players = pool[0]
        return f"{describe_deck(variant)}, {players}p"
    return t("lab_session_pool", n=len(pool))


def session_label(s: dict) -> str:
    """One session, in the band above the chart: "vs Itself + past versions · PPO"
    (a general AI: also on which conditions)."""
    where = session_where(s)
    return (session_who(s) + "  ·  " + t("lab_algo_" + s.get("algorithm", "reinforce"))
            + ("  ·  " + where if where else ""))


def session_details(s: dict) -> str:
    """The same with more numbers, for the readout under the pointer."""
    rule = learning_summary(TrainSettings(**{
        k: s[k] for k in ("algorithm", "normalise", "entropy_bonus", "past_versions",
                          "lr_decay") if k in s})).rsplit("   ", 1)[0]
    where = session_where(s)
    return t("lab_hover_session", who=session_who(s), rule=rule,
             games=s.get("games_per_update", "?"), rate=s.get("learning_rate", "?")) + (
        "  ·  " + where if where else "")


def network_label(spec) -> str:
    """A short name for an architecture: its Dense sizes and how many layers in all.
    ("dense:128", "relu", "dense:128", "relu") -> "128-128 (4 layers)"."""
    layers = normalize(spec)
    dense = [str(int(layer_value(l))) for l in layers if layer_kind(l) == "dense"]
    return t("network_label", dense="-".join(dense) or "0", n=len(layers))


def describe_deck(variant: str) -> str:
    """'sea_x3' -> 'Sea x3'; 'families:sea=1,farm=2' -> 'Sea x1 + Farm x2'; else the size.
    Characters are shown on their own line, so they are left out here."""
    from origami_rl.engine.cards import without_objectives
    variant = without_objectives(variant).split("+chars:")[0]
    if variant.startswith("sea_x"):
        return f"{t('family_sea')} x{variant[5:]}"
    if variant.startswith("families:"):
        parts = [p.split("=") for p in variant[len("families:"):].split(",")]
        return " + ".join(f"{t('family_' + k)} x{n}" for k, n in parts)
    cards = sum(n for _, n in deck_contents(variant))
    families = sorted({c.family for c, n in deck_contents(variant) if n and c.family >= 0})
    names = ", ".join(t(f"family_{FAMILY_KEYS[f]}") for f in families)
    return f"{cards} cards ({names})"


def practice_label(value: str) -> str:
    """'random' -> 'Random'; 'ai:<id>' -> that AI's name (if it still exists)."""
    if value.startswith("ai:"):
        meta = find_model(value[3:])
        return meta["name"] if meta else t("lab_deleted_ai")
    return t(f"opponent_{value}")


def _in_english(method):
    """The Lab is always in English, whatever the game's language: its screen (and
    the texts its clicks and keys make) switch to English, then back."""
    @functools.wraps(method)
    def in_english(self, *args, **kwargs):
        current = get_language()
        set_language("en")
        try:
            return method(self, *args, **kwargs)
        finally:
            set_language(current)
    return in_english


def draw_clock_icon(surface, center) -> None:
    """A clock (the button that schedules a training for later)."""
    cx, cy = center
    pygame.draw.circle(surface, TEXT, (cx, cy), 13, 2)
    pygame.draw.line(surface, TEXT, (cx, cy), (cx, cy - 8), 2)
    pygame.draw.line(surface, TEXT, (cx, cy), (cx + 6, cy + 3), 2)


def opponent_label(kind: str) -> str:
    """The name of a test or practice opponent, for texts and the legend
    ("specialist:<id>": one specialist of the Specialists test, shown apart)."""
    if kind.startswith("specialist:"):
        return t("opponent_one_specialist", name=practice_label("ai:" + kind.split(":", 1)[1]))
    return practice_label(kind)


def series_colors(kinds) -> dict:
    """Colour per test opponent. It follows the opponent, never its position: Random is
    always blue and Greedy always orange; saved AIs take slots 4-7 in their order."""
    ais = [k for k in kinds if k.startswith(("ai:", "specialist:"))]
    fixed = {"random": BLUE, "greedy": ORANGE, START: START_GREY, SPECIALISTS: SPECIALIST_RED}
    return {k: fixed.get(k) or AI_SLOTS[ais.index(k) % len(AI_SLOTS)] for k in kinds}


def results_text(result: dict, margins: dict | None = None) -> str:
    """{"random": 0.93, "greedy": 0.4} -> "Random 93% / Greedy 40%"; with the margins
    too: "Random 93% (+8.2) / Greedy 40% (-1.5)"."""
    margins = margins or {}
    return " / ".join(f"{opponent_label(k)} {round(100 * v)}%"
                      + (f" ({margins[k]:+.1f})" if k in margins else "")
                      for k, v in result.items())


def nice_limit(value: float) -> float:
    """The smallest "round" number at least this big (for the margin chart's scale)."""
    for limit in (5, 10, 20, 30, 40, 60, 80, 100, 150, 200, 300, 500):
        if value <= limit:
            return limit
    return value


def settings_of(meta: dict, current: TrainSettings) -> TrainSettings:
    """The settings of a saved AI's last training ("Updates" stays yours: for Continue it
    means how many MORE)."""
    names = {f.name for f in fields(TrainSettings)} - {"updates"}
    old = {k: v for k, v in meta["settings"].items() if k in names}
    old["tests"] = tuple(old.get("tests", BASELINES))
    old["network"], old["memory"] = architecture(meta), remembers(meta)
    return replace(current, **old)


def draw_copy_icon(surface, center, color=TEXT) -> None:
    """The usual "copy" sign: two overlapping sheets."""
    cx, cy = center
    pygame.draw.rect(surface, color, (cx - 3, cy - 8, 11, 13), width=2, border_radius=2)
    front = pygame.Rect(cx - 8, cy - 4, 11, 13)
    pygame.draw.rect(surface, surface.get_at(center), front)   # hides the back sheet's corner
    pygame.draw.rect(surface, color, front, width=2, border_radius=2)


def draw_back_icon(surface, center, color=TEXT) -> None:
    """An arrow pointing left."""
    cx, cy = center
    pygame.draw.line(surface, color, (cx - 7, cy), (cx + 7, cy), 2)
    pygame.draw.line(surface, color, (cx - 7, cy), (cx - 2, cy - 5), 2)
    pygame.draw.line(surface, color, (cx - 7, cy), (cx - 2, cy + 5), 2)


def duration(seconds: float) -> str:
    """45 -> "45s", 754 -> "12m34s", 18835 -> "5h13m55s"."""
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h{seconds // 60 % 60:02d}m{seconds % 60:02d}s"
    return f"{seconds // 60}m{seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


CHOSEN_GREEN = (46, 140, 70)    # an on/off choice that is on (as on the start screen)
LEFT_OUT_RED = (150, 50, 45)    # ...or off

MODELS_SHOWN = 6   # saved AIs in sight at once; the mouse wheel shows the others
