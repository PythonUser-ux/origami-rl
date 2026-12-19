"""The window's on/off switches that stay set from one game to the next, and after the
window is closed: music, animations. Kept in origami/.window_prefs.json.

    from origami_rl import prefs
    if prefs.get("animations"): ...
    prefs.toggle("music")          # switches it and saves the file
"""

import json
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / ".window_prefs.json"
DEFAULTS = {"music": True, "animations": True}

_values: dict | None = None     # (read from FILE the first time they are needed)


def _load() -> dict:
    global _values
    if _values is None:
        _values = dict(DEFAULTS)
        try:
            saved = json.loads(FILE.read_text())
            _values.update({k: bool(v) for k, v in saved.items() if k in DEFAULTS})
        except (OSError, ValueError, AttributeError):
            pass   # no file yet, or a broken one: the defaults
    return _values


def get(key: str) -> bool:
    return _load()[key]


def toggle(key: str) -> bool:
    """Switch it (on <-> off), save, and return the new value."""
    values = _load()
    values[key] = not values[key]
    try:
        FILE.write_text(json.dumps(values))
    except OSError:
        pass   # not being able to remember it must not stop the game
    return values[key]
