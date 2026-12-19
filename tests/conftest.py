"""Shared test settings.

Training normally plays its games on every processor core at once (one process per
core, see origami_rl/training/parallel.py). Starting those processes takes a few
seconds, which is too slow for many tiny test trainings, so the tests use a single
process unless a test asks for more (test_lab.py checks that more workers give
exactly the same result).
"""

import os

os.environ.setdefault("ORIGAMI_WORKERS", "1")

import pytest


@pytest.fixture(autouse=True)
def _own_window_prefs(tmp_path, monkeypatch):
    """Each test has its own music/animations switches (both on), never your saved ones
    (origami/.window_prefs.json)."""
    from origami_rl import prefs
    monkeypatch.setattr(prefs, "FILE", tmp_path / "window_prefs.json")
    monkeypatch.setattr(prefs, "_values", None)
