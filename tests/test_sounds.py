"""The window's music (sounds.py Sounds.music)."""

from pathlib import Path


def test_a_game_plays_a_random_track_of_assets_music(tmp_path, monkeypatch):
    """music(True) once per game: a track chosen at random, repeating; music(False): it
    fades out. The same answer twice does nothing (it is called every frame)."""
    from origami_rl import sounds as sounds_module
    for name in ("a.mp3", "b.ogg", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(sounds_module, "MUSIC_DIR", tmp_path)
    calls = []
    busy = [True]
    class Player:
        get_busy = staticmethod(lambda: busy[0])
        load = staticmethod(lambda path: calls.append(("load", Path(path).name)))
        set_volume = staticmethod(lambda v: calls.append(("volume", v)))
        play = staticmethod(lambda loops=0, fade_ms=0: calls.append(("play", loops)))
        fadeout = staticmethod(lambda ms: calls.append(("fadeout", ms)))
    monkeypatch.setattr(sounds_module.pygame.mixer, "music", Player)
    player = sounds_module.Sounds.__new__(sounds_module.Sounds)
    player._music_on, player._tracks, player._track = False, [], 0
    for _ in range(3):
        player.music(True)                     # (every frame of the game)
    assert [c[0] for c in calls] == ["load", "volume", "play"]
    first = calls[0][1]
    assert first in ("a.mp3", "b.ogg") and calls[2] == ("play", 0)   # once, not repeating
    played = [first]
    for _ in range(3):                         # each track ends: the other one, in turn
        busy[0] = False
        player.music(True)
        busy[0] = True
        player.music(True)
        played.append([c[1] for c in calls if c[0] == "load"][-1])
    other = "b.ogg" if first == "a.mp3" else "a.mp3"
    assert played == [first, other, first, other]
    calls.clear()
    player.music(False)
    player.music(False)
    assert calls == [("fadeout", 1200)]


def test_the_switches_are_remembered(tmp_path):
    from origami_rl import prefs
    assert prefs.get("music") and prefs.get("animations")      # on, the first time
    assert prefs.toggle("animations") is False
    prefs._values = None                                        # (as a new window)
    assert prefs.get("animations") is False and prefs.get("music")


def test_animations_off_the_cards_are_simply_there():
    """No flights (nothing hidden, nothing to wait for) and the whole deal at once."""
    import pygame
    from origami_rl import prefs
    from origami_rl.gui_flights import Flights, Snapshot
    from origami_rl.gui_deal import Deal
    from origami_rl.engine.cards import build_deck
    prefs.toggle("animations")
    card = build_deck("sea_x1")[0]
    flights = Flights()
    before = Snapshot(deck=pygame.Rect(0, 0, 10, 10), discard=[], discard_rect=pygame.Rect(50, 0, 10, 10))
    after = Snapshot(deck=pygame.Rect(0, 0, 10, 10), discard=[card], discard_rect=pygame.Rect(50, 0, 10, 10))
    flights.update("game", before, 0)
    flights.update("game", after, 10)
    assert flights.active == [] and flights.free_at() == 0 and flights.hidden(10) == set()
    deal = Deal(None, 0, opening=([[card], [card, card]], 0))
    assert deal.dealt(0) == len(deal.order) == 3
