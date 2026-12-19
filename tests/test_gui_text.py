"""The window's text box (gui_text.TextField): chat, nickname, players' names."""

import pygame

from origami_rl import gui_text
from origami_rl.gui_text import TextField


def key(k, mod=0, unicode=""):
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=mod, unicode=unicode)


def typed(s):
    return pygame.event.Event(pygame.TEXTINPUT, text=s)


def test_typing_goes_where_the_cursor_is():
    field = TextField("ciao tutti")
    field.handle(key(pygame.K_HOME))
    for _ in range(4):
        field.handle(key(pygame.K_RIGHT))
    field.handle(typed(" a"))
    assert field.text == "ciao a tutti" and field.caret == 6
    field.handle(key(pygame.K_END))
    field.handle(key(pygame.K_BACKSPACE, mod=pygame.KMOD_CTRL))       # a whole word
    assert field.text == "ciao a "
    assert field.handle(key(pygame.K_RETURN)) == "enter"
    assert field.handle(key(pygame.K_ESCAPE)) == "escape"
    assert field.handle(key(pygame.K_m, unicode="m")) is True   # (no shortcut while typing)
    assert field.handle(key(pygame.K_F11)) is False             # (F11 still works)


def test_holding_backspace_keeps_deleting_faster_and_faster(monkeypatch):
    pygame.init()
    field = TextField("x" * 100)
    monkeypatch.setattr(pygame.key, "get_pressed", lambda: {pygame.K_BACKSPACE: True})
    monkeypatch.setattr(pygame.time, "get_ticks", lambda: 0)
    field.handle(key(pygame.K_BACKSPACE))
    assert len(field.text) == 99                     # at once
    field.repeat(gui_text.REPEAT_WAIT_MS - 1)
    assert len(field.text) == 99                     # a short wait first...
    field.repeat(gui_text.REPEAT_WAIT_MS + 1000)     # ...then, held for a second: many
    deleted_in_first_second = 99 - len(field.text)
    assert deleted_in_first_second > 30
    field.handle(pygame.event.Event(pygame.KEYUP, key=pygame.K_BACKSPACE))
    left = len(field.text)
    field.repeat(10_000)
    assert len(field.text) == left                   # let go: it stops


def test_the_hint_goes_away_while_typing():
    pygame.init()
    font = pygame.font.Font(None, 24)
    box = pygame.Rect(0, 0, 300, 40)
    def drawn(focused):
        surface = pygame.Surface((300, 40))
        TextField().draw(surface, font, box, hint="Click here to write", focused=focused,
                         colour=(255, 255, 255), hint_colour=(255, 0, 0))
        return any(surface.get_at((x, y))[:3] == (255, 0, 0) for x in range(300) for y in range(40))
    assert drawn(focused=False)       # not clicked: the hint
    assert not drawn(focused=True)    # clicked, typing: no hint
