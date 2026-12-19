"""Tests for origami_rl/gui_flights.py: drawn and discarded cards fly to their new place."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import pytest

from origami_rl.gui_flights import FLY_MS, MAX_FLIGHTS, PAUSE_MS, Flights, Snapshot, compare

R = pygame.Rect
DECK, PILE = R(20, 288, 106, 159), R(145, 288, 106, 159)


def table(line=(), hand=(), opp=0, pile=(), other=()):
    """A frame: the Draw Line, your hand, the opponent's hidden hand, the pile."""
    return Snapshot(deck=DECK, discard=list(pile), discard_rect=PILE,
                    line=[(c, R(290 + i * 114, 288, 106, 159)) for i, c in enumerate(line)],
                    hands={0: [(c, R(20 + i * 114, 708, 106, 159)) for i, c in enumerate(hand)],
                           1: [(None, R(20 + i * 26, 44, 64, 95)) for i in range(opp)]},
                    other=list(other))


def test_taking_from_the_draw_line_flies_from_the_line_to_your_hand():
    before = table(line=["Gatto", "Cane"], hand=["Ape"])
    now = table(line=["Gatto"], hand=["Ape", "Cane"])
    [(card, start, end, hide)] = compare(before, now)
    assert card == "Cane" and start == before.line[1][1] and end == now.hands[0][1][1]
    assert hide == tuple(end)   # its place in the hand waits until it lands


def test_the_draw_line_refills_from_the_deck():
    before = table(line=["Gatto"])
    now = table(line=["Gatto", "Volpe"])
    [(card, start, end, _)] = compare(before, now)
    assert card == "Volpe" and start == DECK and end == now.line[1][1]


def test_discarding_from_your_hand_flies_to_the_pile():
    before = table(hand=["Ape", "Cane"], pile=["Gatto"])
    now = table(hand=["Ape"], pile=["Gatto", "Cane"])
    [(card, start, end, _)] = compare(before, now)
    assert card == "Cane" and start == before.hands[0][1][1] and end == PILE


def test_the_opponent_s_cards_fly_face_down_unless_everybody_saw_them():
    # from the deck: a card back
    [(card, start, end, _)] = compare(table(opp=2), table(opp=3))
    assert card is None and start == DECK
    # from the Draw Line: face up (it was on the table), landing in the hidden hand
    before, now = table(line=["Gatto", "Cane"], opp=2), table(line=["Gatto"], opp=3)
    [(card, start, end, _)] = compare(before, now)
    assert card == "Cane" and start == before.line[1][1] and end == now.hands[1][2][1]
    # a discard out of the hidden hand: from where its cards are, face up
    [(card, start, end, _)] = compare(table(opp=3), table(opp=2, pile=["Drago"]))
    assert card == "Drago" and start == table(opp=3).hands[1][2][1] and end == PILE


def test_playing_flies_to_the_middle_then_into_a_collection():
    middle, spot = R(700, 288, 106, 159), R(330, 456, 85, 127)
    # hand -> "being played"
    before = table(hand=["Ape", "Cane"])
    now = table(hand=["Ape"])
    now.in_play = [("Cane", middle)]
    [(card, start, end, _)] = compare(before, now)
    assert card == "Cane" and start == before.hands[0][1][1] and end == middle
    # "being played" -> your collection
    later = table(hand=["Ape"])
    later.collections = {(0, 0): [("Cane", spot)]}
    [(card, start, end, _)] = compare(now, later)
    assert card == "Cane" and start == middle and end == spot
    # an opponent plays from their hidden hand straight into a collection: face up
    theirs = table(opp=2)
    theirs.collections = {(1, 1): [("Drago", R(330, 150, 85, 127))]}
    [(card, start, end, _)] = compare(table(opp=3), theirs)
    assert card == "Drago" and start == table(opp=3).hands[1][2][1]


def test_cards_staying_in_a_collection_do_not_fly():
    """A card leaving a collection (Piranha) shifts the others: they are not 'new'."""
    a, b = table(), table()
    a.collections = {(0, 0): [("Ape", R(330, 456, 85, 127)), ("Cane", R(360, 456, 85, 127))]}
    b.collections = {(0, 0): [("Cane", R(330, 456, 85, 127))]}
    assert compare(a, b) == []
    assert compare(None, table()) == []      # the first frame: nothing to compare


def test_flights_start_land_and_skip_big_jumps():
    flights = Flights()
    flights.update("game", table(line=["Gatto", "Cane"]), 0)    # first look: nothing
    assert flights.active == []
    now = table(line=["Gatto"], hand=["Cane"])
    flights.update("game", now, 100)
    assert len(flights.active) == 1 and tuple(now.hands[0][0][1]) in flights.hidden(150)
    assert flights.hidden(100 + FLY_MS) == set()                  # landed
    assert flights.free_at() == 100 + FLY_MS + PAUSE_MS            # the next move waits
    flights.update("other game", table(), 200)                     # Undo / new game
    assert flights.active == []
    flights.update("other game", table(line=["Gatto"] * (MAX_FLIGHTS + 1)), 300)
    assert flights.active == []                                     # a big jump: no show


def test_several_cards_fly_one_after_the_other():
    """Take from the line, the line refills: two flights, the second after a pause."""
    flights = Flights()
    flights.update("g", table(line=["Gatto", "Cane"]), 0)
    flights.update("g", table(line=["Gatto", "Volpe"], hand=["Cane"]), 100)
    first, second = sorted(flights.active, key=lambda f: f.began)
    assert first.began == 100 and second.began == 100 + FLY_MS + PAUSE_MS
    # a move while they fly: it waits for them too
    flights.update("g", table(line=["Gatto", "Volpe"], hand=["Cane"], pile=["Ape"]), 200)
    assert max(f.began for f in flights.active) == second.began + FLY_MS + PAUSE_MS


@pytest.fixture
def screen():
    pygame.init()
    pygame.display.set_mode((1440, 900))
    from origami_rl.gui_table import Screen
    return Screen(pygame.Surface((1440, 900)))


def test_a_real_game_animates_its_draws(screen, monkeypatch):
    """Playing for real: after you draw from the Draw Line, a card flies to your hand,
    its place stays empty while it flies, and it is drawn moving on the table."""
    from origami_rl.engine.rules import StartDraw, Take
    from origami_rl.gui_controller import Controller
    clock = [1000]
    monkeypatch.setattr(pygame.time, "get_ticks", lambda: clock[0])
    game = Controller("sea_x3", 3, "random")
    while not game.waiting_for_you():
        game.advance_one()
    screen.draw(game, (0, 0), None)              # the table as it is
    game.choose(StartDraw())
    take = next(a for a in game.legal() if isinstance(a, Take))
    game.choose(take)
    screen.draw(game, (0, 0), None)              # the card left the line for your hand
    flying = [f for f in screen.flights.active if f.card == take.card]
    assert flying and flying[0].end.y == 708      # (HAND_Y: your hand's row)
    clock[0] += FLY_MS // 2
    screen.images.drawn = []
    screen.draw(game, (0, 0), None)              # half way: drawn between the two places
    spots = [item[2] for item in screen.images.drawn
             if item[0] == "card" and item[1] == take.card]
    assert any(288 < r.y < 708 for r in spots)
