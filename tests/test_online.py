"""Tests for origami_rl/online.py and gui_online.py: the game window as a client of the
web version's room. The server is played here by small functions (no internet); a whole
game against the real server was played by hand (web/dev-server.ts on another port)."""

import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import pytest

from origami_rl.engine.rules import Discard, Pass, PlayCard, StartDraw, Take
from origami_rl.env.actions import ActionTable
from origami_rl.gui_controller import YOU, DrawTake
from origami_rl.gui_setup import Settings
from origami_rl.online import Connection, OnlineGame, action_from, card, room_config

VARIANT = "sea_x3"
TABLE = ActionTable(VARIANT)


def game_view(me=1, decider=1, legal=(), hand=("Granchio", "Delfino"), log=(), frames=(),
              line=("Pesciolino", "Calamaro"), deal=7, winners=None, decision="main"):
    """A view as rooms.ts sends it: 3 seats, you in seat `me`."""
    players = []
    for i in range(3):
        players.append({"hand": list(hand) if i == me else None, "handSize": 2 + i,
                        "collections": [["Squalo"] if i == 2 else [], []],
                        "score": 0, "handLimit": 8, "objective": None})
    return {
        "phase": "playing" if winners is None else "over", "me": me,
        "you": {"pub": "p", "name": "Ann", "color": "#22c55e", "admin": True},
        "people": [], "log": list(log), "frames": list(frames),
        "seats": [{"name": "Bob", "kind": "human"}, {"name": "Ann", "kind": "human"},
                  {"name": "", "kind": "greedy"}],
        "game": {"variant": VARIANT, "current": decider, "decider": decider, "starting": 0,
                 "deck": 30, "rice": 0, "runouts": 0, "turnsLeft": None, "triggerTurn": False,
                 "line": list(line), "discard": [], "characters": [], "pool": [],
                 "inPlay": None, "players": players, "canUndo": False, "objectives": [],
                 "decision": {"kind": decision, "card": None} if decider == me else None,
                 "legal": [{"n": TABLE.encode(a)} for a in legal], "deal": {"id": deal},
                 "peek": None, "winners": winners},
    }


class FakeNet(Connection):
    """Records what is sent instead of sending it."""

    def __init__(self):
        super().__init__("http://test")
        self.sent = []

    def send(self, op, tag=None, **fields):
        self.sent.append((op, fields))


def test_cards_and_moves_from_the_server():
    assert card("Gatto") is None or card("Granchio").name == "Granchio"
    assert card({"name": "Granchio", "folds": 2}).name == "Granchio"   # (the log's whole cards)
    assert action_from({"t": "Take", "card": {"name": "Granchio"}}) == Take(card("Granchio"))
    assert action_from({"t": "StartDraw"}) == StartDraw()
    assert action_from({"t": "Give", "card": None}) is None             # passed face down
    assert action_from({"t": "Look", "target": 2}) is None


def test_you_sit_at_the_bottom_whatever_your_seat():
    game = OnlineGame(FakeNet(), game_view(me=1))
    s = game.state
    assert [c.name for c in s.players[YOU].hand] == ["Granchio", "Delfino"]
    # the table's seat 1 is the server's seat 2 (Greedy, with Squalo); seat 2 is Bob
    assert [c.name for c in s.players[1].collections[0]] == ["Squalo"]
    assert len(s.players[1].hand) == 4 and len(s.players[2].hand) == 2   # (backs: hidden)
    assert game.name(2) == "Bob" and game.name(1) == "Greedy"
    assert s.starting_player == 2                                         # server seat 0


def test_your_choices_are_sent_as_action_numbers():
    take = Take(card("Pesciolino"))
    net = FakeNet()
    game = OnlineGame(net, game_view(legal=[StartDraw(), PlayCard(card("Granchio"))]))
    assert game.waiting_for_you() and StartDraw() in game.legal()
    game.choose(StartDraw())
    assert net.sent[-1] == ("act", {"action": TABLE.encode(StartDraw()), "since": -1})
    assert not game.waiting_for_you()               # until the server answers
    # one click on a Draw Line card: Draw and Take in the same request
    game.receive("act", {}, None)
    game.choose(DrawTake(card("Pesciolino")))
    assert net.sent[-1][1] == {"action": TABLE.encode(StartDraw()), "since": -1, "take": "Pesciolino"}


def test_other_players_moves_are_shown_one_at_a_time():
    net = FakeNet()
    game = OnlineGame(net, game_view(decider=0))
    frame = {"n": 0, "seat": 0, "a": {"t": "Take", "card": {"name": "Pesciolino"}},
             "snap": {"l": ["Calamaro"], "d": None, "dn": 0, "k": 30, "r": 0, "ip": None,
                      "pl": [], "p": [{"c": [[], []], "s": 0, "h": 3},
                                      {"c": [[], []], "s": 0, "h": 2},
                                      {"c": [["Squalo"], []], "s": 0, "h": 4}]}}
    after = game_view(decider=1, legal=[StartDraw(), PlayCard(card("Granchio"))],
                      line=("Calamaro", "Razza"), frames=[frame],
                      log=[{"n": 0, "seat": 0, "a": frame["a"]}])
    game.absorb(after)
    assert not game.waiting_for_you()               # first, Bob's move
    assert game.advance_one()                       # Bob takes Pesciolino
    assert [c.name for c in game.state.draw_line] == ["Calamaro"]
    assert len(game.state.players[2].hand) == 3 and game.log[-1].startswith("Bob:")
    assert game.advance_one()                       # then the newest view: the line refilled
    assert [c.name for c in game.state.draw_line] == ["Calamaro", "Razza"]
    assert game.waiting_for_you()


def test_a_refused_move_says_why_and_catches_up():
    net = FakeNet()
    game = OnlineGame(net, game_view(legal=[StartDraw(), PlayCard(card("Granchio"))]))
    game.choose(StartDraw())
    game.receive("act", None, "not_your_turn")
    assert game.error and net.sent[-1][0] == "view" and not game.sending


def test_the_room_gets_the_start_screen_s_game():
    s = Settings()
    s.players, s.opponents = 4, ["human:bob", "greedy", "ai:abc"]
    config = room_config(s, me="ann", present=["ann", "bob", "cleo"])
    assert config["families"] == {"sea": 3}
    assert config["bots"] == [{"kind": "greedy", "name": ""}, {"kind": "ai", "ai": "abc", "name": ""}]
    assert config["watchers"] == ["cleo"]           # no seat: Cleo watches
    s.card_copies["Granchio"] = 0                   # single-card changes: not online
    with pytest.raises(ValueError):
        room_config(s)


def test_join_play_and_back_to_the_room(tmp_path):
    """The screen: join, the room, a game starts (the table), it ends (the room again)."""
    pygame.init()
    pygame.display.set_mode((1440, 900))     # (the family symbols need a window)
    from origami_rl.gui_online import OnlineScreen
    room = {"phase": "lobby", "me": -1, "you": {"pub": "p", "admin": True}, "game": None,
            "people": [{"pub": "p", "name": "Ann", "color": "#22c55e", "admin": True,
                        "online": True, "seated": False}], "seats": [], "log": []}
    answers = {"join": {"token": "secret", "view": room}, "view": room}
    sent = []

    def post(body):
        sent.append(body)
        return answers.get(body["op"], room)

    events = []
    screen = OnlineScreen(pygame.Surface((1440, 900)), Settings(), back=lambda: events.append("back"),
                          play=lambda g: events.append("play"), show_room=lambda: events.append("room"),
                          server="http://test", post=post, profile_file=tmp_path / "p.json")

    clock = [0]

    def wait(check):
        for _ in range(200):
            clock[0] += 3000                      # (as if 3 s went by: time for news)
            screen.update(clock[0])
            if check():
                return
            time.sleep(0.01)
        raise AssertionError("no answer")

    screen.name = "Ann"
    screen.join()
    wait(lambda: screen.page == "room")
    assert sent[0]["op"] == "join" and screen.is_admin()
    assert "secret" in (tmp_path / "p.json").read_text()   # the same seat next time
    screen.draw((0, 0))
    answers["view"] = game_view(me=0, decider=0)
    wait(lambda: screen.game is not None)
    assert events == ["play"] and screen.game.me == 0
    answers["view"] = room
    wait(lambda: screen.game is None)
    assert events == ["play", "room"] and screen.page == "room"


def test_the_pattern_is_drawn_as_on_the_lock_screen():
    from origami_rl.online import add_dot
    path = []
    for dot in (0, 2, 8, 8, 6):     # top row in one stroke: the middle dot 1 counts too
        add_dot(path, dot)
    assert path == [0, 1, 2, 5, 8, 7, 6]
    path = [4]
    add_dot(path, 0)                # a neighbour: nothing in between
    add_dot(path, 8)                # over 4, already used: not added again
    assert path == [4, 0, 8]


def test_the_admin_switch_needs_the_pattern(tmp_path):
    pygame.init()
    from origami_rl.gui_online import OnlineScreen
    sent = []

    def post(body):
        sent.append(body)
        return {"admin": body.get("pattern") == "0125"}

    screen = OnlineScreen(pygame.Surface((1440, 900)), Settings(), None, None, None,
                          server="http://test", post=post, profile_file=tmp_path / "p.json")

    def draw(dots):
        screen.toggle_admin()                         # the switch: the pad opens
        assert screen.pad == []
        spots = [(610 + (i % 3) * 110, 340 + (i // 3) * 110) for i in range(9)]
        screen.drag("down", spots[dots[0]])
        for d in dots[1:]:
            screen.drag("move", spots[d])
        screen.drag("up", spots[dots[-1]])
        for _ in range(200):
            screen.update(0)
            if screen._checker is None:
                return
            time.sleep(0.01)

    draw([0, 1, 2, 4])                               # wrong: the switch stays off
    assert screen.admin_pattern == "" and screen.error == "" and screen.pad is None
    draw([0, 1, 2, 5])
    assert screen.admin_pattern == "0125" and sent[-1] == {"op": "check_admin", "token": "",
                                                           "pattern": "0125"}
    screen.draw((0, 0))
    screen.name = "Ann"
    screen.join()                                    # joins as admin, with the pattern
    for _ in range(100):
        if sent[-1]["op"] == "join":
            break
        time.sleep(0.01)
    assert sent[-1]["admin"] is True and sent[-1]["pattern"] == "0125"
    screen.toggle_admin()                            # off at once
    assert screen.admin_pattern == ""


def test_an_admin_runs_the_game_from_the_table():
    view = game_view(me=1)
    view["seats"][0]["online"] = False               # Bob went away
    net = FakeNet()
    game = OnlineGame(net, view)
    labels = [label for label, _ in game.admin_buttons()]
    assert len(labels) == 2 and "Bob" in labels[0]   # the computer plays for Bob; end
    game.admin_buttons()[0][1]()
    assert net.sent[-1] == ("bot", {"seat": 0, "since": -1})
    game.admin_buttons()[-1][1]()                    # End: first "Sure?"
    assert net.sent[-1][0] == "bot" and game._end_armed
    game.admin_buttons()[-1][1]()                    # ...then it ends
    assert net.sent[-1] == ("lobby", {})
    game.rename(1, "Robo")                           # the table's seat 1: Greedy (server 2)
    assert net.sent[-1] == ("rename", {"seat": 2, "name": "Robo", "since": -1})
    game.rename(2, "Bobby")                          # a person: only here
    assert net.sent[-1][0] == "rename" and net.sent[-1][1]["name"] == "Robo"
    view["you"]["admin"] = False
    assert OnlineGame(FakeNet(), view).admin_buttons() == []   # players: no such buttons


def test_the_start_screen_chooses_the_room_s_game():
    pygame.init()
    pygame.display.set_mode((1440, 900))
    from origami_rl.gui_setup import SetupScreen
    from origami_rl.i18n import t
    setup = SetupScreen(pygame.Surface((1440, 900)), Settings(), lambda: None)
    done = []
    setup.online_done = lambda: done.append(1)
    setup.open_online = setup.start_tutorial = lambda: None
    setup.draw((0, 0))
    [button] = [b for b in setup.buttons if b.rect.topleft == (620, 790)]
    button.on_click()
    assert done == [1]
    assert not any(b.rect.topleft == (1100, 790) for b in setup.buttons)   # no Tutorial


def test_people_in_the_room_are_opponents_unless_left_out(tmp_path):
    """Everybody who arrives gets a seat; a person whose seat is given to someone (or
    something) else only watches; leaving the room takes the people's seats away."""
    pygame.init()
    pygame.display.set_mode((1440, 900))
    from origami_rl.gui_online import OnlineScreen
    from origami_rl.gui_setup import SetupScreen
    s = Settings()
    s.players, s.opponents = 2, ["greedy"]
    screen = OnlineScreen(pygame.Surface((1440, 900)), s, lambda: None, None, None,
                          profile_file=tmp_path / "p.json")
    people = [{"pub": p, "name": p.title(), "color": "#22c55e", "admin": p == "ann",
               "online": True, "seated": False} for p in ("ann", "bob", "cleo")]
    screen._room_view({"phase": "lobby", "you": {"pub": "ann", "admin": True}, "catalog": [],
                       "people": people, "me": -1})
    assert s.players == 4 and s.seat_opponents() == ["human:bob", "human:cleo", "greedy"]
    # the start screen offers the people as opponents: Cleo's seat becomes Random
    setup = SetupScreen(pygame.Surface((1440, 900)), s, lambda: None)
    setup.online_done, setup.online_people = (lambda: None), screen.people_options
    assert ("human:bob", "Bob") in setup.opponent_options()
    while s.seat_opponents()[1] != "random":
        setup._next_opponent(1)
        assert s.seat_opponents()[1] != "human:bob"        # (Bob has a seat already)
    assert room_config(s, "ann", ["ann", "bob", "cleo"])["watchers"] == ["cleo"]
    assert [p["pub"] for p in screen.players_in()] == ["ann", "bob"]
    screen.draw((0, 0))
    screen._room_view({"phase": "lobby", "you": {"pub": "ann", "admin": True}, "catalog": [],
                       "people": people, "me": -1})
    assert s.seat_opponents() == ["human:bob", "random", "greedy"]   # not put back
    screen.leave()                                                   # a local game again
    assert s.seat_opponents() == ["random", "greedy"] and s.players == 3


def test_a_chat_message_shows_its_day_and_time():
    from datetime import datetime
    from origami_rl.gui_online import chat_time
    at = datetime(2026, 12, 19, 14, 5).timestamp() * 1000      # (your own time zone)
    assert chat_time(at) == "19/12 14:05"


def test_the_room_has_a_chat(tmp_path):
    pygame.init()
    pygame.display.set_mode((1440, 900))
    from origami_rl.gui_online import OnlineScreen
    screen = OnlineScreen(pygame.Surface((1440, 900)), Settings(), None, None, None,
                          profile_file=tmp_path / "p.json")
    screen.net = FakeNet()
    screen.page = "room"
    screen.view = {"phase": "lobby", "you": {"pub": "ann", "admin": True}, "catalog": [], "me": -1,
                   "people": [{"pub": p, "name": p, "color": "#22c55e", "admin": p == "ann",
                               "online": True, "seated": False, "muted": False} for p in ("ann", "bob")],
                   "chat": [{"id": 7, "pub": "bob", "name": "bob", "color": "#ef4444",
                             "text": "ciao!", "at": 1_766_150_700_000}]}
    screen.draw((0, 0))
    box = next(b for b in screen.buttons if b.rect.topleft == (200, 716))
    screen.click(box.rect.center)                    # the box takes the keyboard
    assert screen.chat_focus
    for ch in "si gioca?":
        assert screen.key(pygame.event.Event(pygame.TEXTINPUT, text=ch))
    assert screen.key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_m))   # (no shortcut)
    screen.key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
    assert screen.net.sent[-1] == ("say", {"text": "si gioca?"}) and screen.chat_text == ""
    screen.draw((0, 0))                              # the admin: x deletes, Mute
    next(b for b in screen.buttons if b.rect.topleft == (622, 468)).on_click()
    assert screen.net.sent[-1] == ("unsay", {"id": 7})
    next(b for b in screen.buttons if b.rect.topleft == (540, 228)).on_click()
    assert screen.net.sent[-1] == ("mute", {"pub": "bob"})


def test_a_new_online_game_shows_its_deal_face_up():
    view = game_view(me=1)
    view["game"]["deal"] = {"id": 7, "starting": 2,
                            "hands": [["Granchio"], ["Delfino", "Squalo"], ["Calamaro"]]}
    hands, starting = OnlineGame(FakeNet(), view).opening()
    # you (server seat 1) are seat 0: your hand first, then the next seats round the table
    assert [[c.name for c in h] for h in hands] == [["Delfino", "Squalo"], ["Calamaro"], ["Granchio"]]
    assert starting == 1                               # server seat 2 = the seat after you
    pygame.init()
    from origami_rl.gui_deal import Deal
    deal = Deal(None, 0, opening=(hands, starting))
    assert [s for s, _ in deal.order] == [0, 1, 2, 0]   # one card each, round the table
    view["log"] = [{"n": 0, "seat": 1, "a": {"t": "StartDraw"}}]   # you moved: no deal again
    assert OnlineGame(FakeNet(), view).opening() is None


def test_your_own_replayed_moves_take_the_cards_out_of_your_hand():
    """A card you pay goes from your hand to the pile in the same frame (so it flies
    from your hand, not from the deck); a card you take from the line comes in."""
    game = OnlineGame(FakeNet(), game_view(me=1, hand=("Granchio", "Delfino")))
    def frame(n, line, pile, hands):
        return {"n": n, "seat": 1, "at": 0, "a": {"t": "Pay"},
                "snap": {"l": line, "d": pile[-1] if pile else None, "dn": len(pile), "k": 30,
                         "r": 0, "ip": None, "pl": [],
                         "p": [{"c": [[], []], "s": 0, "h": h} for h in hands]}}
    game._apply_frame(frame(1, ["Pesciolino", "Calamaro"], ["Delfino"], [2, 1, 4]))
    assert [c.name for c in game.state.players[0].hand] == ["Granchio"]
    game._apply_frame(frame(2, ["Pesciolino", "Squalo"], ["Delfino"], [2, 2, 4]))
    assert [c.name for c in game.state.players[0].hand] == ["Granchio", "Calamaro"]
    game._apply_frame(frame(3, ["Pesciolino", "Squalo"], ["Delfino"], [2, 2, 4]))
    assert len(game.state.players[0].hand) == 2      # nothing moved: nothing changes


def test_a_one_click_draw_is_one_request_draw_and_take():
    net = FakeNet()
    game = OnlineGame(net, game_view(legal=[StartDraw(), PlayCard(card("Granchio"))]))
    game.choose(DrawTake(card("Pesciolino")))
    assert net.sent == [("act", {"action": TABLE.encode(StartDraw()), "since": game.seen,
                                 "take": "Pesciolino"})]
    assert game.sending and game.then_take is None


def test_cards_set_aside_face_down_show_the_back_of_the_deck():
    """A card you cannot see ("?" from the server) is drawn face down like the deck, not as
    a Carta di riso; a real Carta di riso set aside face up still shows as itself."""
    import pygame
    from origami_rl.gui_table import Screen
    view = game_view(me=1)
    view["game"]["pool"] = ["?", "?", "Carta di riso"]
    game = OnlineGame(FakeNet(), view)
    assert [c.name for c in game.state.pool] == ["?", "?", "Carta di riso"]
    pygame.init()
    pygame.display.set_mode((1440, 900))
    screen = Screen(pygame.Surface((1440, 900)))
    screen.draw(game, (0, 0), None)
    on_table = [t.card.name for t in screen.targets if t.card is not None]
    assert "?" not in on_table                       # (face down: no picture, no preview)
    assert "Carta di riso" in on_table
