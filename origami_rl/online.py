"""Playing online from the game window: the same shared room as the web version.

The web version's server (web/src/server/rooms.ts) runs the game: it keeps every hand
secret, plays the computer players, and answers each person with what they may see
(a "view"). This program can be one more client of it, as a phone is:

  - `Connection` sends the requests (join, start, "I choose action number N", "what is new?")
    in a background thread, so the window never freezes waiting for the internet;
  - `OnlineGame` turns the server's views into a GameState the table can draw. It offers
    the same methods as the local Controller (state, legal(), choose(), advance_one()...),
    so gui_table.Screen draws an online game exactly like a local one.

Seats: the window always shows YOU as seat 0 (bottom of the table). Online you may sit
anywhere, so every seat number is turned: the table's seat = (the server's seat - yours),
counted round the table. Actions need no turning: the server numbers them with the same
ActionTable as Python (web/test checks they match), and a Pick's "offset" is already
counted from the player deciding.

Other players' moves: the server sends each one with a picture of the public table right
after it (a "frame"). They are shown one at a time (advance_one), so the cards fly and you
can follow the game; when they have all been shown, the full view (with your hand and
your choices) is applied.
"""

import dataclasses
import json
import os
import queue
import random
import threading
import urllib.error
import urllib.request

from origami_rl.engine import rules
from origami_rl.engine.cards import ALL_CARDS, FAMILY_KEYS, RICE_PAPER, deck_contents
from origami_rl.engine.rules import Pass, Pay, StartDraw, Take, TakeTopDiscard
from origami_rl.engine.state import MAIN, PAY, Decision, GameState, PlayerState
from origami_rl.env.actions import ActionTable
from origami_rl.gui_controller import YOU, DrawTake, payment_ways
from origami_rl.i18n import as_opponent, t
from origami_rl.play import describe_action
from origami_rl.engine.rules import payment_range

# The site's server (the same one the web page uses: frontend/config.js). ORIGAMI_SERVER
# chooses another, e.g. the dev server: http://localhost:5181
SERVER = os.environ.get("ORIGAMI_SERVER",
                        "https://olwowdfv6i.execute-api.eu-north-1.amazonaws.com")
ROOM = "main"
POLL_MS = 2000        # "anything new?" every 2 seconds (as the web page)
TIMEOUT_S = 15
# Stands for a card you cannot see (another player's hand, the deck, a card set aside that
# only its player sees). Named "?", so the table draws it face down, like the deck; it
# counts as 1 fold, like the Carta di riso whose numbers it borrows.
HIDDEN = dataclasses.replace(RICE_PAPER, name="?")
COLORS = ["#8b5cf6", "#ec4899", "#ef4444", "#f97316", "#eab308", "#22c55e", "#06b6d4", "#3b82f6"]


def card(name):
    """A card from its name (the server sends names; its log, whole cards: {"name": ...})."""
    if isinstance(name, dict):
        name = name.get("name")
    if name is None:
        return None
    return RICE_PAPER if name == RICE_PAPER.name else ALL_CARDS.get(name, HIDDEN)


def add_dot(path: list, dot: int) -> None:
    """The Admin pattern: add a dot (0-8, row by row) to the drawing, as the site's lock
    screen does (frontend/app.js): a dot already used is skipped, and a line jumping over
    an unused dot between two others takes that dot too. So the same drawing gives the
    same code ("01258")."""
    if dot in path:
        return
    if path:
        last = path[-1]
        dr, dc = dot // 3 - last // 3, dot % 3 - last % 3
        if dr % 2 == 0 and dc % 2 == 0:
            middle = (last // 3 + dr // 2) * 3 + last % 3 + dc // 2
            if middle not in path:
                path.append(middle)
    path.append(dot)


MIN_DOTS = 4   # (as the lock screen)


def action_from(data: dict):
    """A move of the server's log (TypeScript names: {"t": "Take", "card": "Gatto"}) as a
    Python action. The field names are the same on both sides. None: not a game move
    (Look, Undo) or a card passed face down (Give, whose card only its giver sees)."""
    kind = getattr(rules, data.get("t", ""), None)
    if kind is None or (data["t"] == "Give" and data.get("card") is None):
        return None
    fields = {key: (card(value) if key == "card" else value)
              for key, value in data.items() if key != "t"}
    try:
        return kind(**fields)
    except TypeError:
        return None


HUMAN = "human:"   # an opponent seat given to a person in the room: "human:<their id>"


def seated_people(settings) -> list[str]:
    """The ids of the people in the room given an opponent seat on the start screen."""
    return [kind[len(HUMAN):] for kind in settings.seat_opponents() if kind.startswith(HUMAN)]


def room_config(settings, me: str = "", present=()) -> dict:
    """The start screen's choices as the room's settings: its deck, Characters and
    Objectives, and its opponent seats: people of the room ("human:<id>") and computer
    players. The people `present` in the room (their ids) without a seat, other than
    you (`me`), only watch: "watchers"."""
    if any(settings.customised(key) for key in FAMILY_KEYS):
        raise ValueError(t("online_no_custom"))
    bots = []
    for kind, name in zip(settings.seat_opponents(), settings.seat_names()):
        if kind.startswith(HUMAN):
            continue
        if kind.startswith("ai:"):
            bots.append({"kind": "ai", "ai": kind[3:], "name": name})
        else:
            bots.append({"kind": kind, "name": name})
    watchers = set(present) - {me} - set(seated_people(settings))
    return {"families": {k: n for k, n in settings.copies.items() if n > 0},
            "characters": sorted(settings.characters), "bots": bots,
            "objectives": bool(settings.objectives),
            "objectivePool": sorted(settings.objective_pool),
            "objectiveCount": settings.objective_count, "watchers": sorted(watchers)}


class Connection:
    """Requests to the room, each in a background thread. Their answers are collected
    with replies() once per frame, on the window's own thread."""

    def __init__(self, server: str = SERVER, room: str = ROOM, post=None):
        self.url = f"{server.rstrip('/')}/public/origami/{room}"
        self.token = ""
        self._post = post or self._http      # (tests give their own: no internet)
        self._answers: queue.Queue = queue.Queue()
        self.waiting = 0                     # requests sent, not answered yet

    def _http(self, body: dict) -> dict:
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                         headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as problem:   # the server said no: why
            try:
                reason = json.loads(problem.read()).get("error")
            except (ValueError, AttributeError):
                reason = None
            raise RuntimeError(reason or f"HTTP {problem.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise RuntimeError("offline") from None

    def send(self, op: str, tag: str | None = None, **fields) -> None:
        body = {"op": op, "token": self.token, **fields}
        self.waiting += 1

        def work():
            try:
                self._answers.put((tag or op, self._post(body), None))
            except Exception as problem:   # (any failure becomes a message, never a crash)
                self._answers.put((tag or op, None, str(problem)))

        threading.Thread(target=work, daemon=True).start()

    def replies(self) -> list:
        """The answers that arrived: [(tag, reply or None, error or None)]."""
        out = []
        while True:
            try:
                out.append(self._answers.get_nowait())
            except queue.Empty:
                break
        self.waiting -= len(out)
        return out


def error_text(code: str) -> str:
    """The server's error code as words (unknown codes are shown as they are)."""
    key = f"online_error_{code}"
    text = t(key)
    return code if text == key else text


class OnlineGame:
    """One online game, seen from your seat: what the table draws, and your choices.
    Same methods as gui_controller.Controller."""

    online = True

    def __init__(self, connection: Connection, view: dict, on_action=None):
        self.net = connection
        self.on_action = on_action
        self.custom_names: dict = {}
        self.legal_before: list = []
        self.peek: dict | None = None
        self.undo_stack: list = []         # (unused online: the server keeps it)
        self.error = ""
        self.view = view                   # the newest view
        g = view["game"]
        self.me = view["me"]
        self.variant = g["variant"]
        self.seats = view["seats"]
        self.n = len(self.seats)
        self.table = ActionTable(self.variant)
        self.copies = {c.name: n for c, n in deck_contents(self.variant)}
        self.deal_id = (g.get("deal") or {}).get("id")
        self.state = GameState(rng=random.Random(0), deck=[], draw_line=[], discard=[],
                               players=[PlayerState() for _ in range(self.n)],
                               starting_player=0, current_player=0, variant=self.variant)
        self._legal: list = []
        self._lines: list[str] = []
        self._logged = -1                  # the last log entry written in the moves list
        self.frames: list = []             # other moves still to show, one at a time
        self._notices: list[str] = []      # what others' cards did to you (see notices)
        self.applied = False               # is the newest view on the table?
        self.sending = False               # a move sent, its answer not back yet
        self.then_take = None              # after a Draw sent: the card to take (DrawTake)
        self.seen = view["log"][-1]["n"] if view["log"] else -1   # (opened now: no replay)
        self.admin = bool((view.get("you") or {}).get("admin"))
        self._end_armed = False            # End the game pressed once: press again to end
        self._apply_view(view)

    def opening(self):
        """The starting hands as dealt, face up (RULES.md §2), in the table's seats (you: 0),
        and who started: ([hand, ...], seat). None if you have moved already (you came
        back in the middle of the game: no deal to show), as on the web page."""
        deal = self.view["game"].get("deal")
        if not deal or not deal.get("hands") or any(e.get("seat") == self.me for e in self.view["log"]):
            return None
        hands = [[card(name) for name in deal["hands"][self.server_seat(seat)]]
                 for seat in range(self.n)]
        return hands, self.seat(deal["starting"])

    # --- seats -------------------------------------------------------------------------

    def seat(self, server_seat: int) -> int:
        """The server's seat number as the table's (you are 0)."""
        return (server_seat - self.me) % self.n

    def server_seat(self, seat: int) -> int:
        return (seat + self.me) % self.n

    def name(self, seat: int) -> str:
        if seat == YOU:
            return t("you")
        if seat in self.custom_names:
            return self.custom_names[seat]
        info = self.seats[self.server_seat(seat)]
        return info["name"] or info.get("aiName") or t(f"opponent_{info['kind']}")

    # --- what the window asks ------------------------------------------------------------

    @property
    def over(self) -> bool:
        return (self.applied and not self.frames
                and (self.view.get("game") or {}).get("winners") is not None)

    @property
    def log(self) -> list[str]:
        return list(self._lines)

    def legal(self) -> list:
        return list(self._legal) if self.applied and not self.sending else []

    def waiting_for_you(self) -> bool:
        return (self.applied and not self.frames and not self.sending and not self.over
                and self.state.decider == YOU and len(self._legal) > 1
                and self.only_payment() is None)

    def only_payment(self):
        """As the Controller: a payment with only one way to finish is made for you."""
        s = self.state
        if not self._legal or s.decider != YOU or s.pending[-1].kind != PAY:
            return None
        d = s.pending[-1]
        low, high = payment_range(d.card, d.discount, s)
        ways = payment_ways(s.players[YOU].hand, low - d.paid, high - d.paid, limit=2)
        if len(ways) != 1:
            return None
        [way] = ways
        return Pay(way[0]) if way else Pass()

    def can_undo(self) -> bool:
        return (self.applied and not self.sending and not self.over
                and bool(self.view["game"].get("canUndo")))

    # --- your choices: sent to the server ----------------------------------------------

    def choose(self, action) -> None:
        self._notices = []   # read: you are moving on
        if isinstance(action, DrawTake) and action.card is not None:
            # one click on a Draw Line card: the server draws AND takes it in one request
            # (with Nobile giallo: no card replaced), so the table never shows the step between
            self._send_move(StartDraw(), take=action.card.name, sound=Take(action.card))
            return
        if isinstance(action, DrawTake):        # the top discard (Mercante): Draw, then take it
            self.then_take = TakeTopDiscard()
            action = StartDraw()
        self._send_move(action)

    def _send_move(self, action, sound=None, **extra) -> None:
        self.sending = True
        self.legal_before = list(self._legal)
        if self.on_action is not None:
            self.on_action(sound or action, YOU)
        self.net.send("act", action=self.table.encode(action), since=self.seen, **extra)

    def undo(self) -> None:
        if self.can_undo():
            self.sending = True
            self.net.send("undo", since=self.seen)

    def look_at(self, seat: int) -> None:
        self.net.send("look", target=self.server_seat(seat), since=self.seen)

    def stop_looking(self) -> None:
        self.peek = None
        self.net.send("close_look", since=self.seen)

    # --- an admin's powers during the game (as on the web page) -----------------------------

    def admin_buttons(self) -> list:
        """[(label, function)]: the computer plays for someone who left; end the game
        (asks "Sure?" first); after the end, everybody back to the room."""
        if not self.admin:
            return []
        if self.over:
            return [(t("online_back_to_room_button"), lambda: self.net.send("lobby"))]
        out = [(t("online_bot_for", name=seat["name"]), lambda i=i: self._computer_plays(i))
               for i, seat in enumerate(self.seats)
               if seat["kind"] == "human" and not seat.get("online", True) and i != self.me]
        out.append((t("online_end_sure") if self._end_armed else t("online_end_game"),
                    self._end_game))
        return out

    def _computer_plays(self, server_seat: int) -> None:
        self.net.send("bot", seat=server_seat, since=self.seen)

    def _end_game(self) -> None:
        if self._end_armed:
            self.net.send("lobby")
        self._end_armed = not self._end_armed

    def rename(self, seat: int, name: str) -> None:
        """A name given on the table: a computer player's is changed for everybody (as on
        the web page); a person's only here."""
        info = self.seats[self.server_seat(seat)]
        if info["kind"] != "human" and name:
            self.net.send("rename", seat=self.server_seat(seat), name=name, since=self.seen)

    def advance_one(self) -> bool:
        """The next thing to show: another player's move, then the newest view. Also
        your payment when only one is possible (as in a local game)."""
        if self.frames:
            self._apply_frame(self.frames.pop(0))
            return True
        if not self.applied:
            self._apply_view(self.view)
            return True
        forced = self.only_payment() if not self.sending else None
        if forced is not None and self.state.decider == YOU:
            self._send_move(forced)
            return True
        return False

    # --- the server's answers --------------------------------------------------------------

    def receive(self, tag: str, reply: dict | None, error: str | None) -> None:
        """The answer to a request of this game (its view was already absorbed)."""
        if tag in ("act", "undo"):
            self.sending = False
            self.error = "" if not error else self.error
        if error:
            self.error = error_text(error)
            self.then_take = None
            self.net.send("view", since=self.seen)   # back in step with the server
            return
        if tag == "act" and self.then_take is not None:   # DrawTake: now take the card
            take, self.then_take = self.then_take, None   # (if the newest view offers it)
            g = self.view.get("game") or {}
            if (g.get("decider") == self.me and (g.get("decision") or {}).get("kind") == "replace_line"
                    and self.table.encode(Pass()) in {x["n"] for x in g.get("legal", [])}):
                self.then_take = take               # Nobile giallo: no card replaced, then take
                self.sending = True
                self.net.send("act", action=self.table.encode(Pass()), since=self.seen)
                return
            if g.get("decider") == self.me and self.table.encode(take) in {
                    x["n"] for x in g.get("legal", [])}:
                self.sending = True
                self.net.send("act", action=self.table.encode(take), since=self.seen)

    def absorb(self, view: dict) -> None:
        """A new view: its moves not shown yet go in the queue; the view waits for them."""
        if not view.get("game"):
            self.view = view
            return
        for frame in view.get("frames") or []:
            if frame["n"] > self.seen:
                self.frames.append(frame)
                self.seen = frame["n"]
        if view["log"]:
            self.seen = max(self.seen, view["log"][-1]["n"])
        self.view = view
        self.seats = view["seats"]
        self.admin = bool((view.get("you") or {}).get("admin"))
        self.applied = False
        if not self.frames:                # nothing to replay: straight onto the table
            self._apply_view(view)

    # --- building the table ----------------------------------------------------------------

    def _line(self, entry: dict) -> None:
        """One move of the log, in the moves list ("Greedy: takes Gatto")."""
        if entry["n"] <= self._logged:
            return
        self._logged = entry["n"]
        mover = self.seat(entry["seat"])
        data = entry["a"]
        action = action_from(data)
        if data.get("t") == "Undo":
            text = t("undo_log")
        elif data.get("t") == "Look":
            text = t("look_log", name=self.name(self.seat(data["target"])))
        elif action is None:
            text = t("online_hidden_move")
        else:
            s = self.state
            saved = s.pending
            s.pending = [Decision(MAIN, player=mover)]
            try:
                text = describe_action(action, s)
            except Exception:              # (a detail the client does not have)
                text = data.get("t", "?")
            finally:
                s.pending = saved
        name = self.name(mover)
        self._lines.append(f"{name}: {as_opponent(text) if mover != YOU else text}")
        del self._lines[:-200]

    @property
    def notices(self) -> list[str]:
        """What another player's card did to you without asking (Colomba...): until your
        next move. The server marks those moves: fx (the card), to (the player it chose)."""
        return list(self._notices)

    def _note(self, frame: dict) -> None:
        a, server_seat = frame.get("a") or {}, frame.get("seat")
        fx = a.get("fx")
        if not fx or server_seat == self.me or (fx == "Volpe artica" and a.get("to") != self.me):
            return
        key = {"Colomba": "fx_colomba", "Leprecauno": "fx_leprecauno", "Renna": "fx_renna",
               "Volpe artica": "fx_volpe_artica"}.get(fx)
        if key is not None:
            self._notices = (self._notices + [t(key, name=self.name(self.seat(server_seat)))])[-3:]

    def _apply_frame(self, frame: dict) -> None:
        """The public table right after one move."""
        self._line(frame)
        self._note(frame)
        snap, s = frame["snap"], self.state
        before = self._public()
        s.draw_line = [card(c) for c in snap["l"]]
        count, top = snap["dn"], snap["d"]
        s.discard = (s.discard[:count - 1] + [card(top)]) if count else []
        s.deck = [HIDDEN] * snap["k"]
        s.rice = snap["r"]
        s.in_play = card(snap["ip"])
        s.pool = [card(c) for c in snap["pl"]]
        for i, p in enumerate(snap["p"]):
            player = s.players[self.seat(i)]
            player.collections = [[card(c) for c in col] for col in p["c"]]
            if self.seat(i) != YOU:
                player.hand = [HIDDEN] * p["h"]
        self._follow_your_hand(before, snap["p"][self.me]["h"])
        s.current_player = self.seat(frame["seat"])
        s.pending = [Decision(MAIN, player=self.seat(frame["seat"]))]
        self._legal = []

    def _public(self) -> dict:
        """Where the cards everybody sees are: {place: [cards]} (to see what moved)."""
        s = self.state
        out = {"line": list(s.draw_line), "pool": list(s.pool),
               "pile": s.discard[-1:], "in_play": [s.in_play] if s.in_play else []}
        for i, p in enumerate(s.players):
            for j, col in enumerate(p.collections):
                out[f"col{i}.{j}"] = list(col)
        out["pile_n"] = len(s.discard)
        return out

    def _follow_your_hand(self, before: dict, size: int) -> None:
        """A frame only says how many cards your hand has: keep its cards in step, so a
        card you pay or play leaves your hand as it lands (and flies FROM your hand),
        and a card you take from the Draw Line or the pile comes in at once. (A card from
        the deck is unknown here: it comes with the next view.)"""
        hand, now = self.state.players[YOU].hand, self._public()
        arrived, left = [], []
        for place in now:
            if place == "pile_n":
                continue
            old, new = list(before.get(place, [])), list(now[place])
            if place == "pile":                     # only the top card is known
                grew, shrank = now["pile_n"] > before["pile_n"], now["pile_n"] < before["pile_n"]
                old, new = ([] if grew else old if shrank else [], new if grew else [])
            for c in old:
                if c in new:
                    new.remove(c)
                else:
                    left.append(c)
            arrived += new
        for c in arrived:                           # out of your hand
            if len(hand) > size and c in hand:
                hand.remove(c)
        for c in left:                              # into it (left one place, landed nowhere)
            if len(hand) < size and c not in arrived and c is not HIDDEN:
                hand.append(c)

    def _apply_view(self, view: dict) -> None:
        """Everything you may see now: the table, your hand, your choices."""
        self.applied = True
        g, s = view["game"], self.state
        for entry in view["log"]:
            self._line(entry)
        s.draw_line = [card(c) for c in g["line"]]
        s.discard = [card(c) for c in g["discard"]]
        s.deck = [HIDDEN] * g["deck"]
        s.rice = g["rice"]
        s.deck_runouts = g["runouts"]
        s.turns_left = g["turnsLeft"]
        s.end_triggered_this_turn = bool(g.get("triggerTurn"))
        s.characters = [card(c) for c in g["characters"]]
        s.pool = [card(c) for c in g["pool"]]
        s.in_play = card(g["inPlay"])
        s.objectives = list(g.get("objectives") or [])
        s.current_player = self.seat(g["current"])
        s.starting_player = self.seat(g["starting"])
        for i, p in enumerate(g["players"]):
            player = s.players[self.seat(i)]
            player.collections = [[card(c) for c in col] for col in p["collections"]]
            player.hand = ([card(c) for c in p["hand"]] if p["hand"] is not None
                           else [HIDDEN] * p["handSize"])
            player.objective = p.get("objective")
        d = g.get("decision")
        if d is not None:
            s.pending = [Decision(
                d["kind"], player=YOU, card=card(d.get("card")),
                family=None if d.get("family") is None else FAMILY_KEYS.index(d["family"]),
                discount=d.get("discount", 0), optional=d.get("optional", False),
                budget=d.get("budget", 0), paid=d.get("paid", 0), count=d.get("count", 0),
                free=d.get("free", False), source=d.get("source", "hand"), cost=d.get("cost"),
                exclude=d.get("exclude"), rule=d.get("rule", ""),
                direction=d.get("direction", 0), cards=[card(c) for c in d.get("cards", [])])]
            cause = d.get("cause")
            s.cause = (self.seat(cause["seat"]), cause["card"]) if cause else None
        else:
            who = g["decider"]
            s.pending = [Decision(MAIN, player=self.seat(who) if who >= 0 else None)]
        if g["winners"] is not None:
            s.turns_left = 0
        self._legal = [self.table.decode(x["n"]) for x in g["legal"]]
        peek = g.get("peek")
        if peek is None:
            self.peek = None
        elif peek["target"] is None:
            self.peek = {"target": None}
        else:
            target = self.seat(peek["target"])
            s.players[target].hand = [card(c) for c in peek["hand"]]
            self.peek = {"target": target}
