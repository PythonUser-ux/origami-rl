"""The Multiplayer pages of the game window: joining the online room, and its waiting
room. The game itself is drawn by gui_table, like a local one (online.OnlineGame).

  start screen --Multiplayer--> "Play online" (nickname, Admin switch, colour) --Join--> the room
  the Admin switch: turning it on asks for the site's Origami pattern (the one that opens
  Origami on the lock screen), drawn on a 3 x 3 pad; the server checks it, and only then
  the switch stays on, and you join as an admin
  the room: who is there; an admin starts the game with the start screen's choices
  a game starts --> the table (the window's "game" mode); it ends and the admin brings
  everybody back --> the room again

OnlineScreen also keeps the connection going while a game is shown: the window calls
update() every frame, in both modes.
"""

import json
from pathlib import Path

import pygame

from origami_rl.gui_setup import (BACKGROUND, BUTTON, BUTTON_HOVER, BUTTON_ON, GLOW, GREY, WHITE,
                                  Button)
from origami_rl.i18n import t
from origami_rl.online import (COLORS, MIN_DOTS, POLL_MS, SERVER, Connection, OnlineGame, add_dot,
                               error_text, room_config)

PROFILE_FILE = Path(".online_profile.json")   # your nickname, colour and room pass
MAX_NAME = 20
GAME_TAGS = ("act", "undo", "look", "close_look", "bot", "rename")
RED = (230, 90, 80)


def _rgb(color: str) -> tuple:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


class OnlineScreen:
    def __init__(self, surface, settings, back, play, show_room, server: str = SERVER,
                 post=None, profile_file: Path = PROFILE_FILE, images=None):
        """back(): to the start screen. play(game): show this OnlineGame on the table.
        show_room(): show this screen again (the game ended, everybody back in the room).
        post: tests answer the requests themselves (no internet)."""
        self.surface = surface
        self.settings = settings
        self.images = images             # the card pictures (the Characters in the room)
        self.back, self.play, self.show_room = back, play, show_room
        self.server, self._post, self.profile_file = server, post, profile_file
        self.font = pygame.font.SysFont("arial", 20)
        self.small = pygame.font.SysFont("arial", 16)
        self.heading = pygame.font.SysFont("arial", 36, bold=True)
        self.buttons: list[Button] = []
        self.page = "join"               # "join" (nickname, colour) or "room"
        self.net: Connection | None = None
        self.view: dict | None = None    # the room as the server last showed it
        self.game: OnlineGame | None = None
        self.error = ""
        self.on_action = None            # the window's sounds, for the game
        self.edit_game = None            # function: the start screen, to choose the game
        self.watching: set = set()       # people the admin left out of the game (their ids)
        self._next_poll = 0
        self._starting = False           # Start pressed: the settings are on their way
        self.admin_pattern = ""          # the Admin switch: the right pattern, "" = off
        self.pad: list | None = None     # the pattern pad, while open: the dots drawn
        self._pressing = False           # ...the mouse button is down on it
        self._checker: Connection | None = None   # asking the server "is it the pattern?"
        profile = self._load_profile()
        self.name = profile.get("name", "")
        self.color = profile.get("color") if profile.get("color") in COLORS else COLORS[5]
        self._token = profile.get("token", "")

    # --- the profile (kept between sessions: the same nickname gets its seat back) --------

    def _load_profile(self) -> dict:
        try:
            return json.loads(self.profile_file.read_text())
        except (OSError, ValueError):
            return {}

    def _save_profile(self) -> None:
        try:
            self.profile_file.write_text(json.dumps(
                {"name": self.name, "color": self.color, "token": self.net.token if self.net else ""}))
        except OSError:
            pass

    # --- actions --------------------------------------------------------------------------

    def enter(self) -> None:
        """The Multiplayer button: the join page (your nickname already written)."""
        self.page, self.error = "join", ""

    def join(self) -> None:
        if not self.name.strip():
            self.error = error_text("name_required")
            return
        self.net = Connection(self.server, post=self._post)
        self.net.token = self._token
        self.error = t("online_connecting")
        self.net.send("join", name=self.name.strip(), color=self.color,
                      admin=bool(self.admin_pattern), pattern=self.admin_pattern or None)

    # --- the Admin switch ----------------------------------------------------------------------

    def toggle_admin(self) -> None:
        """Off: at once. On: first the pattern (the pad opens)."""
        if self.admin_pattern:
            self.admin_pattern = ""
        else:
            self.pad, self.error = [], ""

    def _pad_dot(self, pos) -> int | None:
        for i in range(9):
            x, y = 610 + (i % 3) * 110, 340 + (i // 3) * 110
            if (pos[0] - x) ** 2 + (pos[1] - y) ** 2 <= 40 ** 2:
                return i
        return None

    def drag(self, kind: str, pos) -> None:
        """The mouse on the pad: "down" starts a drawing, "move" adds dots, "up" ends it."""
        if self.pad is None:
            return
        if kind == "down":
            self.pad, self._pressing = [], True
        if not self._pressing:
            return
        dot = self._pad_dot(pos)
        if dot is not None:
            add_dot(self.pad, dot)
        if kind == "up":
            self._pressing = False
            if len(self.pad) < MIN_DOTS:
                self.pad = []
                return
            code, self.pad = "".join(map(str, self.pad)), None
            self._checker = Connection(self.server, post=self._post)
            self._checker.send("check_admin", tag=code, pattern=code)
            self.error = t("online_checking")

    def leave(self) -> None:
        """Back to the start screen. In a game your seat is kept: join again to go on."""
        if self.net is not None:
            self.net.send("leave")
        self.net, self.view, self.game, self.page = None, None, None, "join"
        self.back()

    def start_game(self) -> None:
        """An admin's Start: first the room's settings (from the start screen), then Start."""
        people = len(self.players_in())
        try:
            config = room_config(self.settings, people, self.watching & self._here())
        except ValueError as problem:
            self.error = str(problem)
            return
        self.error, self._starting = "", True
        self.net.send("config", config=config)

    def back_to_room(self) -> None:
        """An admin, after a game: everybody back to the waiting room."""
        if self.net is not None and self.is_admin():
            self.net.send("lobby")

    def _here(self) -> set:
        return {p["pub"] for p in self.view["people"] if p["online"]}

    def players_in(self) -> list:
        """The people who will play: everybody in the room, but those left out (max 6)."""
        return [p for p in self.view["people"]
                if p["online"] and p["pub"] not in self.watching][:6]

    def toggle_watching(self, pub: str) -> None:
        """A click on a person in the seats: out of the game (watches), or back in."""
        self.watching ^= {pub}

    def is_admin(self) -> bool:
        return bool(self.view and (self.view.get("you") or {}).get("admin"))

    # --- talking to the server (every frame) ------------------------------------------------

    def update(self, now: int) -> None:
        if self._checker is not None:     # the pattern's answer: the switch goes on, or not
            for code, reply, error in self._checker.replies():
                self._checker = None
                self.error = ""           # (a wrong pattern: no message, the switch stays off)
                if reply and reply.get("admin"):
                    self.admin_pattern = code
        if self.net is None:
            return
        for tag, reply, error in self.net.replies():
            self._answer(tag, reply, error)
            if self.net is None:
                return
        if self.net.waiting == 0 and now >= self._next_poll and self.net.token:
            since = self.game.seen if self.game is not None else None
            self.net.send("view", since=since)
            self._next_poll = now + POLL_MS

    def _answer(self, tag, reply, error) -> None:
        if error:
            if self.game is not None and tag in GAME_TAGS:
                self.game.receive(tag, None, error)
            else:
                self.error = error_text(error)
                self._starting = False
                if tag == "join":
                    self.net = None
            return
        if tag == "join":
            self.net.token = reply["token"]
            self.error = ""
            self._save_profile()
            reply = reply["view"]
        if tag == "config" and self._starting:
            self._starting = False
            self.net.send("start")
        if reply and reply.get("phase"):
            self._room_view(reply)
        if self.game is not None and tag in GAME_TAGS:
            self.game.receive(tag, reply, None)

    def _room_view(self, view: dict) -> None:
        """A new picture of the room: the waiting room, or a game (yours, or a new one)."""
        self.view = view
        playing = view["phase"] in ("playing", "over") and view.get("game") and view["me"] >= 0
        if playing:
            deal = (view["game"].get("deal") or {}).get("id")
            if self.game is None or self.game.deal_id != deal:
                self.game = OnlineGame(self.net, view, self.on_action)
                self.play(self.game)
            else:
                self.game.absorb(view)
            return
        self.page = "room"
        if self.game is not None:          # the game ended: everybody back in the room
            self.game = None
            self.show_room()

    # --- drawing ------------------------------------------------------------------------------

    def text(self, text, pos, font=None, color=WHITE):
        self.surface.blit((font or self.font).render(text, True, color), pos)

    def button(self, label, rect, on_click, hover_pos, selected=False):
        rect = pygame.Rect(rect)
        color = BUTTON_ON if selected else (BUTTON_HOVER if rect.collidepoint(hover_pos) else BUTTON)
        pygame.draw.rect(self.surface, color, rect, border_radius=8)
        img = self.font.render(label, True, WHITE)
        self.surface.blit(img, img.get_rect(center=rect.center))
        self.buttons.append(Button(rect, on_click))

    def draw(self, hover_pos) -> None:
        self.buttons = []
        self.surface.fill(BACKGROUND)
        if self.page == "join" or self.view is None:
            self._draw_join(hover_pos)
        else:
            self._draw_room(hover_pos)
        if self.error:
            img = self.font.render(self.error, True, RED if self.error != t("online_connecting")
                                   else GLOW)
            self.surface.blit(img, img.get_rect(center=(720, 700)))

    def _draw_join(self, hover_pos) -> None:
        img = self.heading.render(t("online_title"), True, WHITE)
        self.surface.blit(img, img.get_rect(center=(720, 150)))
        self.text(t("online_nickname"), (470, 270))
        box = pygame.Rect(470, 300, 500, 46)
        pygame.draw.rect(self.surface, (20, 30, 45), box, border_radius=8)
        pygame.draw.rect(self.surface, GLOW, box, width=2, border_radius=8)
        caret = "|" if pygame.time.get_ticks() // 500 % 2 == 0 else ""
        self.text(self.name + caret, (box.x + 14, box.y + 11))
        # the Admin switch, under the nickname
        switch = pygame.Rect(470, 366, 56, 30)
        on = bool(self.admin_pattern)
        pygame.draw.rect(self.surface, GLOW if on else (70, 85, 80), switch, border_radius=15)
        pygame.draw.circle(self.surface, WHITE, (switch.right - 15 if on else switch.x + 15,
                                                 switch.centery), 12)
        self.text(t("online_admin_switch"), (switch.right + 14, switch.y + 4))
        self.buttons.append(Button(switch.inflate(120, 10).move(60, 0), self.toggle_admin))
        self.text(t("online_color"), (470, 420))
        for i, color in enumerate(COLORS):
            center = (490 + i * 60, 476)
            pygame.draw.circle(self.surface, _rgb(color), center, 20)
            if color == self.color:
                pygame.draw.circle(self.surface, WHITE, center, 25, width=3)
            rect = pygame.Rect(center[0] - 24, center[1] - 24, 48, 48)
            self.buttons.append(Button(rect, lambda c=color: setattr(self, "color", c)))
        self.button(t("online_join"), (620, 550, 200, 54), self.join, hover_pos)
        self.button(t("online_back"), (140, 790, 200, 50), self.leave, hover_pos)
        if self.pad is not None:
            self._draw_pad(hover_pos)

    def _draw_pad(self, hover_pos) -> None:
        """The pattern pad, over the page: 3 x 3 dots; drawn ones lit and joined."""
        self.buttons = []                 # (only the pad's own buttons while it is open)
        box = pygame.Rect(460, 170, 520, 580)
        pygame.draw.rect(self.surface, (20, 30, 45), box, border_radius=16)
        pygame.draw.rect(self.surface, GLOW, box, width=2, border_radius=16)
        img = self.font.render(t("online_admin_draw"), True, WHITE)
        self.surface.blit(img, img.get_rect(center=(720, 220)))
        spots = [(610 + (i % 3) * 110, 340 + (i // 3) * 110) for i in range(9)]
        if len(self.pad) > 1:
            pygame.draw.lines(self.surface, GLOW, False, [spots[i] for i in self.pad], 6)
        for i, spot in enumerate(spots):
            pygame.draw.circle(self.surface, GLOW if i in self.pad else (120, 135, 130), spot,
                               16 if i in self.pad else 12)
        self.button(t("online_cancel"), (620, 680, 200, 46), self._close_pad, hover_pos)

    def _close_pad(self) -> None:
        self.pad, self._pressing = None, False

    def _draw_room(self, hover_pos) -> None:
        v = self.view
        img = self.heading.render(t("online_room"), True, WHITE)
        self.surface.blit(img, img.get_rect(center=(720, 90)))
        people = [p for p in v["people"] if p["online"] or p["seated"]]
        self.text(t("online_people", n=len(people)), (200, 160), self.font, GLOW)
        me = (v.get("you") or {}).get("pub")
        for i, p in enumerate(people[:14]):
            y = 200 + i * 38
            pygame.draw.circle(self.surface, _rgb(p["color"]), (215, y + 12), 11)
            tags = [t("online_you")] if p["pub"] == me else []
            if p["admin"]:
                tags.append(t("online_admin"))
            if p["seated"]:
                tags.append(t("online_seated"))
            if not p["online"]:
                tags.append(t("online_offline"))
            label = p["name"] + (f"   ({', '.join(tags)})" if tags else "")
            self.text(label, (240, y), self.font, WHITE if p["online"] else GREY)
        x = 700
        if v["phase"] != "lobby":
            self.text(t("online_watching"), (x, 200), self.font, GLOW)
        elif self.is_admin():
            y = self._draw_deck(x, 170)
            y = self._draw_seats(x, y + 20, hover_pos)
            self.button(t("online_start"), (x, y + 20, 260, 54), self.start_game, hover_pos)
            if self.edit_game is not None:
                self.button(t("online_choose_game"), (x + 280, y + 20, 260, 54), self.edit_game,
                            hover_pos)
        else:
            self.text(t("online_waiting_admin"), (x, 200), self.font, GLOW)
        self.button(t("online_leave"), (140, 790, 240, 50), self.leave, hover_pos)

    def _draw_deck(self, x: int, y: int) -> int:
        """The game to be started, as pictures: each family's symbol (x2, x3: its copies),
        the Characters' cards, the Objectives. Returns the y under it."""
        from origami_rl.engine.cards import CHARACTER_PAIRS, FAMILY_KEYS
        from origami_rl.family_symbols import family_icon
        s = self.settings
        if any(s.customised(key) for key in FAMILY_KEYS):    # (single cards: not online)
            self.text(self.fit(t("online_no_custom"), 640), (x, y), self.small, RED)
            return y + 30
        cx = x
        for key in FAMILY_KEYS:
            n = s.copies.get(key, 0)
            if not n:
                continue
            self.surface.blit(family_icon(key, 44), (cx, y))
            if n > 1:
                self.text(f"x{n}", (cx + 46, y + 24), self.small, GLOW)
            cx += 44 + (34 if n > 1 else 14)
            if cx > x + 600:
                cx, y = x, y + 52
        bottom = y + 44
        if s.characters or s.objectives:   # the Characters (and Objectives): a row below
            cx, y = x, y + 56
            bottom = y + 60
        for name in sorted(s.characters):
            picture = CHARACTER_PAIRS[name][0]
            if self.images is not None:
                self.images.blit_card(self.surface, picture, ((cx, y), (40, 60)))
            cx += 46
        if s.objectives:
            box = pygame.Rect(cx + 6, y + 12, 44, 36)   # an Objective card, with how many
            pygame.draw.rect(self.surface, (230, 214, 170), box, border_radius=5)
            pygame.draw.rect(self.surface, GLOW, box, width=2, border_radius=5)
            img = self.font.render(str(s.objectives_dealt()), True, (40, 40, 40))
            self.surface.blit(img, img.get_rect(center=box.center))
        return bottom

    def _draw_seats(self, x: int, y: int, hover_pos=(0, 0)) -> int:
        """Who will sit at the table, seat by seat: the people in the room first (in the
        order they came), then the computer players from the start screen, as many as
        the seats left (red: an AI the site does not have). A click on a person leaves
        them out: they go to the Watching list (a click there: back in). Returns the y
        under it."""
        from origami_rl.gui_controller import opponent_label
        v, s = self.view, self.settings
        people = self.players_in()
        bots = room_config(s, len(people))["bots"] if not any(
            s.customised(k) for k in s.copies) else []
        site = {ai["id"] for ai in v.get("catalog") or []}
        rows = [(p["name"], _rgb(p["color"]), WHITE) for p in people]
        for b in bots:
            kind = "ai:" + b["ai"] if b["kind"] == "ai" else b["kind"]
            missing = b["kind"] == "ai" and b["ai"] not in site
            rows.append((b["name"] or opponent_label(kind), (148, 163, 184),
                         RED if missing else WHITE))
        for i, (name, dot, color) in enumerate(rows):
            row_y = y + i * 34
            self.text(f"{i + 1}", (x, row_y), self.small, GREY)
            if i >= len(people):           # a computer player: a little screen
                pygame.draw.rect(self.surface, dot, (x + 24, row_y + 3, 20, 15), border_radius=3)
                pygame.draw.rect(self.surface, dot, (x + 30, row_y + 18, 8, 3))
            else:
                pygame.draw.circle(self.surface, dot, (x + 34, row_y + 10), 9)
                self._person_button(pygame.Rect(x + 20, row_y - 4, 400, 30), people[i]["pub"],
                                    hover_pos)
            self.text(self.fit(name, 560), (x + 56, row_y - 1), self.font, color)
        y += len(rows) * 34
        if any(c == RED for _, _, c in rows):
            self.text(self.fit(t("online_ai_missing_short"), 640), (x, y), self.small, RED)
            y += 24
        out = [p for p in v["people"] if p["online"] and p["pub"] in self.watching]
        if out:                            # left out: they watch the game
            self.text(t("online_watchers"), (x, y + 6), self.small, GLOW)
            y += 32
            for p in out:
                pygame.draw.circle(self.surface, _rgb(p["color"]), (x + 34, y + 10), 9, width=2)
                self._person_button(pygame.Rect(x + 20, y - 4, 400, 30), p["pub"], hover_pos)
                self.text(self.fit(p["name"], 560), (x + 56, y - 1), self.font, GREY)
                y += 34
        self.text(t("online_click_to_watch"), (x, y + 4), self.small, GREY)
        return y + 28

    def _person_button(self, rect, pub, hover_pos) -> None:
        if rect.collidepoint(hover_pos):
            pygame.draw.rect(self.surface, (40, 80, 60), rect, border_radius=6)
        self.buttons.append(Button(rect, lambda: self.toggle_watching(pub)))

    def fit(self, text: str, width: int) -> str:
        while text and self.font.size(text)[0] > width:
            text = text[:-2] + "…"
        return text

    # --- input ---------------------------------------------------------------------------------

    def click(self, pos) -> None:
        for button in reversed(self.buttons):
            if button.rect.collidepoint(pos):
                button.on_click()
                return
        if self.pad is not None:          # on the pad: a drawing starts
            self.drag("down", pos)

    def key(self, event) -> bool:
        """Typing the nickname on the join page (Enter: join). True if the key was used."""
        if self.page != "join" or self.pad is not None:
            return False
        if event.type == pygame.TEXTINPUT:
            self.name = (self.name + event.text)[:MAX_NAME]
            return True
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_BACKSPACE:
                self.name = self.name[:-1]
                return True
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.join()
                return True
        return False
