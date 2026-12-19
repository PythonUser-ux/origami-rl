"""A one-line text box for the window: the chat, your nickname, the players' names.

What it does, like the text boxes of a web page:
- a thin cursor that fades in and out smoothly (solid while you type);
- arrows, Home and End move it; typing goes where it is;
- Backspace and Delete, held down, keep deleting (faster and faster);
  Ctrl + Backspace / Delete: a whole word;
- the grey hint (placeholder) only while the box is empty AND not being typed in.

    field = TextField(max_len=200)
    field.handle(event)       # -> "enter", "escape", True (used) or False (not a typing key)
    field.draw(surface, font, rect, hint="Write here", focused=True)
"""

import math

import pygame

REPEAT_WAIT_MS = 380     # holding a key: it repeats after this...
REPEAT_FIRST_MS = 55     # ...every this long at first...
REPEAT_FASTEST_MS = 18   # ...getting faster down to this
BLINK_MS = 1000          # the cursor fades out and in once a second
REPEATING = (pygame.K_BACKSPACE, pygame.K_DELETE, pygame.K_LEFT, pygame.K_RIGHT)


class TextField:
    def __init__(self, text: str = "", max_len: int = 200):
        self.text = text[:max_len]
        self.max_len = max_len
        self.caret = len(self.text)    # where typing goes: 0 = before the first character
        self._held = None              # (key, ctrl, when it repeats next, how many repeats)
        self._typed_at = 0             # when the text last changed (the cursor stays solid)
        self._scroll = 0               # pixels of text hidden on the left (long text)

    def set(self, text: str) -> None:
        """Replace the text (the cursor goes to its end)."""
        self.text = text[:self.max_len]
        self.caret = len(self.text)
        self._held = None

    # --- Keys ------------------------------------------------------------------------------

    def handle(self, event):
        """A typed character or a key. Returns "enter", "escape", True if the field used it,
        False if it is not a typing key (then it may be a shortcut of the screen)."""
        if event.type == pygame.TEXTINPUT:
            self._insert(event.text)
            return True
        if event.type == pygame.KEYUP:
            if self._held and event.key == self._held[0]:
                self._held = None
            return False
        if event.type != pygame.KEYDOWN:
            return False
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            return "enter"
        if event.key == pygame.K_ESCAPE:
            return "escape"
        ctrl = bool(getattr(event, "mod", 0) & pygame.KMOD_CTRL)
        if event.key in REPEATING:
            self._do(event.key, ctrl)
            self._held = (event.key, ctrl, pygame.time.get_ticks() + REPEAT_WAIT_MS, 0)
            return True
        if event.key == pygame.K_HOME:
            self.caret = 0
        elif event.key == pygame.K_END:
            self.caret = len(self.text)
        elif ctrl and event.key == pygame.K_v:             # paste
            try:
                pasted = pygame.scrap.get_text() if pygame.scrap.get_init() else ""
            except (pygame.error, AttributeError):
                pasted = ""
            self._insert((pasted or "").replace("\n", " "))
        else:
            # letters come as TEXTINPUT: their KEYDOWN is "used" too, so that typing "m"
            # in the box does not also switch the sound off
            return getattr(event, "unicode", "") != "" or event.key == pygame.K_SPACE
        self._typed_at = pygame.time.get_ticks()
        return True

    def _insert(self, s: str) -> None:
        s = s[:self.max_len - len(self.text)]
        if s:
            self.text = self.text[:self.caret] + s + self.text[self.caret:]
            self.caret += len(s)
        self._typed_at = pygame.time.get_ticks()

    def _word_start(self, i: int) -> int:
        """Where the word before position i starts (spaces before it included)."""
        while i > 0 and self.text[i - 1] == " ":
            i -= 1
        while i > 0 and self.text[i - 1] != " ":
            i -= 1
        return i

    def _word_end(self, i: int) -> int:
        n = len(self.text)
        while i < n and self.text[i] == " ":
            i += 1
        while i < n and self.text[i] != " ":
            i += 1
        return i

    def _do(self, key, ctrl: bool) -> None:
        """One step of a key that repeats when held."""
        c = self.caret
        if key == pygame.K_BACKSPACE and c > 0:
            start = self._word_start(c) if ctrl else c - 1
            self.text, self.caret = self.text[:start] + self.text[c:], start
        elif key == pygame.K_DELETE and c < len(self.text):
            end = self._word_end(c) if ctrl else c + 1
            self.text = self.text[:c] + self.text[end:]
        elif key == pygame.K_LEFT:
            self.caret = self._word_start(c) if ctrl else max(0, c - 1)
        elif key == pygame.K_RIGHT:
            self.caret = self._word_end(c) if ctrl else min(len(self.text), c + 1)
        self._typed_at = pygame.time.get_ticks()

    def repeat(self, now: int) -> None:
        """Called every frame (by draw): a key still held down acts again."""
        if self._held is None:
            return
        key, ctrl, at, count = self._held
        if not pygame.key.get_pressed()[key]:       # (its KEYUP went elsewhere)
            self._held = None
            return
        while now >= at:
            self._do(key, ctrl)
            count += 1
            at += max(REPEAT_FASTEST_MS, REPEAT_FIRST_MS - 4 * count)
        self._held = (key, ctrl, at, count)

    # --- Drawing ---------------------------------------------------------------------------

    def draw(self, surface, font, rect: pygame.Rect, hint: str = "", focused: bool = True,
             colour=(245, 245, 240), hint_colour=(150, 160, 165), caret_colour=None,
             pad: int = 10, hint_while_typing: bool = False) -> None:
        """The text (or the hint) inside rect, and the cursor when focused. The hint shows
        while the box is empty and not being typed in (or, hint_while_typing: whenever
        it is empty, for a box that is typed in from the start: "Type a name, Enter")."""
        now = pygame.time.get_ticks()
        if focused:
            self.repeat(now)
        else:
            self._held = None
        inner = rect.inflate(-2 * pad, 0)
        y = rect.centery - font.get_height() // 2
        if not self.text:
            self._scroll = 0
            if hint and (not focused or hint_while_typing):   # (typing in it: no hint)
                img = font.render(hint, True, hint_colour)
                surface.blit(img, (inner.x, y), area=pygame.Rect(0, 0, inner.w, img.get_height()))
        else:
            caret_x = font.size(self.text[:self.caret])[0]
            # keep the cursor in sight: scroll the text sideways when it is long
            if caret_x - self._scroll > inner.w - 2:
                self._scroll = caret_x - inner.w + 2
            elif caret_x - self._scroll < 0:
                self._scroll = caret_x
            self._scroll = max(0, min(self._scroll, max(0, font.size(self.text)[0] - inner.w + 2)))
            img = font.render(self.text, True, colour)
            surface.blit(img, (inner.x, y),
                         area=pygame.Rect(self._scroll, 0, inner.w, img.get_height()))
        if focused:
            x = inner.x + font.size(self.text[:self.caret])[0] - self._scroll
            since = now - self._typed_at
            # solid just after typing; then a smooth fade out and in
            alpha = 1.0 if since < 500 else 0.5 + 0.5 * math.cos(2 * math.pi * (since - 500) / BLINK_MS)
            if alpha > 0.05:
                base = caret_colour or colour
                bg = surface.get_at((min(max(x, 0), surface.get_width() - 1), rect.centery))
                c = [round(bg[i] + (base[i] - bg[i]) * alpha) for i in range(3)]
                pygame.draw.line(surface, c, (x, y + 1), (x, y + font.get_height() - 2), 2)
