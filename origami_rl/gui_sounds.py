"""The "Sounds" page of the start screen: every sound of the game, the file it would be
replaced by, and when it plays. Click a row to listen.

To try a new sound, put it in assets/sounds/<name>.mp3 (or .ogg / .wav): the game uses
it instead of the built-in one (see sounds.py, custom_file).
"""

import pygame

from origami_rl.i18n import t
from origami_rl.sounds import CUSTOM_DIR, PROJECT_SOUND_NAMES, custom_file

WHITE = (245, 245, 240)
GREY = (150, 170, 160)
GLOW = (255, 214, 0)
BUTTON = (40, 60, 90)
BUTTON_HOVER = (70, 100, 150)
BACKGROUND = (24, 92, 60)
KEYS = "1234567890-="          # one key per row, to listen without the mouse


class SoundsPage:
    def __init__(self, surface, sounds, back):
        self.surface = surface
        self.sounds = sounds          # sounds.Sounds (or None: nothing to play)
        self.back = back
        self.buttons: list[tuple[pygame.Rect, callable]] = []
        self.playing: str | None = None
        self.title = pygame.font.SysFont("arial", 38, bold=True)
        self.font = pygame.font.SysFont("arial", 22)
        self.small = pygame.font.SysFont("arial", 17)

    def listen(self, name: str) -> None:
        self.playing = name
        if self.sounds is not None:
            was = self.sounds.enabled
            self.sounds.enabled = True        # here you always hear it, even when muted
            self.sounds.play(name)
            self.sounds.enabled = was

    def key(self, event) -> bool:
        if event.type != pygame.KEYDOWN:
            return False
        if event.key == pygame.K_ESCAPE:
            self.back()
            return True
        char = event.unicode
        if char and char in KEYS[:len(PROJECT_SOUND_NAMES)]:
            self.listen(PROJECT_SOUND_NAMES[KEYS.index(char)])
            return True
        return False

    def click(self, pos) -> None:
        for rect, on_click in self.buttons:
            if rect.collidepoint(pos):
                on_click()
                return

    def _text(self, text, pos, font=None, color=WHITE):
        self.surface.blit((font or self.font).render(text, True, color), pos)

    def draw(self, hover_pos) -> None:
        s = self.surface
        self.buttons = []
        s.fill(BACKGROUND)
        self._text(t("sounds_title"), (100, 40), self.title, GLOW)
        self._text(t("sounds_intro"), (100, 96), self.small, GREY)
        folder = CUSTOM_DIR.relative_to(CUSTOM_DIR.parents[1]).as_posix()
        self._text(t("sounds_custom", folder=folder), (100, 120), self.small, GREY)

        self._text(t("sounds_head_file"), (190, 160), self.small, GREY)
        self._text(t("sounds_head_when"), (520, 160), self.small, GREY)
        for i, name in enumerate(PROJECT_SOUND_NAMES):
            y = 188 + i * 46
            row = pygame.Rect(100, y, 1240, 40)
            hovered = row.collidepoint(hover_pos)
            pygame.draw.rect(s, BUTTON_HOVER if hovered else BUTTON, row, border_radius=8)
            if self.playing == name:
                pygame.draw.rect(s, GLOW, row, width=2, border_radius=8)
            # a "play" triangle, and the key that plays it
            pygame.draw.polygon(s, GLOW, [(118, y + 10), (118, y + 30), (136, y + 20)])
            self._text(KEYS[i], (148, y + 10), self.small, GREY)
            mine = custom_file(name)
            file = mine.name if mine else f"{name}.mp3"
            tag = t("sounds_yours") if mine else t("sounds_builtin")
            self._text(file, (190, y + 8), self.font, GLOW if mine else WHITE)
            self._text(f"({tag})", (360, y + 11), self.small, GREY)
            self._text(t(f"sound_{name}"), (520, y + 8))
            self.buttons.append((row, lambda n=name: self.listen(n)))

        rect = pygame.Rect(1180, 812, 160, 50)
        pygame.draw.rect(s, BUTTON_HOVER if rect.collidepoint(hover_pos) else BUTTON, rect,
                         border_radius=8)
        img = self.font.render(t("setup_back"), True, WHITE)
        s.blit(img, img.get_rect(center=rect.center))
        self.buttons.append((rect, self.back))
        self._text(t("sounds_keys"), (100, 826), self.small, GREY)
