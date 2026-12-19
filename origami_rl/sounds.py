"""Sound effects for the game window, made with maths (no sound files needed).

A sound is just a long list of numbers between -1 and 1 (the "samples"): the
position of the speaker, 44,100 times per second. So we can BUILD sounds:
  - a pure tone (a "beep") is a sine wave: sin(2 * pi * frequency * time)
  - a paper "swish" is random noise (random numbers), smoothed and faded
  - an "envelope" shapes the volume over time: quick start, then fade out
Then pygame plays the numbers through the speakers.
"""

import random
from pathlib import Path

import numpy as np
import pygame

from origami_rl.engine.rules import (
    Action, ChoosePlayer, ClaimObjective, CopyEffect, Discard, FishDraw, Give, MoveTo, Pass, Pay, Pick, Place,
    PlaceBottom, PlayCard, PlayDiscard, StartDraw, Take, TakeTopDiscard, UseEffect, UseSpecial,
)

RATE = 44_100  # samples per second (the standard for audio)

# Your own sound files: assets/sounds/<name>.mp3 (or .ogg / .wav) replaces the built-in one.
CUSTOM_DIR = Path(__file__).resolve().parents[1] / "assets" / "sounds"
CUSTOM_TYPES = (".mp3", ".ogg", ".wav")
# Music during a game: one of the files in assets/music, chosen at random for each game.
MUSIC_DIR = Path(__file__).resolve().parents[1] / "assets" / "music"
MUSIC_VOLUME = 0.35   # (quiet: the game's own sounds stay clear over it)


def custom_file(name: str) -> Path | None:
    """Your file for this sound, if there is one."""
    return next((CUSTOM_DIR / f"{name}{ext}" for ext in CUSTOM_TYPES
                 if (CUSTOM_DIR / f"{name}{ext}").exists()), None)


# --- Building blocks ------------------------------------------------------------------


def seconds(duration: float) -> np.ndarray:
    """The time of every sample: [0, 1/44100, 2/44100, ... up to duration]."""
    return np.arange(int(RATE * duration)) / RATE


def tone(freq: float, duration: float, decay: float = 8.0) -> np.ndarray:
    """A soft bell-like note: a sine wave (plus a quieter octave) that fades out."""
    t = seconds(duration)
    wave = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * 2 * freq * t)
    attack = np.minimum(1, t / 0.005)           # 5 ms fade-in, so it doesn't "click"
    return wave * attack * np.exp(-decay * t)   # exponential fade-out


def noise(duration: float, smooth: int, decay: float, rng: np.random.Generator) -> np.ndarray:
    """A paper-like swish: random numbers, smoothed (bigger smooth = duller), faded."""
    t = seconds(duration)
    raw = rng.uniform(-1, 1, len(t))
    soft = np.convolve(raw, np.ones(smooth) / smooth, mode="same")  # moving average
    soft /= np.abs(soft).max()
    attack = np.minimum(1, t / 0.003)
    return soft * attack * np.exp(-decay * t)


def sequence(*parts: tuple[float, np.ndarray]) -> np.ndarray:
    """Mix sounds that start at different times: sequence((0.0, a), (0.1, b))."""
    end = max(int(start * RATE) + len(s) for start, s in parts)
    out = np.zeros(end)
    for start, s in parts:
        i = int(start * RATE)
        out[i:i + len(s)] += s
    return out


def make_all(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Every sound of the game, as lists of samples."""
    C5, E5, G5, C6 = 523.3, 659.3, 784.0, 1046.5  # musical notes (Hz)
    return {
        "card":    noise(0.12, 6, 30, rng) * 0.6,                         # a card is played
        "take":    noise(0.09, 3, 45, rng) * 0.45,                        # take from the line
        "pay":     noise(0.07, 12, 60, rng) * 0.5 + tone(180, 0.07, 50) * 0.3,  # a soft tap
        "place":   noise(0.10, 20, 40, rng) * 0.6 + tone(110, 0.1, 35) * 0.5,   # thud on table
        "discard": noise(0.18, 4, 18, rng) * 0.4,                         # a longer swish
        "draw":    noise(0.15, 2, 22, rng) * 0.3,                         # start drawing
        "special": sequence((0, tone(G5, 0.4)), (0.07, tone(C6, 0.5))) * 0.35,  # magic chime
        "pass":    tone(330, 0.12, 30) * 0.2,                             # a small "nope"
        "turn":    tone(E5, 0.35, 10) * 0.25,                             # your turn
        "objective": sequence((0, tone(E5, 0.3)), (0.09, tone(G5, 0.3)),
                              (0.18, tone(C6, 0.6, 5))) * 0.3,           # an Objective taken
        "win":     sequence((0, tone(C5, 0.5)), (0.12, tone(E5, 0.5)),
                            (0.24, tone(G5, 0.5)), (0.36, tone(C6, 0.9, 4))) * 0.35,
        "lose":    sequence((0, tone(G5 / 2, 0.5)), (0.18, tone(E5 / 2, 0.5)),       # going down
                            (0.36, tone(C5 / 2, 1.0, 3))) * 0.3,
    }


# The order of the "Sounds" page (the same names as make_all).
PROJECT_SOUND_NAMES = ["card", "take", "pay", "place", "discard", "draw", "special", "pass",
                       "objective", "turn", "win", "lose"]


def sound_for(action: Action) -> str:
    """Which sound goes with which action."""
    if isinstance(action, (PlayCard, PlayDiscard)):
        return "card"
    if isinstance(action, (Take, TakeTopDiscard, FishDraw)):
        return "take"
    if isinstance(action, Pay):
        return "pay"
    if isinstance(action, (Place, PlaceBottom, MoveTo)):
        return "place"
    if isinstance(action, (Discard, Give)):
        return "discard"
    if isinstance(action, (UseSpecial, UseEffect, CopyEffect)):
        return "special"
    if isinstance(action, (StartDraw, Pick, ChoosePlayer)):
        return "draw"
    if isinstance(action, Pass):
        return "pass"
    if isinstance(action, ClaimObjective):
        return "objective"
    raise TypeError(f"unknown action: {action}")


# --- Playing them ----------------------------------------------------------------------


class Sounds:
    """Plays the game's sounds. If there is no sound card, it simply stays silent."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.sounds: dict[str, pygame.mixer.Sound] = {}
        self._music_on = False     # a track is playing (see music())
        self._tracks: list[Path] = []   # ...the tracks of assets/music, in turn
        self._track = 0                 # ...and which one is playing
        try:
            pygame.mixer.init(frequency=RATE, size=-16, channels=2)
        except pygame.error:
            return  # no audio device: the game works, just without sound
        _, _, channels = pygame.mixer.get_init()
        for name, samples in make_all(np.random.default_rng(0)).items():
            mine = custom_file(name)
            if mine is not None:
                try:
                    self.sounds[name] = pygame.mixer.Sound(str(mine))
                    continue
                except pygame.error:
                    pass   # a file pygame cannot read: the built-in sound
            pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)  # -> 16-bit numbers
            if channels > 1:
                pcm = np.repeat(pcm[:, None], channels, axis=1)        # same on each speaker
            self.sounds[name] = pygame.sndarray.make_sound(np.ascontiguousarray(pcm))

    def play(self, name: str, volume: float = 1.0) -> None:
        if self.enabled and name in self.sounds:
            channel = self.sounds[name].play()
            if channel is not None:
                channel.set_volume(volume)

    def action(self, action: Action, by_opponent: bool) -> None:
        """The sound of an action; the opponent's are a little quieter."""
        self.play(sound_for(action), 0.6 if by_opponent else 1.0)

    def music(self, wanted: bool) -> None:
        """Call it every frame: True while a game is being played. When it becomes True a
        track of assets/music starts, chosen at random; when it ends the next one plays,
        round and round (with two tracks: one, the other, the first again...). When it
        becomes False (the game is over, you left it, or the sound is off) it fades out."""
        try:
            if wanted == self._music_on:
                if wanted and self._tracks and not pygame.mixer.music.get_busy():
                    self._track = (self._track + 1) % len(self._tracks)   # ended: the next
                    self._play_track(fade_ms=0)
                return
            self._music_on = wanted
            if not wanted:
                pygame.mixer.music.fadeout(1200)
                return
            self._tracks = sorted(p for p in MUSIC_DIR.glob("*")
                                  if p.suffix.lower() in CUSTOM_TYPES)
            if self._tracks:
                self._track = random.randrange(len(self._tracks))
                self._play_track(fade_ms=1500)
        except pygame.error:
            self._tracks = []   # no audio device, or a file pygame cannot read: no music

    def _play_track(self, fade_ms: int) -> None:
        pygame.mixer.music.load(str(self._tracks[self._track]))
        pygame.mixer.music.set_volume(MUSIC_VOLUME)
        pygame.mixer.music.play(fade_ms=fade_ms)      # once: then music() plays the next

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        return self.enabled


# --- For the web version -------------------------------------------------------------------


def save_wavs(folder) -> list[str]:
    """Write every sound as a .wav file (the same numbers the game window plays), so the
    web version (anki/frontend/origami/sounds) sounds exactly the same."""
    import wave
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for name, samples in make_all(np.random.default_rng(0)).items():
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")      # 16-bit numbers, mono
        with wave.open(str(folder / f"{name}.wav"), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(pcm.tobytes())
        names.append(name)
    return names


if __name__ == "__main__":
    # PYTHONPATH=. .venv/Scripts/python -m origami_rl.sounds [folder]
    import sys
    from pathlib import Path
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "frontend" / "origami" / "sounds"
    print("saved", ", ".join(save_wavs(target)), "in", target)
