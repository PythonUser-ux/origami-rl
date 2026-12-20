"""Origami as a real game window, with the card pictures.

Run it from the project folder with:
    python -m origami_rl.gui                (then choose everything on the start screen)
    python -m origami_rl.gui --lang it      (start in Italian)

Keys: M = sound on/off, L = language (English/Italiano), N = new game with the same
settings (when it's over), Esc = back to the start screen (on the start screen: quit).

How to play: legal choices glow yellow. Click a glowing card, a glowing
collection slot, or one of the buttons on the right. Hover any card to see it big.
"""

import argparse
import copy
import json
import os
import random
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pygame

from origami_rl.engine.rules import Pass, StartDraw, Take, TakeTopDiscard, winners
from origami_rl.engine.state import MAIN, REPLACE_LINE
from origami_rl.i18n import get_language, next_language, set_language, t
from origami_rl.gui_lab import LabScreen, set_lab_width
from origami_rl.gui_online import OnlineScreen
from origami_rl.gui_setup import SetupScreen, Settings
from origami_rl import gui_tutorial, gui_deal, prefs
from origami_rl.sounds import Sounds

# The game's logic and its table now live in their own files; these names are imported
# here too, so `from origami_rl.gui import Controller` (tests, scripts) keeps working.
from origami_rl.gui_controller import (  # noqa: F401
    OPPONENT, UNDO, YOU, Controller, DrawTake, make_opponent, opponent_label, payment_ways,
)
from origami_rl.gui_table import (  # noqa: F401
    BACK, BIG, CARD_DIR, HAND, HEIGHT, LOG_KEEP, LOG_SHOWN, MAX_GAME_WIDTH, OPPONENT_DELAY_MS,
    WIDTH, Images, Screen, Target, cause_text, end_message, tutorial_zones,
)


# --- Fitting the game into any window size ---------------------------------------------
# The game is always drawn on a CANVAS of WIDTH x HEIGHT pixels (in memory). Each frame the
# canvas is shrunk (or grown) to fit the real window, keeping its shape; any leftover
# space becomes black bars. Mouse positions are converted back the other way.


# --- Refresh: restart the program with the newest code, keeping your choices ------------

PROJECT = Path(__file__).resolve().parents[1]
ICON_FILE = PROJECT / "assets" / "icon" / "bee.png"   # made by tools/make_icon.py (not in git)


def own_taskbar_button() -> None:
    """On Windows: the game gets its own taskbar button, with its own icon (without this,
    Windows shows the game under Python, with Python's icon). Before the window opens."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Origami.Game")
        except (AttributeError, OSError):
            pass


def set_window_icon() -> None:
    """The bee of the Ape card as the window's icon (top-left corner, Alt+Tab, taskbar).
    No icon file: the usual icon."""
    if ICON_FILE.exists():
        try:
            pygame.display.set_icon(pygame.image.load(str(ICON_FILE)))
        except pygame.error:
            pass


RESTORE_FILE = PROJECT / ".refresh_state.json"   # written just before a refresh, then deleted


def save_for_refresh(mode: str, settings: Settings, lab: LabScreen, sounds: Sounds,
                     window_size, fullscreen: bool = False) -> None:
    """Write down everything needed to come back to the same place after a restart."""
    state = {
        "mode": "lab" if mode == "lab" else "setup",  # a game in progress is not kept
        "language": get_language(),
        "muted": not sounds.enabled,
        "window": list(window_size),
        "fullscreen": fullscreen,
        "settings": settings_dict(settings),
        "lab_conditions": settings_dict(lab.game_settings),
        "lab": asdict(lab.train),
    }
    RESTORE_FILE.write_text(json.dumps(state))


def load_after_refresh() -> dict | None:
    """The state saved by the refresh that started this program (read once, then deleted)."""
    if not RESTORE_FILE.exists():
        return None
    try:
        return json.loads(RESTORE_FILE.read_text())
    except ValueError:
        return None
    finally:
        RESTORE_FILE.unlink(missing_ok=True)


def settings_dict(settings: Settings) -> dict:
    return {"players": settings.players, "opponents": settings.opponents,
            "copies": settings.copies, "card_copies": settings.card_copies,
            "characters": sorted(settings.characters), "objectives": settings.objectives,
            "names": list(settings.names)}


def apply_settings(settings: Settings, s: dict) -> None:
    settings.players = s["players"]
    settings.opponents = list(s["opponents"])
    settings.copies = dict(s["copies"])
    settings.card_copies.update(s["card_copies"])
    settings.characters = set(s["characters"])
    settings.objectives = bool(s.get("objectives", False))
    settings.names = list(s.get("names", []))


def apply_restored(state: dict, settings: Settings, lab: LabScreen) -> None:
    apply_settings(settings, state["settings"])
    lab.enter()  # the Lab's conditions: the start screen's, or its own if it had changed them
    if "lab_conditions" in state:
        apply_settings(lab.game_settings, state["lab_conditions"])
    apply_train(lab, state["lab"])


def apply_train(lab: LabScreen, saved: dict) -> None:
    """The Lab's training settings, from a dict written by asdict(lab.train)."""
    lab_settings = dict(saved)
    lab_settings["tests"] = tuple(lab_settings.get("tests", ()))
    if "network" in lab_settings:  # JSON has lists, the settings use tuples
        lab_settings["network"] = tuple(lab_settings["network"])
    known = set(vars(lab.train))
    lab.train = type(lab.train)(**{k: v for k, v in lab_settings.items() if k in known})


# The Lab's last training settings, kept from one time the game is opened to the next
LAB_SETTINGS_FILE = PROJECT / ".lab_settings.json"


def save_lab_settings(lab: LabScreen) -> None:
    try:
        LAB_SETTINGS_FILE.write_text(json.dumps(asdict(lab.train)))
    except OSError:
        pass  # not being able to remember them must not stop the game from closing


def load_lab_settings(lab: LabScreen) -> None:
    """The training settings saved when the game was last closed (if any). Opponents that
    are saved AIs deleted since then are left out."""
    from origami_rl.training.lab import find_model
    try:
        saved = json.loads(LAB_SETTINGS_FILE.read_text())
    except (OSError, ValueError):
        return
    exists = lambda kind: not kind.startswith("ai:") or find_model(kind[3:]) is not None
    saved["tests"] = [k for k in saved.get("tests", ()) if exists(k)]
    if not exists(saved.get("practice", "random")):
        saved.pop("practice")
    try:
        apply_train(lab, saved)
    except (TypeError, ValueError):
        pass  # an old or damaged file: keep the defaults


def start_new_copy() -> None:
    """Start the game again in a new process (it loads the code as it is now on disk)."""
    subprocess.Popen([sys.executable, "-m", "origami_rl.gui", "--restore"], cwd=PROJECT)


def starting_window_size() -> tuple[int, int]:
    """The biggest window with the game's shape that fits comfortably on the screen."""
    screen_w, screen_h = pygame.display.get_desktop_sizes()[0]
    scale = min(1.0, screen_w * 0.95 / WIDTH, screen_h * 0.85 / HEIGHT)  # room for taskbar
    return int(WIDTH * scale), int(HEIGHT * scale)


def game_width(window_size: tuple[int, int]) -> int:
    """The width of the game's canvas for a window of this shape (no black bars)."""
    w, h = window_size
    return max(WIDTH, min(MAX_GAME_WIDTH, round(HEIGHT * w / max(1, h))))


def fit(window_size: tuple[int, int], width: int = WIDTH) -> pygame.Rect:
    """Where the canvas (width x HEIGHT) goes inside a window of this size."""
    scale = min(window_size[0] / width, window_size[1] / HEIGHT)
    rect = pygame.Rect(0, 0, int(width * scale), int(HEIGHT * scale))
    rect.center = (window_size[0] // 2, window_size[1] // 2)
    return rect


def to_canvas(pos, area: pygame.Rect, width: int = WIDTH) -> tuple[int, int]:
    """A mouse position in the window -> the same spot on the canvas."""
    return (int((pos[0] - area.x) * width / area.width),
            int((pos[1] - area.y) * HEIGHT / area.height))


# --- The main loop -------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Origami in a game window.")
    parser.add_argument("--lang", default="en", choices=["en", "it"], help="first language")
    parser.add_argument("--seed", type=int, default=None, help="same seed = same game")
    parser.add_argument("--mute", action="store_true", help="start without sound (M toggles)")
    parser.add_argument("--windowed", action="store_true",
                        help="start in a window instead of full screen (F11 switches)")
    parser.add_argument("--restore", action="store_true",
                        help="(used by Refresh) come back to the saved choices")
    args = parser.parse_args()
    set_language(args.lang)
    restored = load_after_refresh() if args.restore else None
    if restored:
        set_language(restored["language"])
        args.mute = args.mute or restored["muted"]

    # Tell Windows we handle screen scaling ourselves, so the picture stays sharp.
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    own_taskbar_button()
    pygame.init()
    window_size = tuple(restored["window"]) if restored else starting_window_size()
    fullscreen = restored.get("fullscreen", True) if restored else not args.windowed

    def show_window(full: bool) -> None:
        """Full screen (the whole monitor; the picture keeps its shape, black bands fill
        the rest) or a normal window that can be resized. F11 switches."""
        nonlocal fullscreen
        fullscreen = full
        if full:
            pygame.display.set_mode((0, 0), pygame.FULLSCREEN)  # (0, 0) = the monitor's size
        else:
            pygame.display.set_mode(window_size, pygame.RESIZABLE)

    show_window(fullscreen)
    pygame.display.set_caption("Origami")
    set_window_icon()
    clock = pygame.time.Clock()
    canvas = pygame.Surface((WIDTH, HEIGHT))
    wide = pygame.Surface((WIDTH, HEIGHT))   # the game's canvas, as wide as the window
    screen = Screen(canvas)
    sounds = Sounds(enabled=not args.mute)
    settings = Settings()

    # The window is always in one of three modes: the start screen, the Lab, or a game.
    mode = "setup"
    game = None
    tutorial = None         # the interactive tutorial, while one is being played
    deal = None             # the opening deal shown face up (gui_deal.py), until Play
    next_auto_move = 0
    was_your_turn = False   # to play a "ding" when your turn starts
    end_sound_played = False

    def on_action(action, who):
        if len(game.legal_before) > 1:  # forced moves stay silent, only real choices click
            sounds.action(action, by_opponent=who != YOU)

    def start_game():
        nonlocal game, mode, end_sound_played, tutorial, deal  # "nonlocal": main()'s variables
        tutorial = None
        seed = args.seed if args.seed is not None else random.randrange(1_000_000)
        try:
            game = Controller(settings.deck(), seed, settings.seat_opponents(), on_action,
                              num_players=settings.players, names=settings.seat_names())
        except (ValueError, SystemExit) as problem:  # e.g. deck too small, no trained file
            setup.error = str(problem)
            return
        deal = gui_deal.Deal(game, pygame.time.get_ticks(), sounds)   # first: the deal, face up
        mode = "game"
        end_sound_played = False

    setup = SetupScreen(canvas, settings, start_game, screen.images)
    setup.sounds = sounds

    def start_tutorial():
        """The Tutorial button: a fixed, explained game (gui_tutorial.py)."""
        nonlocal game, mode, end_sound_played, tutorial, deal
        deal = None
        game = Controller(gui_tutorial.DECK, gui_tutorial.SEED, gui_tutorial.OPPONENT,
                          on_action)
        tutorial = gui_tutorial.Tutorial()
        screen.log_scroll = 0
        mode = "game"
        end_sound_played = False

    setup.start_tutorial = start_tutorial

    def save_name(result):
        """An opponent renamed during the game (empty: back to the usual name). Kept
        for the next games too, as if typed on the start screen (not in the tutorial)."""
        if not result or result[0] != "save":
            return
        _, seat, name = result
        if getattr(game, "online", False):
            game.rename(seat, name)     # a computer player: renamed for everybody
        if name:
            game.custom_names[seat] = name
        else:
            game.custom_names.pop(seat, None)
        if tutorial is None and not getattr(game, "online", False):
            names = settings.seat_names()
            names[seat - 1] = name
            settings.names = names

    def set_mode(new_mode):
        nonlocal mode
        mode = new_mode

    lab = LabScreen(canvas, settings, back=lambda: set_mode("setup"), images=screen.images)

    def open_lab():
        lab.enter()  # the Lab starts from the start screen's choices
        set_mode("lab")

    setup.open_lab = open_lab

    def play_online(online_game):
        """An online game started (or you came back to yours): show it on the table."""
        nonlocal game, mode, end_sound_played, tutorial, deal
        game, tutorial = online_game, None
        opening = online_game.opening()     # a new game: first its deal, face up
        deal = (gui_deal.Deal(game, pygame.time.get_ticks(), sounds, opening)
                if opening is not None else None)
        setup.online_done = None          # (choosing the room's game: over, it started)
        screen.log_scroll = 0
        mode = "game"
        end_sound_played = False

    online = OnlineScreen(canvas, settings, back=lambda: set_mode("setup"), play=play_online,
                          show_room=lambda: set_mode("online"),
                          profile_file=PROJECT / ".online_profile.json", images=screen.images)
    online.on_action = on_action

    def open_online():
        online.enter()
        set_mode("online")

    def edit_online_game():
        """The room's admin chooses the game on the start screen; Done: back to the room."""
        def done():
            setup.online_done = None
            set_mode("online")
        setup.online_done = done
        set_mode("setup")

    online.edit_game = edit_online_game
    setup.online_people = online.people_options

    setup.open_online = open_online
    if restored:
        apply_restored(restored, settings, lab)
        mode = restored["mode"]
    else:
        load_lab_settings(lab)

    refresh_now = False

    def refresh():
        """Refresh button / F5: save the choices, start a new copy, close this one."""
        nonlocal refresh_now
        if lab.run is not None and lab.run.active and not lab.confirm_refresh:
            lab.confirm_refresh = True   # first click: "Sure? Training stops"
            return
        size = window_size if fullscreen else pygame.display.get_surface().get_size()
        save_for_refresh(mode, settings, lab, sounds, size, fullscreen)
        start_new_copy()
        refresh_now = True

    setup.refresh = refresh
    lab.refresh = refresh
    # Refresh during a training: the first click asks (on whichever screen it was clicked)
    setup.refresh_sure = lambda: (lab.confirm_refresh and lab.run is not None
                                  and lab.run.active)

    def switch_window():
        """The window button / F11: full screen <-> a window."""
        nonlocal window_size
        if not fullscreen:  # remember the window's size for coming back
            window_size = pygame.display.get_surface().get_size()
        show_window(not fullscreen)

    setup.window_switch = lab.window_switch = (switch_window, lambda: fullscreen)

    menu_x = 0   # where the menus' 1440-wide layout starts inside a wider canvas

    def place_screens(canvas_w):
        """(Lab main page?, menu_x) for the page shown now; the Lab draws on the wide
        canvas (its own layout widens), its sub-pages and the menus on the 1440 one."""
        lab_page = mode == "lab" and not lab.editing_conditions and not lab.builder.active
        set_lab_width(canvas_w)
        lab.surface = wide if lab_page else canvas
        return lab_page, 0 if mode == "game" or lab_page else (canvas_w - WIDTH) // 2

    def in_menu(pos):
        """A point on the canvas -> the same point in a menu's own 1440-wide layout."""
        return (pos[0] - menu_x, pos[1])

    while True:
        now = pygame.time.get_ticks()
        window = pygame.display.get_surface()  # it changes when you resize the window
        # Every screen fills the window's width: the game and the Lab use the extra room
        # (the Lab: a wider chart); the menus keep their 1440 x 900 layout, centred, with
        # their background on both sides (menu_x: where that layout starts).
        canvas_w = game_width(window.get_size())
        if wide.get_width() != canvas_w:
            wide = pygame.Surface((canvas_w, HEIGHT))
        lab_page, menu_x = place_screens(canvas_w)
        screen.surface = wide if mode == "game" else canvas
        screen.images.canvas_w = canvas_w
        area = fit(window.get_size(), canvas_w)
        if refresh_now:
            save_lab_settings(lab)
            pygame.quit()
            return
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                save_lab_settings(lab)
                pygame.quit()
                return
            if mode == "lab" and lab.key(event):
                continue  # the key was typed into an AI's name
            if mode == "setup" and setup.key(event):
                continue  # arrows, R or Esc on the "Show cards" page
            if mode == "online" and online.key(event):
                continue  # typing your nickname
            if (mode == "game" and screen.renaming is not None
                    and event.type in (pygame.KEYDOWN, pygame.TEXTINPUT)):
                save_name(screen.rename_key(event))   # typing an opponent's new name
                continue
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if mode == "setup" and setup.online_done is not None:
                        setup.online_done()   # choosing the room's game: back to the room
                    elif mode == "online" or (mode == "game" and getattr(game, "online", False)):
                        online.leave()   # (an online game keeps your seat: join to go on)
                    elif mode in ("game", "lab"):  # Esc in a game or the Lab: start screen
                        mode = "setup"
                    elif setup.picking_ai or setup.editing is not None:
                        setup.picking_ai, setup.editing = False, None  # a page back
                    else:                   # Esc on the start screen: quit
                        save_lab_settings(lab)
                        pygame.quit()
                        return
                if event.key == pygame.K_n and mode == "game" and game.over:
                    if getattr(game, "online", False):
                        online.back_to_room()   # (an admin: everybody back to the room)
                    else:
                        start_game()            # same settings, new cards
                if event.key == pygame.K_F11:
                    switch_window()
                if event.key == pygame.K_F5 and mode in ("setup", "lab"):
                    refresh()
                if event.key == pygame.K_m:
                    sounds.toggle()
                if event.key == pygame.K_l:
                    next_language()
            if event.type == pygame.MOUSEWHEEL and mode == "game":   # the moves list
                if screen.log_rect.collidepoint(to_canvas(pygame.mouse.get_pos(), area,
                                                          canvas_w)):
                    screen.scroll_log(-event.y, len(game.log))
                elif screen.objectives_rect.collidepoint(to_canvas(pygame.mouse.get_pos(), area,
                                                                   canvas_w)):
                    screen.scroll_objectives(-event.y)
            if mode == "online" and event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONUP):
                # drawing the Admin pattern (gui_online.py)
                online.drag("move" if event.type == pygame.MOUSEMOTION else "up",
                            in_menu(to_canvas(event.pos, area, canvas_w)))
            if event.type == pygame.MOUSEWHEEL and mode == "lab":    # the saved AIs list
                lab.wheel(in_menu(to_canvas(pygame.mouse.get_pos(), area, canvas_w)), -event.y)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = in_menu(to_canvas(event.pos, area, canvas_w))
                if mode == "setup":
                    setup.click(pos)
                    continue
                if mode == "lab":
                    lab.click(pos)
                    continue
                if mode == "online":
                    online.click(pos)
                    continue
                if screen.renaming is not None:   # a click anywhere ends the renaming (saved)
                    save_name(screen.finish_rename())
                if deal is not None:        # the opening deal: skip it, or Play
                    if deal.click(pos, now):
                        deal = None
                        next_auto_move = now + 300
                    continue
                action = screen.clicked(pos)
                if action == UNDO:
                    game.undo()
                    next_auto_move = now + 250
                elif (isinstance(action, DrawTake) and game.waiting_for_you()
                      and getattr(game, "online", False)):
                    game.choose(action)     # (online: the server is asked, step by step)
                elif isinstance(action, DrawTake) and game.waiting_for_you():
                    game.legal_before = game.legal()
                    game.choose(StartDraw())
                    if (game.waiting_for_you() and game.state.pending[-1].kind == REPLACE_LINE
                            and Pass() in game.legal()):
                        game.choose(Pass())     # Nobile giallo: no card replaced
                    take = Take(action.card) if action.card is not None else TakeTopDiscard()
                    if game.waiting_for_you() and take in game.legal():
                        game.choose(take)
                    next_auto_move = now + 250
                elif action is not None and game.waiting_for_you() and action in game.legal():
                    game.legal_before = game.legal()
                    game.choose(action)
                    next_auto_move = now + 250

        lab.follow_training()   # the menus show the conditions of the training going on
        online.update(now)      # an online room: its news (also while its game is shown)
        lab_page, menu_x = place_screens(canvas_w)   # (a click may have changed the page)
        mouse = in_menu(to_canvas(pygame.mouse.get_pos(), area, canvas_w))
        # Music while a game is played (a random track each game; off when it ends)
        sounds.music(mode == "game" and game is not None and not game.over and sounds.enabled
                     and prefs.get("music"))
        if mode == "setup":
            setup.draw(mouse)
        elif mode == "lab":
            lab.draw(mouse)
        elif mode == "online":
            online.draw(mouse)
        else:
            if tutorial is not None:   # a new situation to explain? (the game then waits)
                tutorial.update(game)
            paused = (tutorial is not None and tutorial.blocking()) or deal is not None
            # Forced moves and the opponents' moves happen by themselves, one at a time.
            # (and only once the cards of the last move have landed: gui_flights)
            if (not game.over and not game.waiting_for_you() and game.peek is None
                    and now >= next_auto_move and now >= screen.flights.free_at()
                    and not paused):
                mover = game.state.decider
                game.legal_before = game.legal()
                game.advance_one()
                # Your forced moves go fast; the opponents' are slower so you can follow.
                next_auto_move = now + (150 if mover == YOU else OPPONENT_DELAY_MS)

            # A "ding" when a new turn of yours starts, and music when the game ends.
            your_turn = game.waiting_for_you() and game.state.pending[-1].kind == MAIN
            if your_turn and not was_your_turn:
                sounds.play("turn")
            was_your_turn = your_turn
            if game.over and not end_sound_played:
                sounds.play("win" if YOU in winners(game.state) else "lose")
                end_sound_played = True
            message = end_message(game) if game.over else None
            if getattr(game, "online", False):   # online: the server's "no", or what N does
                if game.over and online.is_admin():
                    message += "\n" + t("online_back_to_room")
                message = message or game.error or None
            screen.draw(game, mouse, message)
            if deal is not None:
                deal.draw(screen, game, mouse, now)
            if tutorial is not None:
                tutorial.draw(screen, mouse, Target, tutorial_zones(screen))

        if menu_x:   # a menu: its 1440 layout in the middle, its background on both sides
            wide.fill(canvas.get_at((1, HEIGHT - 2)))
            wide.blit(canvas, (menu_x, 0))
        shown = wide if mode == "game" or lab_page or menu_x else canvas
        window.fill((0, 0, 0))
        stretched = pygame.transform.smoothscale(shown, area.size)
        window.blit(stretched, area)
        screen.images.sharpen(window, stretched, area, menu_x)  # cards: resized once, sharp
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
