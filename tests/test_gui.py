"""Tests for origami_rl/gui.py, run without opening a real window."""

import dataclasses
import os
import random

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # draw into memory, not on screen
pygame = pytest.importorskip("pygame")

from origami_rl.gui import HEIGHT, WIDTH, Controller, Screen, end_message  # noqa: E402
from origami_rl.engine.rules import StartDraw  # noqa: E402


@pytest.fixture(scope="module")
def screen():
    pygame.init()
    yield Screen(pygame.display.set_mode((WIDTH, HEIGHT)))
    pygame.quit()


ALL_FAMILIES = ("families:sea=1,farm=1,sky=1,savannah=1,lawn=1,dinosaurs=1,exotic=1,"
                "legendary=1,polar=1")
WITH_CHARACTERS = ("families:sea=1,farm=1,polar=1+chars:Ninja,Attore,Geisha,Monaco,"
                   "Lottatore di sumo,Nobile,Musicista,Pescatore,Samurai,Mercante")


def check_clickable(screen, game) -> set:
    """Every legal choice can be clicked, and nothing else. The Draw is a click on a Draw
    Line card (Draw, then take it); when no line card fits, a Draw would take nothing and
    has no place to click. Returns the clickable choices."""
    actions = [t.action for t in screen.targets if t.action not in (None, "undo")]
    quick = any(type(a).__name__ == "DrawTake" for a in actions)
    clickable = {a for a in actions if type(a).__name__ != "DrawTake"}
    if quick:
        clickable.add(StartDraw())
    legal = set(game.legal())
    if not quick:
        legal.discard(StartDraw())
    assert clickable == legal
    return clickable


@pytest.mark.parametrize("variant", ["razza_only", "sea_x3", ALL_FAMILIES, WITH_CHARACTERS])
def test_every_legal_choice_is_clickable_and_whole_games_finish(screen, variant):
    for seed in range(5):
        game, rng = Controller(variant, seed, "greedy"), random.Random(seed)
        while not game.over:
            if game.peek is not None:  # a Farfalla's hand is shown: close it
                screen.draw(game, (0, 0), None)
                game.stop_looking()
                continue
            if game.waiting_for_you():
                screen.draw(game, (0, 0), None)
                clickable = check_clickable(screen, game)  # nothing missing, nothing extra
                game.choose(rng.choice(sorted(clickable, key=str)))
            else:
                assert game.advance_one()
        screen.draw(game, (0, 0), end_message(game))


def test_everything_fits_inside_the_window(screen):
    game = Controller("sea_x3", 1, "random")
    rng = random.Random(1)
    window = pygame.Rect(0, 0, WIDTH, HEIGHT)
    while not game.over:
        if game.waiting_for_you():
            screen.draw(game, (0, 0), None)
            for target in screen.targets:
                assert window.contains(target.rect), target
            game.choose(rng.choice(game.legal()))
        else:
            game.advance_one()


def test_the_canvas_fits_any_window_and_clicks_map_back():
    from origami_rl.gui import fit, to_canvas
    for size in [(1440, 900), (1152, 690), (800, 800), (1920, 1000)]:
        area = fit(size)
        assert area.width <= size[0] and area.height <= size[1]
        assert abs(area.width / area.height - WIDTH / HEIGHT) < 0.01  # same shape
        assert to_canvas(area.topleft, area) == (0, 0)
        x, y = to_canvas(area.center, area)
        assert abs(x - WIDTH // 2) <= 1 and abs(y - HEIGHT // 2) <= 1


def test_every_action_has_a_sound_and_sounds_are_valid():
    import numpy as np
    from origami_rl.env.actions import ActionTable
    from origami_rl.sounds import make_all, sound_for
    sounds = make_all(np.random.default_rng(0))
    for action in ActionTable("sea_x3").actions:
        assert sound_for(action) in sounds
    for name, samples in sounds.items():
        assert 0 < len(samples) < 3 * 44_100, name        # short
        assert np.abs(samples).max() <= 1.0, name         # not too loud (no distortion)


def test_controller_reports_every_move():
    seen = []
    game = Controller("sea_x3", 0, "random", on_action=lambda a, who: seen.append(who))
    while not game.waiting_for_you():
        game.advance_one()
    game.choose(game.legal()[0])
    assert seen and seen[-1] == 0


def test_both_languages_have_every_sentence_and_games_show_in_italian(screen):
    from origami_rl.i18n import TEXT, set_language
    assert set(TEXT["en"]) == set(TEXT["it"])  # no sentence missing in either language
    set_language("it")
    try:
        game, rng = Controller("sea_x3", 2, "random"), random.Random(2)
        while not game.over:
            if game.waiting_for_you():
                screen.draw(game, (0, 0), None)
                game.choose(rng.choice(game.legal()))
            else:
                game.advance_one()
        assert game.log[0].startswith("Nuova partita")
        screen.draw(game, (0, 0), end_message(game))
    finally:
        set_language("en")  # other tests expect English


@pytest.mark.parametrize("players", [3, 4, 5])
def test_games_with_more_players_finish_and_everything_fits(screen, players):
    game, rng = Controller("sea_x3", players, "greedy", num_players=players), random.Random(0)
    window = pygame.Rect(0, 0, WIDTH, HEIGHT)
    while not game.over:
        if game.waiting_for_you():
            screen.draw(game, (0, 0), None)
            clickable = check_clickable(screen, game)
            for target in screen.targets:
                assert window.contains(target.rect), target
            game.choose(rng.choice(game.legal()))
        else:
            assert game.advance_one()
    screen.draw(game, (0, 0), end_message(game))


def test_start_screen_changes_settings_and_starts(screen):
    from origami_rl.engine.cards import CHARACTER_NAMES
    from origami_rl.gui_setup import SetupScreen, Settings
    from origami_rl.i18n import set_language
    started = []
    settings = Settings()
    setup = SetupScreen(screen.surface, settings, lambda: started.append(True))

    setup.draw((0, 0))
    n = len(setup.buttons)
    # every enabled button can be clicked without crashing
    for b in list(setup.buttons):
        b.on_click()
    set_language("en")
    assert 2 <= settings.players <= 5 and settings.copies["sea"] >= 0
    started.clear()                               # clicking every button also pressed Start
    setup.editing = None                          # (the loop also opened the Single cards page)
    for family in list(settings.copies) + ["sea"]:  # every family down to 0 copies
        settings.set_family_copies(family, 0)
    setup._press_start()
    assert setup.error and not started            # no cards: refused with a message
    settings.set_family_copies("sea", 2)
    setup._press_start()
    assert settings.characters == set(CHARACTER_NAMES)  # clicking every name chose them all
    assert settings.objectives                     # ...and switched the Objectives on
    # (switched on: every Objective may come out, players + 1 of them dealt: plain "+obj")
    assert settings.objective_pool == set(range(10)) and settings.objective_count is None
    assert started and settings.deck() == "sea_x2+chars:" + ",".join(CHARACTER_NAMES) + "+obj"
    settings.characters.clear()
    assert settings.deck() == "sea_x2+obj"
    settings.change_objective_count(-1)            # one fewer: the number joins the deck name
    assert settings.deck() == f"sea_x2+obj{settings.players}"
    settings.objective_pool -= {0}
    assert settings.deck() == f"sea_x2+obj{settings.players}:1,2,3,4,5,6,7,8,9"
    settings.change_objective_count(+1)            # back to players + 1: no number
    assert settings.deck() == "sea_x2+obj:1,2,3,4,5,6,7,8,9"
    settings.objective_pool = set(range(10))
    settings.objectives = False
    assert settings.deck() == "sea_x2"
    # 2 languages, players -/+, 9 families x (-, +, Single cards), 10 Characters, 1 seat,
    # Objectives, 1 name box, "any saved AI", Start, Sounds; minus 9 grayed "-" (players at
    # 2, the 8 families at 0 copies: they cannot go lower)
    assert n == 38


def test_a_too_small_deck_is_refused():
    with pytest.raises(ValueError):
        Controller("sea_x1", 0, "random", num_players=5)


def test_single_card_copies_make_a_custom_deck_and_a_badge(screen):
    from origami_rl.engine.cards import build_deck
    from origami_rl.gui_setup import SetupScreen, Settings
    settings = Settings()
    assert settings.deck() == "sea_x3" and settings.deck_size() == 54
    settings.card_copies["Razza"] = 10            # changed on the Single cards page
    assert settings.customised("sea")
    deck = build_deck(settings.deck())
    assert len(deck) == 54 - 6 + 10 == settings.deck_size()
    assert sum(card.name == "Razza" for card in deck) == 10

    setup = SetupScreen(screen.surface, settings, lambda: None, screen.images)
    setup.editing = "sea"
    setup.draw((0, 0))
    assert len(setup.buttons) == 8 * 2 + 1        # -/+ for each card, and Back

    game = Controller(settings.deck(), 0, "random")
    assert game.copies["Razza"] == 10
    razza = next(c for c, _ in __import__("origami_rl.engine.cards", fromlist=["x"]).SEA_FAMILY
                 if c.name == "Razza")
    plain = screen.images.card(razza, (100, 150))
    badge = screen.images.card(razza, (100, 150), 10)
    assert plain is not badge                     # a different picture, with the badge
    assert screen.images.card(razza, (100, 150), 2) is not plain  # always written (the printed one is often cut off)


@pytest.mark.parametrize("players", [2, 4])
def test_all_families_fit_inside_the_window_and_every_choice_is_clickable(screen, players):
    window = pygame.Rect(0, 0, WIDTH, HEIGHT)
    for seed in range(3):
        game = Controller(ALL_FAMILIES, seed, "random", num_players=players)
        rng = random.Random(seed)
        while not game.over:
            if game.peek is not None:  # a Farfalla's hand is shown: close it
                screen.draw(game, (0, 0), None)
                game.stop_looking()
                continue
            if game.waiting_for_you():
                screen.draw(game, (0, 0), None)
                clickable = check_clickable(screen, game)
                for target in screen.targets:
                    assert window.contains(target.rect), target
                game.choose(rng.choice(game.legal()))
            else:
                assert game.advance_one()


def test_each_seat_has_its_own_opponent_and_six_players_fit(screen):
    game = Controller("sea_x2", 0, ["random", "greedy", "random", "greedy", "random"],
                      num_players=6)
    assert [game.kinds[s] for s in range(1, 6)] == ["random", "greedy", "random", "greedy",
                                                    "random"]
    window, rng = pygame.Rect(0, 0, WIDTH, HEIGHT), random.Random(0)
    while not game.over:
        if game.waiting_for_you():
            screen.draw(game, (0, 0), None)
            assert all(window.contains(t.rect) for t in screen.targets)
            game.choose(rng.choice(game.legal()))
        else:
            assert game.advance_one()


def test_lab_ais_are_offered_only_for_their_conditions_and_can_play(screen, tmp_path,
                                                                  monkeypatch):
    from origami_rl.gui_setup import SetupScreen, Settings
    from origami_rl.training import lab
    monkeypatch.setattr(lab, "MODELS", tmp_path)
    settings = Settings()
    settings.players = 3
    tiny = lab.Settings(updates=1, games_per_update=1, eval_every=1, eval_games=1)
    run = lab.TrainingRun(settings.conditions(), tiny)
    run.run()
    setup = SetupScreen(screen.surface, settings, lambda: None)
    kinds = [kind for kind, _ in setup.opponent_options()]
    assert kinds == ["random", "greedy", f"ai:{run.meta['id']}"]
    setup._next_opponent(0)
    setup._next_opponent(0)                       # random -> greedy -> the AI
    setup.draw((0, 0))
    assert settings.seat_opponents()[0].startswith("ai:")
    game = Controller(settings.deck(), 0, settings.seat_opponents(), num_players=3)
    while not game.over:                          # the AI really plays (you play randomly)
        if game.waiting_for_you():
            game.choose(game.legal()[0])
        else:
            game.advance_one()
    settings.players = 2                          # other conditions: the AI is not offered,
    setup.draw((0, 0))                            # and the seat goes back to Random
    assert settings.seat_opponents() == ["random"]


def test_the_lab_screen_draws_and_every_button_works(screen, tmp_path, monkeypatch):
    from origami_rl.gui_lab import LabScreen
    from origami_rl.gui_setup import Settings
    from origami_rl.training import lab
    import origami_rl.gui_lab as gui_lab
    monkeypatch.setattr(lab, "MODELS", tmp_path)
    back = []
    page = LabScreen(screen.surface, Settings(), back=lambda: back.append(True))
    page.train = lab.Settings(updates=10, games_per_update=4, eval_every=1, eval_games=2)
    page.draw((0, 0))
    page._train_or_stop()                         # start a run in the background...
    page.run._thread.join(timeout=300)            # ...and wait for it
    assert page.run.status == "done"
    page.draw((700, 300))                         # the curve and the hover readout
    page.metric = "margin"                        # the same chart in points
    low, high, grid, fmt = page._scale(page.run.curve_margin, page.run.margins)
    assert low == -high and 0 in grid and fmt(0) == "0" and fmt(2.5) == "+2.5"
    page.draw((700, 300))
    page.metric = "wins"
    # The Network builder: add, change, move, remove layers
    b = page.builder
    b.open_edit()
    page.draw((700, 300))
    b.selected = 1                                # after the first ReLU...
    b.add("dropout")                              # ...a Dropout 20%
    b.change(0, 1)                                # Dense 128 -> 256
    b.add("tanh")                                 # after the Dropout (now selected)
    assert page.train.network == ("dense:256", "relu", "dropout:0.2", "tanh", "dense:128", "relu")
    b.move(3, 1)                                  # Tanh one step right
    b.remove(4)                                   # ...and away
    assert page.train.network == ("dense:256", "relu", "dropout:0.2", "dense:128", "relu")
    for point in [(140, 300), (700, 610), (100, 800)]:  # pointing explains a layer
        page.draw(point)
    for rect, on_click in list(page.buttons):     # every button on the page once
        on_click()
        page.draw((0, 0))
    b.open_edit()                                 # (Done, clicked above, closed it)
    b.reset()
    assert page.train.network == ("dense:128", "relu", "dense:128", "relu")
    assert page.key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    assert not b.active
    b.open_ai(lab.list_models()[0])               # a saved AI: coloured by its weights
    page.draw((700, 300))
    assert b._weights([list(range(3))] * 0 + [[0, 1], [0], [0], [0]]) is not None
    b.use_this()                                  # its shape for the next training
    assert b.source == "edit"
    b.close()
    page.train = dataclasses.replace(page.train, network=("dense:128", "relu", "dense:128", "relu"))
    page.draw((700, 300))                         # the Lab again (its own buttons)
    page.window_switch = (lambda: None, lambda: True)  # the window button and its icon
    page.draw((0, 0))
    page.window_switch = None
    for rect, on_click in list(page.buttons):     # click everything once
        if on_click != page._train_or_stop:
            on_click()
    page.builder.close()                          # (a Network button opened the builder)
    page._close_conditions()                      # (and Change... the conditions page)
    copies = [m for m in lab.list_models() if m.get("cloned_from")]   # (and Copy)
    assert len(copies) == 1 and page.shown["id"] == copies[0]["id"]
    lab.delete_model(copies[0])
    page.shown = None
    page._forget_models()
    # Axes...: zoom in on part of the chart, then back to automatic
    page.metric = "wins"
    page._show(lab.list_models()[0])
    page.draw((700, 300))
    page._open_axes()
    page.draw((700, 300))
    for which, step in (("x0", 1), ("x1", -1), ("y0", 1), ("y1", -1)):
        page._change_axis(which, step)
        page.draw((700, 300))
    assert page.x_range == (1, 9) and page.y_range["wins"] == (0.05, 0.95)
    page.metric = "margin"
    page._change_axis("y1", -1)
    page.draw((700, 300))
    assert page.y_range["margin"] is not None and page.y_range["wins"] is not None
    page._auto_axes()
    page.metric = "wins"
    page._auto_axes()
    assert page.x_range is None and page.y_range == {"wins": None, "margin": None}
    page._open_axes()
    page._show(lab.list_models()[0])               # (Show again: hidden)
    # "Test": a panel to choose the opponents and the games, then it runs in the background
    meta = lab.list_models()[0]
    page.test_panel = None
    page._open_test_panel(meta)
    page.draw((700, 300))
    page._toggle_retest("greedy")                 # untick Greedy: only Random stays
    page._toggle_retest("random")                 # the last one cannot be unticked
    assert page.retest_kinds == ("random",)
    page._change_retest_games(-10)                # the fewest games: 20
    assert page.retest_games == 20
    page.draw((700, 300))
    page._start_retest()
    assert page.test_panel is None
    while page.testing:
        pygame.time.wait(100)
    last = lab.list_models()[0]["evaluations"][-1]  # its result was saved
    assert last["games"] == 20 and set(last["margins"]) == {"random"}
    assert page.test_view == meta["id"]             # ...and is shown in the chart area
    for metric in ("margin", "wins"):
        page.metric = metric
        page.draw((700, 300))
    page._open_test_panel(lab.list_models()[0])     # later: its last result, from the panel
    page.draw((0, 0))
    page._view_test(lab.list_models()[0])
    assert page.test_view == meta["id"] and page.test_panel is None
    page._show(meta)                                # Show: back to its learning curve
    assert page.test_view is None
    # Renaming: Rename, type, Enter. Keys typed meanwhile do nothing else (L, M, Esc...).
    meta = lab.list_models()[0]
    page._rename(meta)
    page.draw((0, 0))
    for _ in range(30):
        assert page.key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE))
    assert page.key(pygame.event.Event(pygame.TEXTINPUT, text="Campione è"))
    page.draw((0, 0))
    assert page.key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
    assert lab.list_models()[0]["name"] == "Campione è" and page.renaming is None
    assert lab.list_models()[0]["evaluations"]    # the rename kept the test results
    page._rename(lab.list_models()[0])            # Esc cancels: the name stays
    page.key(pygame.event.Event(pygame.TEXTINPUT, text="xyz"))
    page.key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    assert lab.list_models()[0]["name"] == "Campione è"
    assert not page.key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_l))  # not typing
    # "Practice against" now also offers the saved AI, by its name
    choices = page._choices("practice")
    assert choices[:4] == ["random", "greedy", "self", "league"] and len(choices) == 5
    for _ in range(4):
        page._step("practice", 1)
    assert page.train.practice == choices[4] and choices[4].startswith("ai:")
    page.draw((0, 0))
    assert gui_lab.practice_label(page.train.practice) == "Campione è"
    # "Test against": tick the saved AI, untick Random; at least one always stays
    ai = choices[4]
    page.choosing_tests = True
    page._toggle_test(ai)
    page._toggle_test("random")
    assert page.train.tests == ("greedy", ai)
    page._toggle_test("greedy")
    page._toggle_test(ai)                          # the last one cannot be removed
    assert page.train.tests == (ai,)
    page.draw((700, 300))                          # the checklist over the chart
    page.choosing_tests = False
    page.shown = lab.list_models()[0]             # Show: a Continue button appears
    page.draw((0, 0))
    assert any(c == page._continue for _, c in page.buttons)
    page.train = lab.Settings(updates=2, games_per_update=2, eval_every=1, eval_games=2)
    page._continue()
    page.run._thread.join(timeout=300)
    assert page.run.status == "done" and lab.list_models()[0]["updates_done"] == 12
    page.draw((700, 300))                         # the whole history on the chart
    page.shown = lab.list_models()[0]             # Show: its conditions are written
    assert "razza_only" not in page._conditions_line(page.shown)
    assert page._conditions_line(page.shown).count("2")  # 2 players
    page.draw((0, 0))
    page.confirm_delete = "x"                     # "Sure?" showing...
    page.draw((0, 0))
    page.click((5, 5))                            # ...a click elsewhere: the bin again
    assert page.confirm_delete is None
    for _ in range(2):                            # Delete needs 2 clicks ("Sure?")
        page.draw((0, 0))
        [delete] = [c for r, c in page.buttons if c.__defaults__ and c.__code__.co_name == "<lambda>"
                    and "_delete" in c.__code__.co_names]
        delete()
    assert back and lab.list_models() == []       # Back pressed; the AI deleted


def test_refresh_saves_the_choices_and_the_new_copy_gets_them_back(screen, tmp_path, monkeypatch):
    import origami_rl.gui as gui
    from origami_rl.gui_lab import LabScreen
    from origami_rl.gui_setup import Settings
    from origami_rl.i18n import get_language, set_language
    from origami_rl.sounds import Sounds
    monkeypatch.setattr(gui, "RESTORE_FILE", tmp_path / "state.json")
    settings = Settings(players=4)
    settings.set_family_copies("farm", 2)
    settings.characters = {"Ninja"}
    settings.opponents = ["greedy", "random", "self"]
    lab = LabScreen(screen.surface, settings, back=lambda: None)
    lab.train = type(lab.train)(updates=200, practice="greedy", tests=("greedy",))
    lab.enter()
    lab.game_settings.players = 3                     # the Lab's own conditions
    set_language("it")
    gui.save_for_refresh("lab", settings, lab, Sounds(enabled=False), (1000, 625))
    set_language("en")

    state = gui.load_after_refresh()
    assert not (tmp_path / "state.json").exists()     # read once, then deleted
    fresh, fresh_lab = Settings(), LabScreen(screen.surface, Settings(), back=lambda: None)
    gui.apply_restored(state, fresh, fresh_lab)
    assert state["mode"] == "lab" and state["language"] == "it" and state["muted"]
    assert fresh.players == 4 and fresh.characters == {"Ninja"}
    assert fresh.deck() == settings.deck() and fresh.opponents == settings.opponents
    assert fresh_lab.train == lab.train               # tests come back as a tuple
    assert fresh_lab.game_settings.players == 3 and fresh_lab.game_settings.characters == {"Ninja"}
    assert gui.load_after_refresh() is None           # nothing left for the next start
    set_language("en")
    assert get_language() == "en"


def test_a_payment_with_only_one_way_is_made_for_you():
    from origami_rl.engine.cards import ALL_CARDS
    from origami_rl.engine.rules import Pass, Pay, PlayCard, UseSpecial
    from origami_rl.engine.state import PAY, PLACE
    from origami_rl.play import describe_action
    D, P = ALL_CARDS["Delfino"], ALL_CARDS["Pesciolino"]
    calamaro = ALL_CARDS["Calamaro"]                      # costs 8

    game = Controller("sea_x3", 0, "random")
    while game.state.current_player != 0 or game.state.pending[-1].kind != "main":
        game.advance_one()
    me = game.state.players[0]
    me.hand = [calamaro, D, D, P, P]                      # 8 = 3+3+1+1: the ONLY way
    game.choose(PlayCard(calamaro))
    assert game.state.pending[-1].kind == PAY
    assert not game.waiting_for_you()                     # not a real choice...
    while game.state.pending[-1].kind == PAY:
        assert game.advance_one()                         # ...so it is paid for you
    assert game.state.pending[-1].kind == PLACE and me.hand == []

    # Delfino on a Pesciolino: paying 0 or 1 fold are both possible, so you choose,
    # and the "stop paying" button says clearly that 0 is allowed
    game = Controller("sea_x3", 0, "random")
    while game.state.current_player != 0 or game.state.pending[-1].kind != "main":
        game.advance_one()
    me = game.state.players[0]
    me.hand, me.collections = [P, P], [[D], []]
    game.choose(UseSpecial(0))
    game.choose(PlayCard(P))
    assert game.waiting_for_you() and set(game.legal()) == {Pay(P), Pass()}
    assert describe_action(Pass(), game.state) == "Pay nothing (0 folds)"
    game.choose(Pass())
    assert game.state.pending[-1].kind == PLACE and me.hand == [P]


def test_the_lab_has_its_own_conditions_starting_from_the_start_screen(screen, tmp_path,
                                                                        monkeypatch):
    from origami_rl.gui_lab import LabScreen
    from origami_rl.gui_setup import Settings
    from origami_rl.training import lab as lab_module
    monkeypatch.setattr(lab_module, "MODELS", tmp_path)
    main = Settings(players=3)
    page = LabScreen(screen.surface, main, back=lambda: None, images=screen.images)
    page.enter()
    assert page.game_settings.players == 3 and page.game_settings is not main
    page._open_conditions()                       # Change...: the start screen's controls
    page.draw((0, 0))
    labels = [b.on_click for b in page.conditions_page.buttons]
    assert page._close_conditions in labels       # a Done button, no Start
    page.conditions_page._players(1)              # 4 players...
    page.conditions_page._copies("farm", 1)       # ...and a Farm family, in the Lab only
    page.conditions_page.settings.toggle_character("Ninja")
    page.conditions_page._edit("farm")            # its single cards page works too
    page.draw((0, 0))
    assert page.key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))  # cards -> page
    assert page.editing_conditions
    assert page.key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))  # page -> Lab
    assert not page.editing_conditions
    c = page.game_settings.conditions()
    assert c.players == 4 and "farm" in c.variant and c.characters == ("Ninja",)
    assert main.players == 3 and main.copies.get("farm", 0) == 0   # the start screen: unchanged
    page.draw((0, 0))
    page.enter()                                  # opened again from the start screen
    assert page.game_settings.players == 3


def test_playing_against_any_saved_ai_takes_its_conditions(screen, tmp_path, monkeypatch):
    from origami_rl.gui_setup import Settings, SetupScreen
    from origami_rl.training import lab
    monkeypatch.setattr(lab, "MODELS", tmp_path)
    conditions = lab.Conditions("families:sea=1,farm=1+chars:Ninja", 3, ("Ninja",))
    lab.TrainingRun(conditions, lab.Settings(updates=1, games_per_update=2, eval_every=1,
                                             eval_games=2), workers=1).run()
    [meta] = lab.list_models()
    settings = Settings()                          # Sea x3, 2 players: other conditions
    setup = SetupScreen(screen.surface, settings, lambda: None, screen.images)
    setup.draw((0, 0))
    assert setup._open_ai_picker in [b.on_click for b in setup.buttons]
    setup._open_ai_picker()
    setup.draw((700, 160))                         # the list, pointing at the first row
    [play] = [b.on_click for b in setup.buttons if getattr(b.on_click, "__defaults__", None)
              and isinstance(b.on_click.__defaults__[0], dict)
              and b.on_click.__defaults__[0].get("id") == meta["id"]]
    play()
    assert not setup.picking_ai
    assert settings.conditions().matches(meta)     # its deck, players and Characters
    assert settings.seat_opponents() == [f"ai:{meta['id']}"] * 2
    setup.draw((0, 0))                             # the seats show its name
    assert dict(setup.opponent_options())[f"ai:{meta['id']}"] == meta["name"]


def test_a_farfalla_shows_you_a_hand_and_the_game_waits(screen):
    game = Controller("families:sea=1,lawn=1", 3, ["random", "random"], num_players=3)
    game.state.look_request = 0                    # as if you just played a Farfalla
    game._check_look()
    assert game.peek == {"target": None} and game.state.look_request is None
    assert not game.advance_one()                  # the game waits while you look
    screen.draw(game, (0, 0), None)
    [choose] = [t.on_click for t in screen.targets
                if t.on_click is not None and getattr(t.on_click, "__defaults__", None)
                and t.on_click.__defaults__ == (2,)]
    choose()                                       # Opponent 2's hand
    assert game.peek == {"target": 2} and "2" in game.log[-1]
    screen.draw(game, (0, 0), None)                # its cards, face up
    shown = [t.card for t in screen.targets if t.card is not None]
    assert all(card in shown for card in game.state.players[2].hand)
    screen.clicked((5, 5))                         # outside the box: nothing happens
    assert game.peek is not None
    [close] = [t for t in screen.targets if t.on_click == game.stop_looking]
    screen.clicked(close.rect.center)
    assert game.peek is None
    game.state.look_request = 1                    # an opponent's Farfalla: nothing shown
    game._check_look()
    assert game.peek is None
    two = Controller("families:sea=1,lawn=1", 3, ["random"], num_players=2)
    two.state.look_request = 0                     # 2 players: the only opponent, at once
    two._check_look()
    assert two.peek == {"target": 1}


def test_the_series_panel_asks_only_n_m_z_and_starts_a_series(screen, tmp_path, monkeypatch):
    from dataclasses import replace
    from origami_rl.gui_lab import LabScreen
    from origami_rl.gui_setup import Settings
    from origami_rl.training import lab
    monkeypatch.setattr(lab, "MODELS", tmp_path)
    page = LabScreen(screen.surface, Settings(), back=lambda: None)
    page.draw((0, 0))
    page._open_series()
    page.draw((0, 0))
    assert page.series_panel
    limits = {"series_n": 9, "series_m": 10, "series_z": 6, "series_z_to": 6, "series_skip_f": 95,
              "series_skip_c": 95, "series_skip": 95}
    for name in limits:                                  # 1-9, 0-10, 2-6, 0-95% x 3
        for _ in range(25):
            page._change_series(name, 1)
        assert getattr(page, name) == limits[name]
        for _ in range(25):
            page._change_series(name, -1)
    assert (page.series_n, page.series_m, page.series_z) == (1, 0, 2)
    page._change_series("series_z", 2)                   # players: from 4...
    assert (page.series_z, page.series_z_to) == (4, 4)   # ...pushes "to" up
    page._change_series("series_z_to", -1)               # to 3: pushes "from" down
    assert page._series_players() == (3,)
    page._change_series("series_z", -1)
    page._change_series("series_z_to", 1)
    assert page._series_players() == (2, 3, 4)           # 2 to 4
    page.series_n = 3                                    # (decks big enough for 4)
    page.draw((0, 0))
    assert {c.players for c in page._mixed_pool()} == {2, 3, 4}
    page.series_z = page.series_z_to = 2
    page.series_n, page.series_m = 2, 2                  # 36 decks x 45 Character sets
    page.series_skip_f, page.series_skip_c, page.series_skip = 50, 50, 50
    page.draw((0, 0))
    plan, combos, steps = page._series_plan()
    assert combos == 1620 and len(plan) == 207           # 18 x 23 = 414, then half
    assert [gone for _, gone, _ in steps] == [0, 810, 396, 0, 207]  # each step's share
    assert combos - sum(gone for _, gone, _ in steps) == len(plan)
    page.series_n, page.series_m = 1, 0
    page.series_skip_f = page.series_skip_c = page.series_skip = 0
    page.train = replace(page.train, updates=1, games_per_update=2, eval_every=1, eval_games=2)
    page._start_series()                                 # 9 decks: one family each
    assert page.series is not None and not page.series_panel
    while page.series.run is None:                       # the first training starts...
        pass
    page.draw((0, 0))
    line = page._status_line(None, None)
    assert "training 1 of 9" in line and "after this one" not in line
    page._train_or_stop()                                # Stop: the whole series
    page.series._stop.wait(1)
    while page.series.active:
        page.draw((0, 0))
    assert page.series.status == "stopped" and len(page.series.saved) <= 1
    page.draw((0, 0))
    assert "Series 1" in page._status_line(None, None)


def test_an_ai_trained_with_characters_can_sit_at_the_table(tmp_path, monkeypatch):
    from origami_rl.gui import Controller
    from origami_rl.gui_setup import Settings
    from origami_rl.training import lab
    monkeypatch.setattr(lab, "MODELS", tmp_path)
    settings = Settings(copies={})
    settings.set_family_copies("sea", 1)
    settings.set_family_copies("farm", 1)
    settings.characters = {"Ninja", "Nobile"}
    lab.TrainingRun(settings.conditions(), lab.Settings(updates=1, games_per_update=2,
                    eval_every=1, eval_games=2)).run()
    meta = lab.list_models()[0]
    assert lab.Conditions.of(settings.deck(), 2) == settings.conditions()
    game = Controller(settings.deck(), 1, f"ai:{meta['id']}")   # it used to be refused
    assert game.opponents[1].observer is not None


def test_the_saved_ai_page_filters_by_families_characters_and_players(screen):
    from origami_rl.engine.cards import deck_families
    from origami_rl.gui_setup import AiFilter
    assert deck_families("families:sea=1,farm=2+chars:Ninja") == {"sea": 1, "farm": 2}
    assert deck_families("sea_x3") == {"sea": 3}
    assert deck_families("custom:Pesciolino=4,Gatto=1") == {"sea": None, "farm": None}
    assert deck_families("not a deck") == {}
    a = {"variant": "families:sea=1,sky=1+chars:Ninja", "players": 3, "characters": ["Ninja"]}
    b = {"variant": "sea_x3", "players": 2, "characters": []}
    f = AiFilter()
    assert f.keeps(a) and f.keeps(b) and not f.active()      # nothing chosen: all shown
    f.toggle("families", "sea")
    assert f.keeps(a) and f.keeps(b)
    f.toggle("families", "sky")                               # Sea AND Sky
    assert f.keeps(a) and not f.keeps(b)
    f.clear()
    f.toggle("players", 2)
    f.toggle("players", 4)                                    # 2 OR 4 players
    assert f.keeps(b) and not f.keeps(a)
    f.clear()
    f.toggle("characters", "Ninja")
    assert f.keeps(a) and not f.keeps(b)
    f.toggle("characters", "Ninja")                           # a second click: off again
    assert not f.active()


def test_family_icons_are_drawn_from_the_shared_symbols(screen):
    from origami_rl.engine.cards import FAMILY_KEYS
    from origami_rl.family_symbols import family_icon
    for key in FAMILY_KEYS:
        icon = family_icon(key, 24)
        assert icon.get_size() == (24, 24)
        assert icon.get_at((12, 1))[3] > 0                    # the coloured square is there


def test_show_cards_goes_through_every_card_and_keeps_the_marks(screen, tmp_path):
    import pygame
    from origami_rl.gui_cards import CardViewer, every_card, load_marks
    from origami_rl.gui_setup import Settings, SetupScreen
    setup = SetupScreen(screen.surface, Settings(), lambda: None, screen.images)
    setup.draw((0, 0))
    assert setup.open_cards in [b.on_click for b in setup.buttons]
    setup.open_cards()
    viewer = setup.viewer = CardViewer(screen.surface, screen.images, setup.close_cards,
                                       marks_file=tmp_path / "retake.txt")
    cards = every_card()
    assert len({c.name for c in cards}) == len(cards)          # each card once
    viewer.step(-1)
    assert viewer.card is cards[-1]                            # it goes round
    viewer.step(1)
    key = lambda k: setup.key(pygame.event.Event(pygame.KEYDOWN, key=k))
    assert key(pygame.K_r)                                     # R marks the first card
    assert load_marks(tmp_path / "retake.txt") == {cards[0].name}
    key(pygame.K_RIGHT); key(pygame.K_RIGHT); key(pygame.K_r)
    viewer.toggle_only_marked()                                # only the marked ones
    viewer.step(1)
    assert viewer.card is cards[0]
    setup.draw((0, 0))
    key(pygame.K_r); key(pygame.K_r)                           # off and on again
    viewer.toggle_mark()
    assert load_marks(tmp_path / "retake.txt") == {cards[2].name}
    assert key(pygame.K_ESCAPE) and setup.viewer is None


def test_undo_takes_back_your_choices_until_something_hidden_comes_out():
    from origami_rl.engine.rules import PlayCard, StartDraw, Take
    from origami_rl.engine.state import MAIN
    for seed in range(40):
        game = Controller("sea_x3", seed, "random")
        while not game.over and not (game.waiting_for_you() and game.state.pending[-1].kind == MAIN):
            game.advance_one()
        plays = [a for a in game.legal() if isinstance(a, PlayCard)]
        if plays:
            break
    me = game.state.decider
    hand = [c.name for c in game.state.players[me].hand]
    log = list(game.log)
    assert not game.can_undo()
    game.choose(plays[0])                    # changed my mind about this card...
    assert game.can_undo()
    game.undo()
    assert [c.name for c in game.state.players[me].hand] == hand
    assert game.state.pending[-1].kind == MAIN and game.log[:-1] == log
    assert not game.can_undo()
    game.choose(StartDraw())                 # nothing seen yet: can be taken back
    assert game.can_undo()
    takes = [a for a in game.legal() if isinstance(a, Take)]
    if takes and len(game.state.deck):
        game.choose(takes[0])                # the row is refilled from the deck: no going back
        assert not game.can_undo()


def test_the_sounds_page_lists_every_sound(screen):
    import numpy as np
    from origami_rl.engine.rules import ClaimObjective
    from origami_rl.gui_sounds import SoundsPage
    from origami_rl.i18n import set_language, t
    from origami_rl.sounds import PROJECT_SOUND_NAMES, make_all, sound_for
    set_language("en")
    assert sorted(PROJECT_SOUND_NAMES) == sorted(make_all(np.random.default_rng(0)))
    assert sound_for(ClaimObjective(0)) == "objective"
    back = []
    page = SoundsPage(screen.surface, None, back=lambda: back.append(True))
    page.draw((0, 0))
    assert len(page.buttons) == len(PROJECT_SOUND_NAMES) + 1     # one row each + Back
    for name in PROJECT_SOUND_NAMES:
        assert t(f"sound_{name}") != f"sound_{name}"
    page.buttons[0][1]()
    assert page.playing == "card"
    page.buttons[-1][1]()
    assert back


def test_opponents_can_be_named_on_the_start_screen(screen):
    from origami_rl.gui_setup import SetupScreen, Settings
    settings = Settings()
    settings.players = 3
    setup = SetupScreen(screen.surface, settings, lambda: None)
    setup.draw((0, 0))
    setup._start_naming(1)
    for ch in "Zia Pina":
        setup.key(pygame.event.Event(pygame.TEXTINPUT, text=ch))
    setup.key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, unicode="\r"))
    assert settings.seat_names() == ["", "Zia Pina"] and setup.naming is None
    setup.draw((0, 0))
    game = Controller("sea_x3", 1, settings.seat_opponents(), num_players=3,
                      names=settings.seat_names())
    assert game.name(2) == "Zia Pina" and game.name(1) != "Zia Pina"
    screen.draw(game, (0, 0), None)


def test_on_your_turn_a_draw_line_card_is_drawn_in_one_click(screen):
    from origami_rl.engine.rules import StartDraw, Take
    from origami_rl.engine.state import MAIN
    from origami_rl.gui import DrawTake
    game = Controller("sea_x3", 2, "random")
    for _ in range(2000):   # play on (your choices: the first one) until your turn starts
        if game.waiting_for_you() and game.state.pending[-1].kind == MAIN:
            break
        if game.waiting_for_you():
            game.choose(game.legal()[0])
        else:
            game.advance_one()
    screen.draw(game, (0, 0), None)
    quick = [t.action for t in screen.targets if isinstance(t.action, DrawTake)]
    assert quick and StartDraw() in game.legal()
    card = quick[0].card
    game.choose(StartDraw())
    assert Take(card) in game.legal()      # what the click does next


def test_while_drawing_end_turn_is_a_button_under_the_deck(screen):
    from origami_rl.engine.rules import Pass, StartDraw, Take
    from origami_rl.engine.state import DRAW, MAIN
    from origami_rl.gui_table import BIG, MID_Y
    for seed in range(40):
        game = Controller("sea_x3", seed, "random")
        for _ in range(2000):   # play on (your choices: the first one) until your turn starts
            if game.waiting_for_you() and game.state.pending[-1].kind == MAIN:
                break
            if game.waiting_for_you():
                game.choose(game.legal()[0])
            else:
                game.advance_one()
        game.choose(StartDraw())
        cheap = [a for a in game.legal() if isinstance(a, Take) and a.card.folds == 1]
        if not cheap:
            continue
        game.choose(cheap[0])
        if not (game.waiting_for_you() and game.state.pending[-1].kind == DRAW and Pass() in game.legal()):
            continue
        screen.draw(game, (0, 0), None)
        stop = [t for t in screen.targets if t.action == Pass()]
        assert len(stop) == 1
        assert stop[0].rect.top > MID_Y + BIG[1] and stop[0].rect.left < 145   # under the deck
        return
    raise AssertionError("no game with a draw that can go on")


def test_the_ai_filter_counts_families():
    from origami_rl.gui_setup import AiFilter
    one = {"variant": "sea_x3", "players": 2}
    three = {"variant": "families:sea=1,farm=1,sky=1+obj", "players": 3}
    f = AiFilter()
    f.toggle("family_counts", 3)
    assert f.active() and f.keeps(three) and not f.keeps(one)
    f.toggle("family_counts", 1)
    assert f.keeps(one) and f.keeps(three)
    f.clear()
    assert not f.active()


def test_the_ai_filter_checks_the_objectives():
    from origami_rl.gui_setup import AiFilter
    plain = {"variant": "sea_x3", "players": 2}
    every = {"variant": "sea_x3+obj", "players": 2}
    some = {"variant": "sea_x3+obj:1,4", "players": 2}
    f = AiFilter()
    assert f.keeps(plain) and f.keeps(every)
    f.toggle("objectives", "with")
    assert not f.keeps(plain) and f.keeps(every) and f.keeps(some)


def test_the_start_screen_chooses_the_objectives():
    from origami_rl.gui_setup import Settings
    s = Settings()
    s.objectives = True
    assert s.deck() == "sea_x3+obj"
    s.objective_pool -= {0, 9}
    assert s.deck() == "sea_x3+obj:1,2,3,4,5,6,7,8"
    other = Settings()
    assert other.load_conditions(s.deck(), 2) and other.objective_pool == s.objective_pool


def test_the_chart_names_each_training_session(screen, tmp_path, monkeypatch):
    """A continued AI: the band above the chart names who each session practised
    against, and the readout under the pointer gives that session's settings."""
    from origami_rl.gui_lab import LabScreen, session_details, session_label
    from origami_rl.gui_setup import Settings
    from origami_rl.training import lab
    monkeypatch.setattr(lab, "MODELS", tmp_path)
    conditions = lab.Conditions("razza_only", players=2)
    tiny = lab.Settings(updates=2, games_per_update=2, eval_every=1, eval_games=2)
    lab.TrainingRun(conditions, tiny, workers=1).run()
    meta = lab.list_models()[0]
    more = dataclasses.replace(tiny, practice="self", algorithm="ppo", past_versions=True)
    lab.TrainingRun(conditions, more, workers=1, resume=meta).run()
    meta = lab.list_models()[0]
    page = LabScreen(screen.surface, Settings(), back=lambda: None)
    page.game_settings.conditions = lambda: conditions
    page._show(meta)
    sessions = page._sessions()
    assert [s["first_update"] for s in sessions] == [1, 3]
    assert "Random" in session_label(sessions[0]) and "REINFORCE" in session_label(sessions[0])
    assert "Itself + past versions" in session_label(sessions[1])
    assert page._session_at(sessions, 0) is sessions[0]
    assert page._session_at(sessions, 4) is sessions[1]
    assert "2 games" in session_details(sessions[1])
    for metric in ("wins", "margin"):
        page.metric = metric
        page.draw((1300, 300))                     # with the readout
    page._change_axis("x0", 1)                     # zoomed: only the part in view
    page.draw((1300, 300))


def test_the_test_lines_break_where_the_tests_changed(screen):
    """Greedy tested, then not, then again: two pieces. "Itself at the start" restarts
    at each session (another AI each time)."""
    from origami_rl.gui_lab import AI_SLOTS, LabScreen, series_colors
    from origami_rl.gui_setup import Settings
    page = LabScreen(screen.surface, Settings(), back=lambda: None)
    s1, s2, s3 = ({"first_update": 1}, {"first_update": 3}, {"first_update": 5})
    tests = [(0, {"greedy": .1}), (2, {"greedy": .2}), (4, {"start": .5}),
             (5, {"greedy": .3, "start": .6}), (6, {"greedy": .4, "start": .7})]
    every = lambda u: True
    runs = page._test_runs(tests, "greedy", [s1, s2, s3], every)
    assert [[u for u, _ in run] for run in runs] == [[0, 2], [5, 6]]
    runs = page._test_runs(tests, "start", [s1, s2, s3], every)
    assert [[u for u, _ in run] for run in runs] == [[4], [5, 6]]
    kinds = [f"ai:{i}" for i in range(8)]
    assert len(set(series_colors(kinds).values())) == 8 == len(AI_SLOTS)


def test_with_mercante_rosso_the_top_discard_is_drawn_in_one_click_too(screen):
    """Mercante rosso: the top discard counts as a Draw Line card, so on your turn it
    glows too (Draw, then take it), with no Draw button to press first."""
    from origami_rl.engine.cards import CHARACTER_PAIRS
    from origami_rl.engine.rules import StartDraw, TakeTopDiscard
    from origami_rl.engine.state import MAIN
    from origami_rl.gui import DrawTake
    game = Controller("sea_x3+chars:Mercante", 2, "random")
    for _ in range(2000):   # play on until your turn starts
        if game.waiting_for_you() and game.state.pending[-1].kind == MAIN:
            break
        if game.waiting_for_you():
            game.choose(game.legal()[0])
        else:
            game.advance_one()
    s = game.state
    s.characters[:] = [CHARACTER_PAIRS["Mercante"][1]]          # Mercante rosso in play
    s.discard.append(min(s.deck, key=lambda c: c.folds))        # a cheap card on top
    screen.draw(game, (0, 0), None)
    assert DrawTake(None) in [t.action for t in screen.targets]
    game.choose(StartDraw())                                    # what the click does
    assert TakeTopDiscard() in game.legal()


def test_the_moves_list_shows_the_newest_first_and_scrolls_back_to_30(screen):
    from origami_rl.gui import LOG_KEEP, LOG_SHOWN
    game = Controller("sea_x3", 4, "greedy")
    game.log = [f"move {i}" for i in range(50)]
    screen.draw(game, (0, 0), None)
    assert screen.log_rect.bottom <= HEIGHT - 20                # clear of the bottom edge
    screen.scroll_log(100, len(game.log))                       # as far back as it goes
    assert screen.log_scroll == LOG_KEEP - LOG_SHOWN            # the oldest kept: move 20
    screen.scroll_log(-100, len(game.log))
    assert screen.log_scroll == 0


def test_with_no_characters_per_deck_every_character_shows_red(screen, tmp_path, monkeypatch):
    from origami_rl.gui_lab import LEFT_OUT_RED, LabScreen
    from origami_rl.gui_setup import Settings
    from origami_rl.training import lab
    monkeypatch.setattr(lab, "MODELS", tmp_path)
    page = LabScreen(screen.surface, Settings(), back=lambda: None)
    page._open_series()
    page.series_m = 0
    page.draw((0, 0))
    chips = [(r, c) for r, c in page.buttons if getattr(c, "__name__", "") == "<lambda>"
             and r.h == 28 and r.y > 445]   # (the Characters row)
    assert chips and all(screen.surface.get_at((r.centerx, r.y + 3))[:3] == LEFT_OUT_RED
               for r, _ in chips[:3])
    page._use_character("Ninja")                     # a click: Ninja, 1 per deck
    assert page.series_m == 1 and "Ninja" in page.series_chars


def test_test_against_offers_the_series_range_for_one_ai_for_all(screen, tmp_path, monkeypatch):
    """The AIs trained in the Series panel's range (and Specialists) can be ticked; a
    normal Train leaves them out, One AI for all keeps them."""
    from origami_rl.gui_lab import LabScreen
    from origami_rl.gui_setup import Settings
    from origami_rl.training import lab
    monkeypatch.setattr(lab, "MODELS", tmp_path)
    tiny = lab.Settings(updates=1, games_per_update=2, eval_every=1, eval_games=2)
    lab.TrainingRun(lab.Conditions("families:sea=1,farm=1", 2), tiny, workers=1).run()
    [other] = lab.list_models()
    page = LabScreen(screen.surface, Settings(), back=lambda: None)   # Lab: Sea x3
    page.series_n, page.series_m = 2, 0
    page.series_fams = {"sea", "farm", "sky"}
    options = page._test_options()
    assert lab.SPECIALISTS in options and f"ai:{other['id']}" in options
    page._toggle_test(lab.SPECIALISTS)
    page._toggle_test(f"ai:{other['id']}")
    page._open_test_chooser()
    page.draw((0, 0))
    assert f"ai:{other['id']}" in page.train.tests             # kept while choosing
    normal = page._tests_for(general=False).tests
    assert lab.SPECIALISTS not in normal and f"ai:{other['id']}" not in normal
    assert page._tests_for(mixed=page._mixed_pool()).tests == page.train.tests


def test_the_tutorial_explains_a_whole_game(screen):
    """The tutorial's fixed game: you start; its lessons come one at a time, the game
    waits while one is open, "Got it" closes it, and the game reaches its end."""
    from origami_rl import gui_tutorial
    from origami_rl.gui import Target, tutorial_zones
    game = Controller(gui_tutorial.DECK, gui_tutorial.SEED, gui_tutorial.OPPONENT)
    assert game.state.starting_player == 0
    tutorial = gui_tutorial.Tutorial()
    rng = random.Random(0)
    shown = []
    for _ in range(5000):
        tutorial.update(game)
        if tutorial.blocking():
            shown.append(tutorial.queue[0])
            screen.draw(game, (0, 0), None)
            tutorial.draw(screen, (0, 0), Target, tutorial_zones(screen))
            [got_it] = [t for t in screen.targets if t.on_click == tutorial.next]
            assert screen.clicked(got_it.rect.center) is None   # never a move
            continue
        if game.over:
            break
        if game.waiting_for_you():
            game.choose(rng.choice(game.legal()))
        else:
            game.advance_one()
    assert game.over
    assert shown[:4] == ["welcome", "cards", "table", "your_turn"]
    assert shown[-1] == "game_over" and len(shown) == len(set(shown))


def test_skipping_the_tutorial_stops_its_lessons():
    from origami_rl import gui_tutorial
    game = Controller(gui_tutorial.DECK, gui_tutorial.SEED, gui_tutorial.OPPONENT)
    tutorial = gui_tutorial.Tutorial()
    tutorial.update(game)
    assert tutorial.blocking()
    tutorial.skip()
    tutorial.update(game)
    assert not tutorial.blocking()


def test_objectives_drop_down_and_count(screen):
    from origami_rl.engine.cards import objectives_count
    from origami_rl.engine.state import new_game
    from origami_rl.gui_setup import SetupScreen, Settings
    settings = Settings()
    setup = SetupScreen(screen.surface, settings, lambda: None)
    setup._toggle_objectives()
    setup._toggle_objective_menu()
    setup.draw((0, 0))
    first = setup.buttons[0]                       # the open list's rows come first
    first.on_click()                               # unchecks the first Objective
    assert 0 not in settings.objective_pool
    setup.buttons[11].on_click()                   # a click outside closes the list
    assert not setup.objectives_menu
    settings.objective_count = 2
    variant = settings.deck()
    assert objectives_count(variant) == 2
    assert len(new_game(1, variant, num_players=3).objectives) == 2


def test_the_series_panel_repeat_switch(screen):
    """Repeat families off: n different families, one copy each (no copies setting).
    On: n family decks in all, the same family at most k times (Sea x2 + Farm x2 = 4)."""
    from origami_rl.gui_lab import LabScreen
    from origami_rl.gui_setup import Settings
    page = LabScreen(screen.surface, Settings(), back=lambda: None)
    page.draw((0, 0))
    page._open_series()
    page.series_n = 2
    page.draw((0, 0))
    assert len(page._mixed_pool()) == 36         # off: 2 different families of 9, once
    assert all("=2" not in c.variant and "_x" not in c.variant for c in page._mixed_pool())
    labels = []
    page.text = lambda text, *a, **k: labels.append(text)
    page.draw((0, 0))
    assert "Same family: at most" not in labels  # (nothing to set without repetitions)
    page._toggle_repeat()
    labels.clear()
    page.draw((0, 0))
    assert "Same family: at most" in labels and page.series_k == 2
    assert len(page._mixed_pool()) == 45         # on: 2 decks, Sea x2 etc. too
    page.series_fams.clear()
    page.series_fams.update({"sea", "farm"})
    page._change_series("series_n", 5)
    assert page.series_n == 4                    # 2 families x at most 2 each
    assert {c.variant for c in page._series_plan()[0]} == {"families:sea=2,farm=2"}
    page._change_series("series_k", -1)          # at most 1: n comes back to 2
    assert page.series_n == 2
    page._toggle_repeat()                        # off: k is ignored (one copy each)
    page.series_k = 3
    assert [c.variant for c in page._mixed_pool()] == ["families:sea=1,farm=1"]


def test_the_menus_and_the_ai_list_follow_the_training(screen, tmp_path, monkeypatch):
    """While an AI trains, the start screen and the Lab show its conditions, and "AI for
    these conditions" lists the AIs trained like it (a mix: those of any of its decks)."""
    import json
    from types import SimpleNamespace
    from origami_rl.gui_lab import LabScreen
    from origami_rl.gui_setup import Settings
    from origami_rl.training import lab as lab_module
    from origami_rl.training.lab import Conditions, Mixed, family_deck
    monkeypatch.setattr(lab_module, "MODELS", tmp_path)
    sea_sky, sea_farm = family_deck(["sea", "sky"]), family_deck(["sea", "farm"])
    for n, variant, players in ((1, sea_sky, 3), (2, sea_farm, 2), (3, sea_sky, 2)):
        meta = {"id": f"m{n}", "name": f"AI {n}", "variant": variant, "players": players,
                "characters": []}
        (tmp_path / f"m{n}.json").write_text(json.dumps(meta))
        (tmp_path / f"m{n}.pt").write_bytes(b"")
    main = Settings(players=4)                    # the start screen: something else
    page = LabScreen(screen.surface, main, back=lambda: None, images=screen.images)
    page.enter()
    assert page.models() == []
    page.run = SimpleNamespace(conditions=Conditions(sea_sky, 3), active=True, tests=[],
                               status="running")
    page.follow_training()
    assert main.players == 3 and main.conditions().variant == sea_sky   # the start screen
    assert page.game_settings.conditions() == Conditions(sea_sky, 3)    # the Lab
    assert [m["id"] for m in page.models()] == ["m1"]
    main.players = 2                              # changed afterwards: allowed...
    page.follow_training()
    assert main.players == 2
    assert [m["id"] for m in page.models()] == ["m1"]   # ...the list still follows it
    page.run = SimpleNamespace(conditions=Mixed((Conditions(sea_sky, 2), Conditions(sea_farm, 2))),
                               active=True, tests=[], status="running")
    page.follow_training()                        # a mix: no single deck to set
    assert main.players == 2
    assert [m["id"] for m in page.models()] == ["m2", "m3"]
    page.use_conditions(main.copy())              # you choose others (as Lab.enter does)
    assert [m["id"] for m in page.models()] == ["m3"]   # ...yours win: Sea + Sky, 2
    page.run.status, page.run.active = "done", False   # over: the Lab's own conditions
    page.follow_training()
    assert [m["id"] for m in page.models()] == ["m3"]


def test_the_chart_can_show_each_specialist_apart(screen, tmp_path, monkeypatch):
    """"Split Specialists": the Specialists line becomes one line per specialist, where
    the tests recorded them (older tests keep their single line)."""
    from origami_rl.gui_lab import LabScreen
    from origami_rl.gui_lab_common import opponent_label
    from origami_rl.gui_setup import Settings
    from origami_rl.training import lab
    monkeypatch.setattr(lab, "MODELS", tmp_path)
    page = LabScreen(screen.surface, Settings(), back=lambda: None)
    from dataclasses import asdict
    page.shown = {"id": "g", "name": "GEN", "settings": dict(asdict(lab.Settings()), updates=20),
                  "curve": [(1, 0.5)],
                  "variant": lab.UNIVERSAL_VARIANT, "universal": True, "players": 2,
                  "characters": [], "sessions": [],
                  "tests": [(0, {"greedy": 0.3, lab.SPECIALISTS: 0.2}),
                            (10, {"greedy": 0.6, lab.SPECIALISTS: 0.5})],
                  "specialist_tests": [(10, {"a": 0.4, "b": 0.6})]}
    _, tests, _, _ = page._curve_data()
    assert tests[1][1] == {"greedy": 0.6, lab.SPECIALISTS: 0.5}    # together (the default)
    page.draw((0, 0))
    assert any(b[1] == page._toggle_split for b in page.buttons)   # the switch is there
    page._toggle_split()
    _, tests, _, _ = page._curve_data()
    assert tests[0][1] == {"greedy": 0.3, lab.SPECIALISTS: 0.2}    # (not recorded apart)
    assert tests[1][1] == {"greedy": 0.6, "specialist:a": 0.4, "specialist:b": 0.6}
    page.draw((0, 0))
    assert opponent_label("specialist:a").endswith("(specialist)")


def test_times_are_easy_to_read():
    from origami_rl.gui_lab_common import duration
    assert [duration(s) for s in (45, 754, 18835)] == ["45s", "12m34s", "5h13m55s"]


def test_general_ais_are_listed_for_any_deck(screen, tmp_path, monkeypatch):
    """A general AI can play any deck: the Lab lists it for every conditions (marked
    "not practised here" where it never practised), and it can practise, test or be
    continued there. Ordinary AIs: only for their own."""
    import json
    from origami_rl.gui_lab import LabScreen
    from origami_rl.gui_setup import Settings
    from origami_rl.training import lab
    from origami_rl.training.lab import Conditions, can_play, family_deck
    monkeypatch.setattr(lab, "MODELS", tmp_path)
    pair = family_deck(["sea", "sky"])
    metas = [{"id": "g", "name": "GEN", "variant": lab.UNIVERSAL_VARIANT, "universal": True,
              "players": 2, "characters": [], "sessions": [{"pool": [[pair, 2]]}]},
             {"id": "o", "name": "Pair AI", "variant": pair, "players": 2, "characters": []}]
    for meta in metas:
        (tmp_path / f"{meta['id']}.json").write_text(json.dumps(meta))
        (tmp_path / f"{meta['id']}.pt").write_bytes(b"")
    page = LabScreen(screen.surface, Settings(players=2), back=lambda: None)
    page.enter()                                   # the start screen's deck (not the pair)
    assert [m["id"] for m in page.models()] == ["g"]
    assert can_play(page.game_settings.conditions(), metas[0])
    assert not page.game_settings.conditions().matches(metas[0])   # (not practised here)
    assert not can_play(page.game_settings.conditions(), metas[1])
    assert can_play(Conditions(pair, 2), metas[1])
    page.draw((0, 0))                              # its row, with the "not practised" mark


def test_an_others_card_that_hits_you_without_asking_leaves_a_notice():
    """Colomba, Leprecauno, Renna (and Volpe artica choosing you) change your cards without a
    question: a notice says so, in the side panel, until your next move (as on the web page)."""
    from origami_rl.gui_controller import Controller
    from origami_rl.i18n import set_language
    set_language("en")
    for seed in range(200):
        game, rng = Controller("families:sky=1,legendary=1,polar=1", seed, "random", num_players=3), \
            random.Random(seed)
        for _ in range(600):
            if game.over:
                break
            if game.notices:
                notice = game.notices[-1]
                assert any(c in notice for c in ("Colomba", "Leprecauno", "Renna", "Volpe artica")), notice
                game.choose(rng.choice(game.legal()))
                assert game.notices == [], "read: gone with your next move"
                return
            if game.waiting_for_you():
                game.choose(rng.choice(game.legal()))
            elif not game.advance_one():
                game.choose(rng.choice(game.legal()))
    raise AssertionError("no game had another player's Colomba, Leprecauno or Renna")


def test_placing_names_no_card_and_a_character_belongs_to_nobody():
    from origami_rl.engine.state import CHOOSE_PLAY, PLACE, Decision
    from origami_rl.gui_table import YOU, cause_text
    from origami_rl.i18n import get_language, set_language
    before = get_language()
    set_language("it")
    try:
        game = Controller("sea_x3", 1, "random")
        game.state.pending.append(Decision(PLACE, player=YOU, cause=(YOU, "Musicista rosso")))
        assert cause_text(game) == ""          # placing the card you play is nobody's effect
        game.state.pending[-1] = Decision(CHOOSE_PLAY, player=YOU, source="line", free=True,
                                          optional=True, cause=(YOU, "Musicista rosso"))
        text = cause_text(game)
        assert "personaggio Musicista rosso" in text and "tua" not in text
        game.state.pending[-1] = Decision(CHOOSE_PLAY, player=YOU, cause=(YOU, "Razza"))
        assert "Razza" in cause_text(game)     # an origami's effect still says whose it is
        from origami_rl.engine.cards import ALL_CARDS
        from origami_rl.engine.state import USE_EFFECT
        game.state.pending[-1] = Decision(USE_EFFECT, player=YOU, card=ALL_CARDS["Rana dorata"],
                                          cause=(YOU, "Rana dorata"))
        assert cause_text(game) == ""          # "Use Rana dorata's effect?" says it already
    finally:
        set_language(before)
