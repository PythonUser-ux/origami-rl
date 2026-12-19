"""One general AI for many conditions: the general layout (env/actions.py
UNIVERSAL_VARIANT, Observer(universal=True)), games dealt from a pool, and the Lab's
Mixed trainings."""

from dataclasses import replace

import numpy as np
import pytest

from origami_rl.agents.greedy_agent import GreedyAgent
from origami_rl.agents.random_agent import RandomAgent
from origami_rl.engine.state import new_game
from origami_rl.env.actions import UNIVERSAL_VARIANT, ActionTable
from origami_rl.env.observation import Observer
from origami_rl.env.origami_env import OrigamiEnv
from origami_rl.evaluate import evaluate
from origami_rl.training import lab

SEA = lab.Conditions("sea_x1", 2)
MIX = lab.Mixed((SEA, lab.Conditions.of("families:sea=1,farm=1+chars:Ninja", 3),
                 lab.Conditions.of("families:exotic=1,polar=1+obj", 2)))
TINY = lab.Settings(updates=2, games_per_update=3, eval_every=1, eval_games=3,
                    tests=("greedy",))


def test_the_general_layout_is_the_same_for_every_game():
    """Same size whatever the deck and players; the cards a game lacks stay at zero and
    the last numbers say which game it is."""
    observer = Observer("anything", universal=True)
    sizes = set()
    for variant, players in [("sea_x1", 2), ("families:sea=1,farm=1+chars:Ninja", 3),
                             ("families:exotic=1,polar=1+obj", 6)]:
        state = new_game(1, variant, players)
        values = observer.observe(state, 0)
        sizes.add(len(values))
        game = dict(zip(observer.names, values))
        assert game[f"game: {players} players"] == 1
        assert game["game: Objectives"] == int(variant.endswith("+obj"))
        assert game["game: Character Ninja"] == int("Ninja" in variant)
    assert sizes == {observer.size}
    assert len(ActionTable(UNIVERSAL_VARIANT)) > len(ActionTable("sea_x3"))


def test_each_game_is_dealt_from_the_pool_by_its_seed():
    pool = [(c.variant, c.players) for c in MIX.pool]
    env = OrigamiEnv(universal=True, pool=pool, opponent=GreedyAgent(UNIVERSAL_VARIANT))
    seen = []
    for seed in range(12):
        env.reset(seed=seed)
        seen.append((env.variant, env.num_players))
    assert set(seen) == set(pool)                           # every one comes out...
    again = OrigamiEnv(universal=True, pool=pool)
    for seed in range(12):
        again.reset(seed=seed)
        assert (again.variant, again.num_players) == seen[seed]   # ...always the same
    assert evaluate(RandomAgent(), env, 6, seed=0)["games"] == 6


def test_players_with_another_menu_sit_at_the_same_table():
    """Greedy for one deck at a general table (and the other way round)."""
    env = OrigamiEnv("sea_x1", opponent=GreedyAgent("sea_x1"), universal=True)
    assert evaluate(RandomAgent(), env, 3, seed=0)["games"] == 3
    env = OrigamiEnv("sea_x1", opponent=GreedyAgent(UNIVERSAL_VARIANT))
    assert evaluate(RandomAgent(), env, 3, seed=0)["games"] == 3


def test_a_general_ai_trains_continues_and_meets_the_others(tmp_path):
    run = lab.TrainingRun(MIX, replace(TINY, tests=("greedy", "start"), practice="self",
                                       past_versions=True), folder=tmp_path, workers=1)
    run.run()
    assert run.status == "done", run.status
    [general] = lab.list_models(tmp_path)
    assert lab.is_universal(general) and len(general["sessions"][0]["pool"]) == 3
    agent = lab.load_agent(general, tmp_path)               # its own view and menu
    assert agent.observer.universal and len(agent.table) == general["n_actions"]
    # it shows up for any conditions; an ordinary AI only for its own
    lab.TrainingRun(SEA, TINY, folder=tmp_path, workers=1).run()
    special = next(m for m in lab.list_models(tmp_path) if not lab.is_universal(m))
    assert len(lab.matching_models(SEA, tmp_path)) == 2
    assert len(lab.matching_models(MIX.pool[1], tmp_path)) == 1
    # more mixed training, tested against the ordinary AI (on ITS conditions)
    more = lab.TrainingRun(MIX, replace(TINY, tests=("greedy", f"ai:{special['id']}")),
                           folder=tmp_path, workers=1, resume=general)
    more.run()
    assert more.status == "done", more.status
    # continued on ONE conditions: it becomes an expert of those (the band says where)
    expert = lab.TrainingRun(SEA, replace(TINY, practice=f"ai:{special['id']}"),
                             folder=tmp_path, workers=1,
                             resume=lab.find_model(general["id"], tmp_path))
    expert.run()
    assert expert.status == "done", expert.status
    general = lab.find_model(general["id"], tmp_path)
    assert general["updates_done"] == 6
    assert [len(s["pool"]) for s in general["sessions"]] == [3, 3, 1]
    # tested on chosen conditions, and as an opponent of the ordinary AI
    result = lab.evaluate_model(general, 4, tmp_path, workers=1,
                                kinds=["random", f"ai:{special['id']}"], conditions=SEA)
    assert set(result) == {"random", f"ai:{special['id']}"}
    assert lab.find_model(general["id"], tmp_path)["evaluations"][-1]["conditions"] == ["sea_x1", 2]
    assert lab.evaluate_model(special, 4, tmp_path, workers=1, kinds=[f"ai:{general['id']}"])


def test_a_general_ai_plays_in_the_game_window(tmp_path, monkeypatch):
    from origami_rl.gui import Controller
    monkeypatch.setattr(lab, "MODELS", tmp_path)
    lab.TrainingRun(MIX, TINY, workers=1).run()
    [general] = lab.list_models()
    # only the conditions it learned: its pool, not any deck
    assert lab.trained_on(general) == lab.pool_of(MIX)
    assert not lab.Conditions.of("families:sea=1,farm=1", 3).matches(general)
    with pytest.raises(ValueError):
        Controller("families:sea=1,farm=1", seed=3, opponent=f"ai:{general['id']}", num_players=3)
    game = Controller("families:sea=1,farm=1+chars:Ninja", seed=3,
                      opponent=f"ai:{general['id']}", num_players=3)
    for _ in range(5000):
        if game.over:
            break
        if not game.advance_one():   # your turn: play your first legal move
            game.choose(game.legal()[0])
    assert game.over


def test_a_general_ai_is_tested_against_the_specialists_of_its_pool(tmp_path):
    """Specialists: each test game is one of the pool's conditions that has a saved AI,
    against that AI (the most trained one, if several)."""
    for conditions in MIX.pool[:2]:
        lab.TrainingRun(conditions, TINY, folder=tmp_path, workers=1).run()
    pool = lab.pool_of(MIX)
    found = lab.specialists(pool, tmp_path)
    assert [(m["variant"], m["players"]) for m in found] == pool[:2]
    assert len(lab.pool_ais(pool, tmp_path)) == 2
    for workers in (1, 2):
        run = lab.TrainingRun(MIX, replace(TINY, tests=(lab.SPECIALISTS, "greedy")),
                              folder=tmp_path, workers=workers)
        run.run()
        assert run.status == "done", run.status
        assert set(run.tests[-1][1]) == {lab.SPECIALISTS, "greedy"}
        # ...and each specialist apart (on one core and on two), for the chart
        update, rate = run.tests[-1][0], run.tests[-1][1][lab.SPECIALISTS]
        (u, each), (_, each_margin) = run.specialist_tests[-1], run.specialist_margins[-1]
        assert u == update and set(each) == set(each_margin) == {m["id"] for m in found}
        seeds = range(lab.TEST_SEED, lab.TEST_SEED + TINY.eval_games)   # game -> seed % 2
        played = [sum(seed % 2 == k for seed in seeds) for k in range(2)]
        together = sum(n * each[m["id"]] for n, m in zip(played, found)) / sum(played)
        assert abs(together - rate) < 1e-9   # the same games, only counted apart
        saved = lab.find_model(run.meta["id"], tmp_path)
        assert [tuple(r) for r in saved["specialist_tests"]][-1][0] == update
    # an ordinary AI cannot use them
    bad = lab.TrainingRun(SEA, replace(TINY, tests=(lab.SPECIALISTS,)), folder=tmp_path,
                          workers=1)
    bad.run()
    assert bad.status.startswith("error")
