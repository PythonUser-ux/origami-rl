"""The Objectives expansion (origami_rl/engine/objectives.py, rules.py _offer_objectives)."""

import random

from origami_rl.engine.cards import ALL_CARDS, RICE_PAPER, has_objectives, without_objectives
from origami_rl.engine.objectives import OBJECTIVES, met
from origami_rl.engine.rules import (
    ClaimObjective, Pass, apply_action, legal_actions, objectives_met, score,
)
from origami_rl.engine.state import OBJECTIVE, new_game
from origami_rl.env.actions import ActionTable
from origami_rl.env.observation import Observer

THREE = "families:sea=1,farm=1,sky=1"
N = {o.key: i for i, o in enumerate(OBJECTIVES)}


def c(name):
    return ALL_CARDS[name]


def test_the_deck_name_switches_the_expansion_on():
    assert has_objectives("sea_x3+obj") and not has_objectives("sea_x3")
    assert without_objectives("sea_x3+chars:Ninja+obj") == "sea_x3+chars:Ninja"
    a, b = new_game(7, THREE, 3), new_game(7, THREE + "+obj", 3)
    assert a.objectives == [] and len(b.objectives) == 4          # players + 1
    assert [x.name for x in a.deck] == [x.name for x in b.deck]  # the same cards dealt
    assert a.starting_player == b.starting_player


def test_each_objective_checks_the_collections():
    sea, farm, sky = c("Pesciolino"), c("Gatto"), c("Colomba")
    granchio = c("Granchio")
    one_of_each = [sea, farm, sky]
    assert met(N["every_family_one"], [one_of_each, []], THREE)
    assert not met(N["every_family_both"], [one_of_each, [sea, farm]], THREE)
    assert met(N["every_family_both"], [one_of_each, list(one_of_each)], THREE)
    assert met(N["origami_4"], [[sea, farm], [sky, sea]], THREE)
    assert not met(N["origami_4"], [[sea, RICE_PAPER], [sky, sea]], THREE)  # not an origami
    assert met(N["family_3"], [[sea, granchio, sea], [farm]], THREE)
    assert not met(N["family_3"], [[sea, granchio], [sea]], THREE)          # ONE collection
    assert met(N["identical_3"], [[sea, farm, sea, sea], []], THREE)
    assert not met(N["identical_3"], [[sea, granchio, sea], []], THREE)
    assert met(N["identical_tops"], [[farm, sea], [sky, sea]], THREE)
    assert not met(N["identical_tops"], [[sea, farm], [sea]], THREE)        # the TOPS


def _claim_game(seed=3):
    """A game where seat `me` meets an Objective at the end of the turn."""
    s = new_game(seed, THREE + "+obj", 2)
    s.objectives = [N["origami_4"], N["family_5"], N["identical_tops"]]
    me = s.current_player
    s.players[me].collections = [[c("Pesciolino"), c("Gatto")], [c("Colomba")]]
    s.players[me].hand = [c("Granchio")] + s.players[me].hand
    return s, me


def _finish_turn(s, me):
    """Play cards / stop drawing until the turn passes or an Objective is offered."""
    rng = random.Random(0)
    while s.current_player == me and s.pending[-1].kind != OBJECTIVE:
        apply_action(s, rng.choice(legal_actions(s)))


def test_meeting_an_objective_asks_and_taking_it_scores():
    s, me = _claim_game()
    s.players[me].collections[1].append(c("Razza"))            # 4 origami: met now
    before = score(s.players[me], s)
    _finish_turn(s, me)
    assert s.pending[-1].kind == OBJECTIVE and s.decider == me
    assert ClaimObjective(N["origami_4"]) in legal_actions(s) and Pass() in legal_actions(s)
    apply_action(s, ClaimObjective(N["origami_4"]))
    assert s.players[me].objective == N["origami_4"] and N["origami_4"] not in s.objectives
    assert score(s.players[me], s) >= before + 2
    assert all(p.objective is None for i, p in enumerate(s.players) if i != me)


def test_passing_is_not_asked_again_until_met_anew():
    s, me = _claim_game()
    s.players[me].collections[1].append(c("Razza"))
    _finish_turn(s, me)
    apply_action(s, Pass())
    assert N["origami_4"] in s.players[me].declined
    assert s.pending[-1].kind != OBJECTIVE or s.decider != me     # not asked again now
    s.players[me].collections = [[c("Pesciolino")], []]           # no longer met...
    assert objectives_met(s, me) == []


def test_the_ai_gets_objective_numbers_only_with_the_expansion():
    plain, extra = ActionTable(THREE), ActionTable(THREE + "+obj")
    assert len(extra) == len(plain) + len(OBJECTIVES)
    assert Observer(THREE + "+obj", 3).size > Observer(THREE, 3).size
    s = new_game(1, THREE + "+obj", 3)
    obs = Observer(THREE + "+obj", 3).observe(s, 0)
    assert obs.shape == (Observer(THREE + "+obj", 3).size,)


def test_random_games_with_objectives_finish_and_never_share_one():
    for seed in range(30):
        variant = [THREE + "+obj", "sea_x3+obj", THREE + "+chars:Ninja,Geisha+obj"][seed % 3]
        s = new_game(seed, variant, 2 + seed % 4)
        rng = random.Random(seed)
        steps = 0
        while not s.game_over and steps < 4000:
            apply_action(s, rng.choice(legal_actions(s)))
            steps += 1
        assert s.game_over
        taken = [p.objective for p in s.players if p.objective is not None]
        assert len(taken) == len(set(taken)) and not set(taken) & set(s.objectives)
