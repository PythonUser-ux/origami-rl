"""Tests for origami_rl/play.py: the text it shows is correct and never crashes."""

import random

from origami_rl.engine.cards import RAZZA
from origami_rl.engine.rules import Pay, Place, PlayCard, StartDraw, apply_action, legal_actions
from origami_rl.engine.state import new_game
from origami_rl.play import describe_action, describe_decision, describe_table


def test_describe_actions():
    assert describe_action(StartDraw()).startswith("Draw cards")
    assert describe_action(PlayCard(RAZZA)) == "Play Razza"
    assert describe_action(Pay(RAZZA)) == "Pay with Razza (4 folds)"
    assert describe_action(Place(1)) == "Put it on your right collection"


def test_table_hides_the_opponents_hand():
    state = new_game(seed=0)
    text = describe_table(state)
    assert "(hidden)" in text
    assert "Hand: Razza, Razza, Razza" in text


def test_a_whole_game_can_be_shown():
    state = new_game(seed=3, variant="sea_x3")
    rng = random.Random(3)
    while not state.game_over:
        actions = legal_actions(state)
        describe_table(state)
        describe_decision(state)
        for action in actions:
            describe_action(action, state)
        apply_action(state, rng.choice(actions))
