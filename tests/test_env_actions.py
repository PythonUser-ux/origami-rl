"""Tests for origami_rl/env/actions.py: numbers <-> game actions, and the mask."""

import random

import pytest

from origami_rl.engine.cards import RAZZA
from origami_rl.engine.rules import Pass, PlayCard, StartDraw, apply_action, legal_actions
from origami_rl.engine.state import new_game
from origami_rl.env.actions import ActionTable
from origami_rl.env.origami_env import OrigamiEnv


def test_menu_sizes():
    assert len(ActionTable("razza_only")) == 216  # 210 fixed + 6 x 1 card type
    assert len(ActionTable("sea_x3")) == 258      # 210 fixed + 6 x 8 card types
    assert OrigamiEnv("sea_x3").action_space.n == 258


@pytest.mark.parametrize("variant", ["razza_only", "sea_x3"])
def test_every_action_appears_once_and_round_trips(variant):
    table = ActionTable(variant)
    assert len(set(table.actions)) == len(table)
    for number in range(len(table)):
        assert table.encode(table.decode(number)) == number


def test_mask_at_the_start_of_the_razza_game():
    table = ActionTable("razza_only")
    mask = table.mask(new_game(seed=0))  # 3 Razzas: draw, or play Razza
    legal = [table.decode(n) for n in range(len(table)) if mask[n]]
    assert legal == [StartDraw(), PlayCard(RAZZA)]


@pytest.mark.parametrize("variant", ["razza_only", "sea_x3"])
def test_every_legal_action_has_a_number_and_the_mask_matches(variant):
    table = ActionTable(variant)
    for seed in range(20):
        game = new_game(seed, variant)
        rng = random.Random(seed)
        while not game.game_over:
            actions = legal_actions(game)
            mask = table.mask(game)
            assert sorted(table.encode(a) for a in actions) == \
                [n for n in range(len(table)) if mask[n]]
            assert mask.sum() >= 1
            apply_action(game, rng.choice(actions))


def test_pass_is_one_number():
    table = ActionTable("sea_x3")
    assert table.decode(1) == Pass()
