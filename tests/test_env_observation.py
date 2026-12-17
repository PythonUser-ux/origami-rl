"""Tests for origami_rl/env/observation.py: the game as numbers, without secrets."""

import random

from origami_rl.engine.cards import BALENA, RAZZA
from origami_rl.engine.rules import apply_action, legal_actions
from origami_rl.engine.state import new_game
from origami_rl.env.observation import Observer
from origami_rl.env.origami_env import OrigamiEnv


def value(observer, obs, name):
    return obs[observer.names.index(name)]


def test_sizes():
    assert Observer("razza_only").size == 13 * 1 + 40 == 53
    assert Observer("sea_x3").size == 13 * 8 + 40 == 144
    assert OrigamiEnv("sea_x3").observation_space.shape == (144,)


def test_observation_at_the_start():
    game = new_game(seed=0, variant="razza_only")
    me = game.starting_player
    o = Observer("razza_only")
    obs = o.observe(game, me)
    assert value(o, obs, "my hand: Razza") == 3
    assert value(o, obs, "opponent hand size") == 3
    assert value(o, obs, "deck size") == 26
    assert value(o, obs, "draw line: Razza") == 4
    assert value(o, obs, "I am the starting player") == 1
    assert value(o, obs, "deciding: main") == 1


def test_my_and_their_collections_swap_with_the_point_of_view():
    game = new_game(seed=0, variant="sea_x3")
    game.players[0].collections = [[RAZZA, BALENA], []]
    o = Observer("sea_x3")
    mine = o.observe(game, 0)
    theirs = o.observe(game, 1)
    assert value(o, mine, "my left top is Balena") == 1
    assert value(o, mine, "my left contains Razza") == 1
    assert value(o, theirs, "opponent left top is Balena") == 1
    assert value(o, theirs, "my left collection size") == 0


def test_hidden_information_does_not_change_the_observation():
    game = new_game(seed=0, variant="sea_x3")
    o = Observer("sea_x3")
    before = o.observe(game, 0).tolist()
    game.deck.reverse()                              # nobody can see the deck order
    opp = game.players[1]
    opp.hand = list(reversed(opp.hand))              # nor the order of the opponent's hand
    assert o.observe(game, 0).tolist() == before
    opp.hand[0] = RAZZA if opp.hand[0] != RAZZA else BALENA  # nor WHICH cards they hold
    assert o.observe(game, 0).tolist() == before


def test_observations_stay_inside_the_observation_space():
    env = OrigamiEnv("sea_x3")
    for seed in range(10):
        game = new_game(seed, "sea_x3")
        rng = random.Random(seed)
        while not game.game_over:
            for player in (0, 1):
                assert env.observation_space.contains(env.observer.observe(game, player))
            apply_action(game, rng.choice(legal_actions(game)))
