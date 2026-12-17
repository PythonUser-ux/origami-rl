"""Tests for the simple agents and for swapping the environment's opponent."""

import numpy as np
import pytest

from origami_rl.agents.greedy_agent import GreedyAgent
from origami_rl.agents.random_agent import RandomAgent
from origami_rl.engine.cards import CALAMARO, PESCIOLINO
from origami_rl.engine.rules import Pay, PlayCard, StartDraw, UseSpecial
from origami_rl.env.actions import ActionTable
from origami_rl.env.origami_env import OPPONENT, OrigamiEnv


class AlwaysFirstLegal:
    """A test opponent that always picks the lowest legal number (0 = StartDraw)."""

    def act(self, observation, action_mask, rng):
        return int(np.flatnonzero(action_mask)[0])


class Recorder(AlwaysFirstLegal):
    """Like AlwaysFirstLegal, but remembers every observation it was given."""

    def __init__(self):
        self.seen = []

    def act(self, observation, action_mask, rng):
        self.seen.append(observation)
        return super().act(observation, action_mask, rng)


class Cheater:
    """A test opponent that ignores the mask and always tries UseSpecial(0)."""

    def act(self, observation, action_mask, rng):
        return 2


def test_random_agent_only_picks_legal_actions():
    agent, rng = RandomAgent(), np.random.default_rng(0)
    mask = np.array([1, 0, 0, 1, 0, 1, 0, 0])
    assert {agent.act(None, mask, rng) for _ in range(200)} == {0, 3, 5}


def test_greedy_prefers_special_then_valuable_cards():
    table, greedy = ActionTable("sea_x3"), GreedyAgent("sea_x3")
    rng = np.random.default_rng(0)

    def choose(*actions):
        mask = np.zeros(len(table), dtype=np.int8)
        for a in actions:
            mask[table.encode(a)] = 1
        return table.decode(greedy.act(None, mask, rng))

    assert choose(StartDraw(), PlayCard(CALAMARO), UseSpecial(0)) == UseSpecial(0)
    assert choose(StartDraw(), PlayCard(PESCIOLINO), PlayCard(CALAMARO)) == PlayCard(CALAMARO)
    assert choose(Pay(PESCIOLINO), Pay(CALAMARO)) == Pay(PESCIOLINO)  # pay with the cheapest


def test_the_environment_uses_the_opponent_it_was_given():
    env = OrigamiEnv("sea_x3", opponent=AlwaysFirstLegal())  # it only ever draws
    _, info = env.reset(seed=0)
    for _ in range(5):
        _, _, _, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
    assert env.state.players[OPPONENT].collections == [[], []]


def test_the_opponent_sees_the_game_from_its_own_seat():
    recorder = Recorder()
    env = OrigamiEnv("sea_x3", opponent=recorder)
    for seed in range(5):
        env.reset(seed=seed)
        if recorder.seen:
            break
    names = env.observer.names
    obs = recorder.seen[-1]
    # From its own seat, the opponent's hand is "my hand" (counted card by card).
    hand = env.state.players[OPPONENT].hand
    assert sum(obs[names.index(f"my hand: {c.name}")] for c in set(hand)) == len(hand)


def test_an_opponent_that_breaks_the_rules_is_stopped():
    env = OrigamiEnv("sea_x3", opponent=Cheater())
    with pytest.raises(ValueError):
        for seed in range(10):
            _, info = env.reset(seed=seed)
            env.step(int(np.flatnonzero(info["action_mask"])[0]))
