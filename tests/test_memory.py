"""The memory of seen cards (state.known, rules.py "Who knows what") and the AIs
that use it (the Lab's "Opponents' cards: Remembered")."""

import random
from collections import Counter

from origami_rl.engine.rules import (
    Give, StartDraw, Take, UseEffect, apply_action, legal_actions, start_tracking,
)
from origami_rl.engine.state import new_game
from origami_rl.env.observation import Observer
from tests.test_families import ALL, G, P, R, c, play, seat, table


def tracked(*args, **kwargs):
    game, me, i = table(*args, **kwargs)
    start_tracking(game)
    return game, me, i


def test_nothing_is_kept_unless_asked():
    game, me, _ = table([P], line=[R, G])
    assert game.known is None
    apply_action(game, StartDraw())  # (no memory: the engine does no extra work)
    assert game.known is None


def test_a_card_taken_from_the_line_is_known_until_it_leaves():
    game, me, i = tracked([c("Balena"), G, G, G], line=[R, P, G, G])
    apply_action(game, StartDraw())
    apply_action(game, Take(R))                     # everybody sees the Razza go to me
    other = (i + 1) % 2
    assert game.known[other][i] == [R]
    assert game.known[i][i] == []                    # (my own hand: nothing to remember)


def test_cards_from_the_deck_stay_unknown():
    game, me, i = tracked([P, P])
    deck_card = game.deck[-1]
    me.hand.append(game.deck.pop())                  # like a draw
    assert game.known[(i + 1) % 2][i] == []
    assert deck_card in me.hand


def test_playing_a_card_of_a_known_type_forgets_one():
    game, me, i = tracked([c("Cane"), G, G, G])
    other = (i + 1) % 2
    game.known[other][i] = [G]                       # they had seen one Granchio
    play(game, c("Cane"), [G, G])                    # two Granchi paid: which one was it?
    assert game.known[other][i] == []                # never more than you can be sure of


def test_a_secret_pass_makes_the_others_forget_that_hand():
    game, me, i = tracked([c("Zebra"), G, G, R], others=[[P], [G]], players=3)
    left, right = (i + 1) % 3, (i + 2) % 3
    game.known[left][i] = [R]
    play(game, c("Zebra"), [G, G])
    apply_action(game, UseEffect())
    apply_action(game, Give(R))                      # me -> the previous seat (right)
    apply_action(game, Give(P))
    apply_action(game, Give(G))
    assert R not in game.known[left][i]              # it was taken away face down
    assert game.known[i][right] == [R]               # I know what I gave
    assert R not in game.known[left][right]          # the third player did not see it


def test_a_stolen_card_is_known_by_its_old_owner_only():
    game, me, i = tracked([c("Colomba"), G, G], others=[[P], [R]], players=3)
    a, b = (i + 1) % 3, (i + 2) % 3
    game.known[b][a] = [P]
    play(game, c("Colomba"), [G, G])
    apply_action(game, UseEffect())
    assert game.known[a][i] == [P] and game.known[b][i] == [R]  # each victim: its own card
    assert game.known[b][a] == []                    # b cannot know which card a lost


def test_a_butterfly_shows_the_whole_hand():
    game, me, i = tracked([c("Farfalla"), G, G, G], others=[[P, R, c("Balena")]])
    other = (i + 1) % 2
    play(game, c("Farfalla"), [G, G, G])
    assert Counter(game.known[i][other]) == Counter([P, R, c("Balena")])


def test_whole_games_never_know_a_card_that_is_not_there():
    for n in range(120):
        players = 2 + n % 5
        state = new_game(n, ALL + "+chars:Ninja,Geisha,Pescatore,Mercante", players)
        start_tracking(state)
        rng = random.Random(n)
        for _ in range(3000):
            if state.game_over:
                break
            apply_action(state, rng.choice(legal_actions(state)))
            for viewer in range(players):
                assert state.known[viewer][viewer] == []
                for owner in range(players):
                    assert not Counter(state.known[viewer][owner]) - Counter(
                        state.players[owner].hand), (n, viewer, owner)


def test_the_observation_with_memory_has_one_more_count_per_card_and_opponent():
    plain, memory = Observer("sea_x3", 3), Observer("sea_x3", 3, memory=True)
    assert memory.size == plain.size + 2 * len(memory.cards)
    game, me, i = tracked([P], line=[R], players=3)
    game.known[i][(i + 1) % 3] = [R, R]
    values = memory.observe(game, i)
    first = memory.names.index("opponent 1 surely has: Razza")
    assert values[first] == 2
    assert list(plain.observe(game, i)) == list(values[:plain.size])  # the rest: the same
