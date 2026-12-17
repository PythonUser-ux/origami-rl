"""Tests for origami_rl/engine/rules.py: turns follow RULES.md §3-5 and §8."""

import random

import pytest

from origami_rl.engine.cards import (
    BALENA, CALAMARO, CONCHIGLIA, DELFINO, GRANCHIO, PESCIOLINO, RAZZA, SQUALO,
)
from origami_rl.engine.rules import (
    Discard, Pass, Pay, Place, PlayCard, StartDraw, Take, UseSpecial,
    apply_action, legal_actions, legal_collections, score, winner,
)
from origami_rl.engine.state import (
    CHOOSE_PLAY, DISCARD_SEA, DRAW, HAND_LIMIT, MAIN, PAY, PLACE, TAKE_SEA,
    PlayerState, new_game,
)

R, P, G = RAZZA, PESCIOLINO, GRANCHIO


def setup(hand, draw_line=None, collections=None, variant="sea_x3", seed=0):
    """A game where the current player has exactly this hand / Draw Line / collections."""
    game = new_game(seed, variant)
    me = game.players[game.current_player]
    me.hand = list(hand)
    if draw_line is not None:
        game.draw_line = list(draw_line)
    if collections is not None:
        me.collections = [list(c) for c in collections]
    return game, me


def kind(game):
    return game.pending[-1].kind


def play(game, card, payment, collection):
    """Play `card`, paying with exactly `payment`, onto `collection`."""
    apply_action(game, PlayCard(card))
    for c in payment:
        apply_action(game, Pay(c))
    if kind(game) == PAY:
        apply_action(game, Pass())  # "finished paying"
    apply_action(game, Place(collection))


# --- The basic turn, as small decisions (Razza-only deck) --------------------------------


def test_first_decision_of_the_razza_game():
    game = new_game(seed=0)  # 3 Razzas in hand
    assert legal_actions(game) == [StartDraw(), PlayCard(R)]


def test_drawing_is_one_card_at_a_time():
    game = new_game(seed=0)
    me = game.current_player
    apply_action(game, StartDraw())
    assert kind(game) == DRAW
    assert legal_actions(game) == [Take(R), Pass()]
    apply_action(game, Take(R))  # 4 folds used: nothing else fits -> the turn ends by itself
    assert len(game.players[me].hand) == 4
    assert len(game.draw_line) == 4  # refilled
    assert game.current_player == 1 - me
    assert kind(game) == MAIN


def test_playing_is_pay_then_place():
    game = new_game(seed=0)
    me = game.current_player
    apply_action(game, PlayCard(R))
    assert kind(game) == PAY and legal_actions(game) == [Pay(R)]
    apply_action(game, Pay(R))
    apply_action(game, Pay(R))  # 8 folds paid: exactly the cost
    assert kind(game) == PLACE and legal_actions(game) == [Place(0), Place(1)]
    apply_action(game, Place(0))
    assert game.players[me].collections == [[R], []]
    assert game.discard == [R, R]
    assert game.current_player == 1 - me


def test_illegal_action_is_rejected():
    game = new_game(seed=0)
    with pytest.raises(ValueError):
        apply_action(game, UseSpecial(0))  # no collections yet


def test_collection_balance_rule():
    player = PlayerState()
    assert legal_collections(player) == [0, 1]
    player.collections[0].append(R)
    assert legal_collections(player) == [1]
    player.collections[1].append(R)
    assert legal_collections(player) == [0, 1]


# --- Paying ----------------------------------------------------------------------------


def test_payment_must_be_exact():
    # Calamaro costs 8. Other cards: Razza 4 + Granchio 3 + Pesciolino 1 = exactly 8.
    game, _ = setup([CALAMARO, R, G, P])
    apply_action(game, PlayCard(CALAMARO))
    assert set(legal_actions(game)) == {Pay(R), Pay(G), Pay(P)}
    apply_action(game, Pay(R))
    apply_action(game, Pay(G))
    assert legal_actions(game) == [Pay(P)]  # can't stop at 7: must reach exactly 8


def test_cannot_play_without_an_exact_payment():
    game, _ = setup([CALAMARO, R, R])     # 4 + 4 = 8: playable
    assert PlayCard(CALAMARO) in legal_actions(game)
    game, _ = setup([CALAMARO, G, G])     # 3 + 3 = 6: not enough
    assert PlayCard(CALAMARO) not in legal_actions(game)


# --- Instant effects (§8) --------------------------------------------------------------


def test_pesciolino_lets_you_play_another_origami():
    game, me = setup([P, P, P, SQUALO, R])
    play(game, P, [P, P], collection=0)          # cost 2 = 1 + 1
    assert kind(game) == CHOOSE_PLAY
    assert set(legal_actions(game)) == {PlayCard(SQUALO), Pass()}  # optional (§8.1a)
    play(game, SQUALO, [R], collection=1)        # cost 4 = Razza
    assert me.collections == [[P], [SQUALO]]


def test_instant_effects_are_optional():
    game, me = setup([P, P, P, SQUALO, R])
    play(game, P, [P, P], collection=0)
    apply_action(game, Pass())  # decline the effect
    assert me.hand == [SQUALO, R]
    assert kind(game) == MAIN   # the turn is over


def test_conchiglia_plays_a_sea_card_one_fold_cheaper():
    game, me = setup([CONCHIGLIA, G, SQUALO, G])
    play(game, CONCHIGLIA, [G], collection=0)    # cost 3 = Granchio
    apply_action(game, PlayCard(SQUALO))          # Squalo costs 4; may pay 3 or 4
    apply_action(game, Pay(G))                    # 3 folds: allowed thanks to the discount
    assert kind(game) == PLACE


def test_granchio_takes_a_sea_card_then_may_play_it():
    game, me = setup([G, G, G, R], draw_line=[P, BALENA, R, SQUALO])
    play(game, G, [G, G], collection=0)          # cost 6 = 3 + 3
    assert kind(game) == TAKE_SEA
    apply_action(game, Take(SQUALO))
    assert len(game.draw_line) == 4              # refilled
    assert set(legal_actions(game)) == {PlayCard(SQUALO), Pass()}  # only THAT card
    play(game, SQUALO, [R], collection=1)
    assert me.collections == [[G], [SQUALO]]


def test_calamaro_with_an_empty_hand_takes_up_to_6_folds():
    game, me = setup([CALAMARO, R, R], draw_line=[R, G, P, P])
    play(game, CALAMARO, [R, R], collection=0)   # hand is now empty
    assert kind(game) == DRAW and game.pending[-1].budget == 6
    apply_action(game, Take(R))                  # 4 folds, 2 left
    assert set(legal_actions(game)) == {Take(P), Pass()}  # Granchio (3) no longer fits
    apply_action(game, Take(P))
    apply_action(game, Take(P))                  # 6 folds: done, turn ends by itself
    assert sorted(c.name for c in me.hand) == ["Pesciolino", "Pesciolino", "Razza"]


def test_calamaro_does_nothing_if_you_still_have_cards():
    game, me = setup([CALAMARO, R, R, P])
    play(game, CALAMARO, [R, R], collection=0)
    assert me.hand == [P]
    assert kind(game) == MAIN  # no effect: the turn is over


# --- Special Actions (§8) --------------------------------------------------------------


def test_razza_plays_a_sea_card_then_draws():
    game, me = setup([R, R, R], collections=[[R], []])
    assert UseSpecial(0) in legal_actions(game)
    apply_action(game, UseSpecial(0))
    assert kind(game) == CHOOSE_PLAY
    assert legal_actions(game) == [PlayCard(R)]  # not optional: no Pass
    play(game, R, [R, R], collection=1)
    assert me.collections == [[R], [R]]
    assert len(me.hand) == 1                     # the card drawn afterwards


def test_delfino_plays_a_card_two_folds_cheaper():
    # Calamaro (8) can't be paid normally with Razza + Granchio (7), but Delfino allows 6-8.
    game, me = setup([CALAMARO, R, G], collections=[[DELFINO], []])
    actions = legal_actions(game)
    assert PlayCard(CALAMARO) not in actions
    assert UseSpecial(0) in actions
    apply_action(game, UseSpecial(0))
    play(game, CALAMARO, [R, G], collection=1)
    assert me.collections == [[DELFINO], [CALAMARO]]


def test_squalo_discards_a_sea_card_then_draws_three():
    game, me = setup([P], collections=[[SQUALO], []])
    apply_action(game, UseSpecial(0))
    assert kind(game) == DISCARD_SEA and legal_actions(game) == [Discard(P)]
    apply_action(game, Discard(P))
    assert len(me.hand) == 3
    assert P in game.discard


def test_covered_special_actions_cannot_be_used():
    game, me = setup([R, R, R], collections=[[R, P], [R]])  # left Razza covered by Pesciolino
    assert legal_actions(game).count(UseSpecial(1)) == 1    # the right one still works
    assert UseSpecial(0) not in legal_actions(game)


# --- Hand limit and scoring ------------------------------------------------------------


def test_hand_limit_is_a_choice():
    game, me = setup([R] * 4 + [P] * 4, draw_line=[G, G, G, G])
    apply_action(game, StartDraw())
    apply_action(game, Take(G))  # 9 cards; 1 fold left fits nothing, so drawing stops
    assert kind(game) == HAND_LIMIT
    assert set(legal_actions(game)) == {Discard(R), Discard(P), Discard(G)}
    apply_action(game, Discard(P))
    assert len(me.hand) == 8
    assert kind(game) == MAIN                    # next player's turn


def test_balena_scores_one_per_other_sea_card_in_its_collection():
    player = PlayerState(collections=[[R, BALENA, P], []])
    assert score(player) == 5 + (4 + 2) + 3      # Balena: 4 points + 2 other Sea cards
    two_whales = PlayerState(collections=[[BALENA, BALENA], []])
    assert score(two_whales) == 2 * (4 + 1)      # each counts the other (rulebook p.5)


def test_winner_and_tie_break():
    game = new_game(seed=0)
    game.players[0].collections = [[R], []]
    assert winner(game) == 0
    game.players[1].collections = [[R], []]
    game.players[0].hand, game.players[1].hand = [R], [R, R]
    assert winner(game) == 1        # same score: more cards in hand wins
    game.players[0].hand = [R, R]
    assert winner(game) is None     # shared victory


# --- Whole games with random moves -----------------------------------------------------


def play_random_game(seed: int, variant: str):
    game = new_game(seed, variant)
    total = len(game.all_cards())
    rng = random.Random(seed)
    decisions = 0
    while not game.game_over:
        actions = legal_actions(game)
        assert actions, "a player must always have a legal action"
        apply_action(game, rng.choice(actions))
        assert len(game.all_cards()) == total, "a card was lost or created"
        decisions += 1
        assert decisions < 5000, "game did not end"
    return game, decisions


@pytest.mark.parametrize("variant", ["razza_only", "sea_x3"])
def test_random_games_end_and_keep_all_cards(variant):
    for seed in range(30):
        game, _ = play_random_game(seed, variant)
        assert game.deck_runouts >= 2
        assert legal_actions(game) == []


def test_random_games_are_reproducible():
    game_a, n_a = play_random_game(7, "sea_x3")
    game_b, n_b = play_random_game(7, "sea_x3")
    assert n_a == n_b
    assert [score(p) for p in game_a.players] == [score(p) for p in game_b.players]
