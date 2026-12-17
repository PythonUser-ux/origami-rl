"""Tests for origami_rl/engine/state.py: setup follows RULES.md §2."""

from origami_rl.engine.state import PlayerState, new_game


def test_each_player_starts_with_3_cards():
    game = new_game(seed=0)
    for player in game.players:
        assert len(player.hand) == 3
        assert player.hand_folds() >= 10


def test_draw_line_and_deck_sizes():
    game = new_game(seed=0)
    assert len(game.draw_line) == 4
    assert len(game.deck) == 26
    assert game.discard == []


def test_no_card_is_lost_or_created():
    game = new_game(seed=0)
    assert len(game.all_cards()) == 36


def test_collections_start_empty():
    game = new_game(seed=0)
    for player in game.players:
        assert player.collections == [[], []]


def test_starting_player_goes_first():
    game = new_game(seed=0)
    assert game.current_player == game.starting_player


def test_end_not_triggered_at_start():
    game = new_game(seed=0)
    assert game.deck_runouts == 0
    assert game.turns_left is None
    assert not game.game_over


def test_same_seed_gives_same_game():
    a = new_game(seed=42)
    b = new_game(seed=42)
    assert a.starting_player == b.starting_player
    assert a.deck == b.deck


def test_both_players_can_start():
    # Razza always gives a tie, so the starting player is random:
    # across many seeds, both players should get to start.
    starters = {new_game(seed=s).starting_player for s in range(20)}
    assert starters == {0, 1}


def test_players_do_not_share_lists():
    # Guards against the "shared mutable default" trap.
    a, b = PlayerState(), PlayerState()
    a.hand.append("x")
    a.collections[0].append("y")
    assert b.hand == []
    assert b.collections == [[], []]
