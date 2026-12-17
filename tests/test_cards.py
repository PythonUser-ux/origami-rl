"""Tests for origami_rl/engine/cards.py: the card data matches docs/RULES.md §1."""

import dataclasses

import pytest

from origami_rl.engine.cards import RAZZA, Card, EffectType, build_deck


def test_deck_has_36_cards():
    deck = build_deck()
    assert len(deck) == 36


def test_every_card_is_razza():
    deck = build_deck()
    assert all(card == RAZZA for card in deck)


def test_deck_total_folds_is_144():
    deck = build_deck()
    assert sum(card.folds for card in deck) == 144


def test_razza_values_match_rules():
    assert RAZZA.name == "Razza"
    assert RAZZA.family == 0
    assert RAZZA.cost == 8
    assert RAZZA.folds == 4
    assert RAZZA.points == 5
    assert RAZZA.effect_type == EffectType.SPECIAL_ACTION


def test_cards_cannot_be_modified():
    with pytest.raises(dataclasses.FrozenInstanceError):
        RAZZA.cost = 0

def test_build_deck_returns_a_new_list_each_time():
    first = build_deck()
    first.clear()
    assert len(build_deck()) == 36


# --- The Sea family and the 3 x Sea deck --------------------------------------

from origami_rl.engine.cards import (  # noqa: E402  (kept next to the tests that use them)
    BALENA, CALAMARO, PESCIOLINO, SEA_FAMILY,
)


def test_one_sea_family_has_18_cards():
    assert sum(copies for _, copies in SEA_FAMILY) == 18
    assert len(SEA_FAMILY) == 8  # eight different cards


def test_sea_x3_deck_has_54_cards():
    deck = build_deck("sea_x3")
    assert len(deck) == 54
    assert deck.count(PESCIOLINO) == 12  # 4 per family x 3
    assert deck.count(RAZZA) == 6        # 2 per family x 3


def test_sea_card_values_match_rules():
    assert (PESCIOLINO.cost, PESCIOLINO.folds, PESCIOLINO.points) == (2, 1, 3)
    assert (CALAMARO.cost, CALAMARO.folds, CALAMARO.points) == (8, 4, 7)
    assert BALENA.effect_type == EffectType.SCORING


def test_every_sea_card_is_family_0():
    assert all(card.family == 0 for card, _ in SEA_FAMILY)


def test_default_deck_is_still_razza_only():
    assert build_deck() == build_deck("razza_only")
