"""Tests for the Characters (RULES.md §10.3, §11, §13).

Like test_families.py: build a small known situation, do ONE thing, check what
changed. A Character is put "in the middle" simply by adding it to
game.characters. Cards used to pay: P = Pesciolino (1 fold), G = Granchio (3),
R = Razza (4).
"""

import random

from origami_rl.engine.cards import (
    ALL_CARDS, CHARACTER_NAMES, FAMILY_KEYS, GRANCHIO, PESCIOLINO, RAZZA, deck_contents,
)
from origami_rl.engine.rules import (
    Discard, FishDraw, Pass, Pay, Place, PlayCard, PlayDiscard, StartDraw, Take, TakeTopDiscard,
    apply_action, character_bonus, draw_budget, hand_limit, legal_actions, payment_range,
)
from origami_rl.engine.state import CHOOSE_PLAY, DRAW, MAIN, PAY, REPLACE_LINE, new_game
from origami_rl.env.actions import ActionTable
from origami_rl.env.observation import Observer
from origami_rl.env.origami_env import OrigamiEnv

P, G, R = PESCIOLINO, GRANCHIO, RAZZA
FAMILIES = "families:" + ",".join(f"{key}=1" for key in FAMILY_KEYS)
WITH_ALL = FAMILIES + "+chars:" + ",".join(CHARACTER_NAMES)


def c(name):
    return ALL_CARDS[name]


def table(hand, line=None, discard=None, characters=(), players=2):
    """A game where the current player ("me") holds exactly `hand`."""
    game = new_game(0, WITH_ALL, num_players=players)
    me = game.current_player
    game.players[me].hand = list(hand)
    if line is not None:
        game.draw_line = list(line)
    if discard is not None:
        game.discard = list(discard)
    game.characters = [c(name) for name in characters]
    return game, game.players[me], me


def kind(game):
    return game.pending[-1].kind


# --- The deck name ---------------------------------------------------------------------


def test_a_pair_adds_both_versions_once():
    cards = dict((card.name, n) for card, n in deck_contents("sea_x1+chars:Ninja,Geisha"))
    assert cards["Ninja giallo"] == cards["Ninja rosso"] == 1
    assert cards["Geisha giallo"] == cards["Geisha rosso"] == 1
    assert "Monaco giallo" not in cards
    assert sum(cards.values()) == 18 + 4


# --- Playing a Character ------------------------------------------------------------


def test_playing_a_character_puts_it_in_the_middle_then_a_free_origami_from_the_line():
    ninja = c("Ninja rosso")
    game, me, _ = table([ninja, R], line=[c("Gatto"), c("Balena"), P, P])
    apply_action(game, PlayCard(ninja))
    assert kind(game) == PAY
    apply_action(game, Pay(R))                    # costs 4: Razza pays it
    assert game.characters == [ninja]             # in the middle, not in a collection
    assert me.collections == [[], []]
    assert kind(game) == CHOOSE_PLAY              # now: play 1 Draw Line origami for free
    options = {a for a in legal_actions(game)}
    assert PlayCard(c("Balena")) in options and Pass() in options
    apply_action(game, PlayCard(c("Balena")))
    apply_action(game, Place(0))                  # no payment asked
    assert me.collections[0] == [c("Balena")]
    assert len(game.draw_line) == 4               # refilled


def test_playing_one_version_discards_the_other():
    game, me, _ = table([c("Ninja giallo"), R], characters=["Ninja rosso"])
    apply_action(game, PlayCard(c("Ninja giallo")))
    apply_action(game, Pay(R))
    assert game.characters == [c("Ninja giallo")]
    assert game.discard[-1] == c("Ninja rosso")


def test_characters_cannot_be_played_by_effects_that_play_an_origami():
    game, me, _ = table([c("Ninja giallo"), R], line=[c("Ninja rosso"), P, P, P])
    apply_action(game, PlayCard(c("Ninja giallo")))
    apply_action(game, Pay(R))
    # the free play from the Draw Line only offers origami
    assert PlayCard(c("Ninja rosso")) not in legal_actions(game)


# --- Rule-changing Characters ---------------------------------------------------------


def test_ninja_changes_everyones_hand_limit():
    game, _, me = table([], characters=["Ninja giallo"])
    assert hand_limit(game, me) == 7 and hand_limit(game, 1 - me) == 7
    game.characters = [c("Ninja rosso")]
    assert hand_limit(game, me) == 9


def test_musicista_changes_the_cost_of_origami_only():
    game, _, _ = table([], characters=["Musicista giallo"])
    assert payment_range(c("Balena"), 0, game) == (7, 7)       # printed cost 8
    assert payment_range(c("Ninja giallo"), 0, game) == (4, 4)  # Characters: unchanged
    game.characters = [c("Musicista rosso")]
    assert payment_range(c("Balena"), 0, game) == (9, 9)


def test_geisha_giallo_plays_the_top_discard():
    game, me, _ = table([R, P, P], discard=[c("Delfino")], characters=["Geisha giallo"])
    assert PlayDiscard() in legal_actions(game)                # Delfino costs 6 = 4 + 1 + 1
    apply_action(game, PlayDiscard())
    apply_action(game, Pay(R))
    apply_action(game, Pay(P))
    apply_action(game, Pay(P))
    apply_action(game, Place(0))
    assert me.collections[0] == [c("Delfino")]
    assert c("Delfino") not in game.discard


def test_geisha_giallo_only_plays_an_origami():
    game, _, _ = table([R, P], discard=[c("Ninja rosso")], characters=["Geisha giallo"])
    assert PlayDiscard() not in legal_actions(game)


def test_geisha_rosso_lets_you_pay_more_than_the_cost():
    game, me, _ = table([c("Gatto"), R, R], characters=["Geisha rosso"])  # Gatto costs 2
    assert PlayCard(c("Gatto")) in legal_actions(game)          # normally impossible
    apply_action(game, PlayCard(c("Gatto")))
    apply_action(game, Pay(R))
    assert Pay(R) in legal_actions(game)                         # even more is allowed


def test_monaco_giallo_draws_1_when_you_end_your_turn_without_cards():
    game, me, who = table([], line=[], characters=["Monaco giallo"])
    apply_action(game, StartDraw())               # nothing to take: the turn ends
    assert game.current_player != who
    assert len(me.hand) == 1                      # Monaco: 1 card from the deck


def test_monaco_rosso_after_emptying_the_hand():
    game, me, who = table([c("Gatto"), G], line=[P, P, G, P], characters=["Monaco rosso",
                                                                           "Geisha rosso"])
    apply_action(game, PlayCard(c("Gatto")))
    apply_action(game, Pay(G))                    # Geisha rosso: paying 3 for a 2 is fine
    apply_action(game, Place(0))
    while kind(game) != DRAW and game.current_player == who:
        apply_action(game, Pass())                # skip Gatto's own effect
    assert kind(game) == DRAW and game.pending[-1].budget == 3 and game.decider == who
    apply_action(game, Take(G))                   # 3 folds
    assert G in me.hand and game.current_player != who


def test_nobile_giallo_may_replace_1_line_card_before_drawing():
    game, me, _ = table([], line=[c("Balena"), P, P, P], characters=["Nobile giallo"])
    apply_action(game, StartDraw())
    assert kind(game) == REPLACE_LINE
    assert Discard(c("Balena")) in legal_actions(game) and Pass() in legal_actions(game)
    apply_action(game, Discard(c("Balena")))
    assert game.discard[-1] == c("Balena") and len(game.draw_line) == 4
    assert kind(game) == DRAW


def test_nobile_rosso_draws_up_to_6_folds():
    game, _, me = table([], characters=["Nobile rosso"])
    assert draw_budget(game, me) == 6


def test_pescatore_giallo_takes_the_top_discard_and_1_from_the_deck():
    game, me, _ = table([], discard=[c("Balena")], characters=["Pescatore giallo"])
    deck_top = game.deck[-1]
    apply_action(game, FishDraw())
    assert sorted(card.name for card in me.hand) == sorted(["Balena", deck_top.name])


def test_pescatore_giallo_with_an_empty_discard_pile_draws_only_1():
    game, me, _ = table([], discard=[], characters=["Pescatore giallo"])
    apply_action(game, FishDraw())
    assert len(me.hand) == 1


def test_pescatore_rosso_draws_2_from_the_deck():
    game, me, _ = table([], characters=["Pescatore rosso"])
    apply_action(game, FishDraw())
    assert len(me.hand) == 2


def test_mercante_giallo_makes_the_line_5_cards():
    game, me, _ = table([c("Mercante giallo"), R])
    apply_action(game, PlayCard(c("Mercante giallo")))
    apply_action(game, Pay(R))
    assert len(game.draw_line) == 5               # one more card at once


def test_mercante_rosso_the_top_discard_is_part_of_the_line():
    game, me, _ = table([], discard=[G], characters=["Mercante rosso"])
    apply_action(game, StartDraw())
    assert TakeTopDiscard() in legal_actions(game)
    apply_action(game, TakeTopDiscard())          # 3 folds: 1 more allowed
    assert G in me.hand and game.pending[-1].budget == 1


# --- End-of-game bonuses ------------------------------------------------------------


def test_scoring_characters():
    game, me, who = table([P, P, P], characters=["Lottatore di sumo giallo", "Attore rosso"])
    other = game.players[1 - who]
    other.hand = [P]
    assert character_bonus(game, me) == 5         # most cards in hand
    assert character_bonus(game, other) == 3      # fewest cards in hand
    other.hand = [P, P, P]                         # a tie: both score both
    assert character_bonus(game, me) == character_bonus(game, other) == 8


def test_samurai_counts_different_origami():
    game, me, who = table([], characters=["Samurai giallo"])
    other = game.players[1 - who]
    me.collections = [[c("Balena"), c("Delfino")], [c("Gatto")]]
    other.collections = [[c("Gatto"), c("Gatto")], [c("Gatto")]]  # 3 origami, 1 different
    assert character_bonus(game, me) == 5 and character_bonus(game, other) == 0
    game.characters = [c("Samurai rosso")]
    assert character_bonus(game, me) == 0 and character_bonus(game, other) == 5


def test_sumo_rosso_and_attore_giallo():
    game, me, who = table([], characters=["Lottatore di sumo rosso"])
    me.collections = [[P, P], [P]]
    assert character_bonus(game, me) == 3
    game = new_game(0, "sea_x1+chars:Attore", 2)
    game.characters = [c("Attore giallo")]
    player = game.players[0]
    player.collections = [[P], [P]]               # 2 Sea origami: the only family in game
    assert character_bonus(game, player) == 5
    player.collections = [[P], []]
    assert character_bonus(game, player) == 0


# --- Whole games and the RL environment ---------------------------------------------


def test_random_games_with_characters_keep_every_card():
    for players in (2, 3, 6):
        for seed in range(4):
            game = new_game(seed, WITH_ALL, num_players=players)
            total = len(game.all_cards())
            rng = random.Random(seed)
            steps = 0
            while not game.game_over:
                apply_action(game, rng.choice(legal_actions(game)))
                steps += 1
                assert steps < 20000
                assert len(game.all_cards()) == total


def test_decks_without_characters_keep_their_menu_and_observation():
    # so that AIs trained before the Characters existed still fit
    assert len(ActionTable("sea_x3")) == 258 and Observer("sea_x3").size == 144
    assert len(ActionTable("sea_x3+chars:Ninja")) == 258 + 2 * 6 + 3
    # 2 more card types (13 numbers each), "in the middle" for all 10 card types,
    # and 1 more decision kind (Nobile's "replace a card?")
    assert Observer("sea_x3+chars:Ninja").size == 144 + 13 * 2 + 10 + 1


def test_the_environment_runs_with_characters():
    env = OrigamiEnv("families:sea=1,farm=1+chars:Geisha,Pescatore,Mercante", num_players=3)
    obs, info = env.reset(seed=0)
    rng = random.Random(0)
    done = False
    while not done:
        legal = [i for i, ok in enumerate(info["action_mask"]) if ok]
        obs, reward, terminated, truncated, info = env.step(rng.choice(legal))
        done = terminated or truncated
    assert obs.shape == (env.observation_space.shape[0],)
