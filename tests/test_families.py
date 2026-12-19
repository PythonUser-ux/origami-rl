"""Tests for the effects of every family (RULES.md §10-§13).

Each test builds a small, known situation, plays ONE card or uses ONE Special
Action, and checks what changed. The cards used to pay are Sea cards:
    P = Pesciolino (1 fold), G = Granchio (3 folds), R = Razza (4 folds).
"""

import random

import numpy as np

from origami_rl.engine.cards import (
    ALL_CARDS, FAMILY_KEYS, GRANCHIO, PESCIOLINO, RAZZA, RICE_PAPER,
)
from origami_rl.engine.rules import (
    ChoosePlayer, CopyEffect, Discard, Give, MoveTo, Pass, Pay, Pick, Place, PlaceBottom,
    PlayCard, StartDraw, Take, UseEffect, UseSpecial, apply_action, draw_budget, hand_limit,
    legal_actions, score,
)
from origami_rl.engine.state import (
    CHOOSE_PLAY, CHOOSE_PLAYER, COPY, DISCARD, DISCARD_POOL, DRAW, MAIN, MOVE_TO, PAY, PICK,
    PLACE, TAKE, TAKE_BACK, TAKE_DISCARD, TAKE_OR_PLAY, TAKE_POOL, USE_EFFECT, WOLF, PlayerState,
    new_game,
)

P, G, R = PESCIOLINO, GRANCHIO, RAZZA
RICE = RICE_PAPER
ALL = "families:" + ",".join(f"{key}=1" for key in FAMILY_KEYS)


def c(name):
    """A card by its name."""
    return ALL_CARDS[name]


def table(hand, line=None, cols=None, others=(), players=2, discard=None):
    """A game where the current player ("me") has exactly these cards.
    `others` are the hands of the next players, clockwise."""
    game = new_game(0, ALL, num_players=players)
    me = game.current_player
    game.players[me].hand = list(hand)
    if line is not None:
        game.draw_line = list(line)
    if cols is not None:
        game.players[me].collections = [list(x) for x in cols]
    for k, other_hand in enumerate(others):
        game.players[(me + 1 + k) % players].hand = list(other_hand)
    if discard is not None:
        game.discard = list(discard)
    return game, game.players[me], me


def seat(game, me, k):
    """The player sitting k seats after me."""
    return game.players[(me + k) % game.num_players]


def kind(game):
    return game.pending[-1].kind


def play(game, card, payment, collection=0):
    """Play `card`, paying with exactly `payment`, onto `collection`."""
    apply_action(game, PlayCard(card))
    for x in payment:
        apply_action(game, Pay(x))
    if kind(game) == PAY:
        apply_action(game, Pass())
    apply_action(game, Place(collection))


# --- Farm --------------------------------------------------------------------------------


def test_gatto_draws_a_card_if_you_want():
    game, me, _ = table([c("Gatto"), P, P])
    play(game, c("Gatto"), [P, P])
    assert kind(game) == USE_EFFECT
    apply_action(game, UseEffect())
    assert len(me.hand) == 1


def test_pecora_takes_a_farm_card_or_plays_one():
    game, me, _ = table([c("Pecora"), R], line=[c("Gatto"), P, P, P])
    play(game, c("Pecora"), [R])
    assert kind(game) == TAKE_OR_PLAY
    assert set(legal_actions(game)) == {Take(c("Gatto")), Pass()}
    apply_action(game, Take(c("Gatto")))
    assert me.hand == [c("Gatto")]


def test_maiale_takes_back_a_card_you_paid_with():
    game, me, _ = table([c("Maiale"), G, G])
    play(game, c("Maiale"), [G, G])
    assert kind(game) == TAKE_BACK
    apply_action(game, Take(G))
    assert me.hand == [G] and game.discard.count(G) == 1


def test_cane_draws_one_plus_one_per_visible_sheep():
    game, me, i = table([c("Cane"), G, G], line=[c("Pecora"), P, P, P])
    seat(game, i, 1).collections = [[c("Pecora")], []]
    play(game, c("Cane"), [G, G])
    apply_action(game, UseEffect())
    assert len(me.hand) == 3  # 1 + a Sheep on a collection + a Sheep in the Draw Line


def test_coniglio_scores_one_per_two_cards_in_hand():
    player = PlayerState(hand=[P] * 5, collections=[[c("Coniglio")], []])
    assert score(player) == 5 + 2


def test_volpe_draws_three_and_discards_one_of_them():
    game, me, _ = table([], cols=[[c("Volpe")], []])
    apply_action(game, UseSpecial(0))
    assert kind(game) == DISCARD_POOL and len(game.pool) == 3
    apply_action(game, Discard(game.pool[0]))
    assert len(me.hand) == 2 and game.pool == []


def test_procione_takes_the_top_discard_and_up_to_three_folds():
    game, me, _ = table([], line=[P, P, P, R], cols=[[c("Procione")], []],
                        discard=[G, c("Gatto")])
    apply_action(game, UseSpecial(0))
    assert me.hand == [c("Gatto")]
    assert kind(game) == DRAW and game.pending[-1].budget == 3
    assert Take(R) not in legal_actions(game)  # 4 folds: too many


# --- Sky ---------------------------------------------------------------------------------


def test_pulcino_takes_a_sky_card_or_plays_one():
    game, me, _ = table([c("Pulcino"), P, P, c("Gufo"), R], line=[c("Aquila"), P, P, P])
    play(game, c("Pulcino"), [P, P])
    assert set(legal_actions(game)) == {Take(c("Aquila")), PlayCard(c("Gufo")), Pass()}


def test_gufo_makes_each_opponent_discard_a_card_of_their_choice():
    game, me, i = table([c("Gufo"), R], others=[[P, G], [R]], players=3)
    play(game, c("Gufo"), [R])
    apply_action(game, UseEffect())
    assert kind(game) == DISCARD and game.decider == (i + 1) % 3  # someone else decides
    assert set(legal_actions(game)) == {Discard(P), Discard(G)}
    apply_action(game, Discard(G))
    assert game.decider == (i + 2) % 3
    apply_action(game, Discard(R))
    assert seat(game, i, 1).hand == [P] and seat(game, i, 2).hand == []


def test_colomba_takes_a_random_card_from_each_opponent_who_then_draw():
    game, me, i = table([c("Colomba"), G, G], others=[[P], [R]], players=3)
    play(game, c("Colomba"), [G, G])
    apply_action(game, UseEffect())
    assert sorted(x.name for x in me.hand) == ["Pesciolino", "Razza"]
    assert len(seat(game, i, 1).hand) == 1 and len(seat(game, i, 2).hand) == 1


def test_gazza_takes_one_of_the_discarded_cards():
    game, me, i = table([c("Gazza"), R, R], others=[[P, G], [R]], players=3)
    play(game, c("Gazza"), [R, R])
    apply_action(game, UseEffect())
    apply_action(game, Discard(G))  # opponent 1 chooses
    apply_action(game, Discard(R))  # opponent 2 (forced)
    assert kind(game) == TAKE_POOL and game.decider == i
    apply_action(game, Take(R))
    assert me.hand == [R] and G in game.discard and game.pool == []


def test_aquila_takes_the_card_with_the_most_folds():
    game, me, _ = table([c("Aquila"), R, R], line=[P, c("Gatto"), R, G])
    play(game, c("Aquila"), [R, R])
    assert set(legal_actions(game)) == {Take(R), Pass()}


def test_gallina_scores_two_per_chick():
    player = PlayerState(collections=[[c("Gallina"), c("Pulcino")], [c("Pulcino")]])
    assert score(player) == (3 + 2 * 2) + 3 + 3


def test_pappagallo_uses_a_visible_instant_effect():
    game, me, i = table([c("Pappagallo"), G])
    seat(game, i, 1).collections = [[c("Gatto")], []]
    play(game, c("Pappagallo"), [G])
    assert kind(game) == COPY and CopyEffect(c("Gatto")) in legal_actions(game)
    apply_action(game, CopyEffect(c("Gatto")))
    assert len(me.hand) == 1  # Gatto's effect: draw 1


def test_avvoltoio_takes_the_top_discard_to_play_it():
    game, me, _ = table([R], cols=[[c("Avvoltoio")], []], discard=[c("Pecora")])
    apply_action(game, UseSpecial(0))
    assert kind(game) == CHOOSE_PLAY and PlayCard(c("Pecora")) in legal_actions(game)
    assert Pass() not in legal_actions(game)   # taking the discard commits you to play one


def test_avvoltoio_cannot_be_used_if_no_origami_could_be_played():
    # empty hand, an expensive card on the discards: nothing to pay with, so no Special
    game, me, _ = table([], cols=[[c("Avvoltoio")], []], discard=[c("Drago")])
    assert UseSpecial(0) not in legal_actions(game)
    # with cards to pay, the same discard can be played: the Special is offered
    game, me, _ = table([P] * 6, cols=[[c("Avvoltoio")], []], discard=[c("Drago")])
    assert UseSpecial(0) in legal_actions(game)


# --- Savannah ----------------------------------------------------------------------------


def test_scimmia_discards_one_to_draw_two():
    game, me, _ = table([c("Scimmia"), P, P, G])
    play(game, c("Scimmia"), [P, P])
    apply_action(game, Discard(G))
    assert len(me.hand) == 2


def test_ghepardo_gives_an_extra_action():
    game, me, i = table([c("Ghepardo"), G, P, P])
    play(game, c("Ghepardo"), [G, P, P])
    apply_action(game, UseEffect())
    assert kind(game) == MAIN and game.current_player == i  # still my turn


def test_rinoceronte_replaces_the_draw_line_then_extra_action():
    game, me, i = table([c("Rinoceronte"), R], line=[P, P, P, P])
    play(game, c("Rinoceronte"), [R])
    apply_action(game, UseEffect())
    assert game.discard[-4:] == [P, P, P, P] and len(game.draw_line) == 4
    assert kind(game) == MAIN and game.current_player == i


def test_serpente_may_go_under_a_collection():
    game, me, _ = table([c("Serpente"), G, G], cols=[[R], [G]])
    apply_action(game, PlayCard(c("Serpente")))
    apply_action(game, Pay(G))
    apply_action(game, Pay(G))
    assert PlaceBottom(0) in legal_actions(game)
    apply_action(game, PlaceBottom(0))
    assert me.collections[0] == [c("Serpente"), R]


def test_zebra_everyone_passes_a_card_to_the_right_at_the_same_time():
    game, me, i = table([c("Zebra"), G, G, R], others=[[P], [G]], players=3)
    play(game, c("Zebra"), [G, G])
    apply_action(game, UseEffect())
    apply_action(game, Give(R))   # me -> my right (the previous seat)
    apply_action(game, Give(P))   # seat 1 -> me
    apply_action(game, Give(G))   # seat 2 -> seat 1
    assert me.hand[0] == P and len(me.hand) == 2  # + 1 card drawn
    assert seat(game, i, 1).hand == [G] and seat(game, i, 2).hand == [R]


def test_gorilla_takes_all_savannah_cards_from_the_line():
    game, me, _ = table([c("Gorilla"), R, R], line=[c("Scimmia"), P, c("Leone"), G])
    play(game, c("Gorilla"), [R, R])
    apply_action(game, UseEffect())
    assert me.hand == [c("Scimmia"), c("Leone")]


def test_leone_plays_a_savannah_origami_for_free():
    game, me, _ = table([c("Leone"), R, R, c("Elefante")])
    play(game, c("Leone"), [R, R])
    assert set(legal_actions(game)) == {PlayCard(c("Elefante")), Pass()}
    apply_action(game, PlayCard(c("Elefante")))
    assert kind(game) == PLACE  # no payment


def test_elefante_draws_then_plays():
    game, me, _ = table([c("Elefante"), R, P])
    play(game, c("Elefante"), [R])
    apply_action(game, UseEffect())
    assert len(me.hand) == 2 and kind(game) == CHOOSE_PLAY


# --- Lawn --------------------------------------------------------------------------------


def test_mosca_takes_a_one_fold_card():
    game, me, _ = table([c("Mosca"), P, P], line=[P, R, c("Gatto"), G])
    play(game, c("Mosca"), [P, P])
    assert set(legal_actions(game)) == {Take(P), Take(c("Gatto")), Pass()}


def test_bruco_becomes_a_farfalla():
    game, me, _ = table([c("Farfalla")], cols=[[c("Bruco")], []])
    apply_action(game, UseSpecial(0))
    assert me.collections == [[c("Farfalla")], []] and me.hand == []
    assert game.discard[-1] == c("Bruco")


def test_formica_is_worth_five_with_two_ants():
    assert score(PlayerState(collections=[[c("Formica")], [c("Formica")]])) == 10
    assert score(PlayerState(collections=[[c("Formica")], []])) == 3


def test_ape_scores_one_per_lawn_origami_itself_included():
    ape, mosca, formica = c("Ape"), c("Mosca"), c("Formica")
    player = PlayerState(collections=[[ape, mosca], [formica]])
    assert score(player) == (ape.points + 3) + mosca.points + formica.points


def test_grillo_takes_a_card_then_plays_a_different_one_of_its_family():
    game, me, _ = table([c("Pecora"), c("Gatto"), R], line=[c("Gatto"), P, R, G],
                        cols=[[c("Grillo")], []])
    apply_action(game, UseSpecial(0))
    apply_action(game, Take(c("Gatto")))
    assert kind(game) == CHOOSE_PLAY
    assert set(legal_actions(game)) == {PlayCard(c("Pecora")), Pass()}


def test_ragno_takes_exactly_six_folds():
    game, me, _ = table([], line=[R, G, G, P], cols=[[c("Ragno")], []])
    apply_action(game, UseSpecial(0))
    assert legal_actions(game) == [Take(G)]  # 4 or 1 can never make exactly 6 here
    apply_action(game, Take(G))
    apply_action(game, Take(G))
    assert me.hand == [G, G]


# --- Dinosaurs ---------------------------------------------------------------------------


def test_hand_modifiers_change_the_hand_limit():
    game, me, i = table([])
    me.collections = [[c("Stegosauro")], [c("Brontosauro")]]
    assert hand_limit(game, i) == 8 + 1 + 3
    me.collections = [[c("Velociraptor"), c("Velociraptor")], [c("Velociraptor")]]
    assert hand_limit(game, i) == 8 + 2 * 3  # 2 visible, each +1 per Velociraptor
    seat(game, i, 1).collections = [[c("Spettro")], []]
    assert hand_limit(game, i) == 8 + 6 - 1  # an opponent's Spettro: -1 for everybody


def test_the_cards_that_change_the_hand_limit_are_named():
    """The hand-limit question says which cards changed the limit: their sum is the
    change, so 8 + the changes is always the limit itself."""
    from origami_rl.engine.rules import hand_limit_changes
    game, me, i = table([])
    me.collections = [[c("Velociraptor"), c("Velociraptor")], [c("Brontosauro")]]
    seat(game, i, 1).collections = [[c("Spettro")], []]
    game.characters = [c("Ninja giallo")]
    changes = hand_limit_changes(game, i)
    assert sorted(changes, key=str) == sorted([(i, "Velociraptor", 2), (i, "Brontosauro", 3),
                                               ((i + 1) % game.num_players, "Spettro", -1),
                                               (None, "Ninja giallo", -1)], key=str)
    assert 8 + sum(ch for _, _, ch in changes) == hand_limit(game, i) == 11


def test_mesosauro_draws_three_plus_hand_modifiers():
    game, me, i = table([], cols=[[c("Mesosauro")], [c("Brontosauro")]])
    assert draw_budget(game, i) == 3 + 3


def test_triceratopo_and_tirannosauro_count_cards_in_hand():
    game, me, i = table([P, P, P], others=[[P]])
    me.collections = [[c("Triceratopo")], [c("Tirannosauro")]]
    printed = c("Triceratopo").points + c("Tirannosauro").points
    assert score(me, game) == printed + 2 + 3  # 1 player with fewer cards; 3 cards in hand


def test_pterodattilo_needs_four_cards_in_hand_for_its_extra_action():
    game, me, i = table([c("Pterodattilo"), R, R, P, P, P, P])
    play(game, c("Pterodattilo"), [R, R])
    apply_action(game, UseEffect())
    assert kind(game) == MAIN and game.current_player == i
    game, me, i = table([c("Pterodattilo"), R, R, P])
    play(game, c("Pterodattilo"), [R, R])
    assert game.current_player != i  # condition not met: nothing to ask


# --- Exotic animals ----------------------------------------------------------------------


def test_piranha_moves_one_of_your_origami():
    game, me, _ = table([c("Piranha"), P, P], cols=[[R, G], [P]])
    play(game, c("Piranha"), [P, P], collection=1)
    assert kind(game) == PICK
    apply_action(game, Pick(0, 0, 0))  # the Razza at the bottom of the left collection
    assert kind(game) == MOVE_TO
    assert set(legal_actions(game)) == {MoveTo(0, False), MoveTo(0, True)}  # balance rule
    apply_action(game, MoveTo(0, False))
    assert me.collections[0] == [G, R]


def test_ara_scores_three_next_to_another_ara():
    ara = c("Ara")
    assert score(PlayerState(collections=[[ara, ara], []])) == 2 * (ara.points + 3)
    assert score(PlayerState(collections=[[ara, P, ara], []])) == 2 * ara.points + P.points


def test_bradipo_moves_any_origami_to_the_bottom():
    game, me, i = table([c("Bradipo"), R])
    seat(game, i, 1).collections = [[P, G], [R]]
    play(game, c("Bradipo"), [R])
    apply_action(game, Pick(1, 0, 1))
    assert seat(game, i, 1).collections[0] == [G, P]


def test_caimano_gives_an_extra_action_for_cost_4_or_6():
    game, me, i = table([c("Kappa"), R], cols=[[c("Caimano")], []])
    play(game, c("Kappa"), [R], collection=1)
    assert kind(game) == MAIN and game.current_player == i


def test_anaconda_scores_the_difference_between_collections():
    player = PlayerState(collections=[[c("Anaconda"), R], [P]])
    assert score(player) == (4 + abs((4 + 5) - 3)) + 5 + 3


def test_formichiere_plays_a_cost_2_card_from_the_line_for_free():
    game, me, _ = table([c("Formichiere"), R, R], line=[c("Gatto"), R, P, G])
    play(game, c("Formichiere"), [R, R])
    assert set(legal_actions(game)) == {PlayCard(c("Gatto")), PlayCard(P), Pass()}
    apply_action(game, PlayCard(c("Gatto")))
    assert kind(game) == PLACE and len(game.draw_line) == 4


def test_rana_dorata_takes_all_one_and_two_fold_cards():
    game, me, _ = table([c("Rana dorata"), R, R], line=[c("Gatto"), R, c("Pecora"), G])
    play(game, c("Rana dorata"), [R, R])
    apply_action(game, UseEffect())
    assert me.hand == [c("Gatto"), c("Pecora")]


# --- Legendary creatures -----------------------------------------------------------------


def test_fenice_everyone_discards_one_and_draws_two():
    game, me, i = table([c("Fenice"), P, P, G], others=[[R]])
    play(game, c("Fenice"), [P, P])
    apply_action(game, UseEffect())
    apply_action(game, Discard(G))            # me first
    assert game.decider != i
    apply_action(game, Discard(R))            # then the opponent
    assert len(me.hand) == 2 and len(seat(game, i, 1).hand) == 2


def test_leprecauno_everyone_draws_one():
    game, me, i = table([c("Leprecauno"), P, P], others=[[], []], players=3)
    play(game, c("Leprecauno"), [P, P])
    apply_action(game, UseEffect())
    assert [len(seat(game, i, k).hand) for k in range(3)] == [1, 1, 1]


def test_volpe_a_nove_code_passes_left_and_right_at_the_same_time():
    a, b, cc, d, e, f = (P, G, R, c("Gatto"), c("Mosca"), c("Ara"))
    game, me, i = table([c("Volpe a nove code"), G, a, b], others=[[cc, d], [e, f]], players=3)
    play(game, c("Volpe a nove code"), [G])
    apply_action(game, UseEffect())
    for card in (a, b, cc, d, e, f):  # each player: left gift, then right gift
        apply_action(game, Give(card))
    assert set(me.hand) == {d, e}
    assert set(seat(game, i, 1).hand) == {a, f}
    assert set(seat(game, i, 2).hand) == {b, cc}


def test_unicorno_everyone_reuses_one_of_their_visible_instant_effects():
    game, me, i = table([c("Unicorno"), R], cols=[[c("Gatto")], []])
    play(game, c("Unicorno"), [R], collection=1)
    apply_action(game, UseEffect())
    assert kind(game) == COPY and set(legal_actions(game)) == {CopyEffect(c("Gatto")), Pass()}
    apply_action(game, CopyEffect(c("Gatto")))
    assert len(me.hand) == 1
    assert game.decider != i and legal_actions(game) == [Pass()]  # nothing visible to reuse


def test_unicorno_asks_each_player_because_of_the_unicorno_even_after_other_effects():
    game, me, i = table([c("Unicorno"), R], cols=[[c("Gatto")], []])
    seat(game, i, 1).collections = [[c("Gatto")], []]
    play(game, c("Unicorno"), [R], collection=1)
    apply_action(game, UseEffect())
    apply_action(game, CopyEffect(c("Gatto")))
    game.cause = (i, "Gatto")           # (as if my copied effect had started another card's)
    assert game.decider != i and game.pending[-1].cause == (i, "Unicorno")


def test_kappa_gives_five_to_the_player_with_most_legendary_origami():
    game, me, i = table([])
    me.collections = [[c("Kappa")], [c("Fenice")]]
    seat(game, i, 1).collections = [[c("Fenice")], []]
    kappa, fenice = c("Kappa").points, c("Fenice").points
    assert score(me, game) == kappa + 5 + fenice
    assert score(seat(game, i, 1), game) == fenice


def test_drago_everyone_may_play_but_extra_actions_only_on_your_own_turn():
    game, me, i = table([c("Drago"), G, G], others=[[c("Ghepardo"), G, P, P]])
    play(game, c("Drago"), [G, G])
    apply_action(game, UseEffect())
    apply_action(game, Pass())                       # I play nothing
    apply_action(game, PlayCard(c("Ghepardo")))      # the opponent plays Ghepardo
    for x in (G, P, P):
        apply_action(game, Pay(x))
    apply_action(game, Place(0))
    apply_action(game, UseEffect())                  # its extra action: not on my turn
    assert len(game.pending) == 1 and kind(game) == MAIN and game.current_player != i


def test_oni_everyone_discards_two():
    game, me, i = table([c("Oni"), G, G, P, P], others=[[R, R, R]])
    play(game, c("Oni"), [G, G])
    apply_action(game, UseEffect())
    for _ in range(2):
        apply_action(game, Discard(P))
    for _ in range(2):
        apply_action(game, Discard(R))
    assert me.hand == [] and seat(game, i, 1).hand == [R]


# --- Polar animals and Rice Paper --------------------------------------------------------


def test_rice_paper_only_pays_and_goes_back_to_its_own_deck():
    game, me, _ = table([RICE, RICE, c("Lepre artica")])
    assert game.rice == 18
    assert PlayCard(RICE) not in legal_actions(game)  # not an origami
    apply_action(game, PlayCard(c("Lepre artica")))
    apply_action(game, Pay(RICE))
    apply_action(game, Pay(RICE))
    assert game.rice == 20 and RICE not in game.discard


def test_lepre_foca_renna_draw_rice_paper():
    game, me, _ = table([c("Foca"), R])
    play(game, c("Foca"), [R])
    apply_action(game, UseEffect())
    assert me.hand == [RICE] * 3 and game.rice == 15
    game, me, i = table([c("Renna"), R, R], others=[[], []], players=3)
    play(game, c("Renna"), [R, R])
    apply_action(game, UseEffect())
    assert all(seat(game, i, k).hand == [RICE] * 2 for k in range(3))


def test_pinguino_draws_one_rice_paper_per_origami_under_it():
    game, me, _ = table([c("Pinguino"), G, P, P], cols=[[R, G], [P]])
    play(game, c("Pinguino"), [G, P, P], collection=1)
    apply_action(game, UseEffect())
    assert me.hand == [RICE]


def test_orso_polare_scores_one_per_rice_paper_in_hand():
    assert score(PlayerState(hand=[RICE] * 3, collections=[[c("Orso polare")], []])) == 5 + 3


def test_volpe_artica_swaps_rice_paper_for_a_random_card():
    game, me, i = table([c("Volpe artica"), R, RICE], others=[[G]])
    play(game, c("Volpe artica"), [R])
    assert kind(game) == CHOOSE_PLAYER
    apply_action(game, ChoosePlayer(1))
    assert me.hand == [G] and seat(game, i, 1).hand == [RICE]


def test_tricheco_takes_any_discard_if_paid_with_rice_paper():
    game, me, _ = table([c("Tricheco"), R, RICE, RICE, RICE, RICE], discard=[c("Gatto"), P])
    play(game, c("Tricheco"), [R, RICE, RICE, RICE, RICE])
    assert kind(game) == TAKE_DISCARD
    apply_action(game, Take(c("Gatto")))
    assert me.hand == [c("Gatto")]


def test_lupo_bianco_swaps_rice_paper_for_deck_cards_after_drawing():
    game, me, _ = table([RICE, RICE], line=[R, P, P, P], cols=[[c("Lupo bianco")], []])
    apply_action(game, StartDraw())
    apply_action(game, Take(R))           # 4 folds: drawing is over
    assert kind(game) == WOLF
    apply_action(game, Discard(RICE))
    assert me.hand.count(RICE) == 1 and len(me.hand) == 3 and kind(game) == WOLF
    apply_action(game, Pass())


# --- Whole games --------------------------------------------------------------------------


def test_random_games_with_every_family_finish_and_keep_every_card():
    for seed in range(12):
        players = 2 + seed % 4
        game = new_game(seed, ALL, num_players=players)
        start = sorted(card.name for card in game.all_cards() if card != RICE)
        rng = random.Random(seed)
        steps = 0
        while not game.game_over:
            apply_action(game, rng.choice(legal_actions(game)))
            steps += 1
            assert steps < 20000
        assert sorted(card.name for card in game.all_cards() if card != RICE) == start
        assert game.all_cards().count(RICE) == 18


def test_the_environment_runs_with_every_family():
    from origami_rl.env.origami_env import OrigamiEnv
    env = OrigamiEnv(ALL)
    rng = np.random.default_rng(0)
    for seed in range(3):
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            assert obs.shape == env.observation_space.shape
            action = int(rng.choice(np.flatnonzero(info["action_mask"])))
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated


def test_farfalla_lets_its_player_look_at_a_hand():
    game, me, who = table([c("Farfalla"), G, G, G])
    assert game.look_request is None
    play(game, c("Farfalla"), [G, G, G])
    assert game.look_request == who      # the game window shows the hand
