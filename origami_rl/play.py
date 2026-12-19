"""Play Origami in the terminal against an opponent that picks random moves.

Run it from the project folder with:
    python -m origami_rl.play                       (3 x Sea deck)
    python -m origami_rl.play --deck razza_only     (the old Razza-only deck)
    python -m origami_rl.play --seed 42             (the same seed gives the same game)

Decisions with only one possible option are made automatically.
"""

import argparse
import random

from origami_rl.engine.cards import DECK_HELP, FAMILY_KEYS, deck_contents
from origami_rl.engine.rules import (
    Action, ChoosePlayer, ClaimObjective, CopyEffect, Discard, FishDraw, Give, MoveTo, Pass, Pay, Pick, Place,
    PlaceBottom, PlayCard, PlayDiscard, StartDraw, Take, TakeTopDiscard, UseEffect, UseSpecial,
    active,
    apply_action, hand_limit, legal_actions, payment_range, score, winner,
)
from origami_rl.i18n import as_opponent, set_language, t
from origami_rl.engine.state import (
    CHOOSE_PLAY, CHOOSE_PLAYER, COPY, DISCARD, DISCARD_POOL, DRAW, GIVE, HAND_LIMIT, MAIN,
    MOVE_TO, PAY, PICK, PLACE, TAKE, TAKE_BACK, TAKE_DISCARD, TAKE_OR_PLAY, TAKE_POOL,
    OBJECTIVE, REPLACE_LINE, USE_EFFECT, WOLF, GameState, PlayerState, new_game,
)
from origami_rl.engine.objectives import OBJECTIVES

YOU = 0       # you are always player 0
OPPONENT = 1  # the random opponent is player 1


# --- Turning things into text -------------------------------------------------------
# These functions only build strings; they never print or ask for input.


def card_names(cards) -> str:
    """[Razza, Razza] -> 'Razza, Razza'   and   [] -> '(none)'"""
    return ", ".join(card.name for card in cards) if cards else t("none")


def side(collection: int) -> str:
    """0 -> 'left', 1 -> 'right' (in the current language)."""
    return t("left") if collection == 0 else t("right")


def family_name(family: int) -> str:
    """0 -> 'Sea' (in the current language)."""
    return t(f"family_{FAMILY_KEYS[family]}")


def seat_name(state: GameState, seat: int) -> str:
    """How the games call a seat: 'You', 'Opponent' (2 players) or 'Opponent 2'."""
    if seat == YOU:
        return t("you")
    return t("opponent") if state.num_players == 2 else f"{t('opponent')} {seat}"


def describe_action(action: Action, state: GameState | None = None) -> str:
    """Write one decision as a short sentence a person can read (current language)."""
    d = state.pending[-1] if state is not None and state.pending else None
    kind = d.kind if d is not None else None
    if isinstance(action, StartDraw):
        return t("draw_start")
    if isinstance(action, PlayCard):
        return t("play", card=action.card.name)
    if isinstance(action, UseSpecial):
        return t("special", side=side(action.source))
    if isinstance(action, Take):
        return t("take", card=action.card.name, folds=action.card.folds)
    if isinstance(action, Pay):
        return t("pay", card=action.card.name, folds=action.card.folds)
    if isinstance(action, Place):
        return t("place", side=side(action.collection))
    if isinstance(action, PlaceBottom):
        return t("place_bottom", side=side(action.collection))
    if isinstance(action, Discard):
        if kind == REPLACE_LINE:
            return t("replace_line", card=action.card.name)
        return t("discard", card=action.card.name)
    if isinstance(action, PlayDiscard):
        return t("play_discard", card=state.discard[-1].name)
    if isinstance(action, FishDraw):
        return t("fish_yellow" if active(state, "pescatore_giallo") else "fish_red")
    if isinstance(action, TakeTopDiscard):
        card = state.discard[-1]
        return t("take_top_discard", card=card.name, folds=card.folds)
    if isinstance(action, Give):
        return t("give", card=action.card.name)
    if isinstance(action, UseEffect):
        return t("use_effect", card=d.card.name if d is not None and d.card else "")
    if isinstance(action, CopyEffect):
        return t("copy", card=action.card.name)
    if isinstance(action, Pick):
        owner = (state.decider + action.offset) % state.num_players
        card = state.players[owner].collections[action.collection][action.index]
        where = (t("pick_yours", side=side(action.collection)) if action.offset == 0
                 else t("pick_theirs", name=seat_name(state, owner), side=side(action.collection)))
        return t("pick", card=card.name, where=where, n=action.index + 1)
    if isinstance(action, MoveTo):
        return t("move_bottom" if action.bottom else "move_top", side=side(action.collection))
    if isinstance(action, ChoosePlayer):
        seat = (state.decider + action.offset) % state.num_players
        return t("choose_player", name=seat_name(state, seat))
    if isinstance(action, ClaimObjective):
        objective = OBJECTIVES[action.objective]
        return t("claim_objective", text=t(f"objective_{objective.key}"), points=objective.points)
    if isinstance(action, Pass):
        if kind == OBJECTIVE:
            return t("dont_claim")
        if kind == USE_EFFECT:
            return t("dont_use")
        if kind == REPLACE_LINE:
            return t("dont_replace")
        if kind == PAY:  # "Pass" while paying = stop here, with what is paid so far
            return t("pay_nothing") if d.paid == 0 else t("finish_paying_n", n=d.paid)
        return {DRAW: t("stop_drawing")}.get(kind, t("pass"))
    raise TypeError(f"unknown action: {action}")


def describe_decision(state: GameState) -> str:
    """What the deciding player is being asked right now (current language)."""
    d = state.pending[-1]
    if d.kind == MAIN:
        return t("ask_main")
    if d.kind == DRAW:
        return t("ask_draw", budget=d.budget)
    if d.kind == CHOOSE_PLAY:
        if d.card:
            what = d.card.name
        elif d.family is not None:
            what = t("an_family_origami", family=family_name(d.family))
        else:
            what = t("an_origami")
        extra = t("cost_extra", n=d.cost) if d.cost is not None else ""
        extra += t("from_line_extra") if d.source == "line" else ""
        extra += t("other_than_extra", card=d.exclude) if d.exclude else ""
        extra += t("discount_extra", n=d.discount) if d.discount else ""
        extra += t("free_extra") if d.free else ""
        return t("ask_choose", what=what, extra=extra)
    if d.kind == PAY:
        low, high = payment_range(d.card, d.discount, state)
        need = t("exactly", n=high) if low == high else t("between", low=low, high=high)
        return t("ask_pay", card=d.card.name, paid=d.paid, need=need)
    if d.kind == PLACE:
        return t("ask_place", card=state.in_play.name)
    if d.kind == TAKE:
        special = {"folds1": "ask_take_folds1", "most_folds": "ask_take_most",
                   "grillo": "ask_take_grillo"}
        if d.rule in special:
            return t(special[d.rule])
        if d.family is not None:
            return t("ask_take_family", family=family_name(d.family))
        return t("ask_take")
    if d.kind == DISCARD:
        if d.rule == "to_pool":
            return t("ask_discard_pool")
        if d.family is not None:
            return t("ask_discard_family", family=family_name(d.family))
        if d.count:   # (Fenice: everyone must; "?" only when it is a choice)
            return t("ask_discard_draw" if d.optional else "ask_discard_then_draw", n=d.count)
        return t("ask_discard")
    if d.kind == HAND_LIMIT:
        return t("ask_hand_limit", n=hand_limit(state, state.decider))
    if d.kind == OBJECTIVE:
        return t("ask_objective")
    if d.kind == USE_EFFECT:
        return t("ask_use_effect", card=d.card.name)
    if d.kind == TAKE_OR_PLAY:
        return t("ask_take_or_play", family=family_name(d.family))
    if d.kind == COPY and d.rule == "own":     # Unicorno: only your own effects
        return t("ask_copy_own")
    simple = {TAKE_POOL: "ask_take_pool", DISCARD_POOL: "ask_choose_pool",
              TAKE_BACK: "ask_take_back", TAKE_DISCARD: "ask_take_discard", COPY: "ask_copy",
              MOVE_TO: "ask_move_to", CHOOSE_PLAYER: "ask_choose_player", WOLF: "ask_wolf",
              REPLACE_LINE: "ask_replace_line"}
    if d.kind in simple:
        return t(simple[d.kind])
    if d.kind == GIVE:
        return t("ask_give_left" if d.direction == 1 else "ask_give_right")
    if d.kind == PICK:
        return t("ask_pick_own" if d.rule == "own" else "ask_pick_any")
    return d.kind


def describe_collections(player: PlayerState) -> str:
    lines = []
    for i, collection in enumerate(player.collections):
        top = f"   (top: {collection[-1].name})" if collection else ""
        lines.append(f"    {side(i):>5}: {card_names(collection)}{top}")
    return "\n".join(lines)


def describe_table(state: GameState) -> str:
    """Everything YOU are allowed to see (RULES.md §6). The opponent's hand stays hidden."""
    you, opp = state.players[YOU], state.players[OPPONENT]
    end = "not triggered yet" if state.turns_left is None else f"{state.turns_left} turn(s) left"
    return "\n".join([
        "=" * 70,
        f"Deck: {len(state.deck)} cards | Discard pile: {len(state.discard)} cards | "
        f"Deck ran out: {state.deck_runouts} time(s) | End: {end}",
        f"Draw Line: {card_names(state.draw_line)}",
        f"Characters: {card_names(state.characters)}" if state.characters else "",
        "",
        f"OPPONENT  - {len(opp.hand)} card(s) in hand (hidden) - score {score(opp, state)}",
        describe_collections(opp),
        "",
        f"YOU       - score {score(you, state)}",
        f"  Hand: {card_names(you.hand)}",
        describe_collections(you),
        "=" * 70,
    ])


def describe_cards(variant: str) -> str:
    """A short reference of every card in the deck."""
    lines = ["Cards in this deck (cost / folds / points / copies):"]
    for card, copies in deck_contents(variant):
        lines.append(f"  {card.name:<11} {card.cost} / {card.folds} / {card.points}   x{copies}"
                     f"   {card.effect_type.value}")
    return "\n".join(lines)


# --- Talking to the player -------------------------------------------------------------


def ask_for_action(state: GameState, actions: list[Action]) -> Action:
    """Show the numbered legal actions and keep asking until the player picks one."""
    print(describe_decision(state))
    for number, action in enumerate(actions, start=1):
        print(f"  {number}. {describe_action(action, state)}")
    while True:
        try:
            answer = input(f"Choose 1-{len(actions)} (or q to quit): ").strip()
        except (EOFError, KeyboardInterrupt):  # input closed, or Ctrl+C pressed
            raise SystemExit("\nBye!")
        if answer.lower() == "q":
            raise SystemExit("Bye!")
        if answer.isdigit() and 1 <= int(answer) <= len(actions):
            return actions[int(answer) - 1]
        print("  That is not one of the numbers above, try again.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Origami in the terminal.")
    parser.add_argument("--deck", default="sea_x3", help=DECK_HELP)
    parser.add_argument("--seed", type=int, default=None, help="same seed = same game")
    parser.add_argument("--lang", default="en", choices=["en", "it"], help="language")
    args = parser.parse_args()
    set_language(args.lang)
    seed = args.seed if args.seed is not None else random.randrange(1_000_000)

    state = new_game(seed, args.deck)
    opponent_rng = random.Random(seed + 1)  # the opponent's own dice
    print(f"New game (seed {seed}, deck {args.deck}).")
    print(describe_cards(args.deck))
    print("Starting player:", "you" if state.starting_player == YOU else "the opponent")

    while not state.game_over:
        actions = legal_actions(state)
        mover = state.decider
        if mover == YOU and state.pending[-1].kind == MAIN:
            print(describe_table(state))         # show the table at the start of your turn
        if len(actions) == 1:                    # forced: no real choice
            action = actions[0]
        elif mover == YOU:
            if state.pending[-1].kind != MAIN:
                print(f"  Hand: {card_names(state.players[YOU].hand)}")
            action = ask_for_action(state, actions)
        else:
            action = opponent_rng.choice(actions)
        who = "You" if mover == YOU else "Opponent"
        text = describe_action(action, state)
        if mover == OPPONENT:
            text = as_opponent(text)
        print(f"{who}: {text}")
        apply_action(state, action)

    print(describe_table(state))
    you, opp = score(state.players[YOU], state), score(state.players[OPPONENT], state)
    result = {YOU: "You win!", OPPONENT: "The opponent wins.", None: "Shared victory!"}
    print(f"Game over. You {you} - {opp} opponent. {result[winner(state)]}")


# Run main() only when this file is started directly, not when it is imported.
if __name__ == "__main__":
    main()
