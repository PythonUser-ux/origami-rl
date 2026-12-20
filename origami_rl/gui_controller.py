"""The game logic behind the window: whose turn it is, what a click means, the
opponents' moves and the history of the game. No drawing here, so it can be tested
without a screen (gui_table.py draws it; gui.py runs the window).
"""

import copy
import random
import re
from dataclasses import dataclass

import numpy as np

from origami_rl.engine.cards import ALL_CARDS, RICE_PAPER, Card, deck_contents
from origami_rl.engine.rules import (
    Action, ChoosePlayer, Pass, Pay, UseEffect, apply_action, payment_range, legal_actions, start_tracking,
)
from origami_rl.engine.state import PAY, GameState, new_game
from origami_rl.env.actions import ActionTable
from origami_rl.env.observation import Observer
from origami_rl.i18n import LANGUAGES, as_opponent, get_language, set_language, t
from origami_rl.play import describe_action

YOU, OPPONENT = 0, 1

# --- The game logic behind the window (no drawing here, so it can be tested) --------


UNDO = "undo"   # the Undo button's "action"


@dataclass(frozen=True)
class DrawTake:
    """A click on a Draw Line card on your turn: Draw, then take this card.
    card None: the top discard (Mercante rosso: it counts as a Draw Line card)."""
    card: Card | None

_NAME_TAG = re.compile("\x01(\\d+)\x02")   # a player's name in a log line (Controller._tag)


def in_every_language(make) -> dict:
    """{language: text} for every language: make() is called once in each one."""
    current = get_language()
    try:
        texts = {}
        for language in LANGUAGES:
            set_language(language)
            texts[language] = make()
        return texts
    finally:
        set_language(current)   # back to the one in use


class Controller:
    """Runs one game: your choices, the opponent's choices, forced moves, and a log."""

    def __init__(self, variant: str, seed: int, opponent, on_action=None,
                 num_players: int = 2, names=None):
        """`opponent`: one kind for every other seat ("random", "greedy" or "ai:<id>"),
        or a list with one kind per seat (seats 1, 2, ...). `names`: the names you gave
        the opponents, one per seat ("" = the usual "Opponent 2 (Greedy)")."""
        self.custom_names = {seat: name.strip() for seat, name in enumerate(names or [], start=1)
                             if name and name.strip()}
        self.on_action = on_action  # called as on_action(action, who) after every move
        self.variant = variant
        self.seed = seed
        self.state: GameState = new_game(seed, variant, num_players)  # may raise ValueError
        self.table = ActionTable(variant)
        self.copies = {card.name: n for card, n in deck_contents(variant)}  # for the badges
        self.observer = Observer(variant, num_players)  # what trained AIs look at
        self.rng = np.random.default_rng(seed + 1)  # the opponents' dice
        kinds = opponent if isinstance(opponent, (list, tuple)) else [opponent] * (num_players - 1)
        if len(kinds) != num_players - 1:
            raise ValueError(f"{num_players} players need {num_players - 1} opponents")
        self.kinds = {seat: kind for seat, kind in enumerate(kinds, start=1)}
        self.opponents = {seat: make_opponent(kind, variant, num_players)
                          for seat, kind in self.kinds.items()}
        # (each saved AI brings its own observer; if one remembers seen cards, the
        # engine keeps that memory for this game)
        if any(getattr(getattr(a, "observer", None), "memory", False)
               for a in self.opponents.values()):
            start_tracking(self.state)
        # AI names are read once; "Random"/"Greedy" are translated when shown (language switch)
        self.ai_names = {seat: opponent_label(kind) for seat, kind in self.kinds.items()
                         if kind.startswith("ai:")}
        self.legal_before: list[Action] = []  # the options just before the last move
        # Undo: the game before each of YOUR choices this turn. Emptied as soon as something
        # hidden comes out (a card from the deck, another hand) or another player moves.
        self.undo_stack: list[tuple] = []
        # Farfalla played by you: None, or {"target": the seat whose hand you see (None
        # while you choose, with 3+ players)}. The game waits while it is open.
        self.peek: dict | None = None
        # The moves list: each line written in EVERY language when it happens, so that
        # switching language (L) also changes the lines already written. self.log gives
        # them in the language in use now.
        # Player names go in as tags (_tag), filled in when the log is read: a name changed
        # later shows in the lines already written too.
        self._notices: list[dict] = []   # see notices
        self._log: list[dict] = [in_every_language(
            lambda: t("new_game", seed=seed) + " " + (
                t("you_start") if self.state.starting_player == YOU
                else t("player_starts", name=self._tag(self.state.starting_player))))]

    @property
    def notices(self) -> list[str]:
        """What another player's card did to you without asking (Colomba took one of your
        cards...), in the language in use: shown until your next move."""
        language = get_language()
        return [_NAME_TAG.sub(lambda m: self.name(int(m.group(1))), line[language])
                for line in self._notices]

    def _notice(self, action: Action, who: int) -> None:
        """Before a move of another player: if it sets off one of these cards' effects,
        keep a notice for you (as the website: web/src/client/main.ts noticeOf)."""
        if who == YOU:
            return
        top = self.state.pending[-1] if self.state.pending else None
        if isinstance(action, UseEffect) and top is not None and top.card is not None:
            fx = top.card.name
        elif isinstance(action, ChoosePlayer):
            cause = (top.cause if top is not None and top.cause else None) or self.state.cause
            fx = cause[1] if cause else None
            if (who + action.offset) % self.state.num_players != YOU:
                return              # (Volpe artica chose somebody else)
        else:
            return
        key = {"Colomba": "fx_colomba", "Leprecauno": "fx_leprecauno", "Renna": "fx_renna",
               "Volpe artica": "fx_volpe_artica"}.get(fx)
        if key is not None:
            self._notices.append(in_every_language(lambda: t(key, name=self._tag(who))))
            del self._notices[:-3]

    @staticmethod
    def _tag(seat: int) -> str:
        """A player's name in a log line: replaced by the name in use when it is shown."""
        return f"\x01{seat}\x02"

    @property
    def log(self) -> list[str]:
        language = get_language()
        return [_NAME_TAG.sub(lambda m: self.name(int(m.group(1))), line[language])
                for line in self._log]

    @log.setter
    def log(self, lines: list[str]) -> None:   # plain texts: the same in every language
        self._log = [dict.fromkeys(LANGUAGES, line) for line in lines]

    @property
    def over(self) -> bool:
        return self.state.game_over

    def legal(self) -> list[Action]:
        return legal_actions(self.state)

    def waiting_for_you(self) -> bool:
        """True when YOU have a real choice to make (more than one option). A payment
        that can be completed in only one way is not a choice: it is made for you."""
        return (not self.over and self.state.decider == YOU and len(self.legal()) > 1
                and self.only_payment() is None)

    def only_payment(self) -> Action | None:
        """While YOU are paying: if there is exactly ONE way to finish the payment (one
        group of cards), the next step of it (a Pay, or Pass when it is complete)."""
        s = self.state
        if self.over or s.decider != YOU or s.pending[-1].kind != PAY:
            return None
        d = s.pending[-1]
        low, high = payment_range(d.card, d.discount, s)
        ways = payment_ways(s.players[YOU].hand, low - d.paid, high - d.paid, limit=2)
        if len(ways) != 1:
            return None
        [way] = ways
        return Pay(way[0]) if way else Pass()

    def _hidden(self):
        """What a player must not be able to see and then take back: the deck (and its
        order, through the dice), the other hands, a hand being looked at."""
        s = self.state
        return (len(s.deck), s.rng.getstate(), s.current_player, s.look_request,
                [[c.name for c in p.hand] for i, p in enumerate(s.players) if i != YOU])

    def _apply(self, action: Action, who: int) -> bool:
        """Make a move. True if it can still be undone (yours, and nothing hidden came out)."""
        def line():
            text = describe_action(action, self.state)
            return f"{self._tag(who)}: {as_opponent(text) if who != YOU else text}"
        self._log.append(in_every_language(line))
        self._notice(action, who)
        before = self._hidden()
        apply_action(self.state, action)
        private = who == YOU and self._hidden() == before and not self.state.game_over
        self._check_look()
        if not private:
            self.undo_stack.clear()
        if self.on_action is not None:
            self.on_action(action, who)
        return private

    def _copy_state(self):
        memo = {id(c): c for c in ALL_CARDS.values()}   # the cards themselves stay shared
        memo[id(RICE_PAPER)] = RICE_PAPER
        return copy.deepcopy(self.state, memo)

    def can_undo(self) -> bool:
        return bool(self.undo_stack) and not self.over and self.peek is None

    def undo(self) -> None:
        """Back to just before your last choice (and the forced moves after it)."""
        if not self.can_undo():
            return
        self.state, log = self.undo_stack.pop()
        self._log = log + [in_every_language(lambda: t("undo_log"))]

    def _check_look(self) -> None:
        """After a move: did a Farfalla let YOU look at a hand? (2 players: the only
        opponent's, at once; more: you choose.) An opponent's Farfalla shows nothing."""
        if self.state.look_request is None:
            return
        if self.state.look_request == YOU:
            self.peek = {"target": None}
            if self.state.num_players == 2:
                self.look_at(1)
        self.state.look_request = None

    def look_at(self, seat: int) -> None:
        """Farfalla: show this opponent's hand (until you close it)."""
        self.peek = {"target": seat}
        self._log.append(in_every_language(
            lambda: f"{t('you')}: {t('look_log', name=self._tag(seat))}"))

    def stop_looking(self) -> None:
        self.peek = None

    def name(self, seat: int) -> str:
        """'You', the name you gave, or else the AI's own name ('Greedy', a Lab AI's name),
        numbered when two seats would have the same one ('Greedy 1', 'Greedy 2')."""
        if seat == YOU:
            return t("you")
        if seat in self.custom_names:
            return self.custom_names[seat]
        label = self.ai_label(seat)
        same = [s for s in self.kinds if s not in self.custom_names and self.ai_label(s) == label]
        return label if len(same) == 1 else f"{label} {same.index(seat) + 1}"

    def ai_label(self, seat: int) -> str:
        """The AI at this seat: a Lab AI's name, or 'Random' / 'Greedy' (translated)."""
        return self.ai_names.get(seat) or t(f"opponent_{self.kinds[seat]}")

    def choose(self, action: Action) -> None:
        """You picked an action (must be legal)."""
        self._notices.clear()   # read: you are moving on
        saved = (self._copy_state(), list(self._log))
        if self._apply(action, YOU):
            self.undo_stack.append(saved)
            del self.undo_stack[:-30]

    def advance_one(self) -> bool:
        """Do ONE automatic move (forced, or the opponent's). Returns False if it's your turn."""
        if self.over or self.waiting_for_you() or self.peek is not None:
            return False  # (while you look at a hand, the game waits)
        actions = self.legal()
        mover = self.state.decider  # usually the current player; effects may ask others
        if len(actions) == 1:
            action = actions[0]
        elif mover == YOU:           # your payment, when only one is possible
            action = self.only_payment()
        else:  # the opponent in this seat decides
            from origami_rl.env.origami_env import own_table
            agent = self.opponents[mover]
            observer = getattr(agent, "observer", None) or self.observer
            obs = observer.observe(self.state, mover)
            table = own_table(agent, self.table)   # a general AI brings its own menu
            action = table.decode(agent.act(obs, table.mask(self.state), self.rng))
        self._apply(action, mover)
        return True


def make_opponent(kind: str, variant: str, num_players: int):
    """"random", "greedy", or "ai:<id>": an AI trained in the Lab for these conditions."""
    from origami_rl.agents.greedy_agent import GreedyAgent
    from origami_rl.agents.random_agent import RandomAgent
    if kind == "greedy":
        return GreedyAgent(variant)
    if kind.startswith("ai:"):
        from origami_rl.training.lab import Conditions, find_model, load_agent
        meta = find_model(kind[3:])
        if meta is None or not Conditions.of(variant, num_players).matches(meta):
            raise ValueError(f"{kind} was not trained for this deck and number of players")
        return load_agent(meta)
    return RandomAgent()


def opponent_label(kind: str) -> str:
    """'Random', 'Greedy' or the AI's name, in the current language."""
    if kind.startswith("ai:"):
        from origami_rl.training.lab import find_model
        meta = find_model(kind[3:])
        return meta["name"] if meta else kind
    return t(f"opponent_{kind}")


def payment_ways(hand: list[Card], low: int, high: int, limit: int = 2) -> list[tuple]:
    """The different groups of hand cards whose folds add up to low..high (a group is
    a tuple of cards; the empty group means "pay nothing more"). Stops after `limit`
    groups: the window only needs to know whether there is exactly one."""
    kinds = list(dict.fromkeys(hand))            # each card type once
    counts = [hand.count(card) for card in kinds]
    ways: list[tuple] = []

    def pick(i: int, total: int, chosen: list) -> None:
        if len(ways) >= limit or total > high:
            return
        if i == len(kinds):
            if total >= low:
                ways.append(tuple(chosen))
            return
        for n in range(counts[i] + 1):           # 0, 1, 2... copies of this card type
            pick(i + 1, total + n * kinds[i].folds, chosen + [kinds[i]] * n)

    pick(0, 0, [])
    return ways
