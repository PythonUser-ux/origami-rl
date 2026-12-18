"""The RL environment: Origami behind the standard Gymnasium interface.

The learning agent only ever sees numbers. This class translates:
    game state  -> observation (numbers)
    number      -> game action
    game result -> reward

Each step is ONE small decision (e.g. "pay with this card"). Decisions with a
single legal option are made automatically, for every player.

Any number of players (2-6): the learning agent sits in seat 0 and the other
seats are played by opponents that live inside the environment.
"""

import gymnasium as gym
import numpy as np

from origami_rl.agents.base import Agent
from origami_rl.agents.random_agent import RandomAgent
from origami_rl.engine.rules import apply_action, score, start_tracking, winners
from origami_rl.engine.state import NUM_PLAYERS, new_game
from origami_rl.env.actions import UNIVERSAL_VARIANT, ActionTable
from origami_rl.env.observation import Observer

AGENT = 0  # the learning agent always sits in seat 0; opponents in seats 1, 2, ...
OPPONENT = 1  # the opponent's seat in 2-player games
OBS_HIGH = 1000.0  # no observation number gets anywhere near this


def own_table(agent, table: ActionTable) -> ActionTable:
    """The menu a player chooses from: its own (a saved AI, Greedy) or the table's.
    Returns `table` itself when both give the same numbers (no need to work it out twice)."""
    mine = getattr(agent, "table", None)
    return table if mine is None or mine.signature == table.signature else mine


# Safety net: this many moves in a row by the others (no decision of the agent between)
# means a loop: the game is cut short (truncated).
MAX_OTHER_MOVES = 20_000


class OrigamiEnv(gym.Env):
    """One agent plays Origami against an opponent that lives inside the environment."""

    def __init__(self, variant: str = "razza_only", opponent=None,
                 max_agent_decisions: int = 2000, margin_bonus: float = 0.0,
                 num_players: int = NUM_PLAYERS, memory: bool = False,
                 universal: bool = False, pool=None):
        """universal=True: the agent in seat 0 uses the general layout (the same inputs
        and moves for every game: a general AI). pool: [(deck name, players), ...]: each
        game is dealt with one of them, chosen by its seed (then `variant` and
        `num_players` are only the first game's). Opponents may bring their own menu
        (agent.table) and view (agent.observer): any AI can sit at any table."""
        super().__init__()
        self.pool = [tuple(c) for c in pool] if pool else None
        if self.pool:
            variant, num_players = self.pool[0]
        self.variant = variant
        self.num_players = num_players
        self.universal = universal
        # the action menu and observation builder of the agent in seat 0
        self.table = ActionTable(UNIVERSAL_VARIANT if universal else variant)
        self.observer = Observer(variant, num_players, memory, universal=universal)
        # Who the agent plays against: one Agent for every other seat, or a list with one
        # Agent per seat (seats 1, 2, ...). Random by default.
        if isinstance(opponent, (list, tuple)):
            if len(opponent) != num_players - 1:
                raise ValueError(f"{num_players} players need {num_players - 1} opponents")
            self.opponents = {seat: agent for seat, agent in enumerate(opponent, start=1)}
        else:
            agent = opponent if opponent is not None else RandomAgent()
            self.opponents = {seat: agent for seat in range(1, num_players)}
        self.opponent = self.opponents[1]  # (kept for older code: the first opponent)
        # Safety net (RULES.md §7): cut a game short after this many agent decisions.
        self.max_agent_decisions = max_agent_decisions
        # Extra final reward per point of score difference (0 = only win/loss counts).
        self.margin_bonus = margin_bonus

        self.action_space = gym.spaces.Discrete(len(self.table))
        self.observation_space = gym.spaces.Box(
            low=0, high=OBS_HIGH, shape=(self.observer.size,), dtype=np.float32
        )
        self.state = None  # no game yet: reset() creates one

    # --- Starting a game ---------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        """Start a new game. Returns (observation, info)."""
        super().reset(seed=seed)  # sets up self.np_random from the seed
        if self.pool:   # this game's conditions (by the seed: the same seed, the same game)
            self.variant, self.num_players = self.pool[
                int(self.np_random.integers(len(self.pool)))]
            if len(self.opponents) != self.num_players - 1:   # one opponent for every seat
                self.opponents = {seat: self.opponent for seat in range(1, self.num_players)}
        game_seed = int(self.np_random.integers(2**31))
        self.state = new_game(game_seed, self.variant, self.num_players)
        if self.needs_memory():  # someone at the table remembers the cards they see
            start_tracking(self.state)
        self.agent_decisions = 0
        self.stalled = False
        self._advance_to_agent()
        return self._observation(), self._info()

    def needs_memory(self) -> bool:
        return self.observer.memory or any(
            getattr(getattr(agent, "observer", None), "memory", False)
            for agent in self.opponents.values())

    def _observation(self) -> np.ndarray:
        return self.observer.observe(self.state, AGENT)

    def _info(self) -> dict:
        return {"action_mask": self.table.mask(self.state)}

    def _advance_to_agent(self) -> None:
        """Play forced decisions and the opponent's decisions until the agent must choose.
        Safety net: if the others make MAX_OTHER_MOVES moves in a row (a loop the rules
        did not foresee), the game is cut short (`stalled`: step says truncated)."""
        for _ in range(MAX_OTHER_MOVES):
            if self.state.game_over:
                return
            mask = self.table.mask(self.state)
            legal = np.flatnonzero(mask)
            if len(legal) == 1:                       # only one option: no real choice
                apply_action(self.state, self.table.decode(int(legal[0])))
            elif self.state.decider == AGENT:         # a real choice for the agent
                return
            else:                                     # a real choice for an opponent
                seat = self.state.decider
                agent = self.opponents[seat]
                observer = getattr(agent, "observer", None) or self.observer  # its own view
                observation = observer.observe(self.state, seat)
                table = own_table(agent, self.table)                       # its own menu
                theirs = mask if table is self.table else table.mask(self.state)
                number = agent.act(observation, theirs, self.np_random)
                if theirs[number] == 0:
                    raise ValueError(f"the opponent chose an illegal action: {number}")
                apply_action(self.state, table.decode(number))
        self.stalled = True

    # --- One decision ------------------------------------------------------------------

    def step(self, action):
        """The agent makes one decision. Returns (observation, reward, terminated, truncated, info)."""
        if self.state is None or self.state.game_over:
            raise RuntimeError("call reset() before step()")
        if self.table.mask(self.state)[action] == 0:
            raise ValueError(f"action {action} is not legal now (check the action mask)")

        apply_action(self.state, self.table.decode(action))
        self.agent_decisions += 1
        self._advance_to_agent()

        terminated = self.state.game_over
        truncated = not terminated and (self.agent_decisions >= self.max_agent_decisions
                                        or self.stalled)
        reward = self._final_reward() if terminated else 0.0
        return self._observation(), reward, terminated, truncated, self._info()

    def _final_reward(self) -> float:
        """+1 win, -1 loss, 0 shared victory (RULES.md §5), plus margin_bonus per point
        ahead of the best opponent (behind = negative)."""
        won = winners(self.state)
        outcome = 1.0 if won == [AGENT] else 0.0 if AGENT in won else -1.0
        return outcome + self.margin_bonus * self.point_margin()

    def point_margin(self) -> int:
        """The agent's points minus the best opponent's points (now, or at the end).
        Positive: ahead of everybody. Negative: someone has more points."""
        scores = [score(p, self.state) for p in self.state.players]
        return scores[AGENT] - max(scores[1:])
