"""The Lab: train AIs under chosen conditions, keep them, and study them.

An "experiment" = CONDITIONS (which game) + SETTINGS (how to train):

    Conditions  the deck (families and copies), the number of players, the Characters.
                A trained AI only knows the game it was trained on, so it is only
                offered as an opponent when the conditions match exactly.
    Settings    the hyperparameters: how long to train, how many games per update,
                how big each learning step is, who to practise against...

Every saved AI is two files in models/lab/:
    <id>.pt     the network's knobs (PyTorch)
    <id>.json   everything else, readable by people: conditions, settings, the
                learning curve, and the results of every test.

The game window's Lab screen (gui_lab.py) is only a face for this module; the same
training can be run without a window (experiments/train.py).
"""

import copy
import itertools
import json
import os
import random
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from origami_rl.agents.greedy_agent import GreedyAgent
from origami_rl.agents.policy import DEFAULT_HIDDEN, PolicyNetwork, normalize
from origami_rl.agents.policy_agent import PolicyAgent
from origami_rl.agents.random_agent import RandomAgent
from origami_rl.engine.cards import CHARACTER_NAMES, FAMILY_KEYS, objectives_suffix
from origami_rl.engine.state import new_game
from origami_rl.env.actions import UNIVERSAL_VARIANT, ActionTable
from origami_rl.env.origami_env import OrigamiEnv
from origami_rl.evaluate import evaluate
from origami_rl.training.awake import keep_awake
from origami_rl.training.parallel import GamePool, game_seed
from origami_rl.training.actor_critic import Critic, actor_critic_update, ppo_update
from origami_rl.training.reinforce import reinforce_update

MODELS = Path("models/lab")
BASELINES = ("random", "greedy")  # the hand-written opponents (the default tests)
START = "start"   # test opponent: the AI itself as it was when this session started
SPECIALISTS = "specialists"   # general AIs' test opponent: in each game, the saved AI
                              # trained for that game's conditions (see specialists)
MAX_TEST_AIS = 4                   # saved AIs in one test set (the chart has colours for 4)
TEST_SEED = 10_000                 # the tests during training always use games 10000, 10001...
RETEST_SEED = 50_000               # the Test button uses other games: 50000, 50001...


@dataclass(frozen=True)
class Conditions:
    """Which game an AI is trained for."""

    variant: str                  # the deck name (cards.deck_contents)
    players: int = 2
    characters: tuple = ()        # Character pairs (they are also in the deck name)

    @classmethod
    def of(cls, variant: str, players: int = 2) -> "Conditions":
        """The conditions of a deck name, with its Characters read from the name itself
        ("...+chars:Ninja,Nobile" -> ("Ninja", "Nobile")), so they are never forgotten."""
        from origami_rl.engine.cards import without_objectives
        base = without_objectives(variant)
        names = base.split("+chars:")[1].split(",") if "+chars:" in base else []
        return cls(variant, players, tuple(sorted(names)))

    def matches(self, meta: dict) -> bool:
        """Was the saved AI described by `meta` trained under exactly these conditions?
        A general AI (see Mixed): were these among the conditions it was trained on?"""
        if meta.get("universal"):
            return (self.variant, self.players) in trained_on(meta)
        return (meta["variant"] == self.variant and meta["players"] == self.players
                and tuple(meta.get("characters", ())) == tuple(self.characters))


@dataclass(frozen=True)
class Mixed:
    """Many conditions at once, for ONE general AI: every practice game (and test game)
    is dealt with one of them, at random. The AI uses the general layout (the same
    inputs and moves for every game, env/actions.py UNIVERSAL_VARIANT), so it can play
    any conditions, even ones it never practised. Continue it with plain Conditions
    to make it an expert of those (after Copy, to keep the general one too)."""

    pool: tuple                   # of Conditions

    variant = UNIVERSAL_VARIANT   # (the layout's deck: every family and Character)
    characters = ()

    @property
    def players(self) -> int:
        return max(c.players for c in self.pool)

    def matches(self, meta: dict) -> bool:
        return bool(meta.get("universal"))


def specialists(pool, folder: Path | None = None) -> list[dict]:
    """For a general AI's pool [(deck name, players), ...]: the saved ordinary AI of each
    of those conditions that has one (if several: the most trained), in pool order."""
    best: dict = {}
    for meta in list_models(folder):
        if is_universal(meta):
            continue
        key = (meta["variant"], meta["players"])
        if key not in best or meta.get("updates_done", 0) > best[key].get("updates_done", 0):
            best[key] = meta
    return [best[tuple(c)] for c in pool if tuple(c) in best]


def pool_ais(pool, folder: Path | None = None) -> list[dict]:
    """Every saved ordinary AI trained for one of the conditions of a pool."""
    wanted = {tuple(c) for c in pool}
    return [m for m in list_models(folder)
            if not is_universal(m) and (m["variant"], m["players"]) in wanted]


def pool_of(conditions) -> list[tuple[str, int]]:
    """[(deck name, players), ...] of Conditions or Mixed, as the environment wants it."""
    every = conditions.pool if isinstance(conditions, Mixed) else (conditions,)
    return [(c.variant, c.players) for c in every]


def typical_mean(values: list[float]) -> float:
    """The average without the outliers (Tukey's rule): sort the values, take the middle
    half (from the 1st quarter mark Q1 to the 3rd, Q3; its width is IQR = Q3 - Q1), and
    drop whatever lies more than 1.5 x IQR beyond it. E.g. 10, 11, 10, 12, 95 s: the 95
    (the computer was busy with something else) is dropped -> 10.75 s, not 27.6 s."""
    if len(values) < 4:   # too few to tell what is unusual
        return sum(values) / len(values)
    ordered = sorted(values)
    q1, q3 = ordered[len(ordered) // 4], ordered[(3 * len(ordered)) // 4]
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    kept = [v for v in ordered if low <= v <= high]
    return sum(kept) / len(kept)


def time_left(run) -> float | None:
    """Seconds until the training ends (a guess), or None before the first update ends:
    the typical update x the updates left + the typical test x the tests left. (Tests
    are counted apart: they come only every few updates, so in a plain average of the
    updates they would look like outliers and be dropped, or blur it.)"""
    if not run.update_seconds:
        return None
    s = run.settings
    still = range(run.update + 1, run.target + 1)
    tests = sum(u % s.eval_every == 0 or u == run.target for u in still)
    left = typical_mean(run.update_seconds) * len(still)
    if run.test_seconds:
        left += typical_mean(run.test_seconds) * tests
    return left


def next_test(run) -> int:
    """The update after which the next test is played: the next multiple of eval_every,
    or the last update if that comes first."""
    every = run.settings.eval_every
    return min(run.target, (run.update // every + 1) * every)


def time_to_next_test(run) -> float | None:
    """Seconds until the next test starts (a guess), or None before the first update
    ends: the typical update x the updates still to play before it (the one being
    played included, as in time_left)."""
    if not run.update_seconds:
        return None
    return typical_mean(run.update_seconds) * (next_test(run) - run.update)


def is_universal(meta: dict | None) -> bool:
    """Is this saved AI a general one (any conditions)?"""
    return bool(meta and meta.get("universal"))


def trained_on(meta: dict) -> list[tuple[str, int]]:
    """A general AI's conditions: every (deck name, players) one of its sessions dealt
    games from, in order. It CAN read any deck (one layout for all) but has only learned
    these, so it is offered only for these. An ordinary AI: its own conditions."""
    if not is_universal(meta):
        return [(meta["variant"], meta["players"])]
    seen: dict = {}
    for session in meta.get("sessions", []):
        for variant, players in session.get("pool", []):
            seen[(variant, players)] = True
    return list(seen)


@dataclass
class Settings:
    """How to train: the hyperparameters (chosen by us, not learned)."""

    updates: int = 100            # how many times the knobs are turned
    games_per_update: int = 32    # the batch: how many games each turn is based on
    learning_rate: float = 0.003  # how big each turn of the knobs is
    margin_bonus: float = 0.01    # extra reward per point ahead of the best opponent
    practice: str = "random"      # who it plays against while learning: random, greedy,
                                  # "self" (copies of its own network: self-play),
                                  # "league" (a pool: itself, Greedy and its own
                                  # snapshots; see League), or
                                  # "ai:<id>" (a saved AI trained for the same conditions)
    eval_every: int = 10          # test it every this many updates...
    eval_games: int = 60          # ...with this many games against each test opponent
    tests: tuple = BASELINES      # the test opponents: "random", "greedy", "ai:<id>"...
                                  # and START (itself at the start of the session)
    seed: int = 0                 # same seed + same settings = same result
    network: tuple = DEFAULT_HIDDEN  # the architecture: the hidden layers (policy.py)
    memory: bool = False          # remembers the cards it SAW go into opponents' hands
    lr_decay: bool = False        # lower the learning rate linearly, to 10% at the last update
    # The learning rule (Lab: "Learning rule..."; see reinforce.py and actor_critic.py):
    algorithm: str = "reinforce"  # "reinforce", "actor_critic" or "ppo"
    normalise: bool = False       # advantages rescaled to spread 1: steadier step sizes
    entropy_bonus: float = 0.0    # reward for keeping its choices varied (0 = none)
    past_versions: bool = False   # practice also against its own earlier versions


LR_DECAY_END = 0.1   # with lr_decay, the last update uses 10% of the learning rate
ALGORITHMS = ("reinforce", "actor_critic", "ppo")
PAST_EVERY = 25      # with past_versions: a copy of the AI every this many updates...
PAST_KEEP = 10       # ...keeping the latest this many


LEAGUE_EVERY = 20    # practice "league": a snapshot of the AI every this many updates...
LEAGUE_KEEP = 8      # ...keeping the latest this many
LEAGUE_FIXED = ("self", "greedy")   # always in the league (not Random: too easy to teach much)
LEAGUE_STEP = 0.1    # how fast a win rate follows new games (see League.record)
LEAGUE_FLOOR = 0.02  # even an opponent beaten every time keeps a few games


class League:
    """Practice "league": a POOL of opponents instead of one, the hardest played most.

    The pool: the AI itself as it is now ("self", self-play), Greedy, Random and frozen
    snapshots of the AI (one every LEAGUE_EVERY updates, the latest LEAGUE_KEEP).
    Old snapshots keep the AI from forgetting how to beat its old styles; Greedy and
    Random keep it honest against players that are not like itself.

    Each opponent has a win rate (the AI's, against it), learned from the practice games
    themselves. Before each update every game's opponent is drawn at random, each one
    with a weight (1 - win rate)^2 + LEAGUE_FLOOR ("prioritized" choice): beaten 50% ->
    0.27, beaten 90% -> 0.03. So most games go to the opponents it beats least, like
    practising the exercises you get wrong rather than those you already know."""

    def __init__(self):
        # each member: its key ("self", "greedy" or "@<update>": a snapshot),
        # the AI's win rate against it (unknown at first: 50%) and the games played
        self.members = [{"key": key, "win": 0.5, "games": 0} for key in LEAGUE_FIXED]
        self.snapshots: list[tuple[str, dict]] = []   # (key, weights), oldest first

    def add_snapshot(self, update: int, weights: dict) -> None:
        """A frozen copy of the AI joins; past LEAGUE_KEEP, the oldest one leaves."""
        key = f"@{update}"
        self.snapshots.append((key, {k: v.clone() for k, v in weights.items()}))
        self.members.append({"key": key, "win": 0.5, "games": 0})
        if len(self.snapshots) > LEAGUE_KEEP:
            gone, _ = self.snapshots.pop(0)
            self.members = [m for m in self.members if m["key"] != gone]

    @property
    def past(self) -> list[dict]:
        """The snapshots' weights, in order (the workers keep a player for each)."""
        return [weights for _, weights in self.snapshots]

    def weights(self) -> list[float]:
        return [(1 - m["win"]) ** 2 + LEAGUE_FLOOR for m in self.members]

    def picks(self, seeds: list[int], rng) -> dict:
        """{seed: opponent} for this update's games: "self", "greedy" or a
        number (that snapshot, as in self.past). Drawn with the weights above."""
        weights = self.weights()
        total = sum(weights)
        chosen = rng.choice(len(self.members), size=len(seeds), p=[w / total for w in weights])
        position = {key: i for i, (key, _) in enumerate(self.snapshots)}
        codes = [position.get(m["key"], m["key"]) for m in self.members]
        return {seed: codes[i] for seed, i in zip(seeds, chosen)}

    def record(self, picks: dict, seeds: list[int], episodes) -> None:
        """After the games: each win rate moves LEAGUE_STEP of the way towards each new
        result (1 = won, 0 = lost). An "exponential moving average": recent games count
        most, so the rate follows the AI as it improves."""
        by_code = {}
        for m in self.members:
            code = next((i for i, (key, _) in enumerate(self.snapshots) if key == m["key"]),
                        m["key"])
            by_code[code] = m
        for seed, episode in zip(seeds, episodes):
            member = by_code[picks[seed]]
            won = 1.0 if episode.final_reward > 0 else 0.0
            member["win"] += LEAGUE_STEP * (won - member["win"])
            member["games"] += 1

    def summary(self) -> list[tuple[str, float, float]]:
        """[(key, win rate, share of the next games)], for the Lab's status line."""
        weights = self.weights()
        total = sum(weights)
        return [(m["key"], m["win"], w / total) for m, w in zip(self.members, weights)]


def learning_rate_at(s: Settings, step: int, steps: int) -> float:
    """The learning rate for the step-th update (1..steps) of this session: the chosen one,
    or with lr_decay going down in a straight line from it to LR_DECAY_END of it."""
    if not s.lr_decay or steps <= 1:
        return s.learning_rate
    done = (step - 1) / (steps - 1)    # 0 at the first update, 1 at the last
    return s.learning_rate * (1 - (1 - LR_DECAY_END) * done)


def make_baseline(kind: str, variant: str):
    """Random or Greedy ("self" also starts as Random: TrainingRun swaps in the AI)."""
    return GreedyAgent(variant) if kind == "greedy" else RandomAgent()


def can_play(conditions: Conditions, meta: dict) -> bool:
    """Can this saved AI sit at a table with these conditions? An ordinary AI: only its
    own (its inputs and moves are laid out for that deck). A general AI: any (one layout
    for every game), even a deck it never practised: then it plays it, untrained."""
    return is_universal(meta) or conditions.matches(meta)


def practice_opponent(practice: str, conditions: Conditions, folder: Path | None = None):
    """The saved AI named by practice = "ai:<id>", checked against the conditions."""
    meta = find_model(practice[3:], folder)
    if meta is None:
        raise ValueError("the practice AI no longer exists")
    if not can_play(conditions, meta):
        raise ValueError(f"{meta['name']} was trained for other conditions")
    return load_agent(meta, folder)


def test_opponent(kind: str, conditions: Conditions, folder: Path | None = None):
    """A test opponent: Random, Greedy, or a saved AI ("ai:<id>", same conditions)."""
    if kind.startswith("ai:"):
        return practice_opponent(kind, conditions, folder)
    return make_baseline(kind, conditions.variant)


def test_against(agent, conditions: Conditions, kind: str, games: int, seed: int = 10_000,
                 folder: Path | None = None) -> dict:
    """Play `games` games with every other seat taken by a `kind` opponent."""
    env = OrigamiEnv(conditions.variant, opponent=test_opponent(kind, conditions, folder),
                     num_players=conditions.players)
    return evaluate(agent, env, games, seed=seed)


class TrainingRun:
    """One experiment. Call run() directly, or start() to run it in the background
    (a "thread": the game window keeps drawing while the training works).

    While it runs, the window reads these attributes to show the progress:
        update        updates done so far
        curve         [(update, share of training games won), ...]  one per update
        tests         [(update, {test opponent: win rate, ...}), ...]
        best          the best test so far, and best_update when it happened
        status        "waiting", "running", "stopping", "done", "stopped" or "error: ..."
        meta          the saved AI's description, once something has been saved
    """

    def __init__(self, conditions: Conditions, settings: Settings, folder: Path | None = None,
                 workers: int | None = None, resume: dict | None = None):
        """resume: a saved AI to CONTINUE training (more updates for the same AI) instead
        of starting a new one. `settings.updates` is then how many updates to add. The
        test opponents and games per test are the ones chosen now (they may differ from
        the earlier sessions'): "the best version" is then decided only on the opponents
        the old best and the new tests have in common (see better_than)."""
        self.workers = workers  # processes playing games at the same time (None: 1 per core)
        self.conditions = conditions
        # A general AI (new with Mixed, or continuing one): the general layout, and each
        # game dealt from the pool (Mixed: many conditions; Conditions: just those)
        self.universal = isinstance(conditions, Mixed) or is_universal(resume)
        self.pool = pool_of(conditions) if self.universal else None
        if resume is not None:
            old = resume["settings"]
            settings = replace(settings, network=architecture(resume),  # its own, of course
                               memory=remembers(resume),      # (they change its inputs)
                               seed=old["seed"])
        self.resume = resume
        self.settings = settings
        self.start_update = 0      # the first update of this session is start_update + 1
        self.target = settings.updates  # ...and the last one is target
        self.earlier_seconds = 0   # training time of earlier sessions (when continuing)
        self.folder = where(folder)
        self.update = 0
        self.curve: list[tuple[int, float]] = []
        self.tests: list[tuple[int, dict]] = []
        # The same, in points: mine minus the best opponent's, averaged over the games
        self.curve_margin: list[tuple[int, float]] = []   # practice games
        self.margins: list[tuple[int, dict]] = []         # tests: {opponent: margin}
        # The Specialists test, each specialist apart: {its id: share won / margin}
        self.specialist_tests: list[tuple[int, dict]] = []
        self.specialist_margins: list[tuple[int, dict]] = []
        self.best_margins: dict | None = None
        self.best: dict | None = None
        self.best_update = 0
        self.status = "waiting"
        self.started = 0.0
        self.ended = 0.0           # when it finished (0: not yet)
        # For the Lab's "time left": when this session's updates began, when the last one
        # finished (its test included), and whether a test is being played right now
        self.updates_began = 0.0
        self.last_update_done = 0.0
        self.testing = False
        self.update_seconds: list[float] = []  # each finished update: its games + learning
        self.test_seconds: list[float] = []    # each test played after an update
        self.meta: dict | None = None
        self.network: PolicyNetwork | None = None  # the network being trained
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- control ---------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop now: the update (or test) going on is thrown away, the games being played
        are cut short, and the AI is kept as it was after the last finished update."""
        if self.status == "running":
            self.status = "stopping"
        self._stop.set()
        games = getattr(self, "games", None)
        if games is not None:
            games.abort()

    @property
    def active(self) -> bool:
        return self.status in ("waiting", "running", "stopping")

    @property
    def elapsed(self) -> float:
        """Seconds from the start to now, or to the end once it is over (the clock stops)."""
        if not self.started:
            return 0.0
        return (self.ended or time.time()) - self.started

    # --- the training loop -------------------------------------------------------------

    def run(self) -> None:
        try:
            with keep_awake():   # the computer must not fall asleep in the middle
                self._train()
            self.ended = time.time()
            self.status = "stopped" if self._stop.is_set() else "done"
        except Exception as problem:  # shown on screen instead of crashing the window
            self.ended = time.time()
            self.status = f"error: {problem}"

    def _train(self) -> None:
        c, s = self.conditions, self.settings
        if not s.tests:
            raise ValueError("choose at least one test opponent")
        for kind in s.tests:  # a missing or mismatched test AI: stop now, with a message
            if kind == START:
                continue
            if kind == SPECIALISTS:   # a general AI against the AIs of its conditions
                if not self.universal or not specialists(self.pool, self.folder):
                    raise ValueError("no saved AI for these conditions to test against")
                continue
            if isinstance(c, Mixed) and kind.startswith("ai:"):  # tested on its own conditions
                if find_model(kind[3:], self.folder) is None:
                    raise ValueError("a test AI no longer exists")
            else:
                test_opponent(kind, c, self.folder)
        self.status, self.started = "running", time.time()
        if s.practice.startswith("ai:"):  # the practice AI must exist and match too
            practice_opponent(s.practice, c, self.folder)
        torch.manual_seed(s.seed)
        env = OrigamiEnv(c.variant, num_players=c.players, memory=s.memory,  # for the sizes
                         universal=self.universal, pool=self.pool)
        network = PolicyNetwork(env.observer.size, len(env.table), s.network)
        self.network = network  # the Lab's network picture reads its weights live
        optimizer = torch.optim.Adam(network.parameters(), lr=s.learning_rate)
        self.critic = self.critic_optimizer = None
        if s.algorithm != "reinforce":   # the critic: used only while learning
            self.critic = Critic(env.observer.size, s.network)
            self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                     lr=s.learning_rate)
        self.past = []                   # weights of earlier versions (past_versions)
        self.league = League() if s.practice == "league" else None
        if self.resume is not None:
            self._continue_from(self.resume, network, optimizer)
        else:
            self.meta = self._new_meta(env)
        # START: a frozen copy of the AI as it is now, before this session's first update
        self.start_weights = ({k: v.clone() for k, v in network.state_dict().items()}
                              if START in s.tests else None)
        # The workers play the games (see parallel.py). Practice opponents:
        #   random / greedy - the hand-written players;
        #   self - every other seat is played by the SAME network, as it is right now:
        #          each time the AI improves, so do its opponents (self-play);
        #   ai:<id> - a saved AI in every other seat, playing its best moves; it never
        #          changes, so the new AI learns how to beat that one.
        # Only seat 0's moves are learned from.
        self.games = GamePool(c, s.practice, s.margin_bonus, self.folder, env.observer.size,
                              len(env.table), self.workers, s.network, s.memory,
                              pool=self.pool, universal=self.universal)
        try:
            self._loop(network, optimizer)
        finally:
            self.games.close()

    def _continue_from(self, meta: dict, network: PolicyNetwork, optimizer) -> None:
        """Load a saved AI and its history, to add more updates to it."""
        meta = copy.deepcopy(find_model(meta["id"], self.folder))  # the file as it is now
        if meta is None:
            raise ValueError("that AI no longer exists")
        if not can_play(self.conditions, meta):   # (a general AI: it learns this one too)
            raise ValueError(f"{meta['name']} was trained for other conditions")
        last = self.folder / f"{meta['id']}.last.pt"
        if last.exists():   # where it stopped: the network AND the optimizer's memory
            saved = torch.load(last)
            network.load_state_dict(saved["network"])
            optimizer.load_state_dict(saved["optimizer"])
            for group in optimizer.param_groups:   # the learning rate chosen now
                group["lr"] = self.settings.learning_rate
            if self.critic is not None and "critic" in saved:   # (else a new critic)
                self.critic.load_state_dict(saved["critic"])
                self.critic_optimizer.load_state_dict(saved["critic_optimizer"])
        else:               # trained before "last" was saved: start from its best version
            network.load_state_dict(torch.load(self.folder / f"{meta['id']}.pt"))
        pairs = lambda rows: [tuple(row) for row in rows]  # JSON lists -> (update, value)
        self.curve, self.tests = pairs(meta["curve"]), pairs(meta["tests"])
        self.curve_margin = pairs(meta.get("curve_margin", []))
        self.margins = pairs(meta.get("margins", []))
        self.specialist_tests = pairs(meta.get("specialist_tests", []))
        self.specialist_margins = pairs(meta.get("specialist_margins", []))
        self.best, self.best_update = meta["best"], meta["best_update"]
        self.best_margins = meta.get("best_margins")
        self.update = self.start_update = meta["updates_done"]
        self.target = self.start_update + self.settings.updates
        self.earlier_seconds = meta.get("seconds", 0)
        # what each session used (the first one is the original training)
        sessions = meta.get("sessions") or [dict(meta["settings"], first_update=1)]
        sessions.append(self._session(self.start_update + 1))
        meta["sessions"] = sessions
        meta["settings"] = dict(asdict(self.settings), updates=self.target)
        meta["continued_from_last"] = last.exists()
        self.meta = meta

    def _loop(self, network: PolicyNetwork, optimizer) -> None:
        try:
            self._updates(network, optimizer)
        except Exception:
            if not self._stop.is_set():
                raise            # a real problem (not the games cut short by Stop)
        if self._stop.is_set():  # stopped: the update going on was thrown away
            if not (self.folder / f"{self.meta['id']}.pt").exists():
                torch.save(network.state_dict(), self.folder / f"{self.meta['id']}.pt")
        elif not self.tests or self.tests[-1][0] != self.update:
            self._test(network)  # (the last update is always tested)
        self._save(None)         # the curve and tests, even if no new best
        self._save_last(network, optimizer)

    def _save_last(self, network: PolicyNetwork, optimizer) -> None:
        """The LAST version (and the optimizer's memory), so that the training can be
        continued later from exactly here; the best version stays in <id>.pt. Saved at
        the end AND after every test: if the game is closed or the computer stops in the
        middle, Continue starts from the last test, with the curve saved at that same
        update. Written to a new file, then swapped in: never half a file."""
        last = {"network": network.state_dict(), "optimizer": optimizer.state_dict()}
        if self.critic is not None:   # the critic too (actor-critic, PPO)
            last.update(critic=self.critic.state_dict(),
                        critic_optimizer=self.critic_optimizer.state_dict())
        path = self.folder / f"{self.meta['id']}.last.pt"
        temp = path.with_name(path.name + ".tmp")
        torch.save(last, temp)
        for attempt in range(20):   # (Windows refuses while it is being read: retry)
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                time.sleep(0.05)
        torch.save(last, path)
        temp.unlink(missing_ok=True)

    def _updates(self, network: PolicyNetwork, optimizer) -> None:
        """The updates of this session, each with its practice games and (some) a test.
        Stop: the games are cut short (an exception) or, if they had just ended, the
        update is not made."""
        s = self.settings
        if self.resume is None:
            self._test(network)  # update 0: how good is it before learning anything?
        else:
            self._remeasure_best(network)
        self.updates_began = time.time()
        for update in range(self.start_update + 1, self.target + 1):
            if self._stop.is_set():
                break
            began = time.time()
            seeds = [game_seed(s.seed, update, i) for i in range(s.games_per_update)]
            picks = None
            if self.league is not None:   # a league: a snapshot now and then, then each
                if (update - self.start_update - 1) % LEAGUE_EVERY == 0:   # game's opponent
                    self.league.add_snapshot(update - 1, network.state_dict())
                picks = self.league.picks(seeds, np.random.default_rng([s.seed, update]))
                self.past = self.league.past
            elif s.past_versions and (update - self.start_update - 1) % PAST_EVERY == 0:
                self.past = (self.past + [{k: v.clone() for k, v in
                                           network.state_dict().items()}])[-PAST_KEEP:]
            episodes = self.games.practice(network, seeds, self.past, picks)  # all cores
            if self.league is not None and not self._stop.is_set():
                self.league.record(picks, seeds, episodes)
            if self._stop.is_set():
                break            # Stop while they played: this update is thrown away
            rate = learning_rate_at(s, update - self.start_update,
                                    self.target - self.start_update)
            for opt in (optimizer, self.critic_optimizer):
                for group in (opt.param_groups if opt is not None else []):
                    group["lr"] = rate
            if s.algorithm == "ppo":
                ppo_update(network, optimizer, self.critic, self.critic_optimizer, episodes,
                           s.normalise, s.entropy_bonus)
            elif s.algorithm == "actor_critic":
                actor_critic_update(network, optimizer, self.critic, self.critic_optimizer,
                                    episodes, s.normalise, s.entropy_bonus)
            else:
                reinforce_update(network, optimizer, episodes, s.normalise, s.entropy_bonus)
            won = sum(ep.final_reward > 0 for ep in episodes) / len(episodes)
            margin = sum(ep.margin for ep in episodes) / len(episodes)
            self.update = update
            self.curve.append((update, won))
            self.curve_margin.append((update, margin))
            played = time.time()
            if update % s.eval_every == 0 or update == self.target:
                self._test(network)
                self._save_last(network, optimizer)   # (the curve was saved by the test)
                self.test_seconds.append(time.time() - played)
            self.update_seconds.append(played - began)
            self.last_update_done = time.time()   # this update is over (test included)

    def _remeasure_best(self, network: PolicyNetwork) -> None:
        """Continuing with test opponents the best version was never measured against
        (e.g. Specialists added): test the best version now against ALL of this
        session's opponents. Otherwise "best" would be judged only on the opponents both
        happen to share (better_than), and a version that beats Greedy a bit more but
        loses more to everyone else would become the best."""
        new = [k for k in self.settings.tests if k != START and k not in (self.best or {})]
        best_file = self.folder / f"{self.meta['id']}.pt"
        if not new or not self.best or not best_file.exists():
            return   # nothing new to measure (or no best yet: the first test sets it)
        best = copy.deepcopy(network)   # the same architecture...
        best.load_state_dict(torch.load(best_file))   # ...with the best version's weights
        seeds = list(range(TEST_SEED, TEST_SEED + self.settings.eval_games))  # same games
        self.testing = True
        try:
            both = {kind: self.games.test(best, kind, seeds,
                                          self.start_weights if kind == START else None)
                    for kind in self.settings.tests}
        finally:
            self.testing = False
        self.best = {kind: rate for kind, (rate, _) in both.items()}
        self.best_margins = {kind: margin for kind, (_, margin) in both.items()}
        self._save(None)   # (best_update stays: the same version, measured on more)

    def _test(self, network: PolicyNetwork) -> None:
        """Test the network's best play (no exploring) against both baselines; keep the
        network if it is the best version so far."""
        seeds = list(range(TEST_SEED, TEST_SEED + self.settings.eval_games))  # same games
        self.testing = True
        try:
            both = {kind: self.games.test(network, kind, seeds,                # every time
                                         self.start_weights if kind == START else None)
                    for kind in self.settings.tests}
        finally:
            self.testing = False
        result = {kind: rate for kind, (rate, _) in both.items()}
        margins = {kind: margin for kind, (_, margin) in both.items()}
        self.margins.append((self.update, margins))
        self.tests.append((self.update, result))
        split = getattr(self.games, "last_split", None) if SPECIALISTS in both else None
        if split:   # (kept apart from the tests: "best" is judged on the tests only)
            self.specialist_tests.append((self.update, {i: r for i, (r, _) in split.items()}))
            self.specialist_margins.append((self.update, {i: m for i, (_, m) in split.items()}))
        if better_than(result, self.best):
            self.best, self.best_update, self.best_margins = result, self.update, margins
            self._save(network)
        else:   # the curve and tests on disk after every test, to follow a run (or
            self._save(None)   # lose at most one test's worth if the game closes)

    # --- saving -------------------------------------------------------------------------

    def _session(self, first_update: int) -> dict:
        """What one session used: the settings, its first update and (general AIs) the
        conditions its games were dealt from."""
        session = dict(asdict(self.settings), first_update=first_update)
        if self.universal:
            session["pool"] = [list(c) for c in self.pool]
        return session

    def _new_meta(self, env: OrigamiEnv) -> dict:
        number = next_number(self.folder)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        if self.universal:   # a general AI: it plays any conditions
            where_from = {"variant": UNIVERSAL_VARIANT, "universal": True,
                          "players": max(p for _, p in self.pool), "characters": [],
                          "sessions": [self._session(1)]}
        else:
            where_from = asdict(self.conditions)
        return {
            "id": f"{stamp}-{number}", "name": f"AI {number}", "created": stamp,
            **where_from, "settings": asdict(self.settings),
            "obs_size": env.observer.size, "n_actions": len(env.table),
        }

    def _save(self, network: PolicyNetwork | None) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        meta = self.meta
        meta.update(best=self.best, best_update=self.best_update, updates_done=self.update,
                    curve=self.curve, tests=self.tests,
                    seconds=round(self.earlier_seconds + self.elapsed),
                    curve_margin=self.curve_margin, margins=self.margins,
                    best_margins=self.best_margins, specialist_tests=self.specialist_tests,
                    specialist_margins=self.specialist_margins)
        meta.setdefault("evaluations", [])
        path = self.folder / f"{meta['id']}.json"
        if path.exists():  # keep a name or a re-test given in the Lab while training
            on_disk = json.loads(path.read_text())
            meta.update(name=on_disk["name"], evaluations=on_disk.get("evaluations", []))
        if network is not None:
            torch.save(network.state_dict(), self.folder / f"{meta['id']}.pt")
        _write_whole(path, json.dumps(meta, indent=1))


def _write_whole(path: Path, text: str) -> None:
    """Write a file in one go (a new file, then swapped in), so the Lab, reading the saved
    AIs many times a second, never reads half a file. Windows refuses the swap while
    the file is being read: then try again a moment later."""
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text)
    for attempt in range(20):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    path.write_text(text)   # (still refused: write it in place, as before)
    temp.unlink(missing_ok=True)


# --- The catalogue of saved AIs ---------------------------------------------------------


def better_than(result: dict, best: dict | None) -> bool:
    """Is this test result a new best version? The win rates are added up over the
    opponents both have in common (the tests may change when an AI is continued), not
    counting START (each session's start is a different AI) unless it is the only one.
    Nothing in common: a new set of tests, so this is the first best of it."""
    if not best:
        return True
    common = [k for k in result if k in best and k != START]
    if not common and set(result) <= {START}:
        common = [k for k in result if k in best]
    if not common:
        return True
    return sum(result[k] for k in common) > sum(best[k] for k in common)


def clone_model(meta: dict, name: str | None = None, folder: Path | None = None) -> dict:
    """A copy of a saved AI under a new id and number: the same network (best and last
    version), optimizer memory, critic and history, so each can be continued its own way.
    Returns the copy's description."""
    import shutil
    folder = where(folder)
    source = json.loads((folder / f"{meta['id']}.json").read_text())
    number = next_number(folder)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    new_id = f"{stamp}-{number}"
    for suffix in (".pt", ".last.pt"):
        if (folder / f"{meta['id']}{suffix}").exists():
            shutil.copyfile(folder / f"{meta['id']}{suffix}", folder / f"{new_id}{suffix}")
    name = " ".join((name or f"AI {number}").split())[:MAX_NAME]
    source.update(id=new_id, created=stamp, name=name, cloned_from=meta["id"])
    (folder / f"{new_id}.json").write_text(json.dumps(source, indent=1))
    return source


def next_number(folder: Path | None = None) -> int:
    """The number of a new AI: one more than the highest so far (ids end in "-<number>"),
    so that deleting an AI never makes two with the same number."""
    numbers = [len(list_models(folder))]
    for meta in list_models(folder):
        tail = str(meta.get("id", "")).rsplit("-", 1)[-1]
        if tail.isdigit():
            numbers.append(int(tail))
    return max(numbers) + 1


def where(folder: Path | None) -> Path:
    """The folder to use: the one given, or MODELS (read now, so tests can change it)."""
    return folder if folder is not None else MODELS


_READ: dict = {}   # path of a saved AI's .json -> ((modified time, size), its contents)


def _read(path: str, stat) -> dict:
    """A saved AI's .json, parsed again only if it changed since the last read."""
    stamp = (stat.st_mtime_ns, stat.st_size)
    known = _READ.get(path)
    if known is None or known[0] != stamp:
        with open(path, encoding="utf-8") as file:
            known = _READ[path] = (stamp, json.load(file))
    return known[1]


def list_models(folder: Path | None = None) -> list[dict]:
    """The description of every saved AI, oldest first. A file is read again only when
    it has changed (the Lab asks for names many times per frame: reading every file
    each time made it laggy). Each call gets its own copies, safe to change."""
    folder = where(folder)
    if not folder.exists():
        return []
    entries = {entry.name: entry for entry in os.scandir(folder)}
    models = []
    for name in sorted(n for n in entries if n.endswith(".json")):
        entry = entries[name]
        meta = _read(entry.path, entry.stat())
        if f"{meta['id']}.pt" in entries:
            models.append(dict(meta))
    return models


def matching_models(conditions: Conditions, folder: Path | None = None) -> list[dict]:
    """The saved AIs that were trained for exactly these conditions."""
    return [meta for meta in list_models(folder) if conditions.matches(meta)]


def find_model(model_id: str, folder: Path | None = None) -> dict | None:
    """A saved AI by its id (its own file, normally <id>.json), or None."""
    folder = where(folder)
    path = folder / f"{model_id}.json"
    try:
        meta = _read(str(path), os.stat(path))
        if meta.get("id") == model_id and (folder / f"{model_id}.pt").exists():
            return dict(meta)
    except (FileNotFoundError, ValueError):
        pass
    return next((m for m in list_models(folder) if m["id"] == model_id), None)


def architecture(meta: dict) -> tuple:
    """A saved AI's hidden layers (the AIs made before this was a setting: the default)."""
    return normalize(meta["settings"].get("network", DEFAULT_HIDDEN))


def remembers(meta: dict) -> bool:
    """Does this saved AI use the memory of seen cards? (Older AIs: no.)"""
    return bool(meta["settings"].get("memory", False))


def load_agent(meta: dict, folder: Path | None = None) -> PolicyAgent:
    """The saved AI as a player that always picks its favourite move. It brings the
    observer it was trained with (with or without the memory of seen cards)."""
    from origami_rl.env.observation import Observer
    network = PolicyNetwork(meta["obs_size"], meta["n_actions"], architecture(meta))
    network.load_state_dict(torch.load(where(folder) / f"{meta['id']}.pt"))
    network.eval()  # playing for real: Dropout (if any) switched off
    universal = is_universal(meta)
    observer = Observer(meta["variant"], meta["players"], memory=remembers(meta),
                        universal=universal)
    table = ActionTable(UNIVERSAL_VARIANT if universal else meta["variant"])  # its own menu
    return PolicyAgent(network, explore=False, observer=observer, table=table)


def evaluate_model(meta: dict, games: int = 200, folder: Path | None = None,
                   workers: int | None = None, kinds=None, progress=None,
                   conditions: "Conditions | None" = None) -> dict:
    """Test a saved AI (it does NOT learn): `games` games against each opponent in
    `kinds` (random, greedy, "ai:<id>"; None = the opponents of its training tests).
    The result is added to its description, so the Lab can show it.
    progress: called after each small batch of games with the results so far,
    {kind: (win rate, average margin, games played)}, so a chart can grow live."""
    network = load_agent(meta, folder).network
    universal = is_universal(meta)
    if conditions is None:  # a general AI is tested on the conditions given (the Lab's)
        if universal:
            raise ValueError("a general AI is tested on chosen conditions")
        conditions = Conditions(meta["variant"], meta["players"],
                                tuple(meta.get("characters", ())))
    if kinds is None:  # its training's test opponents (minus any AI deleted since then)
        kinds = [k for k in meta["settings"].get("tests", BASELINES)
                 if k not in (START, SPECIALISTS)
                 and (not k.startswith("ai:") or find_model(k[3:], folder))]
    for kind in kinds:  # a missing or mismatched AI: stop now, with a message
        test_opponent(kind, conditions, where(folder))
    pool = GamePool(conditions, "random", 0.0, where(folder), meta["obs_size"],
                    meta["n_actions"], workers, architecture(meta), remembers(meta),
                    pool=pool_of(conditions) if universal else None, universal=universal)
    try:
        seeds = list(range(RETEST_SEED, RETEST_SEED + games))  # new games, not the training's
        kinds = list(kinds or BASELINES)
        batch = max(8, pool.workers * 4)       # small batches: the results grow as they come
        totals = {kind: [0.0, 0.0, 0] for kind in kinds}  # wins, margin sum, games
        for start in range(0, games, batch):
            part = seeds[start:start + batch]  # the same games for every opponent
            for kind in kinds:
                rate, margin = pool.test(network, kind, part)
                total = totals[kind]
                total[0] += rate * len(part)
                total[1] += margin * len(part)
                total[2] += len(part)
                if progress is not None:
                    progress({k: (w / n, m / n, n) for k, (w, m, n) in totals.items() if n})
        both = {kind: (w / n, m / n) for kind, (w, m, n) in totals.items()}
    finally:
        pool.close()
    result = {kind: rate for kind, (rate, _) in both.items()}
    margins = {kind: margin for kind, (_, margin) in both.items()}
    entry = {"games": games, **result, "margins": margins}
    if universal:   # which conditions it was tested on
        entry["conditions"] = [conditions.variant, conditions.players]
    meta.setdefault("evaluations", []).append(entry)
    _update_file(meta["id"], folder, evaluations=meta["evaluations"])
    return result


MAX_NAME = 24  # characters


def rename_model(meta: dict, name: str, folder: Path | None = None) -> str:
    """Give a saved AI a new name (an empty name keeps the old one). Returns the name."""
    name = " ".join(name.split())[:MAX_NAME]   # no extra spaces, not too long
    if name:
        meta["name"] = name
        _update_file(meta["id"], folder, name=name)
    return meta["name"]


def _update_file(model_id: str, folder: Path | None, **changes) -> None:
    """Change some fields of a saved AI's .json, reading the file first: so a rename and
    a re-test happening at the same time do not undo each other."""
    path = where(folder) / f"{model_id}.json"
    if not path.exists():
        return
    meta = json.loads(path.read_text())
    meta.update(changes)
    path.write_text(json.dumps(meta, indent=1))


def delete_model(meta: dict, folder: Path | None = None) -> None:
    for suffix in (".pt", ".last.pt", ".json"):
        (where(folder) / f"{meta['id']}{suffix}").unlink(missing_ok=True)


# --- A series: one training for every combination of conditions ------------------------


def family_deck(families, copies=1) -> str:
    """The deck name for these families (the same name the start screen gives it, so the
    AIs show up under those conditions). copies: the same number for every family (2),
    or one per family ({"sea": 2, "farm": 1})."""
    count = copies if isinstance(copies, dict) else {k: copies for k in families}
    families = [k for k in FAMILY_KEYS if k in families]   # always in the usual order
    if families == ["sea"]:
        return f"sea_x{count['sea']}"
    return "families:" + ",".join(f"{k}={count[k]}" for k in families)


def family_sets(families: int, max_copies: int = 1, pool=None, repeat: bool = False) -> list[dict]:
    """Every deck of exactly `families` different families, each family 1 .. max_copies
    times. pool: the families to choose from (None = all of them).
    itertools.product([1, 2], repeat=2) -> (1,1), (1,2), (2,1), (2,2): every way
    to give each of the 2 families 1 or 2 copies.
    2 families, up to 2 copies: 36 pairs x 4 = 144 decks.

    repeat=True: `families` is how many family decks are put together, and the same
    family may come more than once (at most max_copies times): 2 out of {Sea, Farm} ->
    Sea+Sea (= Sea x2), Sea+Farm, Farm+Farm.
    itertools.combinations_with_replacement(["a","b"], 2) -> ("a","a"), ("a","b"), ("b","b")."""
    ordered = _in_order(FAMILY_KEYS, pool)
    if repeat:
        decks = []
        for chosen in itertools.combinations_with_replacement(ordered, families):
            copies = {k: chosen.count(k) for k in dict.fromkeys(chosen)}   # {"sea": 2}
            if max(copies.values()) <= max_copies:
                decks.append(copies)
        return decks
    return [dict(zip(fams, copies))
            for fams in itertools.combinations(ordered, families)
            for copies in itertools.product(range(1, max_copies + 1), repeat=families)]


def playable(variant: str, players: int) -> bool:
    """Is the deck big enough for that many players? (new_game refuses it otherwise)"""
    try:
        new_game(0, variant, players)
        return True
    except ValueError:
        return False


def _in_order(every: list, pool) -> list:
    """The items of `pool` in the usual order of `every` (pool None = all of them)."""
    return list(every) if pool is None else [x for x in every if x in pool]


def series_conditions(families: int, characters: int, players, max_copies: int = 1,
                      skip: int = 0, skip_families: int = 0, skip_characters: int = 0,
                      seed: int = 0, trained=frozenset(), family_pool=None,
                      character_pool=None, objectives: bool = False, objective_pool=None,
                      repeat: bool = False):
    """Every combination: each set of exactly `families` families (each 1 .. max_copies
    copies, see family_sets; repeat: the same family may come more than once),
    each set of exactly `characters` Character pairs, each number of players in `players`.
    family_pool / character_pool: the families / Characters the sets are chosen from
    (None = all of them): 2 families out of {Sea, Sky, Farm} -> 3 sets.
    objectives: every game with the Objectives expansion (the deck names end in "+obj");
    objective_pool: which Objectives may come out (None = all 10: "+obj:0,3,7" for some).
    Returns (the conditions to train, how many were skipped because the deck is too small).

    itertools.combinations(["a","b","c"], 2) -> ("a","b"), ("a","c"), ("b","c"): every
    choice of 2, without caring about order (like choosing a team, not a ranking).

    Skipping at random (percentages, applied in this order):
      skip_families   - leave out that % of the family sets (the others keep EVERY
                        Character set);
      skip_characters - leave out that % of the Character sets (the others go with
                        EVERY family set kept);
      skip            - then leave out that % of the combinations still left.
    trained: conditions that already have a saved AI. A series makes the FIRST AI of
    each conditions (more training is done one AI at a time), so they are left out
    (before the last skip)."""
    decks = family_sets(families, max_copies, family_pool, repeat)
    character_sets = list(itertools.combinations(_in_order(CHARACTER_NAMES, character_pool),
                                                 characters))
    decks = skip_some(decks, skip_families, seed)
    character_sets = skip_some(character_sets, skip_characters, seed + 1)
    found, skipped = [], 0
    for copies in decks:
        deck = family_deck(list(copies), copies)
        # (checked once per deck: Characters only add cards, so they never make it too small)
        big_enough = {n: playable(deck, n) for n in players}
        for chars in character_sets:
            variant = deck + ("+chars:" + ",".join(chars) if chars else "")
            if objectives:
                variant += objectives_suffix(range(10) if objective_pool is None
                                             else objective_pool)
            for n in sorted(players):
                if big_enough[n]:
                    found.append(Conditions(variant, n, tuple(sorted(chars))))
                else:
                    skipped += 1
    found = [c for c in found if c not in trained]
    return skip_some(found, skip, seed + 2), skipped


def trained_conditions(folder: Path | None = None) -> frozenset:
    """The conditions that already have at least one saved AI."""
    return frozenset(Conditions(m["variant"], m["players"], tuple(m.get("characters", ())))
                     for m in list_models(folder) if not is_universal(m))


def skip_some(found: list, percent: int, seed: int = 0) -> list:
    """Leave out `percent`% of the combinations, chosen at random (the same ones for the
    same seed), keeping the others in their order. 30% of 840 -> 588 are kept."""
    keep = len(found) - round(len(found) * percent / 100)
    keep = max(keep, min(1, len(found)))  # never all of them: at least one stays
    chosen = sorted(random.Random(seed).sample(range(len(found)), keep))
    return [found[i] for i in chosen]


def count_series(families: int, characters: int, players, max_copies: int = 1,
                 family_pool=None, character_pool=None, objectives: bool = False,
                 objective_pool=None, repeat: bool = False) -> int:
    """How many combinations, before checking the deck sizes (instant, for the screen).
    (The Objectives switch does not change how many.)"""
    from math import comb  # comb(9, 2) = 36: the ways to choose 2 things out of 9
    n_families = len(_in_order(FAMILY_KEYS, family_pool))
    n_characters = len(_in_order(CHARACTER_NAMES, character_pool))
    if repeat:   # (few enough to count one by one)
        return (len(family_sets(families, max_copies, family_pool, repeat=True))
                * comb(n_characters, characters) * len(players))
    return (comb(n_families, families) * max_copies ** families   # copies: k per family
            * comb(n_characters, characters) * len(players))


def series_settings(settings: Settings) -> Settings:
    """A saved AI only plays its own conditions, so in a series (many conditions) the
    practice and test opponents can only be Random, Greedy or Itself."""
    practice = "random" if settings.practice.startswith("ai:") else settings.practice
    tests = tuple(k for k in settings.tests
                  if not k.startswith("ai:") and k not in (START, SPECIALISTS)) or BASELINES
    return replace(settings, practice=practice, tests=tests)


def next_series_number(folder: Path | None = None) -> int:
    return 1 + max((m.get("series", {}).get("number", 0) for m in list_models(folder)),
                   default=0)


class TrainingSeries:
    """Many trainings, one after the other: one new AI for each conditions in the list,
    all with the same settings. Works in the background like TrainingRun; `run` is the
    training going on now (the Lab shows it like a normal one)."""

    def __init__(self, conditions: list, settings: Settings, folder: Path | None = None,
                 workers: int | None = None):
        self.conditions = list(conditions)
        self.settings = series_settings(settings)
        self.folder, self.workers = folder, workers
        self.number = next_series_number(folder)  # "Series 3": the third one ever
        self.index = 0                 # which training is going on (0 = the first)
        self.run: TrainingRun | None = None
        self.saved: list[dict] = []    # the AIs made so far
        self.failed = 0                # trainings that stopped with an error
        self.already = 0               # skipped: an AI for them appeared meanwhile
        self.status = "waiting"        # "running", "stopping", "done", "stopped"
        self.started = 0.0
        self.ended = 0.0           # when it finished (0: not yet)
        self._stop = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self.go, daemon=True).start()

    def stop(self) -> None:
        """Stop the training going on (it keeps what it learned) and skip the rest."""
        self._stop.set()
        if self.status == "running":
            self.status = "stopping"
        if self.run is not None:
            self.run.stop()

    @property
    def active(self) -> bool:
        return self.status in ("waiting", "running", "stopping")

    @property
    def elapsed(self) -> float:
        """Seconds from the start to now, or to the end once it is over (the clock stops)."""
        if not self.started:
            return 0.0
        return (self.ended or time.time()) - self.started

    def go(self) -> None:
        self.status, self.started = "running", time.time()
        for i, conditions in enumerate(self.conditions):
            if self._stop.is_set():
                break
            self.index = i
            if matching_models(conditions, self.folder):  # trained meanwhile: skip it
                self.already += 1
                continue
            self.run = TrainingRun(conditions, self.settings, self.folder, self.workers)
            self.run.run()                       # (in this thread: one after the other)
            if self.run.meta is None:            # nothing saved: an error at the start
                self.failed += 1
                continue
            meta = self.run.meta
            meta["series"] = {"number": self.number, "index": i + 1,
                              "of": len(self.conditions)}
            _update_file(meta["id"], self.folder, series=meta["series"])
            rename_model(meta, f"Series {self.number} #{i + 1}", self.folder)
            self.saved.append(meta)
        self.ended = time.time()
        self.status = "stopped" if self._stop.is_set() else "done"
