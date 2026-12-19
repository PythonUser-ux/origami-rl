"""Play many games at the same time, one group of games per processor core.

Why: almost all the training time is spent PLAYING games (the rules engine is plain
Python), and Python runs one line at a time per process. A computer with 4 cores can
run 4 processes at once, so 4 "workers" play 4 groups of games at the same time.

How (in TypeScript terms: like worker threads + Promise.all):
    - GamePool starts the workers once, at the beginning of a training.
    - Each time games are needed, it sends every worker a copy of the network's
      weights (the learned numbers) and a list of game seeds.
    - Every worker plays its games and sends back the records (or the results).
    - The learning step itself stays in the main program, as before.

Every game has its OWN seed (its own dice). So the result does not depend on how
many workers there are, or which worker plays which game: 1 core or 32 cores give
exactly the same training.
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from origami_rl.agents.policy import DEFAULT_HIDDEN, PolicyNetwork
from origami_rl.agents.policy_agent import PolicyAgent
from origami_rl.env.origami_env import OrigamiEnv
from origami_rl.evaluate import evaluate
from origami_rl.training.experience import Episode, play_episode


def default_workers() -> int:
    """How many workers to use: one per physical core (Windows counts each core twice,
    "logical processors"). ORIGAMI_WORKERS=1 forces a single process (used by tests)."""
    forced = os.environ.get("ORIGAMI_WORKERS")
    if forced:
        return max(1, int(forced))
    return max(1, (os.cpu_count() or 2) // 2)


def game_seed(run_seed: int, update: int, game: int) -> int:
    """The seed of one practice game: different for every (run, update, game)."""
    return int(np.random.SeedSequence([run_seed, update, game]).generate_state(1)[0])


class Worker:
    """Everything one process needs to play games. Built once per process."""

    def __init__(self, conditions, practice: str, margin_bonus: float, folder, obs_size: int,
                 n_actions: int, hidden=DEFAULT_HIDDEN, memory: bool = False, pool=None,
                 universal: bool = False, counter=None):
        """pool, universal: a general AI (see OrigamiEnv): its games are dealt from
        `pool`, [(deck name, players), ...]. counter: a number shared by all the workers,
        +1 after every practice game (the Lab shows "games m/512" with it)."""
        self.counter = counter
        from origami_rl.training.lab import make_baseline  # (lab imports this module)
        torch.set_num_threads(1)  # one core each: the workers already use all of them
        self.conditions, self.folder, self.memory = conditions, folder, memory
        self.pool, self.universal = pool, universal
        self.sizes = (obs_size, n_actions, hidden)
        self.network = PolicyNetwork(obs_size, n_actions, hidden)  # same architecture
        self.network.eval()  # the workers only play: Dropout (if any) is for learning
        self.learner = PolicyAgent(self.network, explore=True)     # practice: explores
        self.best_play = PolicyAgent(self.network, explore=False)  # tests: favourite move
        self.practice_env = OrigamiEnv(conditions.variant,
                                       opponent=make_baseline(practice, conditions.variant),
                                       margin_bonus=margin_bonus,
                                       num_players=conditions.players, memory=memory,
                                       universal=universal, pool=pool)
        if practice == "self":  # self-play: this worker's copy of the network everywhere
            self._set_opponents(self.practice_env, PolicyAgent(self.network, explore=True))
        elif practice.startswith("ai:"):
            from origami_rl.training.lab import practice_opponent
            self._set_opponents(self.practice_env,
                                practice_opponent(practice, conditions, folder))
        self.opponents = dict(self.practice_env.opponents)   # the practice opponent(s)
        self.league_players = {}   # practice "league": its fixed members, made when needed
        self.past: list[PolicyAgent] = []   # earlier versions of the AI (Lab: Past versions)
        self.test_envs: dict[str, OrigamiEnv] = {}

    @staticmethod
    def _set_opponents(env: OrigamiEnv, agent) -> None:
        env.opponents = {seat: agent for seat in env.opponents}
        env.opponent = env.opponents[1]

    def _league_player(self, code):
        """A league member: "self" (this network, as it is now), "greedy", "random", or a
        number: that snapshot (self.past)."""
        if isinstance(code, int):
            return self.past[code]
        if code not in self.league_players:
            from origami_rl.training.lab import make_baseline
            self.league_players[code] = (PolicyAgent(self.network, explore=True)
                                         if code == "self" else
                                         make_baseline(code, self.conditions.variant))
        return self.league_players[code]

    def practice(self, weights, seeds: list[int], past: list | None = None,
                 picks: dict | None = None) -> list[Episode]:
        """Play one practice game per seed; return the records. `past`: the weights of
        earlier versions of the AI. With some, each game's opponents are, by its seed,
        the practice opponent or one of those versions (all equally often).
        picks: a league (lab.League) chose each game's opponent: {seed: member}."""
        self.network.load_state_dict(weights)
        past = past or []
        while len(self.past) < len(past):
            network = PolicyNetwork(*self.sizes)
            network.eval()
            self.past.append(PolicyAgent(network, explore=True))
        for agent, old in zip(self.past, past):
            agent.network.load_state_dict(old)
        episodes = []
        for seed in seeds:
            if picks is not None:   # a league: the opponent chosen for this game
                self._set_opponents(self.practice_env, self._league_player(picks[seed]))
            elif past:   # (without, the table stays exactly as it was set up)
                pick = seed % (len(past) + 1)
                if pick == 0:
                    self.practice_env.opponents = dict(self.opponents)
                    self.practice_env.opponent = self.opponents[1]
                else:
                    self._set_opponents(self.practice_env, self.past[pick - 1])
            episodes.append(play_episode(self.practice_env, self.learner,
                                         np.random.default_rng(seed), seed=seed))
            if self.counter is not None:   # one more game played (several workers add
                with self.counter.get_lock():   # to it at once: the lock keeps it right)
                    self.counter.value += 1
        return episodes

    def test(self, weights, kind: str, seeds: list[int], opponent=None) -> tuple[int, int]:
        """Play one test game per seed against `kind`. `opponent`: for kind "start", the
        weights of the AI as it was at the start of the session.
        Returns (games won, total point margin over those games)."""
        from origami_rl.training.lab import (
            SPECIALISTS, START, find_model, is_universal, load_agent, test_opponent,
        )
        self.network.load_state_dict(weights)
        if kind == SPECIALISTS:
            return self._test_specialists(seeds)
        if kind not in self.test_envs:
            pool = self.pool
            if kind == START:   # its own network, frozen: plays its best moves
                network = PolicyNetwork(*self.sizes)
                network.eval()
                agent = self.start_agent = PolicyAgent(network, explore=False)
            elif self.universal and kind.startswith("ai:"):
                meta = find_model(kind[3:], self.folder)   # (checked before the start)
                agent = load_agent(meta, self.folder)
                if not is_universal(meta):   # an AI for one conditions: tested on those
                    pool = [(meta["variant"], meta["players"])]
            else:
                agent = test_opponent(kind, self.conditions, self.folder)
            self.test_envs[kind] = OrigamiEnv(
                self.conditions.variant, num_players=self.conditions.players,
                opponent=agent, memory=self.memory, universal=self.universal, pool=pool)
        if kind == START:
            self.start_agent.network.load_state_dict(opponent)
        env = self.test_envs[kind]
        wins = margin = 0
        for seed in seeds:
            wins += evaluate(self.best_play, env, 1, seed=seed)["wins"]
            margin += env.point_margin()    # the game just played, at its end
        return wins, margin


    def _test_specialists(self, seeds: list[int]) -> tuple[int, int, dict]:
        """A general AI against the specialists: each game (by its seed) is one of the
        pool's conditions that has a saved AI, played against that AI. Also each
        specialist's own share: {its id: [games, wins, total margin]}."""
        from origami_rl.training.lab import load_agent, specialists
        if not hasattr(self, "specialist_envs"):
            metas = specialists(self.pool or [], self.folder)
            self.specialist_ids = [meta["id"] for meta in metas]
            self.specialist_envs = [
                OrigamiEnv(meta["variant"], num_players=meta["players"],
                           opponent=load_agent(meta, self.folder), memory=self.memory,
                           universal=True)
                for meta in metas]
        wins = margin = 0
        each: dict = {}
        for seed in seeds:
            which = seed % len(self.specialist_envs)
            env = self.specialist_envs[which]
            won = evaluate(self.best_play, env, 1, seed=seed)["wins"]
            points = env.point_margin()
            wins += won
            margin += points
            games = each.setdefault(self.specialist_ids[which], [0, 0, 0.0])
            games[0] += 1
            games[1] += won
            games[2] += points
        return wins, margin, each


# Inside a worker process there is exactly one Worker, kept in this variable.
_worker: Worker | None = None


def _start_worker(*args) -> None:
    global _worker
    _worker = Worker(*args)


def _practice(weights, past, picks, seeds):
    return _worker.practice(weights, seeds, past, picks)


def _test(weights, kind, opponent, seeds):
    return _worker.test(weights, kind, seeds, opponent)


def _split(items: list, parts: int) -> list[list]:
    """[1..10] into 3 parts -> [[1,2,3,4], [5,6,7], [8,9,10]] (order kept)."""
    size, extra = divmod(len(items), parts)
    groups, start = [], 0
    for p in range(parts):
        end = start + size + (p < extra)
        if end > start:
            groups.append(items[start:end])
        start = end
    return groups


class GamePool:
    """The workers of one training (or one re-test). With workers=1 the games are
    played right here, in this process, with no extra processes at all."""

    def __init__(self, conditions, practice: str, margin_bonus: float, folder, obs_size: int,
                 n_actions: int, workers: int | None = None, hidden=DEFAULT_HIDDEN,
                 memory: bool = False, pool=None, universal: bool = False):
        self.workers = workers or default_workers()
        # practice games finished in the current update, counted by the workers themselves
        # (a number in memory that every process can see: multiprocessing.Value)
        self.counter = multiprocessing.Value("i", 0)
        args = (conditions, practice, margin_bonus, folder, obs_size, n_actions, tuple(hidden),
                memory, pool, universal, self.counter)
        if self.workers == 1:
            self.local, self.executor = Worker(*args), None
        else:
            self.local = None
            self.executor = ProcessPoolExecutor(self.workers, initializer=_start_worker,
                                                initargs=args)

    def _run(self, job, *args, seeds: list[int]) -> list:
        """Run `job` on every group of seeds at the same time; results in seed order."""
        if self.local is not None:
            if job is _practice:
                weights, past, picks = args
                return [self.local.practice(weights, seeds, past, picks)]
            weights, kind, opponent = args
            return [self.local.test(weights, kind, seeds, opponent)]
        futures = [self.executor.submit(job, *args, group)
                   for group in _split(list(seeds), self.workers)]
        return [future.result() for future in futures]

    def practice(self, network: PolicyNetwork, seeds: list[int],
                 past: list | None = None, picks: dict | None = None) -> list[Episode]:
        """picks: {seed: opponent} chosen by a league (every worker gets them all and
        looks up its own games' seeds)."""
        weights = network.state_dict()
        self.counter.value = 0   # a new update: no games played yet
        return [episode for group in self._run(_practice, weights, past or [], picks,
                                               seeds=seeds)
                for episode in group]

    def test(self, network: PolicyNetwork, kind: str, seeds: list[int],
             opponent=None) -> tuple[float, float]:
        """(share of games won, average point margin) against `kind`, one game per seed
        (`opponent`: the weights for kind "start")."""
        groups = self._run(_test, network.state_dict(), kind, opponent, seeds=seeds)
        wins = sum(group[0] for group in groups)
        margin = sum(group[1] for group in groups)
        # Specialists: each one's games apart too, {id: (share won, average margin)}
        each: dict = {}
        for group in groups:
            for model_id, (n, w, m) in (group[2] if len(group) > 2 else {}).items():
                total = each.setdefault(model_id, [0, 0, 0.0])
                total[0] += n
                total[1] += w
                total[2] += m
        if each:   # (only the Specialists test sets it: the other tests leave it alone)
            self.last_split = {i: (w / n, m / n) for i, (n, w, m) in each.items() if n}
        return wins / len(seeds), margin / len(seeds)

    @property
    def games_done(self) -> int:
        """Practice games of the current update finished so far (all workers)."""
        return self.counter.value

    def win_rate(self, network: PolicyNetwork, kind: str, seeds: list[int]) -> float:
        return self.test(network, kind, seeds)[0]

    def abort(self) -> None:
        """Stop: end the workers now, in the middle of their games (whoever is waiting
        for those games gets an error). With no extra processes there is nothing to cut."""
        executor, self.executor = self.executor, None
        if executor is None:
            return
        for process in list(getattr(executor, "_processes", {}).values()):
            process.terminate()
        executor.shutdown(wait=False, cancel_futures=True)

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None
