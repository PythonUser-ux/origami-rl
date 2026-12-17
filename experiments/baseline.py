"""Baselines: how well do the simple agents do against each other?

These are the numbers a trained agent has to beat.
Run from the project folder:
    python -m experiments.baseline                 (3 x Sea deck)
    python -m experiments.baseline razza_only      (the old Razza-only deck)
"""

import sys

from origami_rl.agents.greedy_agent import GreedyAgent
from origami_rl.agents.random_agent import RandomAgent
from origami_rl.env.origami_env import OrigamiEnv
from origami_rl.evaluate import evaluate

VARIANT = sys.argv[1] if len(sys.argv) > 1 else "sea_x3"
N_GAMES = 1000

PLAYERS = {"random": lambda: RandomAgent(), "greedy": lambda: GreedyAgent(VARIANT)}

print(f"deck: {VARIANT}, {N_GAMES} games per pairing")
print(f"{'agent':>8} vs {'opponent':<8}  wins  losses  draws  truncated  win rate")
for agent_name, make_agent in PLAYERS.items():
    for opp_name, make_opp in PLAYERS.items():
        env = OrigamiEnv(VARIANT, opponent=make_opp())
        r = evaluate(make_agent(), env, n_games=N_GAMES, seed=0)
        print(f"{agent_name:>8} vs {opp_name:<8} {r['wins']:5} {r['losses']:7} "
              f"{r['draws']:6} {r['truncated']:10}  {r['win_rate']:7.1%}")
