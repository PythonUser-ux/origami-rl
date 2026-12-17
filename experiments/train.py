"""Train an AI from the command line (the same code as the game window's Lab).

Run from the project folder:
    python -m experiments.train                          (3 x Sea deck, 2 players)
    python -m experiments.train razza_only
    python -m experiments.train families:sea=1,farm=1,sky=1 --players 3 --updates 200

The AI is saved in models/lab/ with its conditions, so the game window offers it
as an opponent whenever you pick the same deck and number of players.
"""

import argparse
import time

from origami_rl.engine.cards import DECK_HELP
from origami_rl.training.lab import Conditions, Settings, TrainingRun


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an Origami AI.")
    parser.add_argument("variant", nargs="?", default="sea_x3", help=DECK_HELP)
    parser.add_argument("--players", type=int, default=2)
    defaults = Settings()
    for name, value in vars(defaults).items():  # one option per setting: --updates, ...
        if isinstance(value, bool):             # a switch: --memory turns it on
            parser.add_argument(f"--{name}", action="store_true", default=value)
        elif isinstance(value, tuple):          # a list: --tests random,greedy,ai:<id>
            kind = int if value and isinstance(value[0], int) else str  # --network 256,256
            parser.add_argument(f"--{name}", default=value,
                                type=lambda v, k=kind: tuple(k(x) for x in v.split(",")))
        else:
            parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    args = vars(parser.parse_args())
    conditions = Conditions.of(args.pop("variant"), args.pop("players"))
    run = TrainingRun(conditions, Settings(**args))
    run.start()
    shown = 0
    while run.active:
        time.sleep(1)
        for update, result in run.tests[shown:]:
            scores = "   ".join(f"vs {kind} {rate:6.1%}" for kind, rate in result.items())
            print(f"update {update:4}   {scores}   ({run.elapsed:.0f} s)")
        shown = len(run.tests)
    print(run.status, "- best:", run.best, "at update", run.best_update,
          "- saved as", run.meta["name"] if run.meta else "nothing")


if __name__ == "__main__":
    main()
