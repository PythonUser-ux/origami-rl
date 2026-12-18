"""Record Python games for the TypeScript parity test (web/test/parity.test.ts).

Each game: the deck, the players, the seed and, for every step, the action number
chosen plus fingerprints (sha1) of the legal action numbers and of the deciding
player's observation (with and without the memory of seen cards), then the same three
in the general layout (a general AI's menu and inputs, UNIVERSAL_VARIANT). The TypeScript
engine replays the same seeds and actions and must produce the same fingerprints.

Run from the origami project:  PYTHONPATH=. .venv/Scripts/python web/test/make_traces.py
"""

import hashlib
import json
import random
import sys
from pathlib import Path

from origami_rl.engine.rules import apply_action, score, start_tracking, winners
from origami_rl.engine.state import new_game
from origami_rl.env.actions import UNIVERSAL_VARIANT, ActionTable
from origami_rl.env.observation import Observer

ALL = "families:" + ",".join(f"{k}=1" for k in
                             ["sea", "farm", "sky", "savannah", "lawn", "dinosaurs", "exotic",
                              "legendary", "polar"])
CHARS = "+chars:Ninja,Attore,Geisha,Monaco,Lottatore di sumo,Nobile,Musicista,Pescatore,Samurai,Mercante"
DECKS = ["sea_x3", "sea_x1", "families:farm=1,sky=1,lawn=1", "families:savannah=1,exotic=1",
         "families:dinosaurs=1,legendary=1,polar=1", ALL, ALL + CHARS,
         "families:sea=1,polar=1+chars:Geisha,Pescatore,Mercante,Nobile",
         "custom:Pesciolino=6,Razza=4,Gatto=5",
         "families:sea=1,farm=1,sky=1+obj", "sea_x3+obj", ALL + CHARS + "+obj",
         "families:sea=1,farm=1,lawn=1+obj:1,4,7,8"]


def sha(values) -> str:
    return hashlib.sha1(",".join(str(int(round(v))) for v in values).encode()).hexdigest()[:16]


def trace(variant: str, players: int, seed: int) -> dict:
    state = new_game(seed, variant, players)
    start_tracking(state)
    table = ActionTable(variant)
    plain, memory = Observer(variant, players), Observer(variant, players, memory=True)
    # the general layout (a general AI at this table): its own menu and inputs
    general = ActionTable(UNIVERSAL_VARIANT)
    wide = Observer(variant, players, universal=True)
    wide_memory = Observer(variant, players, memory=True, universal=True)
    choose = random.Random(seed * 7 + 1)
    steps = []
    while not state.game_over and len(steps) < 3000:
        legal = sorted(table.encode(a) for a in __import__("origami_rl.engine.rules",
                                                           fromlist=["x"]).legal_actions(state))
        who = state.decider
        number = choose.choice(legal)
        general_legal = sorted(general.encode(table.decode(n)) for n in legal)
        steps.append([number, sha(legal), sha(plain.observe(state, who)),
                      sha(memory.observe(state, who)), sha(general_legal),
                      sha(wide.observe(state, who)), sha(wide_memory.observe(state, who))])
        apply_action(state, table.decode(number))
    return {"variant": variant, "players": players, "seed": seed, "steps": steps,
            "scores": [score(p, state) for p in state.players], "winners": winners(state),
            "over": state.game_over}


def main():
    games = []
    for i, variant in enumerate(DECKS):
        for players in (2, 3, 4, 6):
            for seed in range(3):
                try:
                    games.append(trace(variant, players, 1000 * i + 10 * players + seed))
                except ValueError:  # a deck too small for that many players
                    pass
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "web/test/traces.json")
    out.write_text(json.dumps(games))
    print(f"{len(games)} games, {sum(len(g['steps']) for g in games)} steps -> {out}")


if __name__ == "__main__":
    main()
