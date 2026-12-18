"""Export the saved Lab AIs for the web version (anki/origami/web).

The web server cannot run PyTorch, so each AI's numbers are written as plain float32
(<id>.bin) plus a description of its layers. index.json lists every AI with what the
online lobby needs: name, conditions, results. `check.json` keeps a few observations
and the scores PyTorch gives them, so the TypeScript copy of the network can be tested.

    PYTHONPATH=. .venv/Scripts/python -m origami_rl.export_web [output folder]

Without a folder it writes to web/ais next to origami_rl (anki/origami/web/ais once this
project lives inside anki). Then `npm run deploy` in anki uploads them (privately).
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from origami_rl.agents.policy import layer_kind
from origami_rl.engine.rules import apply_action, legal_actions, start_tracking
from origami_rl.engine.state import new_game
from origami_rl.training.lab import (
    architecture, is_universal, list_models, load_agent, remembers, trained_on,
)


def export(meta: dict, out: Path) -> dict:
    agent = load_agent(meta)
    numbers, layers, offset = [], [], 0
    for module, spec in zip(agent.network.layers, list(architecture(meta)) + ["dense:out"]):
        kind = layer_kind(spec)
        if kind == "dense":
            w = module.weight.detach().numpy().astype(np.float32)   # [out, in]
            b = module.bias.detach().numpy().astype(np.float32)
            layers.append({"type": "dense", "in": w.shape[1], "out": w.shape[0], "offset": offset})
            numbers += [w.ravel(), b]
            offset += w.size + b.size
        elif kind == "layernorm":
            w = module.weight.detach().numpy().astype(np.float32)
            b = module.bias.detach().numpy().astype(np.float32)
            layers.append({"type": "layernorm", "size": w.size, "offset": offset})
            numbers += [w, b]
            offset += 2 * w.size
        else:
            layers.append({"type": kind})
    np.concatenate(numbers).astype("<f4").tofile(out / f"{meta['id']}.bin")
    return {"id": meta["id"], "name": meta["name"], "variant": meta["variant"],
            "players": meta["players"], "characters": list(meta.get("characters", [])),
            "memory": remembers(meta), "obs_size": meta["obs_size"],
            "n_actions": meta["n_actions"], "layers": layers,
            "best": meta.get("best"), "updates": meta.get("updates_done", 0),
            # a general AI: it reads every game (UNIVERSAL_VARIANT layout), but is offered
            # only for the conditions it trained on: [[deck name, players], ...]
            "universal": is_universal(meta),
            "pool": [list(c) for c in trained_on(meta)] if is_universal(meta) else []}


def check_vectors(meta: dict, count: int = 3) -> list:
    """A few real observations and PyTorch's scores for them."""
    agent = load_agent(meta)
    variant, players = trained_on(meta)[0]   # (a general AI: one of the games it learned)
    state = new_game(7, variant, players)
    start_tracking(state)
    rng = random.Random(3)
    out = []
    for step in range(60):
        if state.game_over:
            break
        if step % 20 == 0:
            obs = agent.observer.observe(state, state.decider)
            with torch.no_grad():
                scores = agent.network.layers(torch.as_tensor(obs) / 10.0).numpy()
            out.append({"obs": obs.tolist(), "scores": scores.tolist()})
        apply_action(state, rng.choice(legal_actions(state)))
    return out[:count]


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "web" / "ais"
    out.mkdir(parents=True, exist_ok=True)
    index, checks = [], {}
    for meta in list_models():
        if not meta.get("updates_done"):
            continue  # never trained (a run stopped at once)
        index.append(export(meta, out))
        if len(checks) < 6 or architecture(meta) != ("dense:128", "relu", "dense:128", "relu"):
            checks[meta["id"]] = check_vectors(meta)
    (out / "index.json").write_text(json.dumps(index))
    (out / "check.json").write_text(json.dumps(checks))
    print(f"{len(index)} AIs exported to {out}")


if __name__ == "__main__":
    main()
