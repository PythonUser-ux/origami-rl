# Origami RL

Teaching neural networks to play a real card game with reinforcement learning, and
playing against them online.

This is an **unofficial fan project** built on the rules of the card game *Origami*
(designed by Christian Giove, published by dV Giochi). It is not affiliated with or
endorsed by them. **No card art, rulebook text or other published material is
included in this repository**: the game window draws plain placeholder cards.

## What is in it

| Part | What it does |
|---|---|
| `origami_rl/engine/` | The whole game as code: every card effect of the base game and the *Legends* families, the Characters, the Objectives, hidden information, 2–6 players. No AI in here. |
| `origami_rl/env/` | A [Gymnasium](https://gymnasium.farama.org/) environment: observations, the action menu, legal-move masks, rewards. Includes a **universal layout** (2,833 inputs, 757 actions) that lets one network play any deck and player count. |
| `origami_rl/agents/` | Players: random, a hand-written greedy heuristic, and neural-network policies. |
| `origami_rl/training/` | Training: REINFORCE, actor-critic and PPO; self-play against past versions; parallel game workers; the Lab's runs, tests and saved models. |
| `origami_rl/gui*.py` | A pygame window to play against the AIs, and **the Lab**: train, test and compare AIs, with learning curves (see `docs/LAB.md`). |
| `web/src/engine/` | The engine again, in TypeScript, for the browser and the server. It plays **move-for-move identically** to the Python engine on 139 recorded games (`web/test/parity.test.ts`); the trained networks run in it too (`network.test.ts`). |
| `web/src/server/` | Online rooms: the game runs on the server, so no browser ever receives another player's hand. Seats can be filled by trained AIs. Also a one-click private game against the best AI. |
| `web/src/client/` | The phone-first web client. |
| `tests/` | 262 Python tests (rules, environment, training, the Lab, the windows). |

## Results

The strongest AI so far (a 256-128 network trained with PPO, an entropy bonus,
normalised advantages and self-play against its past versions) beats the previous
best AI **about 76% of the time** over its last ten tests (peak 80.5%, 200 games per
test), in 2-player games with the Exotic and Polar families and the Ninja and
Merchant Characters. It reached that after 1,204 updates of 128 games each.

A "general" AI trained on 36 deck/player combinations at once went from 14% to 72%
wins against the greedy heuristic in 60 updates, with one network for all of them.

## Running it

Python 3.11+:

```sh
python -m venv .venv
.venv/Scripts/activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest -q                     # the tests
python -m origami_rl.gui      # the game window; "Lab" trains and studies AIs
```

The web part needs Node 22+ with `typescript`, `tsx` and `@types/node`: it is
type-checked with `npx tsc -p web/tsconfig.json` and tested with
`npx tsx --test web/test/*.test.ts`. Export trained AIs for it with
`python -m origami_rl.export_web`. The hosting code (AWS Lambda, DynamoDB,
CloudFront) lives in a separate private repository.

## How it is built

- **Two engines, one behaviour.** Python is where the AIs learn; TypeScript is where
  people play. `web/test/make_traces.py` records Python games move by move and the
  TypeScript tests replay them, so the two can never drift apart silently.
- **Reproducible training.** Every game is seeded: the same settings give the same AI.
- **Measured, not guessed.** Each training run tests the AI every few updates against
  fixed opponents (random, greedy, earlier AIs, itself at the start, the specialists
  of each condition) on the same games each time, so the learning curves are
  comparable.
