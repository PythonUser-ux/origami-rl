# The Lab: a guide to RL experiments

The Lab is the "Lab" button on the game window's start screen. It is where you
**train AIs and study how they learn**. Everything it does is in
`origami_rl/training/lab.py`; the screen is `origami_rl/gui_lab.py`.

Start the game window with:  `.venv\Scripts\python.exe -m origami_rl.gui`

## 1. Conditions: which game the AI learns

An AI only learns ONE game: the deck (which families, how many copies, single-card
changes), the number of players, and the Character pairs. These are the
**conditions**. When the Lab opens it takes the start screen's choices; **Change...**
(in the Lab's Conditions panel) changes them for the Lab only: family copies, single
cards, players, Characters. The start screen keeps its own choices. The saved-AI list
always shows the AIs for the Lab's current conditions.

Why so strict? The AI's network has a fixed number of inputs (the observation) and
outputs (the action menu), and both depend on the deck and the number of players.
An AI trained for "Sea x3, 2 players" literally cannot read a 4-player table.

When you go back to the start screen, every AI trained for exactly the current
conditions appears in each opponent seat's choices (click the seat's button to cycle
Random → Greedy → AI 1 → AI 2 ...). Each seat can have a different opponent.

## 2. Settings: how the AI learns (hyperparameters)

| Setting | What it means | Try |
|---|---|---|
| Updates | How many times the network's knobs are turned. | More updates = longer training; stop when the curve is flat. |
| Games per update | How many games each turn of the knobs is based on (the "batch"). | Bigger = smoother learning but slower; smaller = noisier. |
| Learning rate | How big each turn of the knobs is. | Too big: the curve jumps around or collapses. Too small: it barely moves. |
| Margin bonus | Extra reward per point ahead of (or behind) the best opponent. | 0 = only win/lose counts. A small bonus gives a signal even in lost games. |
| Practice against | Who the AI plays while learning: Random, Greedy, Itself (self-play), or any saved AI trained for the same conditions. | Random is easy to beat; Greedy plays differently; Itself is always exactly as good as the student; a saved AI teaches the new one to beat it. |
| Test every / Games per test | How often and how carefully progress is measured. | More test games = more precise dots, but slower training. |
| Test against | The opponents of every test (a checklist): Random, Greedy, and up to 4 saved AIs for the same conditions. Each one is a line on the chart. The best version is the one with the highest total over these tests. | Add your previous best AI: then "best" means "beats the old champion too". |
| Seed | The dice of the whole run. | Same seed + same settings = the same result. Change only the seed to see how much is luck. |
| Opponents' cards | **Forgotten** (as before): about the other hands the AI sees only how many cards they hold. **Remembered**: it also sees the cards it *saw* go into each opponent's hand and that are still there (taken from the Draw Line or the discard pile, passed to it, shown by a Butterfly...). Cards drawn from the deck stay unknown. | Train two AIs that differ only here and test them against each other: does knowing their cards help? |

With **Itself** the practice opponents are copies of the learning network, so the
aqua line stays near chance (it plays as well as its opponents). With a **saved AI**,
that AI plays its best moves in every opponent seat and never changes: the aqua line
shows how often the new AI beats it. A good experiment is a "ladder": train AI 2
against AI 1, AI 3 against AI 2, and so on, then compare them with their Test button.

## 3. Reading the chart

- **Blue dots** = test against Random opponents; **orange dots** = test against
  Greedy opponents. In a test the AI always plays its favourite move (no exploring).
- **Aqua line** = share of *practice* games won. It is lower than the tests because
  while practising the AI explores (sometimes picks less likely moves on purpose).
- **Dashed grey line** = chance: with N players, a player who wins as often as
  everyone else wins 1 game in N. Above it = better than average.
- Point at the chart to read the exact numbers of the nearest test.
- **Win % / Point margin** (buttons above the chart) switch what the chart shows. The
  point margin is the AI's points minus the best opponent's points at the end of a
  game, averaged over the games: +10 means it usually finishes 10 points ahead of
  everybody, -5 that someone usually beats it by 5. It tells more than winning: two
  AIs that both win 90% can win by 2 points or by 20. The saved-AI rows show it in
  brackets: "Random 93% (+8.2)".

The best version (highest blue + orange) is the one saved, not necessarily the last.

## 4. Experiments worth trying

Change **one** setting at a time and compare the saved AIs with **Show**:

1. **Learning rate**: 0.001 vs 0.003 vs 0.03 (same seed). Which learns fastest? Which is stable?
2. **Batch size**: 8 vs 32 vs 128 games per update. Compare the curves' noise and the time taken.
3. **Teacher**: practise against Random vs Greedy, then compare both AIs' results vs Greedy.
4. **Luck**: same settings, seeds 0, 1, 2. How different are the curves? (This tells you
   how big a difference must be before it means something.)
5. **More players**: the same deck with 2, 3, 4 players. Is it harder to beat chance?
6. **Bigger decks**: Sea only vs all families. More card types = more to learn.

**Test** (on a saved AI's row) opens a panel: tick its opponents (Random, Greedy,
other saved AIs for the same conditions) and choose how many games against each
(20 to 1000). The AI only plays, it does not learn. The games are new ones, not the
training's, and always the same ones, so two AIs tested the same way are compared on
the same games. More games = more precise (with 200 games, a 70% is really 64-76%).
Use it before deciding that one AI is better than another.

When a Test finishes, the chart area shows its result: one bar per opponent, as
Win % or Point margin (the same two buttons). **Close** goes back to the curve. Later, the **Last result** button in the AI's
Test panel shows it again.

**Network** (the architecture): the button in the Network row opens the **Network
builder**, a page to design the network layer by layer:

- **Layer types**: Dense (N neurons, each looking at all the numbers before it: where
  the learning happens), the activations ReLU, Leaky ReLU, Tanh, Sigmoid, GELU (they
  bend every number: without one, the whole network can only learn straight-line
  rules), Dropout (switches off a share of the numbers while learning, never when
  playing) and LayerNorm (rescales the numbers to average 0, spread 1).
- **Editing**: click a layer (in the picture or its card) to select it; the + buttons
  add a layer after it; on each card: - / + (size), < > (move), x (delete). At most 10
  layers. Point at anything to read what it does; a warning appears for networks that
  cannot work well (no activation, two Dense layers in a row).
- **The picture**: input (what the AI sees) on the left, output (one score per action)
  on the right, a column of neurons for each Dense layer, a band for every other
  layer. While editing the lines are grey: nothing is learned yet.
- **Seeing a trained network**: with an AI shown, or during a training, the **Network**
  button above the chart opens the same page coloured by the real weights: blue =
  positive, orange = negative, brighter and thicker = bigger. During a training it
  changes live. "Use this network to train" copies its shape (not its weights).

The numbers to learn are counted for you. An AI keeps its architecture for ever
(Continue always uses its own). From the command line:
`--network dense:256,relu,dropout:0.2,dense:64,tanh`.

**Opponents' cards: Remembered** in detail. The network has no memory of its own: it
sees only the table as it is now. So the *game* keeps the memory for it, like an
attentive player would: for each player, the cards everybody saw go into their hand.
A card leaving the hand (played, paid, discarded) is crossed off; if they also had an
unseen card of the same type, nobody can tell which one left, so the known one is
crossed off (it never "knows" more than a person could). A card passed or stolen face
down makes the players who did not see it forget that hand. The AI then gets, for
each opponent, one more number per card type: "opponent 1 surely has: 2 Razza". An
AI keeps this setting for ever (it changes the numbers it reads), Continue included.
AIs with and without it can sit at the same table: each reads the table its own way.

**Series...** (next to *Change...*): one new AI for **every combination** of
- **n** families per deck (each family 1 copy),
- **m** Characters,
- **z** players,

trained one after the other with the training settings on the left. Example: n = 2,
m = 0, z = 3 trains 36 AIs: Sea + Farm, Sea + Sky, ... (every pair of the 9 families),
all for 3 players. The panel shows how many trainings that makes: it grows very fast
(n = 3 and m = 1 is already 840), and each one takes as long as a normal training.
Decks too small for z players are skipped.

Three percentages leave combinations out at random, and they work together, in
this order:
1. **Skip family sets**: leaves out that share of the family sets; each family set
   kept still gets every Character set.
2. **Skip Character sets**: leaves out that share of the Character sets; each one kept
   goes with every family set kept.
3. **Skip overall**: then leaves out that share of the combinations still left.

Combinations that **already have a saved AI** are always left out (before step 3): a
series makes the *first* AI of each conditions; to improve one, train it on its own
(Show + Continue). If one gets an AI while the series runs, it is skipped too.

Example: n = 2, m = 2 is 36 x 45 = 1,620 combinations. Skipping 50% of the family sets
keeps 18, 50% of the Character sets keeps 23 (half of 45, rounded), so 18 x 23 = 414;
then 50% overall leaves 207 trainings. The choices are random but the same for the
same Seed. Before starting, the panel shows the number of trainings that will really
run, and what each step took away. A saved AI only plays its own deck, so if
the practice or test opponents include saved AIs, Random/Greedy are used instead.
The chart follows the training going on. Under it, one line for the series ("Series:
training 3 of 36 (Sea x1 + Sky x1 · 3 players) · about 2h 10m
to the end") and one for the training going on. The time is a guess: the trainings
finished so far, on average, times the ones left (before the first one ends, the
guess comes from the first one's speed).
**Stop** stops the whole series (the AI being trained keeps what it learned). The AIs
are named "Series 1 #1", "Series 1 #2"...: to see one, choose its conditions with
*Change...* (or play it from the start screen, "Play against any saved AI").

**Saved AIs list**: click an AI's **name** to rename it (Enter saves, Esc cancels).
The red **bin** deletes it (a second click on "Sure?" confirms).

**Continue**: after **Show** on a saved AI, *Continue <name>: +N* adds N more updates
(N = the Updates setting) to the same AI, from where it stopped (the network and the
optimizer's memory are kept in `<id>.last.pt`). Learning rate, games per update,
practice opponent and margin bonus can be changed for the new updates; its tests stay
the same (same opponents, same games), so the old and new dots can be compared. The
saved version is still the best one tested, old or new. AIs trained before this
existed continue from their best version.

## 5. Files

Each AI is `models/lab/<id>.pt` (the best network), `<id>.last.pt` (where the
training stopped, for Continue) + `models/lab/<id>.json` (its
conditions, settings, learning curve and every test, readable in any text editor).
The same training runs without the window:

    .venv\Scripts\python.exe -m experiments.train sea_x3 --players 3 --updates 200 --learning-rate 0.001

## 6. Speed: all cores at once

Training plays its games on every core of the computer at the same time (one
"worker" process per core, see `origami_rl/training/parallel.py`). Starting the
workers takes a few seconds; after that, on a 4-core laptop, games are played about
2 times faster. Every game has its own seed, so the result is exactly the same with
1 core or 32: only the speed changes.

