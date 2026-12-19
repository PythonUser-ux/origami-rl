// The TypeScript engine must play EXACTLY like the Python one. make_traces.py records
// Python games; here the same seeds and moves are replayed and every fingerprint (legal
// moves, observations with and without memory) and the final scores must match.
//
// All 139 games take about 100 s, so a normal run replays a SAMPLE: one game per deck,
// the number of players changing from deck to deck (13 games, every deck and every
// player count still covered). After changing the rules, replay them all:
//     PARITY_FULL=1 npm run test:origami        (Git Bash; PowerShell: $env:PARITY_FULL=1)

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { ActionTable, Observer, UNIVERSAL_VARIANT } from "../src/engine/ai.ts";
import { applyAction, score, startTracking, winners } from "../src/engine/rules.ts";
import { decider, gameOver, newGame } from "../src/engine/state.ts";

const sha = (values: ArrayLike<number>) =>
  createHash("sha1").update(Array.from(values, (v) => String(Math.round(v))).join(",")).digest("hex").slice(0, 16);

const every = JSON.parse(readFileSync(new URL("./traces.json", import.meta.url), "utf8"));
const games = process.env.PARITY_FULL ? every : sample(every);

/** One game per deck: the first seed, with the deck's player counts taken in turn. */
function sample(all: { variant: string; players: number }[]) {
  const decks = [...new Set(all.map((g) => g.variant))];
  return decks.map((variant, i) => {
    const first = all.filter((g) => g.variant === variant)
      .filter((g, j, list) => list.findIndex((o) => o.players === g.players) === j);  // seed 0 of each
    return first[i % first.length];
  });
}

test(`replays ${games.length} of ${every.length} Python games move by move`, () => {
  for (const g of games) {
    const where = `${g.variant} / ${g.players} players / seed ${g.seed}`;
    const s = newGame(g.seed, g.variant, g.players);
    startTracking(s);
    const table = new ActionTable(g.variant);
    const plain = new Observer(g.variant, g.players);
    const memory = new Observer(g.variant, g.players, true);
    const general = new ActionTable(UNIVERSAL_VARIANT);          // a general AI at this table
    const wide = new Observer(g.variant, g.players, false, true);
    const wideMemory = new Observer(g.variant, g.players, true, true);
    g.steps.forEach(([number, legal, obs, obsMemory, gLegal, gObs, gMemory]: string[] & [number], i: number) => {
      const who = decider(s);
      assert.equal(sha(table.legal(s)), legal, `${where}, step ${i}: legal moves differ`);
      assert.equal(sha(plain.observe(s, who)), obs, `${where}, step ${i}: observation differs`);
      assert.equal(sha(memory.observe(s, who)), obsMemory, `${where}, step ${i}: memory differs`);
      assert.equal(sha(general.legal(s)), gLegal, `${where}, step ${i}: general moves differ`);
      assert.equal(sha(wide.observe(s, who)), gObs, `${where}, step ${i}: general observation differs`);
      assert.equal(sha(wideMemory.observe(s, who)), gMemory, `${where}, step ${i}: general memory differs`);
      applyAction(s, table.decode(number));
    });
    assert.equal(gameOver(s), g.over, `${where}: game over`);
    assert.deepEqual(s.players.map((p) => score(p, s)), g.scores, `${where}: scores`);
    assert.deepEqual(winners(s), g.winners, `${where}: winners`);
  }
});

test("the cards that change the hand limit are named, the same as in Python", async () => {
  const { handLimit, handLimitChanges } = await import("../src/engine/rules.ts");
  const { cardNamed } = await import("../src/engine/cards.ts");
  const s = newGame(0, "families:dinosaurs=1,legendary=1+chars:Ninja", 2);
  const me = s.currentPlayer, other = (me + 1) % 2;
  s.players[me].collections = [[cardNamed("Velociraptor"), cardNamed("Velociraptor")], [cardNamed("Brontosauro")]];
  s.players[other].collections = [[cardNamed("Spettro")], []];
  s.characters = [cardNamed("Ninja giallo")];
  const changes = handLimitChanges(s, me);
  const key = (x: unknown) => JSON.stringify(x);
  assert.deepEqual(changes.map(key).sort(), [[me, "Velociraptor", 2], [me, "Brontosauro", 3],
    [other, "Spettro", -1], [null, "Ninja giallo", -1]].map(key).sort());
  assert.equal(8 + changes.reduce((a, [, , ch]) => a + ch, 0), handLimit(s, me));
  assert.equal(handLimit(s, me), 11);
});
