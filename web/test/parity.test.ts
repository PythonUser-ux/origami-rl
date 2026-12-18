// The TypeScript engine must play EXACTLY like the Python one. make_traces.py records
// Python games; here the same seeds and moves are replayed and every fingerprint (legal
// moves, observations with and without memory) and the final scores must match.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { ActionTable, Observer, UNIVERSAL_VARIANT } from "../src/engine/ai.ts";
import { applyAction, score, startTracking, winners } from "../src/engine/rules.ts";
import { decider, gameOver, newGame } from "../src/engine/state.ts";

const sha = (values: ArrayLike<number>) =>
  createHash("sha1").update(Array.from(values, (v) => String(Math.round(v))).join(",")).digest("hex").slice(0, 16);

const games = JSON.parse(readFileSync(new URL("./traces.json", import.meta.url), "utf8"));

test(`replays ${games.length} Python games move by move`, () => {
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
