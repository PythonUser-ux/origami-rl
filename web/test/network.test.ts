// The TypeScript forward pass must give the same scores as PyTorch (export_web.py
// saved a few observations and PyTorch's scores for them in ais/check.json).

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { forward, readLayers } from "../src/engine/ai.ts";

const folder = new URL("../ais/", import.meta.url);
const index = JSON.parse(readFileSync(new URL("index.json", folder), "utf8"));
const checks = JSON.parse(readFileSync(new URL("check.json", folder), "utf8"));

test("every exported AI loads, and the checked ones score like PyTorch", () => {
  for (const ai of index) {
    const raw = readFileSync(new URL(`${ai.id}.bin`, folder));
    const numbers = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
    const layers = readLayers(ai, numbers);
    for (const { obs, scores } of checks[ai.id] ?? []) {
      assert.equal(obs.length, ai.obs_size);
      const got = forward(layers, obs);
      assert.equal(got.length, ai.n_actions);
      scores.forEach((s: number, i: number) =>
        assert.ok(Math.abs(got[i] - s) < 1e-3, `${ai.name}: score ${i} is ${got[i]}, PyTorch ${s}`));
      const best = (xs: ArrayLike<number>) => Array.from(xs).indexOf(Math.max(...Array.from(xs)));
      assert.equal(best(got), best(scores), `${ai.name}: a different favourite move`);
    }
  }
  assert.ok(Object.keys(checks).length >= 6);
});
