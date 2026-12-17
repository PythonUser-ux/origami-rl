// The Objectives expansion ("Gli obiettivi"): a copy of origami_rl/engine/objectives.py.
// 10 cards, each a goal for your collections; (players + 1) are on the table, each player
// may take one when their collections meet it, and it scores its points at the end.

import { Card, buildDeck } from "./cards.ts";

export interface Objective { key: string; points: number }

// The order is fixed: the action menu and the observation use these positions.
export const OBJECTIVES: Objective[] = [
  { key: "every_family_both", points: 6 },
  { key: "origami_4", points: 2 },
  { key: "every_family_one", points: 3 },
  { key: "identical_3", points: 5 },
  { key: "family_4", points: 5 },
  { key: "family_3", points: 3 },
  { key: "origami_6", points: 3 },
  { key: "family_5", points: 7 },
  { key: "identical_tops", points: 4 },
  { key: "origami_8", points: 4 },
];
export const NUM_OBJECTIVES = OBJECTIVES.length;

const familiesCache = new Map<string, Set<number>>();
function families(variant: string): Set<number> {
  if (!familiesCache.has(variant)) {
    familiesCache.set(variant, new Set(buildDeck(variant).filter((c) => c.family >= 0).map((c) => c.family)));
  }
  return familiesCache.get(variant)!;
}

const most = <T,>(items: T[]) => {
  const counts = new Map<T, number>();
  for (const x of items) counts.set(x, (counts.get(x) ?? 0) + 1);
  return Math.max(0, ...counts.values());
};

/** Do these two collections meet Objective number `index`? */
export function met(index: number, collections: Card[][], variant: string): boolean {
  const cols = collections.map((col) => col.filter((c) => c.family >= 0));   // origami only
  const total = cols[0].length + cols[1].length;
  const key = OBJECTIVES[index].key;
  if (key.startsWith("origami_")) return total >= Number(key.slice(-1));
  if (key.startsWith("family_")) return cols.some((col) => most(col.map((c) => c.family)) >= Number(key.slice(-1)));
  if (key === "identical_3") return cols.some((col) => most(col.map((c) => c.name)) >= 3);
  if (key === "identical_tops") {
    const tops = collections.filter((col) => col.length).map((col) => col[col.length - 1]);
    return tops.length === 2 && tops[0].family >= 0 && tops[0].name === tops[1].name;
  }
  const all = families(variant);
  const hasAll = cols.map((col) => { const f = new Set(col.map((c) => c.family)); return [...all].every((x) => f.has(x)); });
  return key === "every_family_one" ? hasAll.some(Boolean) : hasAll.every(Boolean);
}
