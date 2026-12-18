// The cards: a copy of origami_rl/engine/cards.py (same names, same numbers, same order).
// Every card exists ONCE as an object, so two cards are the same card exactly when they
// are the same object (=== works, like Python's comparison by value).

export type EffectType =
  | "instant" | "scoring" | "special_action" | "ongoing" | "rice_paper" | "character";

export interface Card {
  readonly name: string;
  readonly family: number;
  readonly cost: number;
  readonly folds: number;
  readonly points: number;
  readonly effectType: EffectType;
  readonly effect: string;
}

export const SEA = 0, FARM = 1, SKY = 2, SAVANNAH = 3, LAWN = 4, DINOSAURS = 5, EXOTIC = 6,
  LEGENDARY = 7, POLAR = 8;
export const FAMILY_KEYS = ["sea", "farm", "sky", "savannah", "lawn", "dinosaurs", "exotic",
  "legendary", "polar"];
export const NO_FAMILY = -1;
export const CHARACTER = -2;

const I: EffectType = "instant", S: EffectType = "scoring", X: EffectType = "special_action",
  O: EffectType = "ongoing";

function card(name: string, family: number, cost: number, folds: number, points: number,
  effectType: EffectType, effect?: string): Card {
  return Object.freeze({ name, family, cost, folds, points, effectType,
    effect: effect ?? name.toLowerCase().replaceAll(" ", "_") });
}

type Family = [Card, number][];

export const SEA_FAMILY: Family = [
  [card("Pesciolino", SEA, 2, 1, 3, I), 4], [card("Conchiglia", SEA, 3, 2, 4, I), 2],
  [card("Squalo", SEA, 4, 2, 4, X), 2], [card("Granchio", SEA, 6, 3, 5, I), 2],
  [card("Delfino", SEA, 6, 3, 5, X), 2], [card("Balena", SEA, 8, 4, 4, S), 2],
  [card("Razza", SEA, 8, 4, 5, X), 2], [card("Calamaro", SEA, 8, 4, 7, I), 2],
];
const FARM_FAMILY: Family = [
  [card("Gatto", FARM, 2, 1, 3, I), 4], [card("Procione", FARM, 4, 2, 3, X), 2],
  [card("Pecora", FARM, 4, 2, 4, I), 4], [card("Maiale", FARM, 6, 3, 4, I), 2],
  [card("Cane", FARM, 6, 3, 4, I), 2], [card("Coniglio", FARM, 8, 4, 5, S), 2],
  [card("Volpe", FARM, 8, 4, 6, X), 2],
];
const SKY_FAMILY: Family = [
  [card("Pulcino", SKY, 2, 1, 3, I), 4], [card("Pappagallo", SKY, 3, 2, 4, I), 2],
  [card("Gufo", SKY, 4, 2, 4, I), 2], [card("Colomba", SKY, 6, 3, 4, I), 2],
  [card("Gallina", SKY, 6, 3, 3, S), 2], [card("Gazza", SKY, 8, 4, 6, I), 2],
  [card("Aquila", SKY, 8, 4, 6, I), 2], [card("Avvoltoio", SKY, 8, 4, 6, X), 2],
];
const SAVANNAH_FAMILY: Family = [
  [card("Scimmia", SAVANNAH, 2, 1, 2, I), 4], [card("Elefante", SAVANNAH, 4, 2, 2, I), 2],
  [card("Rinoceronte", SAVANNAH, 4, 2, 3, I), 2], [card("Ghepardo", SAVANNAH, 5, 3, 4, I), 2],
  [card("Serpente", SAVANNAH, 6, 3, 5, I), 2], [card("Zebra", SAVANNAH, 6, 3, 5, I), 2],
  [card("Gorilla", SAVANNAH, 8, 4, 6, I), 2], [card("Leone", SAVANNAH, 8, 4, 3, I), 2],
];
const LAWN_FAMILY: Family = [
  [card("Mosca", LAWN, 2, 1, 4, I), 3], [card("Bruco", LAWN, 3, 2, 3, X), 2],
  [card("Formica", LAWN, 4, 2, 3, S), 5], [card("Grillo", LAWN, 6, 3, 4, X), 2],
  [card("Ragno", LAWN, 6, 3, 4, X), 2], [card("Ape", LAWN, 8, 4, 3, S), 2],
  [card("Farfalla", LAWN, 9, 4, 9, I), 2],
];
const DINOSAURS_FAMILY: Family = [
  [card("Stegosauro", DINOSAURS, 2, 1, 3, O), 4], [card("Velociraptor", DINOSAURS, 3, 2, 3, O), 4],
  [card("Brontosauro", DINOSAURS, 4, 2, 4, O), 2], [card("Mesosauro", DINOSAURS, 6, 3, 4, O), 2],
  [card("Triceratopo", DINOSAURS, 6, 3, 3, S), 2], [card("Pterodattilo", DINOSAURS, 8, 4, 6, I), 2],
  [card("Tirannosauro", DINOSAURS, 8, 4, 3, S), 2],
];
const EXOTIC_FAMILY: Family = [
  [card("Piranha", EXOTIC, 2, 1, 2, I), 4], [card("Ara", EXOTIC, 3, 2, 2, S), 4],
  [card("Bradipo", EXOTIC, 4, 2, 4, I), 2], [card("Caimano", EXOTIC, 6, 3, 3, O), 2],
  [card("Anaconda", EXOTIC, 6, 3, 4, S), 2], [card("Formichiere", EXOTIC, 8, 4, 5, I), 2],
  [card("Rana dorata", EXOTIC, 8, 4, 6, I), 2],
];
const LEGENDARY_FAMILY: Family = [
  [card("Fenice", LEGENDARY, 2, 1, 4, I), 3], [card("Leprecauno", LEGENDARY, 2, 1, 3, I), 2],
  [card("Volpe a nove code", LEGENDARY, 3, 2, 4, I), 2], [card("Unicorno", LEGENDARY, 4, 2, 5, I), 3],
  [card("Kappa", LEGENDARY, 4, 2, 5, S), 2], [card("Drago", LEGENDARY, 6, 3, 5, I), 2],
  [card("Oni", LEGENDARY, 6, 3, 5, I), 2], [card("Spettro", LEGENDARY, 8, 4, 7, O), 2],
];
const POLAR_FAMILY: Family = [
  [card("Lepre artica", POLAR, 2, 1, 3, I), 3], [card("Volpe artica", POLAR, 4, 2, 3, I), 2],
  [card("Foca", POLAR, 4, 2, 3, I), 3], [card("Pinguino", POLAR, 5, 3, 4, I), 2],
  [card("Orso polare", POLAR, 6, 3, 5, S), 2], [card("Lupo bianco", POLAR, 6, 3, 4, O), 2],
  [card("Renna", POLAR, 8, 4, 8, I), 2], [card("Tricheco", POLAR, 8, 4, 6, I), 2],
];

export const RICE_PAPER: Card = Object.freeze({ name: "Carta di riso", family: NO_FAMILY,
  cost: 0, folds: 1, points: 0, effectType: "rice_paper" as EffectType, effect: "rice_paper" });
export const RICE_DECK_SIZE = 18;

export const CHARACTER_NAMES = ["Ninja", "Attore", "Geisha", "Monaco", "Lottatore di sumo",
  "Nobile", "Musicista", "Pescatore", "Samurai", "Mercante"];

function character(name: string, colour: string): Card {
  return Object.freeze({ name: `${name} ${colour}`, family: CHARACTER, cost: 4, folds: 2,
    points: 0, effectType: "character" as EffectType,
    effect: `${name.toLowerCase().replaceAll(" ", "_")}_${colour}` });
}

export const CHARACTER_PAIRS: Record<string, [Card, Card]> = Object.fromEntries(
  CHARACTER_NAMES.map((n) => [n, [character(n, "giallo"), character(n, "rosso")]]));

/** The other colour of the same Character. */
export function otherVersion(c: Card): Card {
  const [yellow, red] = CHARACTER_PAIRS[c.name.slice(0, c.name.lastIndexOf(" "))];
  return c === yellow ? red : yellow;
}

export const FAMILIES: Record<string, Family> = {
  sea: SEA_FAMILY, farm: FARM_FAMILY, sky: SKY_FAMILY, savannah: SAVANNAH_FAMILY,
  lawn: LAWN_FAMILY, dinosaurs: DINOSAURS_FAMILY, exotic: EXOTIC_FAMILY,
  legendary: LEGENDARY_FAMILY, polar: POLAR_FAMILY,
};

export const ALL_CARDS: Record<string, Card> = {};
for (const fam of Object.values(FAMILIES)) for (const [c] of fam) ALL_CARDS[c.name] = c;
for (const pair of Object.values(CHARACTER_PAIRS)) for (const c of pair) ALL_CARDS[c.name] = c;
ALL_CARDS[RICE_PAPER.name] = RICE_PAPER;

/** A card from its name (saved games keep names, not objects). */
export function cardNamed(name: string): Card {
  const c = ALL_CARDS[name];
  if (!c) throw new Error(`unknown card ${name}`);
  return c;
}

const DECKS: Record<string, Family> = {
  razza_only: [[cardNamed("Razza"), 36]],
  sea_x3: SEA_FAMILY.map(([c, n]) => [c, n * 3] as [Card, number]),
};

// The Objectives expansion is switched on by this ending of the deck name ("sea_x3+obj").
// It adds no cards, but an AI trained with it only plays games with it.
export const OBJECTIVES_SUFFIX = "+obj";
// "+obj" = all the Objectives may come out; "+obj:0,3,7" = only these; a number after "obj"
// is how many a game deals ("+obj2:0,3,7"; none: players + 1). cards.py, same rules.
const OBJECTIVES_END = /\+obj(\d+)?(?::([\d,]+))?$/;
export const hasObjectives = (variant: string) => OBJECTIVES_END.test(variant);
export const withoutObjectives = (variant: string) => variant.replace(OBJECTIVES_END, "");
/** The Objectives a deck name allows: null = all of them, else their numbers in order. */
export function chosenObjectives(variant: string): number[] | null {
  const m = OBJECTIVES_END.exec(variant);
  if (!m || m[2] === undefined) return null;
  return [...new Set(m[2].split(",").filter(Boolean).map(Number))].sort((a, b) => a - b);
}
/** How many Objectives a game with this deck name deals: null = players + 1. */
export function objectivesCount(variant: string): number | null {
  const m = OBJECTIVES_END.exec(variant);
  return m && m[1] ? Number(m[1]) : null;
}
/** The end of a deck name for these Objectives: "+obj" (all), "+obj:1,4" (some), "" (none);
 *  with count, how many a game deals ("+obj2:1,4"). */
export function objectivesSuffix(chosen: Iterable<number>, total = 10, count: number | null = null): string {
  const list = [...new Set(chosen)].sort((a, b) => a - b);
  if (!list.length) return "";
  const start = OBJECTIVES_SUFFIX + (count ? String(count) : "");
  return list.length >= total ? start : start + ":" + list.join(",");
}

/** A deck name -> (card, copies) pairs, exactly like cards.deck_contents in Python. */
export function deckContents(variant: string): Family {
  if (hasObjectives(variant)) return deckContents(withoutObjectives(variant));
  const at = variant.indexOf("+chars:");
  if (at >= 0) {
    const base = variant.slice(0, at);
    const pairs = variant.slice(at + 7).split(",").map((n) => n.trim()).filter(Boolean);
    for (const n of pairs) if (!CHARACTER_PAIRS[n]) throw new Error(`unknown Character ${n}`);
    const extra: Family = pairs.flatMap((n) => CHARACTER_PAIRS[n].map((c) => [c, 1] as [Card, number]));
    return (base ? deckContents(base) : []).concat(extra);
  }
  if (DECKS[variant]) return DECKS[variant];
  let m = /^sea_x(\d+)$/.exec(variant);
  if (m && +m[1] > 0) return SEA_FAMILY.map(([c, n]) => [c, n * +m![1]]);
  if (variant.startsWith("families:")) {
    const result: Family = [];
    for (const part of variant.slice(9).split(",")) {
      const [key, number] = part.split("=");
      const fam = FAMILIES[key.trim()];
      if (!fam) throw new Error(`unknown family ${key}`);
      for (const [c, n] of fam) result.push([c, n * parseInt(number, 10)]);
    }
    return result;
  }
  if (variant.startsWith("custom:")) {
    const wanted = new Map<string, number>();
    for (const part of variant.slice(7).split(",")) {
      const [name, number] = part.split("=");
      if (!ALL_CARDS[name.trim()]) throw new Error(`unknown card ${name}`);
      wanted.set(name.trim(), parseInt(number, 10));
    }
    const families = new Set([...wanted.keys()].map((n) => ALL_CARDS[n].family));
    const result: Family = [];
    FAMILY_KEYS.forEach((key, index) => {
      if (!families.has(index)) return;
      for (const [c] of FAMILIES[key]) result.push([c, wanted.get(c.name) ?? 0]);
    });
    return result;
  }
  m = /^razza_(\d+)$/.exec(variant);
  if (m && +m[1] > 0) return [[cardNamed("Razza"), +m[1]]];
  throw new Error(`unknown deck ${variant}`);
}

export function buildDeck(variant: string): Card[] {
  const deck: Card[] = [];
  for (const [c, n] of deckContents(variant)) for (let i = 0; i < n; i++) deck.push(c);
  return deck;
}

/** The families in a deck, with how many copies of each (cards.deck_families in Python):
 *  "families:sea=1,farm=2" -> {sea: 1, farm: 2}. A family whose cards were changed one
 *  by one has no whole number of copies: null. A deck that cannot be read -> {}. */
export function deckFamilies(variant: string): Record<string, number | null> {
  const base = variant.split("+chars:")[0];
  let contents: Family;
  try {
    contents = base ? deckContents(base) : [];
  } catch {
    return {};
  }
  const result: Record<string, number | null> = {};
  for (const [key, cards] of Object.entries(FAMILIES)) {
    const counts = new Map<string, number>(cards.map(([c]) => [c.name, 0]));
    for (const [c, n] of contents) if (counts.has(c.name)) counts.set(c.name, counts.get(c.name)! + n);
    if (![...counts.values()].some((n) => n)) continue;
    const ratios = new Set(cards.map(([c, printed]) => counts.get(c.name)! / printed));
    const n = ratios.size === 1 ? [...ratios][0] : null;
    result[key] = n !== null && Number.isInteger(n) ? n : null;
  }
  return result;
}
