// What the AIs need: the action menu (actions.py), the observation (observation.py), the
// Random and Greedy players (agents/) and a trained network's forward pass (policy.py).
// The numbers must be EXACTLY the Python ones, or a trained AI would misread the game.

import {
  Card, CHARACTER, CHARACTER_NAMES, deckContents, deckFamilies, FAMILY_KEYS, hasObjectives, POLAR, RICE_PAPER,
  withoutObjectives,
} from "./cards.ts";
import { NUM_OBJECTIVES, OBJECTIVES } from "./objectives.ts";
import {
  Action, MAX_PICK_INDEX, key, legalActions, objectivesMet, paymentRange, score,
} from "./rules.ts";
import {
  CHARACTER_DECISION_KINDS, DECISION_KINDS, GameState, MAX_PLAYERS, MIN_PLAYERS, OBJECTIVE_DECISION_KINDS, PAY,
  PLACE, decider, gameOver,
} from "./state.ts";
import { PyRandom } from "./random.ts";

const MAX_PAY_SHOWN = 20;

/** The deck of the "general" layout (actions.py UNIVERSAL_VARIANT): every family, every
 *  Character and the Objectives. A general AI's moves and inputs are laid out for this
 *  deck whatever game it plays: the cards a game does not have are never there. */
export const UNIVERSAL_VARIANT = "families:" + FAMILY_KEYS.map((k) => `${k}=1`).join(",")
  + "+chars:" + CHARACTER_NAMES.join(",") + "+obj";

export function cardTypes(variant: string): Card[] {
  const cards = deckContents(variant).map(([c]) => c);
  if (cards.some((c) => c.family === POLAR)) cards.push(RICE_PAPER);
  return cards;
}

export function hasCharacters(variant: string): boolean {
  return deckContents(variant).some(([c]) => c.family === CHARACTER);
}

/** The menu: an action's position in `actions` is its number. */
export class ActionTable {
  readonly actions: Action[] = [];
  private number = new Map<string, number>();

  constructor(variant: string) {
    const cards = cardTypes(variant);
    const a = this.actions;
    a.push({ t: "StartDraw" }, { t: "Pass" }, { t: "UseSpecial", source: 0 },
      { t: "UseSpecial", source: 1 }, { t: "Place", collection: 0 }, { t: "Place", collection: 1 },
      { t: "PlaceBottom", collection: 0 }, { t: "PlaceBottom", collection: 1 }, { t: "UseEffect" });
    for (const c of [0, 1]) for (const b of [false, true]) a.push({ t: "MoveTo", collection: c, bottom: b });
    for (let k = 1; k < MAX_PLAYERS; k++) a.push({ t: "ChoosePlayer", offset: k });
    for (let o = 0; o < MAX_PLAYERS; o++) {
      for (const c of [0, 1]) for (let i = 0; i < MAX_PICK_INDEX; i++) a.push({ t: "Pick", offset: o, collection: c, index: i });
    }
    for (const t of ["PlayCard", "Take", "Pay", "Discard", "Give", "CopyEffect"] as const) {
      for (const card of cards) a.push({ t, card });
    }
    if (hasCharacters(variant)) a.push({ t: "PlayDiscard" }, { t: "FishDraw" }, { t: "TakeTopDiscard" });
    if (hasObjectives(variant)) for (let i = 0; i < NUM_OBJECTIVES; i++) a.push({ t: "ClaimObjective", objective: i });
    a.forEach((x, i) => this.number.set(key(x), i));
  }

  get size(): number {
    return this.actions.length;
  }

  encode(a: Action): number {
    const i = this.number.get(key(a));
    if (i === undefined) throw new Error(`not on the menu: ${key(a)}`);
    return i;
  }

  decode(i: number): Action {
    return this.actions[i];
  }

  /** The legal action numbers now, smallest first (like numpy's flatnonzero). */
  legal(s: GameState): number[] {
    return legalActions(s).map((a) => this.encode(a)).sort((x, y) => x - y);
  }

  mask(s: GameState): Uint8Array {
    const m = new Uint8Array(this.size);
    for (const i of this.legal(s)) m[i] = 1;
    return m;
  }
}

/** The observation: the game as one player sees it (observation.py, same order). */
export class Observer {
  readonly cards: Card[];
  readonly characters: boolean;
  readonly objectives: boolean;
  readonly kinds: string[];
  readonly size: number;
  readonly numPlayers: number;   // the seats described (universal: all of them)
  private position = new Map<Card, number>();
  private gameNumbers = new Map<string, number[]>();   // universal: per game, which game it is

  /** universal: the general layout, the same for every game (`variant` and `numPlayers`
   *  are then ignored): every card, MAX_PLAYERS seats (the empty ones are zeros) and, at
   *  the end, what game this is. Exactly observation.py's Observer(universal=True). */
  constructor(variant: string, numPlayers: number, readonly memory = false, readonly universal = false) {
    if (universal) [variant, numPlayers] = [UNIVERSAL_VARIANT, MAX_PLAYERS];
    this.numPlayers = numPlayers;
    this.cards = cardTypes(variant);
    this.cards.forEach((c, i) => this.position.set(c, i));
    this.characters = hasCharacters(variant);
    this.objectives = hasObjectives(variant);
    this.kinds = DECISION_KINDS.concat(this.characters ? CHARACTER_DECISION_KINDS : [],
      this.objectives ? OBJECTIVE_DECISION_KINDS : []);
    const k = this.cards.length, others = numPlayers - 1;
    this.size = k + others + 2 * k + 1 + k + 1 + (this.characters ? k : 0)
      + numPlayers * 2 * (1 + 2 * k) + numPlayers + 4
      + (this.objectives ? NUM_OBJECTIVES * (2 + numPlayers) : 0) + this.kinds.length + k + 7
      + (memory ? others * k : 0)
      + (universal ? (MAX_PLAYERS - MIN_PLAYERS + 1) + FAMILY_KEYS.length + CHARACTER_NAMES.length + 1 : 0);
  }

  private counts(cards: Card[]): number[] {
    const out = new Array(this.cards.length).fill(0);
    for (const c of cards) out[this.position.get(c)!] += 1;
    return out;
  }

  private oneHot(c: Card | null): number[] {
    const out = new Array(this.cards.length).fill(0);
    if (c) out[this.position.get(c)!] = 1;
    return out;
  }

  observe(s: GameState, me: number): number[] {
    const np = s.players.length;
    const mine = s.players[me];
    const others = Array.from({ length: np - 1 }, (_, i) => s.players[(me + i + 1) % np]);
    const ended = s.turnsLeft !== null;
    const empty = this.numPlayers - np;   // seats nobody sits in (universal)
    const k = this.cards.length;
    const zeros = (n: number) => new Array(Math.max(0, n)).fill(0);
    const v: number[] = [];
    v.push(...this.counts(mine.hand));
    v.push(...others.map((p) => p.hand.length), ...zeros(empty));
    v.push(...this.counts(s.drawLine), ...this.counts(s.discard), s.deck.length);
    v.push(...this.counts(s.pool), s.rice);
    if (this.characters) v.push(...this.counts(s.characters));
    for (const p of [mine, ...others]) {
      for (const col of p.collections) {
        v.push(col.length, ...this.oneHot(col.length ? col[col.length - 1] : null), ...this.counts(col));
      }
    }
    v.push(...zeros(empty * 2 * (1 + 2 * k)));
    v.push(...[mine, ...others].map((p) => score(p, s)), ...zeros(empty));
    v.push(Math.min(s.deckRunouts, 2), ended ? 1 : 0, ended ? s.turnsLeft! : 0, s.startingPlayer === me ? 1 : 0);
    if (this.objectives) {   // on the table, met by me now, taken by each player
      const meeting = new Set(objectivesMet(s, me));
      for (let i = 0; i < NUM_OBJECTIVES; i++) v.push(s.objectives.includes(i) ? 1 : 0);
      for (let i = 0; i < NUM_OBJECTIVES; i++) v.push(meeting.has(i) ? 1 : 0);
      for (const p of [mine, ...others]) for (let i = 0; i < NUM_OBJECTIVES; i++) v.push(p.objective === i ? 1 : 0);
      v.push(...zeros(empty * NUM_OBJECTIVES));
    }
    const d = s.pending.length && !gameOver(s) && decider(s) === me ? s.pending[s.pending.length - 1] : null;
    v.push(...this.kinds.map((kind) => (d && d.kind === kind ? 1 : 0)));
    let focus: Card | null = null;
    if (d && (d.kind === PAY || d.kind === PLACE)) focus = s.inPlay;
    else if (d) focus = d.card;
    v.push(...this.oneHot(focus));
    let low = 0, high = 0;
    if (d && d.kind === PAY) [low, high] = paymentRange(d.card!, d.discount, s);
    v.push(d && d.family !== null ? 1 : 0, d ? d.discount : 0, d && d.optional ? 1 : 0,
      d ? d.budget : 0, d ? d.paid : 0, low, Math.min(high, MAX_PAY_SHOWN));
    if (this.memory) {
      for (let k = 1; k < np; k++) {
        const seat = (me + k) % np;
        v.push(...this.counts(s.known ? s.known[me][seat] : []));
      }
      v.push(...zeros(empty * k));
    }
    if (this.universal) v.push(...this.game(s.variant, np));
    return v;
  }

  /** Universal: the numbers saying which game this is (observation.py _game). */
  private game(variant: string, players: number): number[] {
    const id = `${variant}|${players}`;
    if (!this.gameNumbers.has(id)) {
      const copies = deckFamilies(variant);
      const base = withoutObjectives(variant);
      const chars = new Set(base.includes("+chars:") ? base.split("+chars:")[1].split(",") : []);
      const out: number[] = [];
      for (let n = MIN_PLAYERS; n <= MAX_PLAYERS; n++) out.push(players === n ? 1 : 0);
      for (const key of FAMILY_KEYS) out.push(copies[key] || (key in copies ? 1 : 0));
      for (const name of CHARACTER_NAMES) out.push(chars.has(name) ? 1 : 0);
      out.push(hasObjectives(variant) ? 1 : 0);
      this.gameNumbers.set(id, out);
    }
    return this.gameNumbers.get(id)!;
  }
}

// --- Players ---------------------------------------------------------------------------------

export interface Player {
  /** Choose one of the legal action numbers. */
  act(s: GameState, seat: number, legal: number[], table: ActionTable): number;
  readonly memory?: boolean;
}

export class RandomPlayer implements Player {
  constructor(private rng: PyRandom) {}
  act(_s: GameState, _seat: number, legal: number[]): number {
    return this.rng.choice(legal);
  }
}

/** agents/greedy_agent.py: always the "biggest" action. */
export class GreedyPlayer implements Player {
  static value(a: Action): number {
    switch (a.t) {
      case "ClaimObjective": return 200 + OBJECTIVES[a.objective].points;   // always
      case "UseSpecial": return 100;
      case "PlayCard": return 50 + a.card.points;
      case "Take": return 20 + a.card.points;
      case "StartDraw": return 10;
      case "UseEffect": case "CopyEffect": return 40;
      case "Pay": case "Discard": case "Give": return 30 - a.card.points;
      case "Place": return 1 - 0.5 * a.collection;
      case "PlaceBottom": return 0.4;
      case "Pick": case "MoveTo": case "ChoosePlayer": return 1;
      default: return 0;
    }
  }
  act(_s: GameState, _seat: number, legal: number[], table: ActionTable): number {
    let best = legal[0];
    for (const i of legal) if (GreedyPlayer.value(table.decode(i)) > GreedyPlayer.value(table.decode(best))) best = i;
    return best;
  }
}

// --- A trained network ---------------------------------------------------------------------------

/** One layer of an exported network (export_web.py writes them). */
export type Layer =
  | { type: "dense"; in: number; out: number; weight: Float32Array; bias: Float32Array }
  | { type: "layernorm"; size: number; weight: Float32Array; bias: Float32Array }
  | { type: "relu" | "leakyrelu" | "tanh" | "sigmoid" | "gelu" | "dropout" };

const INPUT_SCALE = 10;

// erf, for the exact GELU PyTorch uses (Abramowitz & Stegun 7.1.26 is not precise
// enough, so this is the series / continued-fraction version, error < 1e-12).
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  if (ax < 2.5) {
    let sum = ax, term = ax;
    for (let k = 1; k < 60; k++) {
      term *= -ax * ax / k;
      sum += term / (2 * k + 1);
    }
    return sign * (2 / Math.sqrt(Math.PI)) * sum;
  }
  // erfc continued fraction for large x
  let f = 0;
  for (let k = 60; k >= 1; k--) f = k / 2 / (ax + f);
  return sign * (1 - Math.exp(-ax * ax) / Math.sqrt(Math.PI) / (ax + f));
}

/** The network's score for every action (before masking). */
export function forward(layers: Layer[], observation: number[]): Float64Array {
  let x = Float64Array.from(observation, (v) => v / INPUT_SCALE);
  for (const layer of layers) {
    switch (layer.type) {
      case "dense": {
        const y = new Float64Array(layer.out);
        for (let o = 0; o < layer.out; o++) {
          let sum = layer.bias[o];
          const row = o * layer.in;
          for (let i = 0; i < layer.in; i++) sum += layer.weight[row + i] * x[i];
          y[o] = sum;
        }
        x = y;
        break;
      }
      case "layernorm": {
        const mean = x.reduce((a, b) => a + b, 0) / x.length;
        const variance = x.reduce((a, b) => a + (b - mean) ** 2, 0) / x.length;
        const scale = 1 / Math.sqrt(variance + 1e-5);
        x = x.map((v, i) => (v - mean) * scale * layer.weight[i] + layer.bias[i]);
        break;
      }
      case "relu": x = x.map((v) => Math.max(0, v)); break;
      case "leakyrelu": x = x.map((v) => (v >= 0 ? v : 0.01 * v)); break;
      case "tanh": x = x.map(Math.tanh); break;
      case "sigmoid": x = x.map((v) => 1 / (1 + Math.exp(-v))); break;
      case "gelu": x = x.map((v) => 0.5 * v * (1 + erf(v / Math.SQRT2))); break;
      case "dropout": break;  // only while learning
    }
  }
  return x;
}

/** A saved AI playing its favourite move (load_agent: explore=False). A general AI brings
 *  its own menu (`own`, the UNIVERSAL_VARIANT one): it chooses on that menu, and the move
 *  is then given back as a number of the table's menu. */
export class NetworkPlayer implements Player {
  constructor(private layers: Layer[], private observer: Observer, private own: ActionTable | null = null) {}
  get memory(): boolean {
    return this.observer.memory;
  }
  act(s: GameState, seat: number, legal: number[], table?: ActionTable): number {
    const scores = forward(this.layers, this.observer.observe(s, seat));
    const options = this.own ? this.own.legal(s) : legal;
    let best = options[0];
    for (const i of options) if (scores[i] > scores[best]) best = i;
    return this.own ? table!.encode(this.own.decode(best)) : best;
  }
}

/** Read an exported network: a JSON description + all its numbers as float32. */
export function readLayers(spec: { layers: { type: string; in?: number; out?: number; size?: number;
  offset?: number }[] }, numbers: Float32Array): Layer[] {
  return spec.layers.map((l) => {
    if (l.type === "dense") {
      const w = l.in! * l.out!;
      return { type: "dense", in: l.in!, out: l.out!, weight: numbers.subarray(l.offset!, l.offset! + w),
        bias: numbers.subarray(l.offset! + w, l.offset! + w + l.out!) };
    }
    if (l.type === "layernorm") {
      return { type: "layernorm", size: l.size!, weight: numbers.subarray(l.offset!, l.offset! + l.size!),
        bias: numbers.subarray(l.offset! + l.size!, l.offset! + 2 * l.size!) };
    }
    return { type: l.type } as Layer;
  });
}
