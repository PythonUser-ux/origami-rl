// The rules: a line-by-line copy of origami_rl/engine/rules.py (same names in camelCase).
// The tests replay Python games through this file and check every step matches.

import {
  Card, CHARACTER, FARM, LEGENDARY, otherVersion, RICE_PAPER, SAVANNAH, SEA, SKY, buildDeck,
} from "./cards.ts";
import {
  AUTO, CHOOSE_PLAY, CHOOSE_PLAYER, COPY, DISCARD, DISCARD_POOL, DRAW, DRAW_LINE_SIZE, GIVE,
  HAND_LIMIT, MAIN, MOVE_TO, OBJECTIVE, PAY, PICK, PLACE, REPLACE_LINE, TAKE, TAKE_BACK, TAKE_DISCARD,
  TAKE_OR_PLAY, TAKE_POOL, USE_EFFECT, WOLF, Decision, GameState, PlayerState, decider,
  decision, gameOver,
} from "./state.ts";
import { OBJECTIVES, met } from "./objectives.ts";

const DRAW_LIMIT_FOLDS = 4, CALAMARO_FOLDS = 6, RAGNO_FOLDS = 6, PROCIONE_FOLDS = 3;
const HAND_SIZE_LIMIT = 8;
export const MAX_PICK_INDEX = 16;
const NOBILE_FOLDS = 6, MONACO_FOLDS = 3, OVERPAY = 1000;

// --- Actions ---------------------------------------------------------------------------
// Plain objects. key(action) is a text that is equal for equal actions (Python compares
// its frozen dataclasses by value; here we compare the keys).

export type Action =
  | { t: "StartDraw" } | { t: "Pass" } | { t: "UseEffect" } | { t: "PlayDiscard" }
  | { t: "FishDraw" } | { t: "TakeTopDiscard" }
  | { t: "PlayCard"; card: Card } | { t: "Take"; card: Card } | { t: "Pay"; card: Card }
  | { t: "Discard"; card: Card } | { t: "Give"; card: Card } | { t: "CopyEffect"; card: Card }
  | { t: "UseSpecial"; source: number } | { t: "Place"; collection: number }
  | { t: "PlaceBottom"; collection: number }
  | { t: "Pick"; offset: number; collection: number; index: number }
  | { t: "MoveTo"; collection: number; bottom: boolean }
  | { t: "ChoosePlayer"; offset: number }
  | { t: "ClaimObjective"; objective: number };

export function key(a: Action): string {
  switch (a.t) {
    case "PlayCard": case "Take": case "Pay": case "Discard": case "Give": case "CopyEffect":
      return `${a.t}:${a.card.name}`;
    case "UseSpecial": return `UseSpecial:${a.source}`;
    case "Place": case "PlaceBottom": return `${a.t}:${a.collection}`;
    case "Pick": return `Pick:${a.offset},${a.collection},${a.index}`;
    case "MoveTo": return `MoveTo:${a.collection},${a.bottom ? 1 : 0}`;
    case "ChoosePlayer": return `ChoosePlayer:${a.offset}`;
    case "ClaimObjective": return `ClaimObjective:${a.objective}`;
    default: return a.t;
  }
}

const PASS: Action = { t: "Pass" };

// --- Small helpers -----------------------------------------------------------------------

function distinct(cards: Card[]): Card[] {
  return [...new Set(cards)];
}

function removeFirst(cards: Card[], c: Card): void {
  const i = cards.indexOf(c);
  if (i < 0) throw new Error(`${c.name} not there`);
  cards.splice(i, 1);
}

export const isOrigami = (c: Card) => c.family >= 0;
const isCharacter = (c: Card) => c.family === CHARACTER;

export function active(s: GameState, effect: string): boolean {
  return s.characters.some((c) => c.effect === effect);
}
const n = (b: boolean) => (b ? 1 : 0);

const familiesCache = new Map<string, Set<number>>();
function familiesInGame(variant: string): Set<number> {
  if (!familiesCache.has(variant)) {
    familiesCache.set(variant, new Set(buildDeck(variant).filter(isOrigami).map((c) => c.family)));
  }
  return familiesCache.get(variant)!;
}

export function tops(p: PlayerState): [number, Card][] {
  const out: [number, Card][] = [];
  p.collections.forEach((c, i) => { if (c.length) out.push([i, c[c.length - 1]]); });
  return out;
}

function visible(p: PlayerState, effect: string): number {
  return tops(p).filter(([, c]) => c.effect === effect).length;
}

function collectionSizesOk(a: number, b: number): boolean {
  return Math.abs(a - b) <= 1;
}

export function legalCollections(p: PlayerState): number[] {
  const sizes = p.collections.map((c) => c.length);
  return [0, 1].filter((i) => sizes[i] + 1 - sizes[1 - i] <= 1);
}

export function paymentRange(c: Card, discount: number, s: GameState | null): [number, number] {
  let cost = c.cost;
  if (s && isOrigami(c)) cost += n(active(s, "musicista_rosso")) - n(active(s, "musicista_giallo"));
  cost = Math.max(0, cost);
  const high = s && active(s, "geisha_rosso") ? OVERPAY : cost;
  return [Math.max(0, cost - discount), high];
}

function reachableSums(cards: Card[]): Set<number> {
  let sums = new Set([0]);
  for (const c of cards) {
    const next = new Set(sums);
    for (const x of sums) next.add(x + c.folds);
    sums = next;
  }
  return sums;
}

function canFinishPaying(paid: number, cards: Card[], low: number, high: number): boolean {
  for (const x of reachableSums(cards)) if (low <= paid + x && paid + x <= high) return true;
  return false;
}

function canPlay(hand: Card[], c: Card, discount: number, s: GameState | null, inHand = true): boolean {
  const others = [...hand];
  if (inHand) removeFirst(others, c);
  const [low, high] = paymentRange(c, discount, s);
  return canFinishPaying(0, others, low, high);
}

function playable(s: GameState, p: PlayerState, o: { family?: number | null; only?: Card | null;
  discount?: number; free?: boolean; exclude?: string | null; characters?: boolean } = {}): Card[] {
  return distinct(p.hand).filter((c) =>
    (isOrigami(c) || (o.characters && isCharacter(c)))
    && (o.family == null || c.family === o.family)
    && (o.only == null || c === o.only)
    && (o.exclude == null || c.name !== o.exclude)
    && (o.free || canPlay(p.hand, c, o.discount ?? 0, s)));
}

function discardPlayable(s: GameState, p: PlayerState): boolean {
  if (!active(s, "geisha_giallo") || !s.discard.length) return false;
  const top = s.discard[s.discard.length - 1];
  return isOrigami(top) && canPlay(p.hand, top, 0, s, false);
}

function choosePlayOptions(s: GameState, p: PlayerState, d: Decision): Card[] {
  if (d.source === "line") {
    return distinct(s.drawLine).filter((c) => isOrigami(c)
      && (d.cost === null || c.cost === d.cost) && (d.family === null || c.family === d.family));
  }
  return playable(s, p, { family: d.family, only: d.card, discount: d.discount, free: d.free,
    exclude: d.exclude });
}

function payOptions(s: GameState, p: PlayerState, d: Decision): Card[] {
  const [low, high] = paymentRange(d.card!, d.discount, s);
  const options: Card[] = [];
  for (const c of distinct(p.hand)) {
    const paid = d.paid + c.folds;
    const rest = [...p.hand];
    removeFirst(rest, c);
    if (paid <= high && canFinishPaying(paid, rest, low, high)) options.push(c);
  }
  return options;
}

function takeFilter(s: GameState, d: Decision): Card[] {
  const line = distinct(s.drawLine);
  if (d.rule === "folds1") return line.filter((c) => c.folds === 1);
  if (d.rule === "most_folds") {
    const most = Math.max(0, ...line.map((c) => c.folds));
    return line.filter((c) => c.folds === most);
  }
  return line.filter((c) => d.family === null || c.family === d.family);
}

function exactPossible(cards: Card[], target: number): boolean {
  return reachableSums(cards).has(target);
}

function specialPossible(s: GameState, who: number, top: Card): boolean {
  const p = s.players[who];
  switch (top.effect) {
    case "razza": return playable(s, p, { family: SEA }).length > 0;
    case "delfino": return playable(s, p, { discount: 2 }).length > 0;
    case "squalo": return p.hand.some((c) => c.family === SEA);
    case "procione": return s.drawLine.length > 0 || s.discard.length > 0;
    case "volpe": return s.deck.length > 0 || s.discard.length > 0;
    case "avvoltoio": {   // take the top discard, then you MUST play 1 origami: only if one will be playable
      if (!s.discard.length) return false;
      const card = s.discard.pop()!;      // try it: as if the card were already taken...
      p.hand.push(card);
      const ok = playable(s, p).length > 0;
      p.hand.pop();                       // ...then put everything back as it was
      s.discard.push(card);
      return ok;
    }
    case "bruco": return p.hand.some((c) => c.effect === "farfalla");
    case "grillo": return s.drawLine.length > 0;
    case "ragno": return exactPossible(s.drawLine, RAGNO_FOLDS);
    default: return false;
  }
}

function topDiscardTakeable(s: GameState, d: Decision): boolean {
  return active(s, "mercante_rosso") && !d.exact && s.discard.length > 0
    && s.discard[s.discard.length - 1].folds <= d.budget;
}

function ownerOf(s: GameState, who: number, offset: number): number {
  return (who + offset) % s.players.length;
}

// --- Legal actions ------------------------------------------------------------------------

export function legalActions(s: GameState): Action[] {
  if (gameOver(s)) return [];
  const who = decider(s);
  const p = s.players[who];
  const d = s.pending[s.pending.length - 1];
  const actions: Action[] = [];
  const cards = (t: "PlayCard" | "Take" | "Pay" | "Discard" | "Give" | "CopyEffect", list: Card[]) => {
    for (const card of list) actions.push({ t, card } as Action);
  };

  switch (d.kind) {
    case MAIN: {
      actions.push({ t: "StartDraw" });
      if ((active(s, "pescatore_giallo") || active(s, "pescatore_rosso"))
          && (s.deck.length || s.discard.length)) actions.push({ t: "FishDraw" });
      cards("PlayCard", playable(s, p, { characters: true }));
      if (discardPlayable(s, p)) actions.push({ t: "PlayDiscard" });
      const seen = new Set<Card>();
      for (const [source, top] of tops(p)) {
        if (top.effectType !== "special_action" || seen.has(top)) continue;
        if (s.placedThisTurn.has(`${who},${source}`) || s.specialsUsed.has(`${who},${source}`)) continue;
        seen.add(top);
        if (specialPossible(s, who, top)) actions.push({ t: "UseSpecial", source });
      }
      break;
    }
    case OBJECTIVE:   // take any Objective met now, or pass
      for (const objective of objectivesMet(s, who)) actions.push({ t: "ClaimObjective", objective });
      actions.push(PASS);
      break;
    case DRAW: {
      for (const c of distinct(s.drawLine)) {
        if (c.folds > d.budget) continue;
        if (d.exact) {
          const rest = [...s.drawLine];
          removeFirst(rest, c);
          if (!exactPossible(rest, d.budget - c.folds)) continue;
        }
        actions.push({ t: "Take", card: c });
      }
      if (topDiscardTakeable(s, d)) actions.push({ t: "TakeTopDiscard" });
      if (!d.exact || !actions.length) actions.push(PASS);
      break;
    }
    case CHOOSE_PLAY:
      cards("PlayCard", choosePlayOptions(s, p, d));
      if (d.optional || !actions.length) actions.push(PASS);
      break;
    case PAY: {
      cards("Pay", payOptions(s, p, d));
      const [low, high] = paymentRange(d.card!, d.discount, s);
      if (low <= d.paid && d.paid <= high) actions.push(PASS);
      break;
    }
    case PLACE:
      for (const i of legalCollections(p)) actions.push({ t: "Place", collection: i });
      if (d.card && d.card.effect === "serpente") {
        for (const i of legalCollections(p)) actions.push({ t: "PlaceBottom", collection: i });
      }
      break;
    case TAKE:
      cards("Take", takeFilter(s, d));
      if (d.optional || !actions.length) actions.push(PASS);
      break;
    case DISCARD:
      cards("Discard", distinct(p.hand).filter((c) => d.family === null || c.family === d.family));
      if (d.optional || !actions.length) actions.push(PASS);
      break;
    case HAND_LIMIT:
      cards("Discard", distinct(p.hand));
      break;
    case USE_EFFECT:
      actions.push({ t: "UseEffect" }, PASS);
      break;
    case TAKE_OR_PLAY:
      cards("Take", distinct(s.drawLine).filter((c) => c.family === d.family));
      cards("PlayCard", playable(s, p, { family: d.family }));
      actions.push(PASS);
      break;
    case TAKE_POOL: case TAKE_BACK: case TAKE_DISCARD: {
      const source = d.kind === TAKE_POOL ? s.pool : d.kind === TAKE_BACK ? d.cards : s.discard;
      cards("Take", distinct(source));
      if (d.optional || !actions.length) actions.push(PASS);
      break;
    }
    case DISCARD_POOL:
      cards("Discard", distinct(s.pool));
      break;
    case GIVE:
      cards("Give", distinct(p.hand));
      break;
    case COPY:
      cards("CopyEffect", copyOptions(s, who, d));
      actions.push(PASS);
      break;
    case PICK:
      actions.push(...pickOptions(s, who, d), PASS);
      break;
    case MOVE_TO:
      actions.push(...moveOptions(s));
      break;
    case CHOOSE_PLAYER:
      for (let k = 1; k < s.players.length; k++) {
        if (s.players[ownerOf(s, who, k)].hand.length) actions.push({ t: "ChoosePlayer", offset: k });
      }
      actions.push(PASS);
      break;
    case WOLF:
      if (p.hand.includes(RICE_PAPER)) actions.push({ t: "Discard", card: RICE_PAPER });
      actions.push(PASS);
      break;
    case REPLACE_LINE:
      cards("Discard", distinct(s.drawLine));
      actions.push(PASS);
      break;
  }
  return actions.length ? actions : [PASS];
}

// The effects that use another card's effect: never copied themselves (else Pappagallo ->
// Unicorno -> Pappagallo -> ... forever; rules.py COPYING).
const COPYING = ["pappagallo", "unicorno"];

function copyOptions(s: GameState, who: number, d: Decision): Card[] {
  let list: Card[];
  if (d.rule === "own") list = tops(s.players[who]).map(([, c]) => c);
  else list = s.players.flatMap((p) => tops(p).map(([, c]) => c)).concat(s.drawLine);
  return distinct(list).filter((c) => c.effectType === "instant" && !COPYING.includes(c.effect));
}

function pickOptions(s: GameState, who: number, d: Decision): Action[] {
  const offsets = d.rule === "own" ? [0] : [...Array(s.players.length).keys()];
  const picks: Action[] = [];
  for (const offset of offsets) {
    const owner = s.players[ownerOf(s, who, offset)];
    owner.collections.forEach((collection, col) => {
      const first = d.rule === "own" ? 0 : 1;
      for (let index = first; index < Math.min(collection.length, MAX_PICK_INDEX); index++) {
        picks.push({ t: "Pick", offset, collection: col, index });
      }
    });
  }
  return picks;
}

function moveOptions(s: GameState): Action[] {
  const [owner, col] = s.picked!;
  const sizes = s.players[owner].collections.map((c) => c.length);
  sizes[col] -= 1;
  const options: Action[] = [];
  for (const dest of [0, 1]) {
    const next = [...sizes];
    next[dest] += 1;
    if (collectionSizesOk(next[0], next[1])) {
      options.push({ t: "MoveTo", collection: dest, bottom: false },
        { t: "MoveTo", collection: dest, bottom: true });
    }
  }
  return options;
}

// --- The deck, the Draw Line and Rice Paper --------------------------------------------------

function drawFromDeck(s: GameState): Card | null {
  if (!s.deck.length) {
    reshuffleDiscard(s);
    if (!s.deck.length) return null;
  }
  const c = s.deck.pop()!;
  if (!s.deck.length) {
    s.deckRunouts += 1;
    reshuffleDiscard(s);
    if (s.deckRunouts === 2 && s.turnsLeft === null) {
      s.turnsLeft = turnsAfterTrigger(s);
      s.endTriggeredThisTurn = true;
    }
  }
  return c;
}

function turnsAfterTrigger(s: GameState): number {
  const np = s.players.length;
  const k = (((s.currentPlayer - s.startingPlayer) % np) + np) % np;
  return 2 * np - 1 - k;
}

function reshuffleDiscard(s: GameState): void {
  s.deck = s.discard;
  s.discard = [];
  s.rng.shuffle(s.deck);
}

function lineSize(s: GameState): number {
  return DRAW_LINE_SIZE + n(active(s, "mercante_giallo"));
}

function refillDrawLine(s: GameState): void {
  while (s.drawLine.length < lineSize(s)) {
    const c = drawFromDeck(s);
    if (c === null) break;
    s.drawLine.push(c);
  }
}

function drawIntoHand(s: GameState, p: PlayerState, count: number): void {
  for (let i = 0; i < count; i++) {
    const c = drawFromDeck(s);
    if (c !== null) p.hand.push(c);
  }
}

function drawRice(s: GameState, p: PlayerState, count: number): void {
  const k = Math.min(count, s.rice);
  s.rice -= k;
  const got = Array(k).fill(RICE_PAPER);
  p.hand.push(...got);
  learn(s, s.players.indexOf(p), got);
}

function throwAway(s: GameState, c: Card): void {
  if (c === RICE_PAPER) s.rice += 1;
  else s.discard.push(c);
}

function takeFromLine(s: GameState, p: PlayerState, c: Card): void {
  removeFirst(s.drawLine, c);
  p.hand.push(c);
  learn(s, s.players.indexOf(p), [c]);
}

// --- Who knows what (state.known) -------------------------------------------------------------

export function startTracking(s: GameState): void {
  const np = s.players.length;
  s.known = Array.from({ length: np }, () => Array.from({ length: np }, () => [] as Card[]));
}

function learn(s: GameState, owner: number, cards: Card[], viewers: number[] | null = null): void {
  if (!s.known) return;
  const list = viewers ?? [...Array(s.players.length).keys()];
  for (const v of list) if (v !== owner) s.known[v][owner].push(...cards);
}

function hideFromOthers(s: GameState, owner: number, insiders: number[]): void {
  if (!s.known) return;
  for (let v = 0; v < s.players.length; v++) {
    if (v !== owner && !insiders.includes(v)) s.known[v][owner] = [];
  }
}

function counter(cards: Card[]): Map<Card, number> {
  const m = new Map<Card, number>();
  for (const c of cards) m.set(c, (m.get(c) ?? 0) + 1);
  return m;
}

function forgetWhatLeft(s: GameState, before: Map<Card, number>[]): void {
  s.players.forEach((p, owner) => {
    const now = counter(p.hand);
    const left: [Card, number][] = [];
    for (const [c, k] of before[owner]) {
      const gone = k - (now.get(c) ?? 0);
      if (gone > 0) left.push([c, gone]);
    }
    for (let v = 0; v < s.players.length; v++) {
      const known = s.known![v][owner];
      for (const [c, k] of left) {
        for (let i = 0; i < k; i++) {
          const at = known.indexOf(c);
          if (at >= 0) known.splice(at, 1);
        }
      }
      for (const [c, k] of counter(known)) {
        const extra = k - (now.get(c) ?? 0);
        for (let i = 0; i < extra; i++) known.splice(known.indexOf(c), 1);
      }
    }
  });
}

function butterflyTarget(s: GameState, who: number): number {
  const np = s.players.length;
  const others = Array.from({ length: np - 1 }, (_, k) => (who + k + 1) % np);
  const unknown = (seat: number) => s.players[seat].hand.length - (s.known ? s.known[who][seat].length : 0);
  let best = others[0];
  for (const seat of others) if (unknown(seat) > unknown(best)) best = seat;
  return best;
}

// --- Applying an action -----------------------------------------------------------------------

export function applyAction(s: GameState, action: Action): void {
  if (!s.known) {
    applyActionInner(s, action);
    return;
  }
  const before = s.players.map((p) => counter(p.hand));
  applyActionInner(s, action);
  forgetWhatLeft(s, before);
}

function applyActionInner(s: GameState, a: Action): void {
  resolve(s, a);
  const top = s.pending[s.pending.length - 1];
  if (!top || top.kind === MAIN) s.cause = null;   // nothing being resolved any more
}

function resolve(s: GameState, a: Action): void {
  const k = key(a);
  if (!legalActions(s).some((x) => key(x) === k)) throw new Error(`illegal action: ${k}`);
  const who = decider(s);
  const p = s.players[who];
  const d = s.pending.pop()!;
  const passed = a.t === "Pass";

  switch (d.kind) {
    case MAIN:
      if (a.t === "StartDraw") {
        if (active(s, "nobile_giallo") && s.drawLine.length) {
          s.pending.push(decision(REPLACE_LINE, { player: who, budget: drawBudget(s, who) }));
        } else pushDraw(s, who, drawBudget(s, who), false, true);
      } else if (a.t === "PlayCard") startPlaying(s, who, a.card);
      else if (a.t === "PlayDiscard") startPlaying(s, who, s.discard[s.discard.length - 1], { fromDiscard: true });
      else if (a.t === "FishDraw") {
        if (active(s, "pescatore_giallo")) {
          if (s.discard.length) {
            p.hand.push(s.discard.pop()!);
            learn(s, who, [p.hand[p.hand.length - 1]]);
          }
          drawIntoHand(s, p, 1);
        } else drawIntoHand(s, p, 2);
      } else if (a.t === "UseSpecial") {
        s.specialsUsed.add(`${who},${a.source}`);
        useSpecial(s, who, a.source);
      }
      break;
    case DRAW:
      if (a.t === "Take") {
        takeFromLine(s, p, a.card);
        pushDraw(s, who, d.budget - a.card.folds, d.exact, d.rule === "action");
      } else if (a.t === "TakeTopDiscard") {
        const c = s.discard.pop()!;
        p.hand.push(c);
        learn(s, who, [c]);
        pushDraw(s, who, d.budget - c.folds, false, d.rule === "action");
      } else finishDraw(s, who, d.rule === "action");
      break;
    case CHOOSE_PLAY:
      if (a.t === "PlayCard") {
        startPlaying(s, who, a.card, { discount: d.discount, free: d.free, fromLine: d.source === "line" });
      }
      break;
    case PAY:
      if (a.t === "Pay") {
        removeFirst(p.hand, a.card);
        throwAway(s, a.card);
        s.inPlayPaid.push(a.card);
        d.paid += a.card.folds;
        pushPayIfNeeded(s, p, d);
      }
      break;
    case PLACE:
      place(s, who, a as { t: "Place" | "PlaceBottom"; collection: number });
      break;
    case TAKE:
      if (a.t === "Take") {
        takeFromLine(s, p, a.card);
        refillDrawLine(s);
        if (d.rule === "granchio") {
          s.pending.push(decision(CHOOSE_PLAY, { player: who, card: a.card, optional: true }));
        } else if (d.rule === "grillo") {
          s.pending.push(decision(CHOOSE_PLAY, { player: who, optional: true, family: a.card.family,
            exclude: a.card.name }));
        }
      }
      break;
    case DISCARD: case HAND_LIMIT:
      if (a.t === "Discard") {
        removeFirst(p.hand, a.card);
        if (d.rule === "to_pool" && a.card !== RICE_PAPER) s.pool.push(a.card);
        else throwAway(s, a.card);
        if (d.count) drawIntoHand(s, p, d.count);
      } else if (d.count && d.rule === "always_draw") drawIntoHand(s, p, d.count);
      break;
    case USE_EFFECT:
      if (!passed) runEffect(s, who, d.card!, d.cards, d.count);
      break;
    case TAKE_OR_PLAY:
      if (a.t === "Take") {
        takeFromLine(s, p, a.card);
        refillDrawLine(s);
      } else if (a.t === "PlayCard") startPlaying(s, who, a.card);
      break;
    case TAKE_POOL:
      if (a.t === "Take") {
        removeFirst(s.pool, a.card);
        p.hand.push(a.card);
        learn(s, who, [a.card]);
      }
      s.discard.push(...s.pool);
      s.pool = [];
      break;
    case TAKE_BACK: case TAKE_DISCARD:
      if (a.t === "Take") {
        removeLast(s.discard, a.card);
        p.hand.push(a.card);
        learn(s, who, [a.card]);
      }
      break;
    case DISCARD_POOL:
      if (a.t === "Discard") {
        removeFirst(s.pool, a.card);
        s.discard.push(a.card);
      }
      p.hand.push(...s.pool);
      s.pool = [];
      break;
    case GIVE:
      if (a.t === "Give") {
        removeFirst(p.hand, a.card);
        const receiver = (((who + d.direction) % s.players.length) + s.players.length) % s.players.length;
        s.gives.push([who, receiver, a.card]);
        hideFromOthers(s, who, []);
      }
      break;
    case COPY:
      if (a.t === "CopyEffect") runEffect(s, who, a.card, d.cards, d.count);
      break;
    case PICK:
      if (a.t === "Pick") {
        const owner = ownerOf(s, who, a.offset);
        if (d.rule === "own") {
          s.picked = [owner, a.collection, a.index];
          s.pending.push(decision(MOVE_TO, { player: who }));
        } else {
          const collection = s.players[owner].collections[a.collection];
          collection.unshift(collection.splice(a.index, 1)[0]);
        }
      }
      break;
    case MOVE_TO:
      if (a.t === "MoveTo") {
        const [owner, col, index] = s.picked!;
        s.picked = null;
        const collections = s.players[owner].collections;
        const c = collections[col].splice(index, 1)[0];
        if (a.bottom) collections[a.collection].unshift(c);
        else collections[a.collection].push(c);
      }
      break;
    case CHOOSE_PLAYER:
      if (a.t === "ChoosePlayer") {
        const seat = ownerOf(s, who, a.offset);
        const other = s.players[seat];
        const taken = other.hand.splice(s.rng.randrange(other.hand.length), 1)[0];
        removeFirst(p.hand, RICE_PAPER);
        other.hand.push(RICE_PAPER);
        p.hand.push(taken);
        learn(s, seat, [RICE_PAPER]);
        learn(s, who, [taken], [seat]);
        hideFromOthers(s, seat, [who]);
      }
      break;
    case WOLF:
      if (a.t === "Discard") {
        removeFirst(p.hand, RICE_PAPER);
        s.rice += 1;
        drawIntoHand(s, p, 1);
        s.pending.push(decision(WOLF, { player: who, cause: [who, "Lupo bianco"] }));
      }
      break;
    case OBJECTIVE:   // Objectives expansion
      if (a.t === "ClaimObjective") {
        p.objective = a.objective;
        s.objectives.splice(s.objectives.indexOf(a.objective), 1);
      } else for (const i of objectivesMet(s, who)) p.declined.add(i);
      break;
    case REPLACE_LINE:
      if (a.t === "Discard") {
        removeFirst(s.drawLine, a.card);
        s.discard.push(a.card);
        refillDrawLine(s);
      }
      pushDraw(s, who, d.budget, false, true);
      break;
  }
  continueTurn(s);
}

function removeLast(cards: Card[], c: Card): void {
  const i = cards.lastIndexOf(c);
  if (i >= 0) cards.splice(i, 1);
}

export function drawBudget(s: GameState, who: number): number {
  let budget = DRAW_LIMIT_FOLDS;
  if (visible(s.players[who], "mesosauro")) {
    budget = Math.max(budget, 3 + ownHandModifiers(s.players[who]) + ninja(s));
  }
  if (active(s, "nobile_rosso")) budget = Math.max(budget, NOBILE_FOLDS);
  return budget;
}

function pushDraw(s: GameState, who: number, budget: number, exact = false, isAction = false): void {
  let fits = s.drawLine.some((c) => c.folds <= budget);
  fits = fits || topDiscardTakeable(s, decision(DRAW, { budget, exact }));
  if (exact) fits = budget > 0 && exactPossible(s.drawLine, budget);
  if (fits) {
    s.pending.push(decision(DRAW, { player: who, budget, exact, rule: isAction ? "action" : "" }));
  } else finishDraw(s, who, isAction);
}

function finishDraw(s: GameState, who: number, isAction: boolean): void {
  refillDrawLine(s);
  const p = s.players[who];
  if (isAction && visible(p, "lupo_bianco") && p.hand.includes(RICE_PAPER)) {
    s.pending.push(decision(WOLF, { player: who, cause: [who, "Lupo bianco"] }));
  }
}

function startPlaying(s: GameState, who: number, c: Card, o: { discount?: number; free?: boolean;
  fromLine?: boolean; fromDiscard?: boolean } = {}): void {
  const p = s.players[who];
  if (o.fromLine) {
    removeFirst(s.drawLine, c);
    refillDrawLine(s);
  } else if (o.fromDiscard) s.discard.pop();
  else removeFirst(p.hand, c);
  s.inPlay = c;
  s.inPlayPaid = [];
  if (isCharacter(c)) s.pending.push(decision(AUTO, { player: who, card: c, rule: "character" }));
  else s.pending.push(decision(PLACE, { player: who, card: c }));
  if (!o.free) pushPayIfNeeded(s, p, decision(PAY, { player: who, card: c, discount: o.discount ?? 0 }));
}

function pushPayIfNeeded(s: GameState, p: PlayerState, d: Decision): void {
  const [low] = paymentRange(d.card!, d.discount, s);
  if (d.paid >= low && !payOptions(s, p, d).length) return;
  s.pending.push(d);
}

function place(s: GameState, who: number, a: { t: "Place" | "PlaceBottom"; collection: number }): void {
  const p = s.players[who];
  const c = s.inPlay!;
  const paid = s.inPlayPaid;
  s.inPlay = null;
  s.inPlayPaid = [];
  const col = a.collection;
  if (a.t === "PlaceBottom") p.collections[col].unshift(c);
  else {
    p.collections[col].push(c);
    s.placedThisTurn.add(`${who},${col}`);
  }
  if ((c.cost === 4 || c.cost === 6) && visible(p, "caimano")) extraAction(s, who);
  if (c.effectType === "instant") instantEffect(s, who, c, paid, col);
}

function extraAction(s: GameState, who: number): void {
  if (who === s.currentPlayer) s.pending.push(decision(MAIN, { player: who }));
}

function everyoneFrom(s: GameState, who: number): number[] {
  return Array.from({ length: s.players.length }, (_, i) => (who + i) % s.players.length);
}

function pushForEveryone(s: GameState, who: number, make: (seat: number) => Decision[]): void {
  for (const seat of everyoneFrom(s, who).reverse()) {
    for (const d of make(seat)) {
      d.cause = s.cause;     // (the others' effects may come in between)
      s.pending.push(d);
    }
  }
}

// --- Special Actions -------------------------------------------------------------------------

function useSpecial(s: GameState, who: number, source: number): void {
  const p = s.players[who];
  const top = p.collections[source][p.collections[source].length - 1];
  s.cause = [who, top.name];   // what follows is this card's doing
  const push = (d: Decision) => s.pending.push(d);
  switch (top.effect) {
    case "razza":
      push(decision(AUTO, { player: who, rule: "draw", count: 1 }));
      push(decision(CHOOSE_PLAY, { player: who, family: SEA }));
      break;
    case "delfino": push(decision(CHOOSE_PLAY, { player: who, discount: 2 })); break;
    case "squalo": push(decision(DISCARD, { player: who, family: SEA, count: 3 })); break;
    case "procione":
      if (s.discard.length) {
        p.hand.push(s.discard.pop()!);
        learn(s, who, [p.hand[p.hand.length - 1]]);
      }
      pushDraw(s, who, PROCIONE_FOLDS);
      break;
    case "volpe":
      for (let i = 0; i < 3; i++) {
        const c = drawFromDeck(s);
        if (c !== null) s.pool.push(c);
      }
      if (s.pool.length) push(decision(DISCARD_POOL, { player: who }));
      break;
    case "avvoltoio":
      p.hand.push(s.discard.pop()!);
      learn(s, who, [p.hand[p.hand.length - 1]]);
      push(decision(CHOOSE_PLAY, { player: who }));   // must play one (checked before: one is playable)
      break;
    case "bruco": {
      const caterpillar = p.collections[source].pop()!;
      s.discard.push(caterpillar);
      const butterfly = p.hand.find((c) => c.effect === "farfalla")!;
      removeFirst(p.hand, butterfly);
      p.collections[source].push(butterfly);
      break;
    }
    case "grillo": push(decision(TAKE, { player: who, rule: "grillo" })); break;
    case "ragno": pushDraw(s, who, RAGNO_FOLDS, true); break;
  }
}

// --- Instant effects -----------------------------------------------------------------------------

const CONFIRM_FIRST = new Set(["gatto", "cane", "gufo", "colomba", "gazza", "ghepardo", "zebra",
  "rinoceronte", "gorilla", "elefante", "pterodattilo", "rana_dorata", "fenice", "leprecauno",
  "volpe_a_nove_code", "unicorno", "drago", "oni", "lepre_artica", "foca", "pinguino", "renna"]);

function instantEffect(s: GameState, who: number, c: Card, paid: Card[], col: number): void {
  s.cause = [who, c.name];   // what follows is this card's doing
  if (CONFIRM_FIRST.has(c.effect)) {
    if (c.effect === "pterodattilo" && s.players[who].hand.length < 4) return;
    s.pending.push(decision(USE_EFFECT, { player: who, card: c, cards: [...paid], count: col }));
  } else runEffect(s, who, c, paid, col);
}

function runEffect(s: GameState, who: number, c: Card, paid: Card[], col: number): void {
  const p = s.players[who];
  const push = (d: Decision) => s.pending.push(d);
  const others = everyoneFrom(s, who).filter((seat) => seat !== who);
  switch (c.effect) {
    case "pesciolino": push(decision(CHOOSE_PLAY, { player: who, optional: true })); break;
    case "conchiglia":
      push(decision(CHOOSE_PLAY, { player: who, family: SEA, discount: 1, optional: true })); break;
    case "granchio":
      if (s.drawLine.some((x) => x.family === SEA)) {
        push(decision(TAKE, { player: who, family: SEA, optional: true, rule: "granchio" }));
      }
      break;
    case "calamaro": if (!p.hand.length) pushDraw(s, who, CALAMARO_FOLDS); break;
    case "gatto": drawIntoHand(s, p, 1); break;
    case "cane": {
      let sheep = 0;
      for (const q of s.players) for (const [, x] of tops(q)) if (x.effect === "pecora") sheep++;
      for (const x of s.drawLine) if (x.effect === "pecora") sheep++;
      drawIntoHand(s, p, 1 + sheep);
      break;
    }
    case "pecora": push(decision(TAKE_OR_PLAY, { player: who, family: FARM })); break;
    case "maiale": {
      const back = paid.filter((x) => x !== RICE_PAPER);
      if (back.length) push(decision(TAKE_BACK, { player: who, cards: back, optional: true }));
      break;
    }
    case "pulcino": push(decision(TAKE_OR_PLAY, { player: who, family: SKY })); break;
    case "pappagallo": push(decision(COPY, { player: who, card: c, cards: [...paid], count: col })); break;
    case "gufo":
      for (const seat of [...others].reverse()) {
        if (s.players[seat].hand.length) push(decision(DISCARD, { player: seat }));
      }
      break;
    case "colomba":
      for (const seat of others) {
        const other = s.players[seat];
        if (other.hand.length) {
          p.hand.push(other.hand.splice(s.rng.randrange(other.hand.length), 1)[0]);
          learn(s, who, [p.hand[p.hand.length - 1]], [seat]);
          hideFromOthers(s, seat, [who]);
        }
        drawIntoHand(s, other, 1);
      }
      break;
    case "gazza":
      push(decision(TAKE_POOL, { player: who }));
      for (const seat of [...others].reverse()) {
        if (s.players[seat].hand.length) push(decision(DISCARD, { player: seat, rule: "to_pool" }));
      }
      break;
    case "aquila":
      if (s.drawLine.length) push(decision(TAKE, { player: who, rule: "most_folds", optional: true }));
      break;
    case "ghepardo": extraAction(s, who); break;
    case "zebra":
      push(decision(AUTO, { player: who, rule: "draw", count: 1 }));
      pushGives(s, who, [-1]);
      break;
    case "rinoceronte":
      s.discard.push(...s.drawLine);
      s.drawLine = [];
      refillDrawLine(s);
      extraAction(s, who);
      break;
    case "gorilla":
      for (const x of s.drawLine.filter((x) => x.family === SAVANNAH)) takeFromLine(s, p, x);
      refillDrawLine(s);
      break;
    case "elefante":
      drawIntoHand(s, p, 1);
      push(decision(CHOOSE_PLAY, { player: who, optional: true }));
      break;
    case "scimmia":
      if (p.hand.length) push(decision(DISCARD, { player: who, optional: true, count: 2 }));
      break;
    case "leone":
      push(decision(CHOOSE_PLAY, { player: who, family: SAVANNAH, free: true, optional: true }));
      break;
    case "mosca":
      if (s.drawLine.some((x) => x.folds === 1)) {
        push(decision(TAKE, { player: who, rule: "folds1", optional: true }));
      }
      break;
    case "farfalla":
      s.lookRequest = who;
      if (s.known) {
        const target = butterflyTarget(s, who);
        s.known[who][target] = [...s.players[target].hand];
      }
      break;
    case "pterodattilo": if (p.hand.length >= 4) extraAction(s, who); break;
    case "piranha":
      if (p.collections.some((x) => x.length)) push(decision(PICK, { player: who, rule: "own" }));
      break;
    case "bradipo":
      if (s.players.some((q) => q.collections.some((x) => x.length > 1))) {
        push(decision(PICK, { player: who, rule: "any" }));
      }
      break;
    case "formichiere":
      if (s.drawLine.some((x) => x.cost === 2)) {
        push(decision(CHOOSE_PLAY, { player: who, source: "line", cost: 2, free: true, optional: true }));
      }
      break;
    case "rana_dorata":
      for (const x of s.drawLine.filter((x) => x.folds === 1 || x.folds === 2)) takeFromLine(s, p, x);
      refillDrawLine(s);
      break;
    case "fenice":
      pushForEveryone(s, who, (seat) => [decision(DISCARD, { player: seat, count: 2, rule: "always_draw" })]);
      break;
    case "leprecauno":
      for (const seat of everyoneFrom(s, who)) drawIntoHand(s, s.players[seat], 1);
      break;
    case "volpe_a_nove_code": pushGives(s, who, [+1, -1]); break;
    case "unicorno":
      pushForEveryone(s, who, (seat) => [decision(COPY, { player: seat, card: c, rule: "own", count: col })]);
      break;
    case "drago":
      pushForEveryone(s, who, (seat) => [decision(CHOOSE_PLAY, { player: seat, optional: true })]);
      break;
    case "oni":
      pushForEveryone(s, who, (seat) => [decision(DISCARD, { player: seat }), decision(DISCARD, { player: seat })]);
      break;
    case "lepre_artica": drawRice(s, p, 1); break;
    case "foca": drawRice(s, p, 3); break;
    case "renna": for (const seat of everyoneFrom(s, who)) drawRice(s, s.players[seat], 2); break;
    case "pinguino": drawRice(s, p, Math.max(0, p.collections[col].length - 1)); break;
    case "volpe_artica":
      if (p.hand.includes(RICE_PAPER)) push(decision(CHOOSE_PLAYER, { player: who }));
      break;
    case "tricheco":
      if (paid.includes(RICE_PAPER) && s.discard.length) {
        push(decision(TAKE_DISCARD, { player: who, optional: true }));
      }
      break;
  }
}

function pushGives(s: GameState, who: number, directions: number[]): void {
  s.pending.push(decision(AUTO, { player: who, rule: "gives" }));
  pushForEveryone(s, who, (seat) => s.players[seat].hand.length
    ? [...directions].reverse().map((direction) => decision(GIVE, { player: seat, direction }))
    : []);
}

// --- Ongoing effects: hand limit -------------------------------------------------------------

function ownHandModifiers(p: PlayerState): number {
  let raptors = 0;
  for (const col of p.collections) for (const c of col) if (c.effect === "velociraptor") raptors++;
  return visible(p, "stegosauro") + 3 * visible(p, "brontosauro")
    + raptors * visible(p, "velociraptor") - visible(p, "spettro");
}

export function handLimit(s: GameState, who: number): number {
  const p = s.players[who];
  let othersSpettro = 0;
  s.players.forEach((q, i) => { if (i !== who) othersSpettro += visible(q, "spettro"); });
  return Math.max(0, HAND_SIZE_LIMIT + ownHandModifiers(p) - othersSpettro + ninja(s));
}

/** The cards that move this player's hand limit away from 8, as [owner seat (null: a
 *  Character in the middle), card name, change]. handLimit() is 8 plus these changes. */
export function handLimitChanges(s: GameState, who: number): [number | null, string, number][] {
  const changes = new Map<string, [number | null, string, number]>();
  const add = (seat: number | null, name: string, change: number) => {
    const key = `${seat}|${name}`;
    const was = changes.get(key);
    changes.set(key, [seat, name, (was ? was[2] : 0) + change]);
  };
  const p = s.players[who];
  let raptors = 0;
  for (const col of p.collections) for (const c of col) if (c.effect === "velociraptor") raptors++;
  const gives: Record<string, number> = { stegosauro: 1, brontosauro: 3, velociraptor: raptors, spettro: -1 };
  for (const col of p.collections) {
    const top = col[col.length - 1];
    if (top && top.effect in gives) add(who, top.name, gives[top.effect]);
  }
  s.players.forEach((q, seat) => {
    if (seat === who) return;
    for (const col of q.collections) {
      const top = col[col.length - 1];
      if (top?.effect === "spettro") add(seat, top.name, -1);
    }
  });
  for (const c of s.characters) {
    if (c.effect === "ninja_giallo") add(null, c.name, -1);
    if (c.effect === "ninja_rosso") add(null, c.name, 1);
  }
  return [...changes.values()].filter(([, , change]) => change !== 0);
}

function ninja(s: GameState): number {
  return n(active(s, "ninja_rosso")) - n(active(s, "ninja_giallo"));
}

function putCharacter(s: GameState, who: number, c: Card): void {
  s.cause = [who, c.name];
  s.inPlay = null;
  s.inPlayPaid = [];
  const other = otherVersion(c);
  if (s.characters.includes(other)) {
    removeFirst(s.characters, other);
    s.discard.push(other);
  }
  s.characters.push(c);
  refillDrawLine(s);
  s.pending.push(decision(CHOOSE_PLAY, { player: who, source: "line", free: true, optional: true }));
}

// --- End of turn ------------------------------------------------------------------------------

function continueTurn(s: GameState): void {
  while (s.pending.length && s.pending[s.pending.length - 1].kind === AUTO) {
    const job = s.pending.pop()!;
    if (job.rule === "draw") drawIntoHand(s, s.players[job.player!], job.count);
    else if (job.rule === "gives") {
      for (const [giver, receiver, c] of s.gives) {
        s.players[receiver].hand.push(c);
        learn(s, receiver, [c], [giver]);
      }
      s.gives = [];
    } else if (job.rule === "character") putCharacter(s, job.player!, job.card!);
  }
  if (s.pending.length) return;
  if (s.objectives.length && offerObjectives(s)) return;   // somebody may take an Objective

  const current = s.currentPlayer;
  if (!s.players[current].hand.length && !s.monkUsed && !gameOver(s)) {
    if (active(s, "monaco_giallo")) {
      s.monkUsed = true;
      drawIntoHand(s, s.players[current], 1);
    } else if (active(s, "monaco_rosso")) {
      s.monkUsed = true;
      pushDraw(s, current, MONACO_FOLDS);
      if (s.pending.length) return;
    }
  }
  if (s.players[current].hand.length > handLimit(s, current)) {
    s.pending.push(decision(HAND_LIMIT, { player: current }));
    return;
  }
  if (s.turnsLeft !== null && !s.endTriggeredThisTurn) s.turnsLeft -= 1;
  s.endTriggeredThisTurn = false;
  s.placedThisTurn = new Set();
  s.specialsUsed = new Set();
  s.monkUsed = false;
  if (!gameOver(s)) {
    s.currentPlayer = (current + 1) % s.players.length;
    s.pending.push(decision(MAIN));
  }
}

// --- Scoring -----------------------------------------------------------------------------------

export function cardScore(c: Card, collection: Card[], p: PlayerState | null = null,
  s: GameState | null = null, index: number | null = null): number {
  let points = c.points;
  const e = c.effect;
  if (e === "balena") points += collection.filter((x) => x.family === SEA).length - 1;
  else if (e === "ara" && index !== null) {
    const neighbours = collection.slice(Math.max(0, index - 1), index).concat(collection.slice(index + 1, index + 2));
    if (neighbours.some((x) => x.effect === "ara")) points += 3;
  }
  if (!p) return points;
  const all = [...p.collections[0], ...p.collections[1]];
  if (e === "coniglio") points += Math.floor(p.hand.length / 2);
  else if (e === "gallina") points += 2 * all.filter((x) => x.effect === "pulcino").length;
  else if (e === "ape") points += all.filter((x) => x.family === c.family).length;
  else if (e === "formica") { if (all.filter((x) => x.effect === "formica").length >= 2) points = 5; }
  else if (e === "tirannosauro") points += p.hand.length;
  else if (e === "anaconda") {
    const sums = p.collections.map((col) => col.reduce((t, x) => t + x.points, 0));
    points += Math.abs(sums[0] - sums[1]);
  } else if (e === "orso_polare") points += p.hand.filter((x) => x === RICE_PAPER).length;
  else if (e === "triceratopo" && s) points += 2 * s.players.filter((q) => q.hand.length < p.hand.length).length;
  return points;
}

/** The Objectives on the table that this player's collections meet now. */
export function objectivesMet(s: GameState, who: number): number[] {
  const p = s.players[who];
  return s.objectives.filter((i) => met(i, p.collections, s.variant));
}

/** Objectives expansion: ask the first player (from the one whose turn it is) who has no
 *  Objective and meets one not passed on. Passed ones no longer met are forgotten. */
function offerObjectives(s: GameState): boolean {
  for (const who of everyoneFrom(s, s.currentPlayer)) {
    const p = s.players[who];
    if (p.objective !== null) continue;
    const now = objectivesMet(s, who);
    for (const i of [...p.declined]) if (!now.includes(i)) p.declined.delete(i);
    if (now.some((i) => !p.declined.has(i))) {
      s.pending.push(decision(OBJECTIVE, { player: who, optional: true }));
      return true;
    }
  }
  return false;
}

export function score(p: PlayerState, s: GameState | null = null): number {
  let total = 0;
  for (const col of p.collections) col.forEach((c, i) => { total += cardScore(c, col, p, s, i); });
  if (p.objective !== null) total += OBJECTIVES[p.objective].points;   // Objectives expansion
  if (s) total += kappaBonus(s, p) + characterBonus(s, p);
  return total;
}

function characterBonus(s: GameState, p: PlayerState): number {
  if (!s.characters.length) return 0;
  const best = (measure: (q: PlayerState) => number, most = true) => {
    const values = s.players.map(measure);
    return measure(p) === (most ? Math.max(...values) : Math.min(...values));
  };
  const origami = (q: PlayerState) => [...q.collections[0], ...q.collections[1]];
  const kinds = (q: PlayerState) => new Set(origami(q).map((c) => c.name)).size;
  let bonus = 0;
  for (const c of s.characters) {
    const e = c.effect;
    if (e === "attore_giallo") {
      const fams = familiesInGame(s.variant);
      const mine = origami(p);
      if (fams.size && [...fams].every((f) => mine.filter((x) => x.family === f).length >= 2)) bonus += 5;
    } else if (e === "attore_rosso" && best((q) => q.hand.length, false)) bonus += 3;
    else if (e === "lottatore_di_sumo_giallo" && best((q) => q.hand.length)) bonus += 5;
    else if (e === "lottatore_di_sumo_rosso" && best((q) => origami(q).length)) bonus += 3;
    else if (e === "samurai_giallo" && best(kinds)) bonus += 5;
    else if (e === "samurai_rosso" && best(kinds, false)) bonus += 5;
  }
  return bonus;
}

function kappaBonus(s: GameState, p: PlayerState): number {
  let kappas = 0;
  for (const q of s.players) for (const col of q.collections) for (const c of col) if (c.effect === "kappa") kappas++;
  if (!kappas) return 0;
  const legendary = (q: PlayerState) => [...q.collections[0], ...q.collections[1]].filter((c) => c.family === LEGENDARY).length;
  const stars = s.players.map(legendary);
  return legendary(p) === Math.max(...stars) ? 5 * kappas : 0;
}

export function winners(s: GameState): number[] {
  const standing = (i: number) => [score(s.players[i], s), s.players[i].hand.length];
  const all = s.players.map((_, i) => standing(i));
  let best = all[0];
  for (const x of all) if (x[0] > best[0] || (x[0] === best[0] && x[1] > best[1])) best = x;
  return all.map((x, i) => [x, i] as const).filter(([x]) => x[0] === best[0] && x[1] === best[1]).map(([, i]) => i);
}
