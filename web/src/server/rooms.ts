// The online Origami game: one shared room, like the site's quiz match.
//
// Anyone with the link joins the waiting room with a nickname and a colour. A player
// whose nickname is in ORIGAMI_ADMINS is an admin: they choose the deck, the Characters and
// the computer players (Random, Greedy, trained AIs), then press Start. Everyone
// connected gets a seat (6 at most, the game's limit; the others watch).
//
// The game runs HERE, on the server, so nobody's browser ever receives another
// player's hand. Browsers only send "I choose action number N" and ask every couple
// of seconds what they may see (view()).
//
// Storage is passed in (DynamoDB on AWS, a Map in the tests and the dev server), and
// so is the loading of trained AIs (S3 on AWS, the disk locally).

import { randomBytes } from "node:crypto";
import { CHARACTER_NAMES, deckContents, FAMILY_KEYS, OBJECTIVES_SUFFIX, objectivesSuffix } from "../engine/cards.ts";
import { ActionTable, GreedyPlayer, Layer, NetworkPlayer, Observer, Player, RandomPlayer, readLayers } from "../engine/ai.ts";
import { Action, applyAction, handLimit, legalActions, objectivesMet, paymentRange, score, startTracking, winners } from "../engine/rules.ts";
import { DISCARD_POOL, GameState, decider, gameOver, newGame, MIN_PLAYERS, MAX_PLAYERS } from "../engine/state.ts";
import { PyRandom } from "../engine/random.ts";
import { loadGame, saveGame, SavedGame } from "../engine/save.ts";

/** The admins' nicknames: the environment variable ORIGAMI_ADMINS, comma separated (set at
 *  deploy time, not written here). Read at each check, so tests can set it. */
export const adminNames = (): string[] =>
  String(globalThis.process?.env?.ORIGAMI_ADMINS ?? "").split(",").map((n) => n.trim().toLowerCase()).filter(Boolean);
export const MAIN_ROOM = "main";
// Colours players can pick (the same as the quiz match's badges).
export const COLORS = ["#8b5cf6", "#ec4899", "#ef4444", "#f97316", "#eab308", "#22c55e", "#06b6d4", "#3b82f6"];
export const BOT_COLOR = "#94a3b8";
const CONNECTED_MS = 15_000;   // not heard from for longer: gone (in the lobby) / away (in a game)
const TOUCH_EVERY_MS = 4_000;  // a view saves "still here" at most this often
const MAX_PEOPLE = 40;
const MAX_NAME = 20;

export const isAdmin = (name: string) => adminNames().includes(name.trim().toLowerCase());
/** An admin of this room: by name (the shared rooms) or as the one who made it (solo games). */
const runs = (room: Room, p: Person) => isAdmin(p.name) || room.owner === p.pub;

// "Play against the AI" (the showcase page): a private room per visitor, the best AI
// already seated and the game started, nothing to set up. Its conditions are the AI's.
export const SOLO_AI = "20261217-102100-162";   // AI 162-1204, exotic + polar with Ninja, Mercante
export const SOLO_PREFIX = "solo-";

export interface Person {
  pub: string;          // public id (others see it)
  token: string;        // secret: proves "I am this person"
  name: string;
  color: string;
  joined: number;
  lastSeen: number;
}

export interface Bot {
  kind: "random" | "greedy" | "ai";
  ai?: string;          // the AI's id (kind "ai")
  name: string;
}

export interface Config {
  families: Record<string, number>;
  characters: string[];
  bots: Bot[];
  objectives?: boolean;   // the Objectives expansion (rooms made before it: off)
  objectivePool?: number[] | null;   // ...which may come out (null = all 10)
}

export interface Seat {
  kind: "human" | "random" | "greedy" | "ai";
  pub?: string;         // the person sitting here (kind "human")
  ai?: string;
  name: string;         // shown to everybody, can be changed while playing
  color?: string;       // kept when the computer takes over a person's seat
}

export interface Room {
  id: string;
  version: number;
  phase: "lobby" | "playing" | "over";
  people: Record<string, Person>;
  config: Config;
  // the game being played (or just finished)
  variant: string;
  seats: Seat[];
  seed: number;
  game: SavedGame | null;
  dice: number[] | null;       // the Random players' generator, between requests
  log: { n: number; seat: number; at?: number; a: Action | { t: "Look"; target: number } | { t: "Undo" } }[];
  // Undo: the game before each choice of this seat in this turn. Emptied as soon as
  // something hidden comes out (deck, another hand) or anybody else moves.
  undo?: { seat: number; saves: SavedGame[] } | null;   // at: when (ms since 1970)
  // the public table right after each recent move (key: the move's n), so phones can
  // replay the moves one at a time instead of jumping to the end
  frames: Record<string, Snapshot>;
  peeks: Record<string, { target: number | null; hand: string[] }>; // Butterfly looks, by seat
  owner?: string;              // solo games: the visitor who made the room runs it (a pub)
}

/** What everybody can see of the table at one moment (short names: it is stored a lot). */
export interface Snapshot {
  l: string[];                          // Draw Line
  d: string | null; dn: number;         // top of the discard pile, how many
  k: number; r: number;                 // cards in the deck, Rice Paper left
  ip: string | null;                    // the card being played
  pl: string[];                         // set-aside cards ("?" when face down)
  p: { c: string[][]; s: number; h: number }[];   // per player: collections, score, hand size
}

const FRAMES_KEPT = 60;

export interface AiInfo {
  id: string; name: string; variant: string; players: number; characters: string[];
  memory: boolean; obs_size: number; n_actions: number; best: Record<string, number> | null;
  updates: number; layers: { type: string; in?: number; out?: number; size?: number; offset?: number }[];
}

export interface Deps {
  load(id: string): Promise<{ room: Room; version: number } | null>;
  save(room: Room, expectedVersion: number | null): Promise<boolean>; // false: changed meanwhile
  catalog(): Promise<AiInfo[]>;
  weights(id: string): Promise<Float32Array>;
  now?: () => number;
}

export class RoomError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

const token = (bytes = 12) => randomBytes(bytes).toString("base64url");
const cleanName = (name: unknown) => String(name ?? "").replace(/\s+/g, " ").trim().slice(0, MAX_NAME);
const connected = (p: Person, now: number) => now - p.lastSeen < CONNECTED_MS;

function emptyRoom(id: string): Room {
  return {
    id, version: 0, phase: "lobby", people: {},
    config: { families: { sea: 3 }, characters: [], bots: [{ kind: "greedy", name: "Greedy" }] },
    variant: "", seats: [], seed: 0, game: null, dice: null, log: [], peeks: {}, frames: {},
  };
}

/** {sea: 1, farm: 2} + ["Ninja"] -> "families:sea=1,farm=2+chars:Ninja" (the start screen's names) */
export function deckName(families: Record<string, number>, characters: string[], objectives = false,
  objectivePool: number[] | null = null): string {
  const used = FAMILY_KEYS.filter((k) => (families[k] ?? 0) > 0);
  let base = used.length === 1 && used[0] === "sea" ? `sea_x${families.sea}`
    : "families:" + used.map((k) => `${k}=${families[k]}`).join(",");
  const chars = CHARACTER_NAMES.filter((c) => characters.includes(c));
  if (chars.length) base += "+chars:" + chars.join(",");
  if (!objectives) return base;
  return base + (objectivesSuffix(objectivePool ?? Array.from({ length: 10 }, (_, i) => i)) || OBJECTIVES_SUFFIX);
}

// --- Requests ------------------------------------------------------------------------------------

/** Read the room, change it, save it; start again if someone changed it meanwhile. */
async function update<T>(deps: Deps, id: string, create: boolean, change: (room: Room, now: number) => Promise<T>): Promise<T> {
  for (let attempt = 0; attempt < 6; attempt++) {
    const found = await deps.load(id);
    if (!found && !create) throw new RoomError(404, "no_room");
    const room = found ? found.room : emptyRoom(id);
    const now = (deps.now ?? Date.now)();
    const result = await change(room, now);
    room.version = (found?.version ?? -1) + 1;
    if (await deps.save(room, found ? found.version : null)) return result;
  }
  throw new RoomError(409, "busy");
}

function personOf(room: Room, tok: unknown): Person | null {
  if (typeof tok !== "string" || !tok) return null;
  return Object.values(room.people).find((p) => p.token === tok) ?? null;
}

function needPerson(room: Room, tok: unknown): Person {
  const me = personOf(room, tok);
  if (!me) throw new RoomError(403, "not_joined");
  return me;
}

function needAdmin(room: Room, tok: unknown): Person {
  const me = needPerson(room, tok);
  if (!runs(room, me)) throw new RoomError(403, "admin_only");
  return me;
}

const seatOf = (room: Room, me: Person | null) => (me ? room.seats.findIndex((s) => s.pub === me.pub) : -1);

function prune(room: Room, now: number) {   // in the lobby, people who left are forgotten
  for (const [pub, p] of Object.entries(room.people)) if (!connected(p, now)) delete room.people[pub];
}

/** A new solo game: a fresh room, this visitor in it as its owner, the showcase AI
 *  opposite, already started. The answer says which room (the page then opens it). */
async function solo(deps: Deps, body: Record<string, any>) {
  const ai = (await deps.catalog()).find((a) => a.id === SOLO_AI);
  if (!ai) throw new RoomError(503, "no_ai");
  const families: Record<string, number> = {};
  const [familyPart] = ai.variant.replace(/^families:/, "").split("+");
  for (const pair of familyPart.split(",")) {
    const [k, n] = pair.split("=");
    families[k] = Number(n);
  }
  const id = SOLO_PREFIX + token(9);
  return update(deps, id, true, async (room, now) => {
    const name = cleanName(body.name) || "Guest";
    const color = COLORS.includes(String(body.color)) ? String(body.color) : COLORS[0];
    const me: Person = { pub: token(5), token: token(), name, color, joined: now, lastSeen: now };
    room.people[me.pub] = me;
    room.owner = me.pub;
    room.config = { families, characters: [...ai.characters], objectives: false,
      bots: [{ kind: "ai", ai: ai.id, name: "AI" }] };
    await start(deps, room);
    if (room.variant !== ai.variant) throw new RoomError(500, "solo_variant");   // the AI's own game
    return { room: id, token: me.token, view: view(room, me, now, []) };
  });
}

export async function handle(deps: Deps, id: string, body: Record<string, any>) {
  const op = String(body.op ?? "");
  if (op === "solo") return solo(deps, body);
  const since = Number.isInteger(body.since) ? Number(body.since) : null;   // the last move this phone showed
  if (op === "view") {
    const found = await deps.load(id);
    const now = (deps.now ?? Date.now)();
    if (!found) return view(emptyRoom(id), null, now, []);
    const me = personOf(found.room, body.token);
    if (!me || now - me.lastSeen < TOUCH_EVERY_MS) return view(found.room, me, now, await catalogFor(deps, found.room, me), since);
    // "still here": saved every few seconds, so the others see who is connected
    return update(deps, id, false, async (room, now) => {
      const me = personOf(room, body.token);
      if (me) me.lastSeen = now;
      return view(room, me, now, await catalogFor(deps, room, me), since);
    });
  }
  if (op === "join" && id !== MAIN_ROOM) {
    if (!(await deps.load(id))) throw new RoomError(404, "no_room");
  }
  return update(deps, id, op === "join", async (room, now) => {
    let me = personOf(room, body.token);
    switch (op) {
      case "join": {
        const name = cleanName(body.name);
        if (!name) throw new RoomError(400, "name_required");
        const color = COLORS.includes(String(body.color)) ? String(body.color) : null;
        const same = Object.values(room.people).find((p) => p !== me && p.name.toLowerCase() === name.toLowerCase());
        if (same && connected(same, now)) throw new RoomError(409, "name_taken");
        if (same) {                    // the same nickname coming back (maybe another device)
          if (me) delete room.people[me.pub];
          me = same;
          me.token = token();
        }
        if (!me) {
          if (room.phase === "lobby") prune(room, now);
          if (Object.keys(room.people).length >= MAX_PEOPLE) throw new RoomError(409, "room_full");
          const used = new Set(Object.values(room.people).map((p) => p.color));
          me = { pub: token(5), token: token(), name, joined: now, lastSeen: now,
            color: color ?? COLORS.find((c) => !used.has(c)) ?? COLORS[0] };
          room.people[me.pub] = me;
        }
        me.name = name;
        if (color) me.color = color;
        me.lastSeen = now;
        const seat = seatOf(room, me);
        if (seat >= 0) room.seats[seat].name = name;
        return { token: me.token, view: view(room, me, now, await catalogFor(deps, room, me)) };
      }
      case "profile": {
        me = needPerson(room, body.token);
        if (body.name != null) {
          const name = cleanName(body.name);
          if (!name) throw new RoomError(400, "name_required");
          const other = Object.values(room.people).find((p) => p !== me && p.name.toLowerCase() === name.toLowerCase());
          if (other && connected(other, now)) throw new RoomError(409, "name_taken");
          if (other) delete room.people[other.pub];
          me.name = name;
          const seat = seatOf(room, me);
          if (seat >= 0) room.seats[seat].name = name;
        }
        if (body.color != null) {
          if (!COLORS.includes(String(body.color))) throw new RoomError(400, "bad_color");
          me.color = String(body.color);
        }
        me.lastSeen = now;
        break;
      }
      case "leave":
        if (me) {
          if (room.phase === "lobby") delete room.people[me.pub];
          else me.lastSeen = 0;   // keeps the seat: coming back with the same nickname resumes it
        }
        return { left: true };
      case "config": {
        me = needAdmin(room, body.token);
        if (room.phase === "playing") throw new RoomError(409, "already_playing");
        room.config = await checkConfig(deps, body.config);
        me.lastSeen = now;
        break;
      }
      case "start": {
        me = needAdmin(room, body.token);
        if (room.phase === "playing") throw new RoomError(409, "already_playing");
        prune(room, now);
        await start(deps, room);
        break;
      }
      case "lobby":       // the admin ends the game (or leaves the results): back to the waiting room
        me = needAdmin(room, body.token);
        Object.assign(room, { phase: "lobby", game: null, seats: [], log: [], peeks: {}, dice: null, frames: {}, undo: null });
        prune(room, now);
        break;
      case "bot": {       // the admin lets the computer play for someone who left
        me = needAdmin(room, body.token);
        const seat = room.seats[Number(body.seat)];
        if (room.phase !== "playing" || !seat || seat.kind !== "human") throw new RoomError(409, "not_allowed");
        Object.assign(seat, { kind: "greedy", pub: undefined, color: room.people[seat.pub!]?.color });
        delete room.peeks[Number(body.seat)];
        room.undo = null;
        const s = loadGame(room.game!);
        await advance(deps, room, s, new ActionTable(room.variant));
        break;
      }
      case "act": {
        me = needPerson(room, body.token);
        const seat = seatOf(room, me);
        if (room.phase !== "playing") throw new RoomError(409, "not_playing");
        const s = loadGame(room.game!);
        if (seat < 0 || decider(s) !== seat) throw new RoomError(409, "not_your_turn");
        const table = new ActionTable(room.variant);
        const number = Number(body.action);
        if (!table.legal(s).includes(number)) throw new RoomError(409, "illegal");
        delete room.peeks[seat];
        const saved = saveGame(s), hiddenBefore = hidden(s, seat), lastN = room.log.at(-1)?.n ?? -1;
        move(room, s, seat, table.decode(number), now);
        await advance(deps, room, s, table);
        const private_ = !gameOver(s) && decider(s) === seat && hidden(s, seat) === hiddenBefore
          && !room.peeks[seat] && room.log.every((e) => e.n <= lastN || e.seat === seat);
        if (private_) {
          if (room.undo?.seat !== seat) room.undo = { seat, saves: [] };
          room.undo.saves.push(saved);
          room.undo.saves = room.undo.saves.slice(-20);
        } else room.undo = null;
        me.lastSeen = now;
        break;
      }
      case "undo": {      // take back your last choice (still your turn, nothing hidden seen)
        me = needPerson(room, body.token);
        const seat = seatOf(room, me);
        if (room.phase !== "playing" || seat < 0 || room.undo?.seat !== seat || !room.undo.saves.length) {
          throw new RoomError(409, "cannot_undo");
        }
        room.game = room.undo.saves.pop()!;
        if (!room.undo.saves.length) room.undo = null;
        delete room.peeks[seat];
        record(room, loadGame(room.game), seat, { t: "Undo" }, now);
        me.lastSeen = now;
        break;
      }
      case "rename": {    // your own seat, or a computer player's
        me = needPerson(room, body.token);
        const n = Number(body.seat);
        const target = room.seats[n];
        if (!target || (target.kind === "human" && target.pub !== me.pub)) throw new RoomError(403, "not_allowed");
        const name = cleanName(body.name);
        if (!name) throw new RoomError(400, "name_required");
        if (target.kind === "human") {
          const other = Object.values(room.people).find((p) => p !== me && p.name.toLowerCase() === name.toLowerCase());
          if (other) throw new RoomError(409, "name_taken");
          me.name = name;
        }
        target.name = name;
        break;
      }
      case "look": {
        me = needPerson(room, body.token);
        const seat = seatOf(room, me);
        const peek = room.peeks[seat];
        const target = Number(body.target);
        if (!peek || peek.target !== null || target === seat || !room.seats[target]) throw new RoomError(409, "not_allowed");
        const s = loadGame(room.game!);
        room.peeks[seat] = { target, hand: s.players[target].hand.map((c) => c.name) };
        record(room, s, seat, { t: "Look", target }, now);
        break;
      }
      case "close_look":
        me = needPerson(room, body.token);
        delete room.peeks[seatOf(room, me)];
        break;
      default:
        throw new RoomError(400, "bad_op");
    }
    return view(room, me, now, await catalogFor(deps, room, me), since);
  });
}

// --- Setting up and starting ---------------------------------------------------------------------

async function checkConfig(deps: Deps, raw: any): Promise<Config> {
  const families: Record<string, number> = {};
  for (const k of FAMILY_KEYS) {
    const n = Math.round(Number(raw?.families?.[k] ?? 0));
    if (n > 0) families[k] = Math.min(3, n);
  }
  const characters = CHARACTER_NAMES.filter((c) => (raw?.characters ?? []).includes(c));
  const catalog = await deps.catalog();
  const bots: Bot[] = (Array.isArray(raw?.bots) ? raw.bots : []).slice(0, MAX_PLAYERS - 1).map((b: any, i: number) => {
    const kind = b?.kind;
    if (kind !== "random" && kind !== "greedy" && kind !== "ai") throw new RoomError(400, "bad_seat");
    if (kind === "ai" && !catalog.some((a) => a.id === b.ai)) throw new RoomError(400, "bad_ai");
    return { kind, ai: kind === "ai" ? String(b.ai) : undefined, name: cleanName(b.name) || `Bot ${i + 1}` };
  });
  const pool = Array.isArray(raw?.objectivePool)
    ? [...new Set<number>(raw.objectivePool.map(Number).filter((n: number) => Number.isInteger(n) && n >= 0 && n < 10))]
    : null;
  return { families, characters, bots, objectives: raw?.objectives === true,
    objectivePool: pool && pool.length ? pool.sort((a, b) => a - b) : null };
}

async function start(deps: Deps, room: Room): Promise<void> {
  const humans = Object.values(room.people).sort((a, b) => a.joined - b.joined).slice(0, MAX_PLAYERS);
  const players = humans.length + room.config.bots.length;
  if (players < MIN_PLAYERS || players > MAX_PLAYERS) throw new RoomError(400, "bad_players");
  const variant = deckName(room.config.families, room.config.characters, !!room.config.objectives,
    room.config.objectivePool ?? null);
  try {
    deckContents(variant);
    newGame(0, variant, players);
  } catch {
    throw new RoomError(400, "bad_deck");
  }
  const catalog = await deps.catalog();
  for (const bot of room.config.bots) {
    const ai = bot.kind === "ai" ? catalog.find((a) => a.id === bot.ai) : null;
    if (bot.kind === "ai" && (!ai || ai.variant !== variant || ai.players !== players)) throw new RoomError(400, "bad_ai");
  }
  Object.assign(room, {
    variant, phase: "playing", seed: randomBytes(4).readUInt32LE() >>> 1, log: [], peeks: {}, frames: {}, undo: null,
    seats: [...humans.map((p): Seat => ({ kind: "human", pub: p.pub, name: p.name })),
      ...room.config.bots.map((b): Seat => ({ kind: b.kind, ai: b.ai, name: b.name }))],
  });
  const s = newGame(room.seed, variant, players);
  if (room.seats.some((seat) => seat.kind === "ai" && catalog.find((x) => x.id === seat.ai)?.memory)) {
    startTracking(s);   // an AI that remembers seen cards is playing
  }
  room.dice = new PyRandom(room.seed + 1).save();
  await advance(deps, room, s, new ActionTable(variant));
}

// --- Playing ---------------------------------------------------------------------------------------

/** What must not be seen and then taken back: the deck (and its order, through the dice),
 *  the other hands, whose turn it is. */
function hidden(s: GameState, seat: number): string {
  return JSON.stringify([s.deck.length, s.rng.save(), s.currentPlayer, s.lookRequest,
    s.players.map((p, i) => (i === seat ? null : p.hand.map((c) => c.name)))]);
}

function move(room: Room, s: GameState, seat: number, a: Action, at: number): void {
  applyAction(s, a);
  record(room, s, seat, a, at);
  if (s.lookRequest !== null) {           // a Butterfly: its player may look at a hand
    const who = s.lookRequest;
    s.lookRequest = null;
    if (room.seats[who].kind === "human") {
      const others = room.seats.map((_, i) => i).filter((i) => i !== who);
      room.peeks[who] = others.length === 1   // 2 players: there is only one hand to see
        ? { target: others[0], hand: s.players[others[0]].hand.map((c) => c.name) }
        : { target: null, hand: [] };
    }
  }
}

/** Add a move to the log, with a picture of the public table right after it. */
function record(room: Room, s: GameState, seat: number, a: Room["log"][number]["a"], at: number): void {
  const n = room.log.length ? room.log[room.log.length - 1].n + 1 : 0;   // keeps counting up
  room.log.push({ n, seat, at, a });
  if (room.log.length > 200) room.log = room.log.slice(-200);
  room.frames ??= {};
  room.frames[n] = snapshot(s);
  delete room.frames[n - FRAMES_KEPT];
}

function snapshot(s: GameState): Snapshot {
  const top = s.pending[s.pending.length - 1];
  const secret = top && top.kind === DISCARD_POOL;   // Volpe's cards: only its player sees them
  return {
    l: s.drawLine.map((c) => c.name), d: s.discard.length ? s.discard[s.discard.length - 1].name : null,
    dn: s.discard.length, k: s.deck.length, r: s.rice, ip: s.inPlay?.name ?? null,
    pl: s.pool.map((c) => (secret ? "?" : c.name)),
    p: s.players.map((p) => ({ c: p.collections.map((col) => col.map((c) => c.name)), s: score(p, s), h: p.hand.length })),
  };
}

/** The final ranking: points, then (for a tie) more cards in hand; equal on both = same place. */
export function ranking(s: GameState) {
  const rows = s.players.map((p, seat) => ({ seat, points: score(p, s), hand: p.hand.length,
    origami: p.collections[0].length + p.collections[1].length, place: 0 }));
  rows.sort((a, b) => b.points - a.points || b.hand - a.hand);
  rows.forEach((row, i) => {
    const prev = rows[i - 1];
    row.place = prev && prev.points === row.points && prev.hand === row.hand ? prev.place : i + 1;
  });
  return rows;
}

const networks = new Map<string, { layers: Layer[]; info: AiInfo }>();

async function playerFor(deps: Deps, room: Room, seat: Seat, dice: PyRandom): Promise<Player> {
  if (seat.kind === "greedy") return new GreedyPlayer();
  if (seat.kind === "ai") {
    if (!networks.has(seat.ai!)) {
      const info = (await deps.catalog()).find((x) => x.id === seat.ai);
      if (!info) throw new RoomError(500, "ai_missing");
      networks.set(seat.ai!, { info, layers: readLayers(info, await deps.weights(info.id)) });
    }
    const { layers, info } = networks.get(seat.ai!)!;
    return new NetworkPlayer(layers, new Observer(room.variant, room.seats.length, info.memory));
  }
  return new RandomPlayer(dice);
}

/** Play forced moves and the computer players' moves until a person must choose. */
async function advance(deps: Deps, room: Room, s: GameState, table: ActionTable): Promise<void> {
  const dice = PyRandom.load(room.dice!);
  const now = (deps.now ?? Date.now)();
  for (let steps = 0; steps < 5000 && !gameOver(s); steps++) {
    const legal = table.legal(s);
    const who = decider(s);
    const seat = room.seats[who];
    if (legal.length === 1) {
      move(room, s, who, table.decode(legal[0]), now);
    } else if (seat.kind === "human") {
      break;
    } else {
      const player = await playerFor(deps, room, seat, dice);
      move(room, s, who, table.decode(player.act(s, who, legal, table)), now);
    }
  }
  room.game = saveGame(s);
  room.dice = dice.save();
  if (gameOver(s)) room.phase = "over";
}

// --- What one person may see -------------------------------------------------------------------------

async function catalogFor(deps: Deps, room: Room, me: Person | null) {
  if (!me || !runs(room, me) || room.phase === "playing") return [];
  return (await deps.catalog()).map(({ layers, obs_size, n_actions, ...a }) => a);
}

export function view(room: Room, person: Person | null, now: number, catalog: unknown[], since: number | null = null) {
  const me = seatOf(room, person);
  // a card passed face down (Zebra, Volpe a nove code): only its giver sees which one
  const hideGive = (e: Room["log"][number]) => (e.a.t === "Give" && e.seat !== me
    ? { ...e, a: { t: "Give" as const, card: null } } : e);
  const people = Object.values(room.people).sort((a, b) => a.joined - b.joined);
  const base = {
    id: room.id, phase: room.phase, version: room.version, me,
    you: person ? { pub: person.pub, name: person.name, color: person.color, admin: runs(room, person) } : null,
    people: people.filter((p) => room.phase !== "lobby" || connected(p, now)).map((p) => ({
      pub: p.pub, name: p.name, color: p.color, admin: runs(room, p), online: connected(p, now),
      seated: room.seats.some((s) => s.pub === p.pub),
    })),
    config: room.config, catalog, colors: COLORS,
    seats: room.seats.map((s, i) => {
      const p = s.pub ? room.people[s.pub] : undefined;
      return { name: s.name, kind: s.kind, ai: s.ai, me: i === me, color: p?.color ?? s.color ?? BOT_COLOR,
        online: s.kind !== "human" || (!!p && connected(p, now)) };
    }),
    log: room.log.slice(-60).map(hideGive),
    // the moves this phone has not shown yet (it says which it has seen: "since"),
    // each with the table right after it, to replay them one at a time
    frames: since === null ? [] : room.log.filter((e) => e.n > since && room.frames?.[e.n]).slice(-40)
      .map((e) => ({ ...hideGive(e), snap: room.frames[e.n] })),
  };
  if (!room.game || room.phase === "lobby") return { ...base, game: null };
  const s = loadGame(room.game);
  const who = gameOver(s) ? -1 : decider(s);
  const top = s.pending[s.pending.length - 1];
  const table = new ActionTable(room.variant);
  const mine = me >= 0 && who === me;
  // Volpe's 3 cards come from the deck: only its player sees them. Gazza's are face up.
  const poolSecret = top && top.kind === DISCARD_POOL && who !== me;
  return {
    ...base,
    ranking: gameOver(s) ? ranking(s) : null,
    game: {
      variant: room.variant, current: s.currentPlayer, decider: who, starting: s.startingPlayer,
      deck: s.deck.length, rice: s.rice, runouts: s.deckRunouts, turnsLeft: s.turnsLeft, triggerTurn: s.endTriggeredThisTurn,
      line: s.drawLine.map((c) => c.name), discard: s.discard.map((c) => c.name),
      characters: s.characters.map((c) => c.name),
      pool: poolSecret ? s.pool.map(() => "?") : s.pool.map((c) => c.name),
      inPlay: s.inPlay?.name ?? null,
      players: s.players.map((p, i) => ({
        hand: i === me ? p.hand.map((c) => c.name) : null, handSize: p.hand.length,
        collections: p.collections.map((col) => col.map((c) => c.name)),
        score: score(p, s), handLimit: handLimit(s, i), objective: p.objective,
      })),
      canUndo: me >= 0 && who === me && room.undo?.seat === me && room.undo.saves.length > 0,
      objectives: s.objectives,                          // Objectives expansion: still on the table
      meets: me >= 0 ? objectivesMet(s, me) : [],        // ...and the ones I meet now
      decision: mine && top ? { kind: top.kind, card: top.card?.name ?? null, budget: top.budget,
        family: top.family === null || top.family < 0 ? null : FAMILY_KEYS[top.family], count: top.count,
        paid: top.paid, discount: top.discount, optional: top.optional, rule: top.rule,
        cost: top.cost, source: top.source, exclude: top.exclude, free: top.free,
        pay: top.kind === "pay" && top.card ? paymentRange(top.card, top.discount, s) : null,
        direction: top.direction, cards: top.cards.map((c) => c.name) } : null,
      legal: mine ? legalActions(s).map((a) => ({ n: table.encode(a), a })) : [],
      peek: me >= 0 ? room.peeks[me] ?? null : null,
      winners: gameOver(s) ? winners(s) : null,
    },
  };
}
