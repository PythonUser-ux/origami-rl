// The online Origami game: one shared room, like the site's quiz match.
//
// Anyone with the link joins the waiting room with a nickname and a colour. A player who
// joins with the Admin switch on, drawing the site's Origami pattern (ORIGAMI_SECRET, the one
// that opens Origami on the lock screen), is an admin: they choose the deck, the Characters and
// the computer players (Random, Greedy, trained AIs), then press Start. Everyone
// connected gets a seat (6 at most, the game's limit; the others watch).
//
// The game runs HERE, on the server, so nobody's browser ever receives another
// player's hand. Browsers only send "I choose action number N" and ask every couple
// of seconds what they may see (view()).
//
// Storage is passed in (DynamoDB on AWS, a Map in the tests and the dev server), and
// so is the loading of trained AIs (S3 on AWS, the disk locally).

import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
import { CHARACTER_NAMES, deckContents, FAMILY_KEYS, OBJECTIVES_SUFFIX, objectivesSuffix } from "../engine/cards.ts";
import {
  ActionTable, GreedyPlayer, Layer, NetworkPlayer, Observer, Player, RandomPlayer, readLayers, UNIVERSAL_VARIANT,
} from "../engine/ai.ts";
import { Action, applyAction, drawBudget, handLimit, handLimitChanges, legalActions, objectivesMet, paymentRange, score, startTracking, winners } from "../engine/rules.ts";
import { DISCARD_POOL, REPLACE_LINE, GameState, decider, gameOver, newGame, MIN_PLAYERS, MAX_PLAYERS } from "../engine/state.ts";
import { PyRandom } from "../engine/random.ts";
import { loadGame, saveGame, SavedGame } from "../engine/save.ts";

/** Is this the Origami pattern (the dots' numbers in drawing order, as the lock screen
 *  sends them)? ORIGAMI_SECRET is set at deploy time, never written here; read at each check,
 *  so tests can set it. Compared as hashes in constant time, like the site's other patterns. */
export function patternOk(pattern: unknown): boolean {
  const secret = String(globalThis.process?.env?.ORIGAMI_SECRET ?? "");
  if (!secret || typeof pattern !== "string" || !pattern) return false;
  const hash = (s: string) => createHash("sha256").update(s, "utf8").digest();
  return timingSafeEqual(hash(pattern), hash(secret));
}
export const MAIN_ROOM = "main";
// Colours players can pick (the same as the quiz match's badges).
export const COLORS = ["#8b5cf6", "#ec4899", "#ef4444", "#f97316", "#eab308", "#22c55e", "#06b6d4", "#3b82f6"];
export const BOT_COLOR = "#94a3b8";
const CONNECTED_MS = 15_000;   // not heard from for longer: gone (in the lobby) / away (in a game)
const TOUCH_EVERY_MS = 4_000;  // a view saves "still here" at most this often
const MAX_PEOPLE = 40;
const MAX_NAME = 20;

/** An admin of this room: joined with the pattern (the shared rooms) or made it (solo games). */
const runs = (room: Room, p: Person) => !!p.admin || room.owner === p.pub;

// "Play against the AI" (the showcase page): a private room per visitor, the best AI
// already seated and the game started, nothing to set up. Its conditions are the AI's.
// The demo's ONLY AI (the proposal page's "play against the AI"): GEN, a general AI
// trained on every pair of families, 2 players, no Characters, no Objectives
export const SOLO_AI = "20261217-115606-163";
export const SOLO_PREFIX = "solo-";

export interface Person {
  pub: string;          // public id (others see it)
  token: string;        // secret: proves "I am this person"
  name: string;
  color: string;
  joined: number;
  lastSeen: number;
  admin?: boolean;      // joined with the Admin switch on and the right pattern
  muted?: boolean;      // an admin stopped them from writing in the chat
  said?: number[];      // when they last wrote (ms), for the chat's speed limit
}

/** A message of the waiting room's chat. */
export interface ChatMessage { id: number; pub: string; name: string; color: string; text: string; at: number }

export interface Bot {
  kind: "random" | "greedy" | "ai";
  ai?: string;          // the AI's id (kind "ai")
  name: string;
  color?: string;       // its colour (the demo's AI: blue); none: BOT_COLOR
}

export interface Config {
  families: Record<string, number>;
  characters: string[];
  bots: Bot[];
  objectives?: boolean;   // the Objectives expansion (rooms made before it: off)
  objectivePool?: number[] | null;   // ...which may come out (null = all 10)
  objectiveCount?: number | null;    // ...how many a game deals (null = players + 1)
  watchers?: string[];               // people in the room who only watch (their pub ids)
}

export interface Seat {
  kind: "human" | "random" | "greedy" | "ai";
  pub?: string;         // the person sitting here (kind "human")
  ai?: string;
  name: string;         // shown to everybody, can be changed while playing ("": the AI's own name)
  aiName?: string;      // kind "ai": that AI's name (the default name, shown when name is "")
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
  log: { n: number; seat: number; at?: number; a: (Action | { t: "Look"; target: number } | { t: "Undo" })
    & { fx?: string; to?: number } }[];   // fx: the card whose effect this move set off; to: the player it chose
  // Undo: the game before each choice of this seat in this turn. Emptied as soon as
  // something hidden comes out (deck, another hand) or anybody else moves.
  undo?: { seat: number; saves: SavedGame[] } | null;   // at: when (ms since 1970)
  // the public table right after each recent move (key: the move's n), so phones can
  // replay the moves one at a time instead of jumping to the end
  frames: Record<string, Snapshot>;
  chat?: ChatMessage[];        // the waiting room's chat: the last CHAT_KEPT messages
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
  // a general AI (export_web.py): it reads any game, and is offered for the games it
  // trained on, [deck name, players] each
  universal?: boolean; pool?: [string, number][];
}

/** A deck name written the same way whatever the order of its families and Characters. */
function canonical(variant: string): string {
  const obj = /\+obj\d*(:[\d,]*)?$/.exec(variant)?.[0] ?? "";
  const [fam, chars] = variant.slice(0, variant.length - obj.length).split("+chars:");
  const families = fam.startsWith("families:") ? "families:" + fam.slice(9).split(",").sort().join(",") : fam;
  return families + (chars ? "+chars:" + chars.split(",").sort().join(",") : "") + obj;
}

/** Can this AI play this game? An ordinary AI: only its own. A general AI: the games
 *  it trained on (it could read others, but never learned them). */
export function aiPlays(ai: AiInfo, variant: string, players: number): boolean {
  if (!ai.universal) return ai.variant === variant && ai.players === players;
  const wanted = canonical(variant);
  return (ai.pool ?? []).some(([v, n]) => n === players && canonical(v) === wanted);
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
// --- The waiting room's chat: limits against spam and abuse -------------------------------------
export const CHAT_MAX = 200;         // characters in a message
const CHAT_KEPT = 50;                // messages kept
const CHAT_GAP_MS = 1_000;           // at least this long between two messages of one person
const CHAT_BURST = 5;                // ...and at most this many
const CHAT_BURST_MS = 15_000;        // ...in this long
const CHAT_REPEAT_MS = 60_000;       // the same message again within this: refused
export const CHAT_TTL_MS = 24 * 60 * 60_000;   // a message is gone after a day

/** The messages less than a day old. */
function freshChat(room: Room, now: number): ChatMessage[] {
  return (room.chat ?? []).filter((m) => now - m.at < CHAT_TTL_MS);
}
const LINK = /(https?:\/\/|www\.|\b[a-z0-9-]+\.(com|net|org|it|io|ly|gg|xyz|ru|info)\b)/i;

/** A message as it may be shown: no invisible characters, spaces tidied, at most CHAT_MAX
 *  characters. "" = nothing left to say. */
export function cleanChat(raw: unknown): string {
  const text = String(raw ?? "").normalize("NFC")
    .replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u202a-\u202e\u2066-\u2069]/g, "")
    .replace(/\s+/g, " ").trim().slice(0, CHAT_MAX);
  return text;
}

const cleanName = (name: unknown) => String(name ?? "").replace(/\s+/g, " ").trim().slice(0, MAX_NAME);
const connected = (p: Person, now: number) => now - p.lastSeen < CONNECTED_MS;

function emptyRoom(id: string): Room {
  return {
    id, version: 0, phase: "lobby", people: {},
    config: { families: { sea: 3 }, characters: [], bots: [{ kind: "greedy", name: "" }] },
    variant: "", seats: [], seed: 0, game: null, dice: null, log: [], peeks: {}, frames: {},
  };
}

/** {sea: 1, farm: 2} + ["Ninja"] -> "families:sea=1,farm=2+chars:Ninja" (the start screen's names) */
export function deckName(families: Record<string, number>, characters: string[], objectives = false,
  objectivePool: number[] | null = null, objectiveCount: number | null = null): string {
  const used = FAMILY_KEYS.filter((k) => (families[k] ?? 0) > 0);
  let base = used.length === 1 && used[0] === "sea" ? `sea_x${families.sea}`
    : "families:" + used.map((k) => `${k}=${families[k]}`).join(",");
  const chars = CHARACTER_NAMES.filter((c) => characters.includes(c));
  if (chars.length) base += "+chars:" + chars.join(",");
  if (!objectives) return base;
  return base + (objectivesSuffix(objectivePool ?? Array.from({ length: 10 }, (_, i) => i), 10, objectiveCount)
    || OBJECTIVES_SUFFIX);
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

/** The games a visitor can choose for a solo game: 2 families (1 copy each) and no or 2
 *  Character pairs, 2 players, no Objectives, for which some AI is offered. */
export function soloGames(catalog: AiInfo[]): { families: string[]; characters: string[] }[] {
  const games = new Map<string, { families: string[]; characters: string[] }>();
  const consider = (variant: string, players: number) => {
    if (players !== 2 || /\+obj/.test(variant) || !variant.startsWith("families:")) return;
    const [fam, ch] = variant.split("+chars:");
    const parts = fam.slice(9).split(",").map((p) => p.split("="));
    if (parts.length !== 2 || parts.some(([k, n]) => !FAMILY_KEYS.includes(k) || n !== "1")) return;
    const characters = ch ? ch.split(",") : [];
    if (characters.length !== 0 && characters.length !== 2) return;
    const families = FAMILY_KEYS.filter((k) => parts.some(([p]) => p === k));
    const sorted = CHARACTER_NAMES.filter((c) => characters.includes(c));
    games.set(families.join(",") + "|" + sorted.join(","), { families, characters: sorted });
  };
  for (const ai of catalog) {
    if (ai.universal) for (const [v, n] of ai.pool ?? []) consider(v, n);
    else consider(ai.variant, ai.players);
  }
  return [...games.values()];
}

/** The AI for a solo game of this deck: the most trained of those that play it. */
function soloAi(catalog: AiInfo[], variant: string): AiInfo | undefined {
  return catalog.filter((a) => aiPlays(a, variant, 2)).sort((x, y) => y.updates - x.updates)[0];
}

/** A new solo game: a fresh room, this visitor in it as its owner, an AI opposite,
 *  already started. The visitor may choose the game (body.families: 2 family keys,
 *  body.characters: none or 2 Character pairs); without a choice, the showcase AI's
 *  own game. The answer says which room (the page then opens it). */
/** The AIs the demo may use: only SOLO_AI. */
const demoCatalog = (catalog: AiInfo[]) => catalog.filter((a) => a.id === SOLO_AI);

async function solo(deps: Deps, body: Record<string, any>) {
  const catalog = demoCatalog(await deps.catalog());
  let ai: AiInfo | undefined, families: Record<string, number> = {}, characters: string[] = [];
  if (Array.isArray(body.families)) {
    const keys = FAMILY_KEYS.filter((k) => body.families.includes(k));
    characters = CHARACTER_NAMES.filter((c) => (Array.isArray(body.characters) ? body.characters : []).includes(c));
    // (the demo: no Characters)
    if (keys.length !== 2 || characters.length !== 0) throw new RoomError(400, "bad_deck");
    for (const k of keys) families[k] = 1;
    ai = soloAi(catalog, deckName(families, characters));
    if (!ai) throw new RoomError(400, "no_ai_for_game");
  } else {
    ai = catalog.find((a) => a.id === SOLO_AI);
    if (!ai) throw new RoomError(503, "no_ai");
    // no choice made: one of the demo's games, at random (no Characters)
    const games = soloGames([ai]).filter((g) => !g.characters.length);
    if (!games.length) throw new RoomError(503, "no_ai");
    for (const k of games[Math.floor(Math.random() * games.length)].families) families[k] = 1;
  }
  const chosen = ai;
  const id = SOLO_PREFIX + token(9);
  return update(deps, id, true, async (room, now) => {
    const name = cleanName(body.name) || "Guest";
    const color = COLORS.includes(String(body.color)) ? String(body.color) : COLORS[0];
    const me: Person = { pub: token(5), token: token(), name, color, joined: now, lastSeen: now };
    room.people[me.pub] = me;
    room.owner = me.pub;
    room.config = { families, characters, objectives: false,
      // the demo's AI is called Andrea, and is blue (cyan if you are blue)
      bots: [{ kind: "ai", ai: chosen.id, name: "Andrea", color: color === "#3b82f6" ? "#06b6d4" : "#3b82f6" }] };
    await start(deps, room);   // (it checks that this AI plays this game)
    return { room: id, token: me.token, view: view(room, me, now, []) };
  });
}

export async function handle(deps: Deps, id: string, body: Record<string, any>) {
  const op = String(body.op ?? "");
  if (op === "solo") return solo(deps, body);
  if (op === "solo_games") return { games: soloGames(demoCatalog(await deps.catalog())), families: FAMILY_KEYS,
    characters: CHARACTER_NAMES };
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
  // The Admin switch: is this the pattern? (only yes or no: being admin comes with joining)
  if (op === "check_admin") return { admin: patternOk(body.pattern) };
  if (op === "join" && body.admin && !patternOk(body.pattern)) throw new RoomError(403, "wrong_pattern");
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
        me.admin = !!body.admin;   // (checked above; each join decides, also for a known nickname)
        const seat = seatOf(room, me);
        if (seat >= 0) room.seats[seat].name = name;
        return { token: me.token, view: view(room, me, now, await catalogFor(deps, room, me)) };
      }
      case "profile": {
        me = needPerson(room, body.token);
        if (body.name != null && id.startsWith(SOLO_PREFIX)) throw new RoomError(403, "not_allowed");   // the demo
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
        // A Draw Line card clicked on your turn ("take": its name): the Draw just made,
        // then (Nobile giallo: no card replaced) that card, in the same request, so no screen
        // shows the table in between, as in the game window's own games
        if (table.decode(number).t === "StartDraw" && body.take !== undefined && body.take !== null) {
          const yours = () => !gameOver(s) && decider(s) === seat;
          if (yours() && s.pending[s.pending.length - 1]?.kind === REPLACE_LINE) {
            const pass = table.legal(s).find((n) => table.decode(n).t === "Pass");
            if (pass !== undefined) move(room, s, seat, table.decode(pass), now);
          }
          const take = table.legal(s).find((n) => {
            const a = table.decode(n);
            return a.t === "Take" && a.card.name === String(body.take);
          });
          if (yours() && take !== undefined) move(room, s, seat, table.decode(take), now);
        }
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
      case "rename": {    // your own seat, or a computer player's (not in the demo: names stay)
        me = needPerson(room, body.token);
        if (id.startsWith(SOLO_PREFIX)) throw new RoomError(403, "not_allowed");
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
      case "say": {       // a message in the waiting room's chat
        me = needPerson(room, body.token);
        if (me.muted) throw new RoomError(403, "muted");
        const text = cleanChat(body.text);
        if (!text) throw new RoomError(400, "empty");
        if (!runs(room, me) && LINK.test(text)) throw new RoomError(400, "no_links");
        const said = (me.said ?? []).filter((at) => now - at < CHAT_BURST_MS);
        if (said.length && now - said[said.length - 1] < CHAT_GAP_MS) throw new RoomError(429, "slow_down");
        if (said.length >= CHAT_BURST) throw new RoomError(429, "slow_down");
        const chat = freshChat(room, now);
        const mine = [...chat].reverse().find((m) => m.pub === me!.pub);
        if (mine && mine.text.toLowerCase() === text.toLowerCase() && now - mine.at < CHAT_REPEAT_MS) {
          throw new RoomError(409, "repeated");
        }
        me.said = [...said, now];
        const id = (chat.at(-1)?.id ?? 0) + 1;
        room.chat = [...chat, { id, pub: me.pub, name: me.name, color: me.color, text, at: now }].slice(-CHAT_KEPT);
        me.lastSeen = now;
        break;
      }
      case "unsay": {     // an admin deletes a message
        me = needAdmin(room, body.token);
        room.chat = (room.chat ?? []).filter((m) => m.id !== Number(body.id));
        break;
      }
      case "mute": {      // an admin stops someone from writing (again: lets them write)
        me = needAdmin(room, body.token);
        const who = room.people[String(body.pub)];
        if (!who || who === me) throw new RoomError(409, "not_allowed");
        who.muted = !who.muted;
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
    return { kind, ai: kind === "ai" ? String(b.ai) : undefined, name: cleanName(b.name) };   // "": the AI's own name
  });
  const pool = Array.isArray(raw?.objectivePool)
    ? [...new Set<number>(raw.objectivePool.map(Number).filter((n: number) => Number.isInteger(n) && n >= 0 && n < 10))]
    : null;
  const count = Number(raw?.objectiveCount);
  return { families, characters, bots, objectives: raw?.objectives === true,
    objectivePool: pool && pool.length ? pool.sort((a, b) => a - b) : null,
    objectiveCount: Number.isInteger(count) && count >= 1 && count <= 10 ? count : null,
    watchers: Array.isArray(raw?.watchers) ? raw.watchers.map(String).slice(0, MAX_PEOPLE) : [] };
}

async function start(deps: Deps, room: Room): Promise<void> {
  const watching = new Set(room.config.watchers ?? []);   // the admin left them out: they watch
  const humans = Object.values(room.people).filter((p) => !watching.has(p.pub))
    .sort((a, b) => a.joined - b.joined).slice(0, MAX_PLAYERS);
  const players = humans.length + room.config.bots.length;
  if (players < MIN_PLAYERS || players > MAX_PLAYERS) throw new RoomError(400, "bad_players");
  const variant = deckName(room.config.families, room.config.characters, !!room.config.objectives,
    room.config.objectivePool ?? null, room.config.objectiveCount ?? null);
  try {
    deckContents(variant);
    newGame(0, variant, players);
  } catch {
    throw new RoomError(400, "bad_deck");
  }
  const catalog = await deps.catalog();
  for (const bot of room.config.bots) {
    const ai = bot.kind === "ai" ? catalog.find((a) => a.id === bot.ai) : null;
    if (bot.kind === "ai" && (!ai || !aiPlays(ai, variant, players))) throw new RoomError(400, "bad_ai");
  }
  Object.assign(room, {
    variant, phase: "playing", seed: randomBytes(4).readUInt32LE() >>> 1, log: [], peeks: {}, frames: {}, undo: null,
    seats: [...humans.map((p): Seat => ({ kind: "human", pub: p.pub, name: p.name })),
      ...room.config.bots.map((b): Seat => ({ kind: b.kind, ai: b.ai, name: b.name, ...(b.color ? { color: b.color } : {}),
        aiName: b.kind === "ai" ? catalog.find((a) => a.id === b.ai)?.name : undefined }))],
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
  // which card's effect this move sets off (Use the effect; Volpe artica's chosen player), so the
  // others can be told what it did to them (Colomba took one of your cards...)
  const top = s.pending[s.pending.length - 1];
  const fx = a.t === "UseEffect" ? top?.card?.name : a.t === "ChoosePlayer" ? (top?.cause ?? s.cause)?.[1] : undefined;
  const to = a.t === "ChoosePlayer" ? (seat + a.offset) % s.players.length : undefined;
  applyAction(s, a);
  record(room, s, seat, fx ? { ...a, fx, ...(to === undefined ? {} : { to }) } : a, at);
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
let universalTable: ActionTable | null = null;   // the general AIs' menu (made once)

async function playerFor(deps: Deps, room: Room, seat: Seat, dice: PyRandom): Promise<Player> {
  if (seat.kind === "greedy") return new GreedyPlayer();
  if (seat.kind === "ai") {
    if (!networks.has(seat.ai!)) {
      const info = (await deps.catalog()).find((x) => x.id === seat.ai);
      if (!info) throw new RoomError(500, "ai_missing");
      networks.set(seat.ai!, { info, layers: readLayers(info, await deps.weights(info.id)) });
    }
    const { layers, info } = networks.get(seat.ai!)!;
    if (info.universal) {   // its own layout and menu, whatever the game
      universalTable ??= new ActionTable(UNIVERSAL_VARIANT);
      return new NetworkPlayer(layers, new Observer(room.variant, room.seats.length, info.memory, true), universalTable);
    }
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

/** The starting hands as dealt (RULES.md §2: face up, so everybody may see them), and who
 *  starts. Rebuilt from the seed: the same seed deals the same cards. The page replays
 *  the deal once, card by card, at the start of the game. */
/** Whose card, and which, the top question comes from: its own (Unicorno and the like ask
 *  everyone, and the others' effects come in between), else the game's. */
function causeOf(top: { cause?: [number, string] | null }, s: { cause: [number, string] | null }) {
  const cause = top.cause ?? s.cause;
  return cause ? { seat: cause[0], card: cause[1] } : null;
}

function openingDeal(room: Room) {
  try {
    const start = newGame(room.seed, room.variant, room.seats.length);
    return { id: room.seed, hands: start.players.map((p) => p.hand.map((c) => c.name)), starting: start.startingPlayer };
  } catch {
    return null;
  }
}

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
      muted: !!p.muted,
      seated: room.seats.some((s) => s.pub === p.pub),
    })),
    config: room.config, catalog, colors: COLORS,
    chat: freshChat(room, now).map(({ id, pub, name, color, text, at }) => ({ id, pub, name, color, text, at })),
    seats: room.seats.map((s, i) => {
      const p = s.pub ? room.people[s.pub] : undefined;
      return { name: s.name, aiName: s.aiName, kind: s.kind, ai: s.ai, me: i === me, color: p?.color ?? s.color ?? BOT_COLOR,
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
        score: score(p, s), handLimit: handLimit(s, i), handLimitBy: handLimitChanges(s, i), objective: p.objective,
      })),
      canUndo: me >= 0 && who === me && room.undo?.seat === me && room.undo.saves.length > 0,
      objectives: s.objectives,                          // Objectives expansion: still on the table
      meets: me >= 0 ? objectivesMet(s, me) : [],        // ...and the ones I meet now
      decision: mine && top ? { kind: top.kind, card: top.card?.name ?? null, budget: top.budget,
        family: top.family === null || top.family < 0 ? null : FAMILY_KEYS[top.family], count: top.count,
        paid: top.paid, discount: top.discount, optional: top.optional, rule: top.rule,
        cost: top.cost, source: top.source, exclude: top.exclude, free: top.free,
        pay: top.kind === "pay" && top.card ? paymentRange(top.card, top.discount, s) : null,
        direction: top.direction, cards: top.cards.map((c) => c.name),
        // whose card, and which, the question comes from ("because of Mario's Zebra")
        cause: causeOf(top, s) } : null,
      legal: mine ? legalActions(s).map((a) => ({ n: table.encode(a), a })) : [],
      // On your turn a Draw Line card worth up to this many folds can be drawn in one click
      // (Draw, then take it), as in the game window. 0: not now. (With Nobile giallo too: the
      // click skips its "replace a card first", which the deck's Draw still offers.)
      quickDraw: mine && top?.kind === "main" ? drawBudget(s, who) : 0,
      deal: openingDeal(room),
      peek: me >= 0 ? room.peeks[me] ?? null : null,
      winners: gameOver(s) ? winners(s) : null,
    },
  };
}
