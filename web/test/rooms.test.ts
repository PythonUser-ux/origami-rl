// The shared room against an in-memory "database": people join with nicknames and
// colours, an admin sets up and starts the game, everyone plays to the end. Checks
// that nobody is ever sent another person's hand.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
process.env.ORIGAMI_SECRET = "01258";   // the Origami pattern of these tests (admins join with it)
const ADMIN = { admin: true, pattern: "01258" };
import { AiInfo, COLORS, deckName, Deps, handle, Room, RoomError, SOLO_AI } from "../src/server/rooms.ts";
import { deckContents } from "../src/engine/cards.ts";

function memoryDeps() {
  const rooms = new Map<string, string>();
  const folder = new URL("../ais/", import.meta.url);
  const catalog: AiInfo[] = JSON.parse(readFileSync(new URL("index.json", folder), "utf8"));
  const clock = { now: 1_000_000 };
  const deps: Deps = {
    now: () => clock.now,
    async load(id) {
      const text = rooms.get(id);
      if (!text) return null;
      const room = JSON.parse(text) as Room;
      return { room, version: room.version };
    },
    async save(room, expected) {
      const old = rooms.get(room.id);
      if (expected === null ? old !== undefined : !old || JSON.parse(old).version !== expected) return false;
      rooms.set(room.id, JSON.stringify(room));
      return true;
    },
    async catalog() { return catalog; },
    async weights(id) {
      const raw = readFileSync(new URL(`${id}.bin`, folder));
      return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
    },
  };
  return { deps, clock, catalog };
}

const call = (deps: Deps, body: object) => handle(deps, "main", body) as Promise<any>;
const fails = (p: Promise<unknown>, error: string) =>
  assert.rejects(p, (e: unknown) => e instanceof RoomError && e.message === error);

test("deck names are the start screen's", () => {
  assert.equal(deckName({ sea: 3 }, []), "sea_x3");
  assert.equal(deckName({ sky: 1, farm: 1, lawn: 1 }, []), "families:farm=1,sky=1,lawn=1");
  assert.equal(deckName({ sea: 1, farm: 1 }, ["Nobile", "Ninja"]), "families:sea=1,farm=1+chars:Ninja,Nobile");
  assert.equal(deckName({ sea: 1, farm: 1 }, ["Ninja"], true), "families:sea=1,farm=1+chars:Ninja+obj");
  assert.equal(deckName({ sea: 3 }, [], true), "sea_x3+obj");
  assert.equal(deckName({ sea: 3 }, [], true, [7, 2]), "sea_x3+obj:2,7");
  assert.equal(deckName({ sea: 3 }, [], true, [7, 2], 2), "sea_x3+obj2:2,7");
  assert.equal(deckName({ sea: 3 }, [], true, null, 4), "sea_x3+obj4");
});

/** Play until the end: whoever must choose picks a move; checks secrecy every step. */
async function playToTheEnd(deps: Deps, tokens: string[]) {
  for (let moves = 0; ; moves++) {
    assert.ok(moves < 4000, "the game does not end");
    const views = await Promise.all(tokens.map((t) => call(deps, { op: "view", token: t })));
    for (const v of views) {
      v.game.players.forEach((p: any, i: number) => assert.equal(p.hand !== null, i === v.me, "a hand leaked"));
      for (const e of v.log) if (e.a.t === "Give" && e.seat !== v.me) assert.equal(e.a.card, null);
    }
    if (views[0].phase === "over") return views[0];
    const turn = views.find((v) => v.me >= 0 && v.game.decider === v.me);
    assert.ok(turn, "nobody can move");
    for (const v of views) if (v !== turn) assert.equal(v.game.legal.length, 0);
    const tok = tokens[views.indexOf(turn)];
    if (turn.game.peek?.target === null) {
      const target = turn.seats.findIndex((_: any, i: number) => i !== turn.me);
      await call(deps, { op: "look", token: tok, target });
    }
    await call(deps, { op: "act", token: tok, action: turn.game.legal[(moves * 7919) % turn.game.legal.length].n });
  }
}

test("people join with nickname and colour; an admin sets up and starts", async () => {
  const { deps, clock } = memoryDeps();
  const empty = await call(deps, { op: "view" });
  assert.equal(empty.phase, "lobby");
  assert.equal(empty.people.length, 0);

  const bea = await call(deps, { op: "join", name: "Bea", color: COLORS[2] });
  assert.equal(bea.view.you.color, COLORS[2]);
  assert.equal(bea.view.you.admin, false);
  await fails(call(deps, { op: "join", name: "bea" }), "name_taken");          // connected: taken
  await fails(call(deps, { op: "start", token: bea.token }), "admin_only");
  await fails(call(deps, { op: "config", token: bea.token, config: {} }), "admin_only");

  // the Admin switch: a wrong pattern is refused, the right one makes you admin
  assert.deepEqual(await call(deps, { op: "check_admin", pattern: "0125" }), { admin: false });
  assert.deepEqual(await call(deps, { op: "check_admin", pattern: "01258" }), { admin: true });
  await fails(call(deps, { op: "join", name: "Andrea", admin: true, pattern: "852" }), "wrong_pattern");
  const andrea = await call(deps, { op: "join", name: "Andrea", ...ADMIN });
  assert.equal(andrea.view.you.admin, true);
  assert.notEqual(andrea.view.you.color, COLORS[2]);                           // a free colour
  assert.ok(andrea.view.catalog.length > 0, "the admin sees the AIs");
  assert.equal(bea.view.catalog.length, 0);
  const smh = await call(deps, { op: "join", name: "CO.HOST", color: COLORS[5], ...ADMIN });
  assert.equal(smh.view.you.admin, true);
  // a nickname is not a key: joining without the switch is joining as a player
  const plain = await call(deps, { op: "join", name: "Nobody" });
  assert.equal(plain.view.you.admin, false);
  await call(deps, { op: "leave", token: plain.token });

  // colour and nickname can change in the lobby
  let v = await call(deps, { op: "profile", token: bea.token, color: COLORS[0], name: "Beatrice" });
  assert.equal(v.you.name, "Beatrice");
  await fails(call(deps, { op: "profile", token: bea.token, name: "andrea" }), "name_taken");
  await fails(call(deps, { op: "profile", token: bea.token, color: "#123456" }), "bad_color");

  // 3 people + 2 computer players on a Characters deck
  v = await call(deps, { op: "config", token: andrea.token, config: {
    families: { farm: 1, sky: 1, lawn: 1 }, characters: ["Geisha", "Pescatore"],
    bots: [{ kind: "random", name: "Dado" }, { kind: "greedy", name: "Golo" }] } });
  assert.equal(v.config.bots.length, 2);
  v = await call(deps, { op: "start", token: smh.token });
  assert.equal(v.phase, "playing");
  assert.deepEqual(v.seats.map((s: any) => s.name), ["Beatrice", "Andrea", "CO.HOST", "Dado", "Golo"]);
  assert.equal(v.seats[0].color, COLORS[0]);

  // someone arriving now watches
  const late = await call(deps, { op: "join", name: "Cleo" });
  assert.equal(late.view.me, -1);
  assert.ok(late.view.game.players.every((p: any) => p.hand === null));

  // renaming a computer player during the game; not someone else
  v = await call(deps, { op: "rename", token: bea.token, seat: 3, name: "Hal" });
  assert.equal(v.seats[3].name, "Hal");
  await fails(call(deps, { op: "rename", token: bea.token, seat: 1, name: "X" }), "not_allowed");

  // Beatrice disappears; with the same nickname she gets her seat back
  clock.now += 60_000;
  const back = await call(deps, { op: "join", name: "Beatrice" });
  assert.equal(back.view.me, 0);
  const end = await playToTheEnd(deps, [back.token, andrea.token, smh.token, late.token]);
  assert.ok(end.game.winners.length >= 1);

  // after the results the admin brings everyone back to the waiting room
  await fails(call(deps, { op: "lobby", token: late.token }), "admin_only");
  v = await call(deps, { op: "lobby", token: andrea.token });
  assert.equal(v.phase, "lobby");
  assert.equal(v.game, null);
});

test("trained AIs play, and the admin can hand a seat to the computer", async () => {
  const { deps, catalog } = memoryDeps();
  for (const ai of catalog.slice(0, 3)) {
    const [base, chars] = ai.variant.split("+chars:");
    const families: Record<string, number> = {};
    if (base.startsWith("sea_x")) families.sea = Number(base.slice(5));
    else for (const part of base.slice(9).split(",")) families[part.split("=")[0]] = Number(part.split("=")[1]);
    const andrea = await call(deps, { op: "join", name: "andrea", ...ADMIN });
    const config = { families, characters: chars ? chars.split(",") : [],
      bots: Array.from({ length: ai.players - 1 }, () => ({ kind: "ai", ai: ai.id, name: "Robo" })) };
    await call(deps, { op: "config", token: andrea.token, config });
    // an AI trained for another number of players is refused at start
    if (ai.players < 6) {
      const extra = await call(deps, { op: "join", name: "Extra" });
      await fails(call(deps, { op: "start", token: andrea.token }), "bad_ai");
      await call(deps, { op: "leave", token: extra.token });
    }
    const v = await call(deps, { op: "start", token: andrea.token });
    assert.equal(v.seats.length, ai.players);
    // the admin lets the computer finish for themself: the game ends by itself
    const done = await call(deps, { op: "bot", token: andrea.token, seat: 0 });
    assert.equal(done.phase, "over");
    await call(deps, { op: "lobby", token: andrea.token });
    await call(deps, { op: "leave", token: andrea.token });
  }
});

test("phones get the moves they have not shown yet, each with the table after it; then the ranking", async () => {
  const { deps } = memoryDeps();
  const a = await call(deps, { op: "join", name: "andrea", ...ADMIN });
  await call(deps, { op: "config", token: a.token, config: { families: { sea: 1, farm: 1 }, characters: [],
    bots: [{ kind: "greedy", name: "Golo" }, { kind: "random", name: "Dado" }] } });
  let v = await call(deps, { op: "start", token: a.token });
  assert.deepEqual(v.frames, [], "without 'since' nothing to replay");
  let seen = v.log.at(-1)?.n ?? -1;
  const ns: number[] = [];
  for (let moves = 0; v.phase === "playing"; moves++) {
    assert.ok(moves < 2000);
    if (v.game.peek?.target === null) v = await call(deps, { op: "look", token: a.token, target: 1, since: seen });
    if (v.game.peek) v = await call(deps, { op: "close_look", token: a.token, since: seen });
    v = await call(deps, { op: "act", token: a.token, action: v.game.legal[moves % v.game.legal.length].n, since: seen });
    for (const f of v.frames) {
      assert.ok(f.n > seen, "only moves not shown yet");
      assert.equal(f.snap.p.length, 3);
      assert.ok(!JSON.stringify(f.snap).includes("hand"), "a snapshot has no hands, only how many cards");
      ns.push(f.n);
    }
    if (v.frames.length) seen = v.frames.at(-1).n;
  }
  for (let i = 1; i < ns.length; i++) assert.equal(ns[i], ns[i - 1] + 1, "every move, in order, once");
  // the ranking: places 1.., ordered by points then cards in hand; the winners are first
  const rank = v.ranking;
  assert.equal(rank.length, 3);
  assert.equal(rank[0].place, 1);
  for (let i = 1; i < rank.length; i++) {
    assert.ok(rank[i - 1].points > rank[i].points || (rank[i - 1].points === rank[i].points && rank[i - 1].hand >= rank[i].hand));
  }
  assert.deepEqual(rank.filter((r: any) => r.place === 1).map((r: any) => r.seat).sort(), [...v.game.winners].sort());
});

test("Objectives switch, and Undo of your own choices until something hidden comes out", async () => {
  const { deps } = memoryDeps();
  const a = await call(deps, { op: "join", name: "andrea", ...ADMIN });
  await call(deps, { op: "config", token: a.token, config: { families: { sea: 1, farm: 1 }, characters: [],
    bots: [{ kind: "greedy", name: "Golo" }], objectives: true } });
  let v = await call(deps, { op: "start", token: a.token });
  assert.equal(v.game.variant, "families:sea=1,farm=1+obj");
  assert.equal(v.game.objectives.length, 3);
  for (let moves = 0; ; moves++) {
    assert.ok(moves < 3000 && v.phase === "playing");
    const play = v.game.decision?.kind === "main" && v.game.legal.find((x: any) => x.a.t === "PlayCard");
    if (play) {
      const before = v.game;
      assert.equal(before.canUndo, false);
      v = await call(deps, { op: "act", token: a.token, action: play.n });
      assert.equal(v.game.canUndo, true, "choosing a card to play can be taken back");
      v = await call(deps, { op: "undo", token: a.token });
      assert.deepEqual(v.game.players[v.me].hand, before.players[v.me].hand);
      assert.deepEqual(v.game.legal, before.legal);
      assert.equal(v.log.at(-1).a.t, "Undo");
      await fails(call(deps, { op: "undo", token: a.token }), "cannot_undo");
      const draw = v.game.legal.find((x: any) => x.a.t === "StartDraw");
      v = await call(deps, { op: "act", token: a.token, action: draw.n });
      const take = v.game.legal.find((x: any) => x.a.t === "Take");
      if (take) {
        const deck = v.game.deck;
        v = await call(deps, { op: "act", token: a.token, action: take.n });
        if (v.game.deck !== deck) assert.equal(v.game.canUndo, false, "cards came from the deck");
        else assert.equal(v.game.canUndo, v.game.decider === v.me);
      }
      return;
    }
    v = await call(deps, { op: "act", token: a.token, action: v.game.legal[moves % v.game.legal.length].n });
  }
});

test("Play against the AI: a private room, the showcase AI seated, the game started", async () => {
  const { deps, catalog } = memoryDeps();
  const ai = catalog.find((a) => a.id === SOLO_AI);
  assert.ok(ai, "the showcase AI is exported (origami_rl.export_web)");
  const first = await handle(deps, "solo", { op: "solo", name: "Rita" }) as any;
  const second = await handle(deps, "solo", { op: "solo" }) as any;
  assert.ok(first.room.startsWith("solo-") && first.room !== second.room, "one room per visitor");
  assert.equal(first.view.phase, "playing");
  assert.equal(first.view.you.admin, true, "the visitor runs their own room");
  assert.equal(second.view.you.name, "Guest");
  assert.deepEqual(first.view.seats.map((s: any) => [s.kind, s.ai ?? null]), [["human", null], ["ai", SOLO_AI]]);
  assert.equal(first.view.seats[1].name, "Andrea", "the demo's AI is called Andrea");
  assert.equal(first.view.seats[1].color, "#3b82f6", "...and is blue");
  // in the demo, names stay: no renaming yourself or the AI
  await fails(handle(deps, first.room, { op: "rename", token: first.token, seat: 1, name: "Bot" }), "not_allowed");
  await fails(handle(deps, first.room, { op: "rename", token: first.token, seat: 0, name: "Me" }), "not_allowed");
  await fails(handle(deps, first.room, { op: "profile", token: first.token, name: "Me" }), "not_allowed");
  // the other visitor is not in it, and is no admin of it
  await fails(handle(deps, first.room, { op: "lobby", token: second.token }), "not_joined");
  const play = (body: object) => handle(deps, first.room, body) as Promise<any>;
  for (let moves = 0; ; moves++) {
    assert.ok(moves < 2000, "the game does not end");
    const v = await play({ op: "view", token: first.token });
    assert.equal(v.game.players[1].hand, null, "the AI's hand leaked");
    if (v.phase === "over") break;
    if (v.game.peek?.target === null) { await play({ op: "look", token: first.token, target: 1 }); continue; }
    if (v.game.peek) { await play({ op: "close_look", token: first.token }); continue; }
    if (!v.game.legal.length) continue;   // the AI's turn: it moved already
    await play({ op: "act", token: first.token, action: v.game.legal[(moves * 7919) % v.game.legal.length].n });
  }
  // and can play again: back to the waiting room, start
  await play({ op: "lobby", token: first.token });
  const again = await play({ op: "start", token: first.token });
  assert.equal(again.phase, "playing");
});

test("the admin can leave people out: they watch, computer players take the seats", async () => {
  const { deps } = memoryDeps();
  const a = await call(deps, { op: "join", name: "andrea", ...ADMIN });
  const bea = await call(deps, { op: "join", name: "Bea" });
  const cleo = await call(deps, { op: "join", name: "Cleo" });
  await call(deps, { op: "config", token: a.token, config: { families: { sea: 1, farm: 1 }, characters: [],
    bots: [{ kind: "greedy", name: "Golo" }], watchers: [bea.view.you.pub] } });
  const v = await call(deps, { op: "start", token: a.token });
  assert.deepEqual(v.seats.map((s: any) => s.name), ["andrea", "Cleo", "Golo"]);
  const watching = await call(deps, { op: "view", token: bea.token });
  assert.equal(watching.me, -1, "Bea watches");
  void cleo;
});

test("the waiting room's chat: limits against spam, admins delete and mute", async () => {
  const { deps, clock } = memoryDeps();
  const a = await call(deps, { op: "join", name: "andrea", ...ADMIN });
  const bea = await call(deps, { op: "join", name: "Bea" });
  let v = await call(deps, { op: "say", token: bea.token, text: "  ciao\u200b   a tutti!\n" });
  assert.deepEqual(v.chat.map((m: any) => [m.name, m.text]), [["Bea", "ciao a tutti!"]]);
  await fails(call(deps, { op: "say", token: bea.token, text: "presto" }), "slow_down");   // < 1 s
  clock.now += 2_000;
  await fails(call(deps, { op: "say", token: bea.token, text: "Ciao a tutti!" }), "repeated");
  await fails(call(deps, { op: "say", token: bea.token, text: "vai su spam.com" }), "no_links");
  await fails(call(deps, { op: "say", token: bea.token, text: "   " }), "empty");
  v = await call(deps, { op: "say", token: bea.token, text: "si gioca?" });
  assert.equal(v.chat.at(-1).text, "si gioca?");
  assert.equal((await call(deps, { op: "say", token: bea.token, text: "x".repeat(500) }).catch(() => null)), null);
  clock.now += 2_000;
  v = await call(deps, { op: "say", token: bea.token, text: "x".repeat(500) });
  assert.equal(v.chat.at(-1).text.length, 200);
  // flooding: at most 5 messages in 15 s
  for (let i = 0; i < 2; i++) { clock.now += 1_100; await call(deps, { op: "say", token: bea.token, text: `m${i}` }); }
  clock.now += 1_100;
  await fails(call(deps, { op: "say", token: bea.token, text: "one more" }), "slow_down");
  // the admin: links allowed, deleting, muting
  v = await call(deps, { op: "say", token: a.token, text: "regole: example.com" });
  await fails(call(deps, { op: "unsay", token: bea.token, id: 1 }), "admin_only");
  v = await call(deps, { op: "unsay", token: a.token, id: 1 });
  assert.ok(!v.chat.some((m: any) => m.id === 1));
  v = await call(deps, { op: "mute", token: a.token, pub: bea.view.you.pub });
  assert.equal(v.people.find((p: any) => p.name === "Bea").muted, true);
  clock.now += 20_000;
  await fails(call(deps, { op: "say", token: bea.token, text: "ehi" }), "muted");
  await call(deps, { op: "mute", token: a.token, pub: bea.view.you.pub });     // again: unmuted
  await call(deps, { op: "say", token: bea.token, text: "grazie" });
});

test("a chat message is gone after 24 hours", async () => {
  const { deps, clock } = memoryDeps();
  const bea = await call(deps, { op: "join", name: "Bea" });
  let v = await call(deps, { op: "say", token: bea.token, text: "ieri" });
  assert.equal(v.chat[0].at, clock.now, "each message keeps when it was written");
  clock.now += 23 * 3_600_000;
  v = await call(deps, { op: "say", token: bea.token, text: "oggi" });
  assert.deepEqual(v.chat.map((m: any) => m.text), ["ieri", "oggi"]);
  clock.now += 2 * 3_600_000;                                   // "ieri" is now 25 hours old
  v = await call(deps, { op: "view", token: bea.token });
  assert.deepEqual(v.chat.map((m: any) => m.text), ["oggi"]);
});

test("a Draw Line card clicked on your turn: Draw and Take in one request", async () => {
  const { deps } = memoryDeps();
  const a = await call(deps, { op: "join", name: "andrea", ...ADMIN });
  await call(deps, { op: "config", token: a.token, config: { families: { sea: 1, farm: 1 }, characters: ["Nobile"],
    bots: [{ kind: "greedy", name: "Golo" }] } });
  let v = await call(deps, { op: "start", token: a.token });
  for (let i = 0; i < 40 && !(v.game.quickDraw > 0 && v.game.decider === v.me); i++) {
    v = await call(deps, { op: "act", token: a.token, action: v.game.legal[0].n });
  }
  const draw = v.game.legal.find((x: any) => x.a.t === "StartDraw");
  const fits = v.game.line.filter((c: string) => deckContents(v.game.variant)
    .some(([card]) => card.name === c && card.folds <= v.game.quickDraw));
  assert.ok(draw && fits.length, "my turn, with a card to draw");
  const before = v.game.players[v.me].hand.length;
  const n = v.log.length ? v.log[v.log.length - 1].n : -1;
  v = await call(deps, { op: "act", token: a.token, action: draw.n, take: fits[0] });
  const mine = v.log.filter((e: any) => e.n > n && e.seat === v.me).map((e: any) => e.a.t);
  assert.deepEqual(mine.filter((t: string) => t !== "Pass").slice(0, 2), ["StartDraw", "Take"]);
  assert.equal(v.log.find((e: any) => e.n > n && e.a.t === "Take").a.card.name, fits[0]);
  assert.ok(v.game.players[v.me].hand.length >= before + 1 || v.game.decider !== v.me);
});

// What another player's card did to you without asking (Colomba, Leprecauno, Renna, Volpe artica):
// the server marks those moves (fx: the card, to: the chosen player) so the others can be told.
test("the cards that hit the others without asking are marked in the log", async () => {
  const seen = new Set<string>();
  const hits = () => ["Colomba", "Leprecauno", "Renna"].some((c) => seen.has(c));
  for (let game = 0; game < 60 && !hits(); game++) {
    const { deps } = memoryDeps();
    const call = (body: object) => handle(deps, "main", body) as Promise<any>;
    const me = await call({ op: "join", name: "Andrea", admin: true, pattern: "01258" });
    await call({ op: "config", token: me.token, config: { families: { sky: 1, legendary: 1, polar: 1 },
      bots: [{ kind: "random", name: "Dado" }, { kind: "random", name: "Golo" }] } });
    let v = await call({ op: "start", token: me.token });
    for (let moves = 0; moves < 400 && v.phase === "playing"; moves++) {
      if (v.game.peek?.target === null) { v = await call({ op: "look", token: me.token, target: 1 }); continue; }
      if (v.game.peek) { v = await call({ op: "close_look", token: me.token }); continue; }
      if (!v.game.legal.length) { v = await call({ op: "view", token: me.token }); continue; }
      v = await call({ op: "act", token: me.token, action: v.game.legal[(moves * 7919 + game) % v.game.legal.length].n });
      // (looked at after every move: the room keeps only its last 200 moves)
      for (const e of (await deps.load("main"))!.room.log) if (e.a.fx) {
        seen.add(e.a.fx);
        if (e.a.fx === "Volpe artica") assert.ok(Number.isInteger(e.a.to), "Volpe artica: whom it chose");
      }
    }
  }
  assert.ok(["Colomba", "Leprecauno", "Renna"].some((c) => seen.has(c)), `marked: ${[...seen].join(", ")}`);
});
