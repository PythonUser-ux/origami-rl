// The Origami web client: phones first, works on computers too.
//
// One shared game, like the site's quiz match: open the link, pick a nickname and a
// colour, wait in the room. A player who joins with the Admin switch on (drawing the site's Origami
// pattern, checked by the server) is an admin: they choose the deck,
// the Characters and the computer players, then start. The game itself runs on the
// server (rooms.ts): this page only shows what the server says this person may see, and
// sends "I choose action number N". It asks again every 2 seconds (polling).

import { t, setLang, lang, familyName } from "./i18n.ts";
import { familyIcon, familyMarker, rich } from "./symbols.ts";
import { music, musicOn, play, playMove, soundOn, toggleMusic, toggleSound } from "./sounds.ts";
import { plan, fly, fresh, animationsOn, busyMs, reduceMotion, toggleAnimations, keepLandingHidden } from "./animate.ts";
import { chosenObjectives, deckContents, hasObjectives, objectivesCount, objectivesSuffix, withoutObjectives } from "../engine/cards.ts";
import { OBJECTIVES } from "../engine/objectives.ts";
import { STARTING_FOLDS } from "../engine/state.ts";

/** The points printed on these cards, added up (scoring effects like Ara or Balena not included). */

const icon = (k: string) => familyIcon(k, familyName(k));

declare global {
  interface Window { ANKI_CONFIG?: { apiUrl?: string } }
}

const API = String(window.ANKI_CONFIG?.apiUrl ?? "").replace(/\/$/, "");
const FAMILIES = ["sea", "farm", "sky", "savannah", "lawn", "dinosaurs", "exotic", "legendary", "polar"];
const CHARACTERS = ["Ninja", "Attore", "Geisha", "Monaco", "Lottatore di sumo", "Nobile",
  "Musicista", "Pescatore", "Samurai", "Mercante"];
const ROOM = /^#\/partita\/([\w-]{1,32})/.exec(location.hash)?.[1] ?? "main";
const SOLO = ROOM.startsWith("solo-");   // a demo game against the AI (server: SOLO_PREFIX)

type Any = any;  // the server's answers are plain JSON

const app = document.getElementById("app")!;
let view: Any = null;          // the last thing the server sent
let shown = "";                // what is on screen (to redraw only when something changed)
let busy = false;
let token = localStorage.getItem(`origami.token.${ROOM}`) || "";
const profile: { name: string; color: string } =
  JSON.parse(localStorage.getItem("origami.profile") || "null") ?? { name: "", color: "" };

// --- Talking to the server -------------------------------------------------------------------

async function roomCall(body: object): Promise<Any> {
  const res = await fetch(`${API}/public/origami/${ROOM}`, { method: "POST",
    headers: { "content-type": "application/json" }, body: JSON.stringify({ token, since: seen ?? undefined, ...body }) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  if (data.phase) { view = nameSeats(data); absorb(data); }   // a room view: keep it, queue its new moves
  return data;
}

// --- Watching the moves -----------------------------------------------------------------------------
//
// The server plays the computer players' moves at once; to let people follow them, the
// phone replays the moves it has not shown yet one at a time (the server sends each with
// a picture of the public table right after it), and gives you the turn at the end.

// Between two moves of the other players: at least this long, and until the cards of the
// move have landed plus a pause (as the game window: gui_table.py OPPONENT_DELAY_MS)
const OPPONENT_DELAY_MS = 600;
let seen: number | null = null;   // the last move shown (null: just opened, nothing to replay)
const queue: Any[] = [];          // moves still to show
let replaying: Any = null;        // the move on screen now
let timer = 0;

function absorb(v: Any) {
  if (v.phase === "lobby") {      // a new game will count its moves from 0
    seen = -1;
    queue.length = 0;
    stopReplay();
    return;
  }
  maybeDeal(v);   // a new game: first its deal, face up (holds back the replay below)
  const last = v.log.length ? v.log[v.log.length - 1].n : -1;
  if (seen === null) { seen = last; return; }   // opened in the middle of a game: start from now
  let upTo: number = seen;
  for (const f of v.frames ?? []) {
    if (f.n <= upTo) continue;
    upTo = f.n;
    if (f.seat !== v.me) queue.push(f);         // your own moves: you saw them happen
  }
  if (!v.frames?.length && last > upTo) upTo = last;   // too far behind: jump
  seen = upTo;
  if (!replaying && !dealing && queue.length) nextMove();
}

/** What another player's card did to you without asking (Colomba took one of your cards...):
 *  kept on screen until your next move. */
let notices: string[] = [];
function noticeOf(f: Any): string | null {
  const fx = f.a?.fx, me = view?.me ?? -1;
  if (!fx || me < 0 || f.seat === me) return null;
  const name = view.seats[f.seat]?.name ?? "";
  switch (fx) {
    case "Colomba": return t("fx_colomba", { name });
    case "Leprecauno": return t("fx_leprecauno", { name });
    case "Renna": return t("fx_renna", { name });
    case "Volpe artica": return f.a.to === me ? t("fx_volpe_artica", { name }) : null;
  }
  return null;
}

function nextMove() {
  replaying = queue.shift() ?? null;
  const notice = replaying ? noticeOf(replaying) : null;
  if (notice) notices = [...notices, notice].slice(-3);
  if (replaying) { playMove(replaying.a.t, true); planMove(replaying.seat, replaying.a, replaying.snap?.l); }
  clearTimeout(timer);
  render(true);   // (this starts the move's flights: busyMs() then knows how long they take)
  if (replaying) timer = window.setTimeout(nextMove, Math.max(OPPONENT_DELAY_MS, busyMs()));
}

function stopReplay() {
  queue.length = 0;
  replaying = null;
  clearTimeout(timer);
}

/** The game as it looked right after the move being replayed. */
function frameGame(g: Any, f: Any): Any {
  const snap = f.snap;
  return { ...g, line: snap.l, discard: snap.d ? [...g.discard.slice(0, Math.max(0, snap.dn - 1)), snap.d] : [], deck: snap.k,
    rice: snap.r, inPlay: snap.ip, pool: snap.pl, decider: f.seat, legal: [], decision: null, peek: null, winners: null,
    players: g.players.map((p: Any, i: number) => ({ ...p, collections: snap.p[i].c, score: snap.p[i].s, handSize: snap.p[i].h })) };
}

function setToken(value: string) {
  token = value;
  if (value) localStorage.setItem(`origami.token.${ROOM}`, value);
  else localStorage.removeItem(`origami.token.${ROOM}`);
}

function saveProfile() {
  localStorage.setItem("origami.profile", JSON.stringify(profile));
}

const errorText = (err: unknown) => t("error_" + (err as Error).message) || (err as Error).message;

// --- Small DOM helpers -----------------------------------------------------------------------

function h(tag: string, attrs: Any = {}, ...children: (Node | string | null | false | undefined)[]): HTMLElement {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = String(v);
    else if (k === "style") el.setAttribute("style", String(v));
    else if (k.startsWith("on")) { if (v) el.addEventListener(k.slice(2), v as EventListener); }
    else if (v !== false && v != null) el.setAttribute(k, String(v));
  }
  for (const c of children) if (c !== null && c !== false && c !== undefined) el.append(c);
  return el;
}

const cardUrl = (name: string) => `cards/${encodeURIComponent(name)}.jpg`;
const bigUrl = (name: string) => `cards/large/${encodeURIComponent(name)}.jpg`;  // sharper, for zooming

// How many of each card this game's deck has, written on every card (bottom left, where the
// real cards print it): with 2+ copies of a family the printed number is wrong, and on many
// pictures that corner is cut off anyway.
let deckCopies: Record<string, number> = {};
let deckFolds: Record<string, number> = {};
let copiesFor = "";
function setDeck(variant: string | undefined) {
  if (!variant || variant === copiesFor) return;
  copiesFor = variant;
  deckCopies = {};
  deckFolds = {};
  try {
    for (const [c, n] of deckContents(variant)) { deckCopies[c.name] = (deckCopies[c.name] ?? 0) + n; deckFolds[c.name] = c.folds; }
  } catch { /* unknown deck: no numbers */ }
}
const copiesBadge = (name: string | null) =>
  name && deckCopies[name] ? h("span", { class: "copies", "aria-hidden": "true" }, String(deckCopies[name])) : null;

function card(name: string | null, opts: { onClick?: () => void; hot?: boolean; small?: boolean; label?: string; enter?: boolean } = {}) {
  const el = h("button", { class: `card${opts.small ? " small" : ""}${opts.hot ? " hot" : ""}${name ? "" : " back"}${opts.enter ? " enter" : ""}`,
    type: "button", "aria-label": name ?? t("face_down") });
  if (name && name !== "?") el.append(h("img", { src: cardUrl(name), alt: name, loading: "lazy" }));
  const copies = name && name !== "?" ? copiesBadge(name) : null;
  if (copies) el.append(copies);
  if (opts.label) el.append(h("span", { class: "badge" }, opts.label));
  if (name && name !== "?") longPress(el, () => showCards([name], 0));   // hold = read it big, always
  el.addEventListener("click", (e) => {
    e.stopPropagation();
    if (opts.onClick) opts.onClick();
    else if (name && name !== "?") showCards([name], 0);
  });
  return el;
}

// Holding a finger (or the mouse) on a card for half a second opens it big, even a card that a tap
// would play. The tap that ends the hold is then swallowed, so the card is not also played.
const HOLD_MS = 450;
let swallowClickUntil = 0;
let held = false;   // a hold just opened a card; the finger is still down
window.addEventListener("pointerup", () => { if (held) { held = false; swallowClickUntil = Date.now() + 400; } }, true);
window.addEventListener("click", (e) => {
  if (Date.now() < swallowClickUntil) { e.stopPropagation(); e.preventDefault(); swallowClickUntil = 0; }
}, true);   // "true" = capture: this runs before the card's own click handler

function longPress(el: HTMLElement, action: () => void) {
  let timer = 0;
  let startX = 0, startY = 0;
  const cancel = () => { clearTimeout(timer); timer = 0; };
  el.addEventListener("pointerdown", (e) => {
    startX = e.clientX; startY = e.clientY;
    cancel();
    timer = window.setTimeout(() => {
      timer = 0;
      held = true;
      navigator.vibrate?.(15);   // a tiny buzz on phones that allow it
      action();
    }, HOLD_MS);
  });
  el.addEventListener("pointermove", (e) => {   // the finger moved (scrolling): not a hold
    if (timer && Math.hypot(e.clientX - startX, e.clientY - startY) > 10) cancel();
  });
  for (const ev of ["pointerup", "pointercancel", "pointerleave"]) el.addEventListener(ev, cancel);
  el.addEventListener("contextmenu", (e) => e.preventDefault());   // no "save image" menu on hold
}

const dot = (color: string) => h("span", { class: "dot", style: `background:${color}` });

function toast(message: string) {
  const el = h("div", { class: "toast" }, message);
  document.body.append(el);
  setTimeout(() => el.remove(), 3500);
}

// --- Start ----------------------------------------------------------------------------------------

async function refresh() {
  try {
    view = nameSeats(await roomCall({ op: "view" }));
    if (token && !view.you) setToken("");   // the server forgot us (left too long ago)
    render();
  } catch (err) {
    app.replaceChildren(h("div", { class: "screen center" }, h("p", {}, `${t("error")}: ${errorText(err)}`),
      h("button", { class: "btn", type: "button", onclick: () => location.reload() }, t("retry"))));
  }
}

async function act(body: object) {
  if (busy) return;
  busy = true;
  notices = [];   // read: you are moving on
  try {
    view = nameSeats(await roomCall(body));
  } catch (err) {
    toast(errorText(err));
    await refresh();
  } finally {
    busy = false;
  }
  // (the others' moves that came with the answer are being replayed already: that drew the
  // table, your move's cards flying and the Draw Line refilling. Drawing it again at once
  // would cut those short: the refilled cards just appeared.)
  if (!replaying) render(true);
}

function choose(n: number, confirmed = false) {
  const g = view?.game;
  const mine = g?.legal?.find((x: Any) => x.n === n);
  // Discarding because of ANOTHER player's card (e.g. Gufo, Gazza, Oni): it cannot be undone, so ask first
  if (!confirmed && mine?.a.t === "Discard" && g.decision?.kind === "discard" && g.current !== view.me) {
    return confirmDiscard(mine.a.card.name, () => choose(n, true));
  }
  if (mine) { playMove(mine.a.t, false); planMove(view.me, mine.a); }   // your own move: its sound and movement
  return act({ op: "act", action: n });
}

/** A Draw Line card clicked on your turn: Draw, then take that card (as in the game window).
 *  If the server then offers no such Take (an effect changed the line), you stay in the draw. */
async function quickDraw(startN: number, name: string) {
  // one request: the server draws, says no to Nobile giallo's replacement, and takes the card
  playMove("Take", false);
  planMove(view.me, { t: "Take", card: { name } });   // its flight (the first draw of a turn too)
  await act({ op: "act", action: startN, take: name });
}

/** "Discard this card?" with the card shown big; Confirm sends it, Cancel lets you choose again. */
function confirmDiscard(name: string, yes: () => void) {
  const box = h("div", { class: "overlay", onclick: (e: Event) => { if (e.target === box) box.remove(); } },
    h("div", { class: "sheet confirm" },
      h("p", {}, t("confirm_discard", { card: name })),
      h("img", { class: "confirm-card", src: bigUrl(name), alt: name }),
      h("button", { class: "btn primary", type: "button", onclick: () => { box.remove(); yes(); } }, t("a_discard", { card: name })),
      h("button", { class: "btn pass", type: "button", onclick: () => box.remove() }, t("cancel"))));
  document.body.append(box);
}

/** The Draw Line cards still coming in (their animation running): card name -> time so far. */
function comingIn(): Map<string, number> {
  const coming = new Map<string, number>();
  for (const el of document.querySelectorAll<HTMLElement>(".line .card.enter")) {
    const run = el.getAnimations()[0];
    if (run && run.playState !== "finished") coming.set(el.getAttribute("aria-label") ?? "", Number(run.currentTime ?? 0));
  }
  return coming;
}

/** After a redraw: those cards go on coming in from where they were, instead of simply
 *  appearing (the page may be redrawn while the Draw Line refills, and the line may shift). */
function stillComingIn(coming: Map<string, number>) {
  if (!coming.size) return;
  for (const el of document.querySelectorAll<HTMLElement>(".line .card")) {
    const time = coming.get(el.getAttribute("aria-label") ?? "");
    if (time === undefined) continue;
    el.classList.add("enter");
    const run = el.getAnimations()[0];
    if (run) run.currentTime = time;
  }
}

/** Redraw if something changed; never while the person is typing in a box. */
function render(force = false) {
  if (!view) return;
  const key = JSON.stringify({ ...view, version: 0 }) + lang();
  if (!force && key === shown) return;
  const typing = document.activeElement instanceof HTMLInputElement && app.contains(document.activeElement);
  if (!force && typing) {     // (not while you type; but the chat's messages still arrive)
    if (document.activeElement?.id === "chat-input") refreshChat();
    return;
  }
  shown = key;
  const scroll = window.scrollY;
  const coming = comingIn();
  if (!view.you) renderJoin();
  else if (view.phase === "lobby") { lastLine = lastHand = null; renderLobby(); }
  else renderGame();
  // whose the game is: at the bottom of the page; on the table look, of the side panel
  // (not in the demo: the page that opens it already says whose the game is)
  if (!SOLO) (document.querySelector(".desk .side") ?? app).append(rights());
  window.scrollTo(0, scroll);
  stillComingIn(coming);
  keepLandingHidden();   // (redrawn while a card flies: its landing spot stays empty)
  fly();   // cards noted by planMove move from where they were to where they are now
  cueSounds();
  if (inspecting !== null) drawInspector();   // the zoomed-in player follows the game
}

// "Your turn" chime and the win/lose jingle, once each, after the replay (as in the game window)
let wasMyTurn = false;
let endPlayed = false;
function cueSounds() {
  const g = view?.game;
  const myTurn = !!g && !replaying && view.phase === "playing" && g.decider === view.me && g.decision?.kind === "main";
  if (myTurn && !wasMyTurn) play("turn");
  wasMyTurn = myTurn;
  const over = view?.phase === "over" && !replaying;
  if (over && !endPlayed && view.me >= 0) play(g.winners.includes(view.me) ? "win" : "lose");
  endPlayed = over;
  music(view?.phase === "playing");   // (a random track each game; it fades out at the end)
}

const clock = (at?: number) => at ? new Date(at).toLocaleTimeString("it-IT", { hour: "2-digit", minute: "2-digit" }) : "--:--";

// --- The language menu: the flag of the language in use; a click opens the list -------------

const FLAGS: Record<string, string> = {   // (drawn: emoji flags show as "GB", "IT" on Windows)
  en: `<svg viewBox="0 0 60 30" aria-hidden="true"><path d="M0 0h60v30H0z" fill="#012169"/>`
    + `<path d="M0 0l60 30M60 0L0 30" stroke="#fff" stroke-width="6"/>`
    + `<path d="M0 0l60 30M60 0L0 30" stroke="#C8102E" stroke-width="2"/>`
    + `<path d="M30 0v30M0 15h60" stroke="#fff" stroke-width="10"/>`
    + `<path d="M30 0v30M0 15h60" stroke="#C8102E" stroke-width="6"/></svg>`,
  it: `<svg viewBox="0 0 3 2" aria-hidden="true"><path d="M0 0h1v2H0z" fill="#009246"/>`
    + `<path d="M1 0h1v2H1z" fill="#f4f5f0"/><path d="M2 0h1v2H2z" fill="#ce2b37"/></svg>`,
};
const LANGUAGE_NAMES: Record<string, string> = { en: "English", it: "Italiano" };

function flag(code: string): HTMLElement {
  const el = h("span", { class: "flag" });
  el.innerHTML = FLAGS[code];   // (our own fixed pictures, above)
  return el;
}

function languageMenu(): HTMLElement {
  const menu = h("details", { class: "lang-menu" },
    h("summary", { class: "ghost", "aria-label": LANGUAGE_NAMES[lang()] }, flag(lang()), h("span", { class: "caret" }, "▾")),
    h("div", { class: "lang-list", role: "menu" }, ...Object.keys(FLAGS).map((code) =>
      h("button", { type: "button", role: "menuitem", class: code === lang() ? "on" : "",
        onclick: () => { setLang(code); render(true); } }, flag(code), LANGUAGE_NAMES[code])))) as HTMLDetailsElement;
  // a click anywhere else closes it
  const away = (e: Event) => { if (!menu.contains(e.target as Node)) menu.open = false; };
  menu.addEventListener("toggle", () => {
    if (menu.open) document.addEventListener("click", away);
    else document.removeEventListener("click", away);
  });
  return menu;
}

/** A small on/off button of the top bar (music, animations): crossed out when off. */
function switchButton(label: string, on: boolean, toggle: () => void, symbol: string): HTMLElement {
  return h("button", { type: "button", class: `ghost switch${on ? "" : " off"}`, title: label,
    "aria-label": label, "aria-pressed": on, onclick: () => { toggle(); render(true); } }, symbol);
}

/** The bar at the top. During a game (playing = true) it is half as tall and has no
 *  language button: the table needs the room. */
function topBar(playing = false) {
  return h("header", { class: `top${playing ? " compact" : ""}` },
    view?.you ? h("span", { class: "who-am-i" }, dot(view.you.color), view.you.name, view.you.admin ? " ★" : "") : null,
    h("button", { type: "button", class: "ghost", "aria-label": t("sound"), "aria-pressed": soundOn(),
      onclick: () => { toggleSound(); render(true); } }, soundOn() ? "🔊" : "🔇"),
    switchButton(t("music"), musicOn(), () => toggleMusic(), "♫"),
    switchButton(t("animations"), animationsOn(), () => toggleAnimations(), "⇢"),
    playing ? null : languageMenu(),
    playing && window.innerWidth >= DESK_MIN_WIDTH ? h("button", { type: "button", class: "ghost", onclick: toggleLayout,
      title: t(wantsDesk() ? "layout_phone" : "layout_desk") }, wantsDesk() ? "📱" : "🖥") : null,
    view?.you ? h("button", { type: "button", class: "ghost", onclick: leave }, t("leave")) : null,
    localStorage.getItem("anki.secret") && !SOLO ? h("button", { type: "button", class: "ghost", title: t("unlock_other"),
      "aria-label": t("unlock_other"), onclick: toLockScreen }, "🔒") : null);
}

/** Whoever came in through the site's pattern lock (not the public solo link): back to it
 * (frontend/app.js keeps the pattern under these keys), to enter another pattern and open
 * the site's other sections. */
function toLockScreen() {
  localStorage.removeItem("anki.secret");
  localStorage.removeItem("anki.mode");
  location.href = "../index.html";
}

async function leave() {
  try { await roomCall({ op: "leave" }); } catch { /* gone anyway */ }
  setToken("");
  if (ROOM.startsWith("solo-")) return leaveDemo();
  await refresh();
}

/** Leaving the demo: not to a room (the demo has none), but back to the page it was opened from
 *  (the proposal page), or else to the demo's start, to choose a new game. */
function leaveDemo() {
  let from: URL | null = null;
  try { from = new URL(document.referrer); } catch { /* no page before */ }
  if (from && from.origin === location.origin && from.pathname !== location.pathname) location.href = from.href;
  else location.replace(wantsDesk() ? "#/solo/tavolo" : "#/solo");
}

// --- Joining: nickname and colour ------------------------------------------------------------------

function swatches(current: string, pick: (c: string) => void) {
  return h("div", { class: "swatches", role: "radiogroup", "aria-label": t("color") },
    ...(view?.colors ?? []).map((c: string) => h("button", {
      type: "button", class: `swatch${c === current ? " on" : ""}`, style: `background:${c}`,
      role: "radio", "aria-checked": c === current, "aria-label": c, onclick: () => pick(c),
    })));
}

// --- The Admin switch: drawing the Origami pattern -------------------------------------------------
//
// The same pattern that opens Origami on the site's lock screen. The dots are numbered 0-8, row
// by row; a line passing over an unused dot between two others takes it too (as on the lock
// screen, frontend/app.js), so the same drawing gives the same code. The server checks it.

let adminPattern = "";   // the right pattern, once drawn (sent with Join), "" = switch off

/** A 3 x 3 pad over the page; resolves with the code drawn, or null (Cancel). */
function askPattern(): Promise<string | null> {
  return new Promise((resolve) => {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 100 100");
    svg.setAttribute("class", "pattern-pad");
    const spot = (i: number) => ({ x: 18 + (i % 3) * 32, y: 18 + Math.floor(i / 3) * 32 });
    const line = document.createElementNS(ns, "polyline");
    line.setAttribute("class", "pattern-line");
    svg.append(line);
    const dots = Array.from({ length: 9 }, (_, i) => {
      const c = document.createElementNS(ns, "circle");
      c.setAttribute("cx", String(spot(i).x)); c.setAttribute("cy", String(spot(i).y)); c.setAttribute("r", "5");
      svg.append(c);
      return c;
    });
    let path: number[] = [];
    let drawing = false;
    const paint = () => {
      dots.forEach((d, i) => d.classList.toggle("on", path.includes(i)));
      line.setAttribute("points", path.map((i) => `${spot(i).x},${spot(i).y}`).join(" "));
    };
    const at = (e: PointerEvent) => {
      const r = svg.getBoundingClientRect();
      const x = ((e.clientX - r.left) / r.width) * 100, y = ((e.clientY - r.top) / r.height) * 100;
      let best = -1, dist = 13;
      for (let i = 0; i < 9; i++) {
        const d = Math.hypot(spot(i).x - x, spot(i).y - y);
        if (d < dist) { dist = d; best = i; }
      }
      return best;
    };
    const visit = (i: number) => {
      if (i < 0 || path.includes(i)) return;
      const last = path[path.length - 1];
      if (last !== undefined) {    // the dot in between, if the line jumps over one
        const dr = Math.floor(i / 3) - Math.floor(last / 3), dc = (i % 3) - (last % 3);
        if (dr % 2 === 0 && dc % 2 === 0) {
          const mid = (Math.floor(last / 3) + dr / 2) * 3 + (last % 3) + dc / 2;
          if (!path.includes(mid)) path.push(mid);
        }
      }
      path.push(i);
      paint();
    };
    const close = (code: string | null) => { overlay.remove(); resolve(code); };
    svg.addEventListener("pointerdown", (e) => {
      e.preventDefault(); drawing = true; path = []; svg.setPointerCapture(e.pointerId); visit(at(e));
    });
    svg.addEventListener("pointermove", (e) => { if (drawing) visit(at(e)); });
    svg.addEventListener("pointerup", () => {
      drawing = false;
      if (path.length >= 4) close(path.join(""));
      else { path = []; paint(); }
    });
    const overlay = h("div", { class: "overlay pattern" }, h("div", { class: "sheet" },
      h("p", { class: "label" }, t("admin_draw")), svg,
      h("button", { class: "btn", type: "button", onclick: () => close(null) }, t("cancel"))));
    document.body.append(overlay);
  });
}

function adminSwitch() {
  const box = h("input", { type: "checkbox", checked: !!adminPattern }) as HTMLInputElement;
  box.addEventListener("change", async () => {
    if (!box.checked) { adminPattern = ""; return; }
    box.checked = false;                       // on only once the pattern is right
    const code = await askPattern();
    if (!code) return;
    try {
      const res = await fetch(`${API}/public/origami/${ROOM}`, { method: "POST",
        headers: { "content-type": "application/json" }, body: JSON.stringify({ op: "check_admin", pattern: code }) });
      const data = await res.json();
      if (data.admin) { adminPattern = code; box.checked = true; }   // (wrong: no message, stays off)
    } catch { /* the switch stays off */ }
  });
  return h("label", { class: "admin-switch" }, box, h("span", { class: "slider" }), t("admin_switch"));
}

function renderJoin() {
  const name = h("input", { value: profile.name, placeholder: t("your_name"), maxlength: 20,
    autocomplete: "nickname" }) as HTMLInputElement;
  const pickColor = (c: string) => {
    profile.color = c;
    saveProfile();
    box.replaceWith(box = swatches(profile.color, pickColor));
  };
  let box = swatches(profile.color, pickColor);
  const join = async () => {
    profile.name = name.value.trim();
    saveProfile();
    if (!profile.name) return toast(t("error_name_required"));
    try {
      const joined = await roomCall({ op: "join", name: profile.name, color: profile.color || undefined,
        admin: !!adminPattern, pattern: adminPattern || undefined });
      setToken(joined.token);
      view = nameSeats(joined.view);
      render(true);
    } catch (err) { toast(errorText(err)); }
  };
  name.addEventListener("keydown", (e) => { if (e.key === "Enter") join(); });
  const playing = view.phase !== "lobby";
  app.replaceChildren(h("div", { class: "screen center" }, topBar(),
    h("h2", {}, t("join_title")),
    playing ? h("p", { class: "muted" }, t("join_playing")) : null,
    h("div", { class: "join" }, name, adminSwitch(), h("p", { class: "label" }, t("color")), box,
      h("button", { class: "btn primary", type: "button", onclick: join }, t("join"))),
    view.people.length ? peopleList() : null));
}

function peopleList() {
  const admin = !!view.you?.admin;
  return h("ul", { class: "lobby" }, ...view.people.map((p: Any) => h("li", { class: p.online ? "" : "away" },
    h("span", {}, dot(p.color), p.name, p.admin ? " ★" : "", p.pub === view.you?.pub ? ` (${t("you")})` : ""),
    h("span", { class: "muted" }, p.online ? "" : t("away"), p.muted ? ` ${t("muted")}` : "",
      admin && view.phase === "lobby" && p.pub !== view.you?.pub
        ? h("button", { type: "button", class: "chip", onclick: () => act({ op: "mute", pub: p.pub }) },
          p.muted ? t("unmute") : t("mute")) : null))));
}

// --- The waiting room's chat (the server limits it: see rooms.ts "say") ----------------------------

let chatDraft = "";   // what you are writing (kept when the page is drawn again)

function chatLog() {
  const admin = !!view.you?.admin;
  const log = h("div", { class: "chat-log", id: "chat-log", "aria-live": "polite" },
    ...(view.chat ?? []).map((m: Any) => h("div", { class: "chat-msg" },
      h("span", { class: "chat-time" }, chatTime(m.at)), dot(m.color), h("b", {}, `${m.name}: `), h("span", {}, m.text),
      admin ? h("button", { type: "button", class: "chat-x", title: t("delete"), "aria-label": t("delete"),
        onclick: () => act({ op: "unsay", id: m.id }) }, "×") : null)));
  requestAnimationFrame(() => { log.scrollTop = log.scrollHeight; });   // the newest at the bottom
  return log;
}

/** When a message was written, in your own time: day/month hh:mm. */
function chatTime(at: number): string {
  const d = new Date(at), two = (n: number) => String(n).padStart(2, "0");
  return `${two(d.getDate())}/${two(d.getMonth() + 1)} ${two(d.getHours())}:${two(d.getMinutes())}`;
}

function refreshChat() {
  document.getElementById("chat-log")?.replaceWith(chatLog());
}

function chatBox() {
  const muted = !!view.people.find((p: Any) => p.pub === view.you?.pub)?.muted;
  const input = h("input", { id: "chat-input", maxlength: 200, value: chatDraft, disabled: muted ? "" : null,
    placeholder: muted ? t("chat_muted") : t("chat_placeholder"), "aria-label": t("chat") }) as HTMLInputElement;
  input.addEventListener("input", () => { chatDraft = input.value; });
  const send = async () => {
    const text = input.value.trim();
    if (!text) return;
    try {
      view = nameSeats(await roomCall({ op: "say", text }));
      chatDraft = input.value = "";
      refreshChat();
    } catch (err) { toast(errorText(err)); }
  };
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") send(); });
  return h("div", { class: "chat" }, h("h3", {}, t("chat")), chatLog(),
    h("div", { class: "chat-row" }, input,
      h("button", { class: "btn", type: "button", disabled: muted ? "" : null, onclick: send }, t("send"))));
}

// --- The waiting room -----------------------------------------------------------------------------

function renderLobby() {
  const you = view.you;
  const name = h("input", { value: you.name, maxlength: 20, "aria-label": t("your_name"),
    disabled: SOLO ? "" : null }) as HTMLInputElement;   // (the demo: names stay)
  const saveName = () => { if (name.value.trim() && name.value.trim() !== you.name) {
    profile.name = name.value.trim(); saveProfile(); act({ op: "profile", name: profile.name }); } };
  name.addEventListener("change", saveName);
  name.addEventListener("keydown", (e) => { if (e.key === "Enter") name.blur(); });
  const me = h("div", { class: "profile" }, h("p", { class: "label" }, t("your_profile")), name,
    swatches(you.color, (c) => { profile.color = c; saveProfile(); act({ op: "profile", color: c }); }));
  const humans = view.people.filter((p: Any) => p.online).length;
  const total = humans + view.config.bots.length;
  app.replaceChildren(h("div", { class: "screen setup" }, topBar(),
    h("h2", {}, t("waiting")),
    h("p", { class: "muted" }, t("invite_help")),
    shareRow(),
    me,
    h("h3", {}, t("people_here", { n: humans })), peopleList(),
    chatBox(),
    you.admin ? adminSetup(humans) : configSummary(),
    you.admin ? h("button", { class: "btn primary", type: "button", disabled: total < 2 || total > 6 ? "" : null,
      onclick: () => act({ op: "start" }) }, t("start_game", { n: total })) : h("p", { class: "muted center" }, t("wait_admin")),
    you.admin && (total < 2 || total > 6) ? h("p", { class: "muted" }, t("players_limit")) : null));
}

function shareRow() {
  const link = `${location.origin}${location.pathname}${ROOM === "main" ? "" : `#/partita/${ROOM}`}`;
  const share = async () => {
    if (navigator.share) {
      try { await navigator.share({ title: "Origami", text: t("invite_text"), url: link }); return; } catch { /* closed */ }
    }
    await navigator.clipboard.writeText(link);
    toast(t("copied"));
  };
  return h("div", { class: "invite" }, h("input", { value: link, readonly: true, "aria-label": "link" }),
    h("button", { class: "btn", type: "button", onclick: share }, t("share")));
}

function deckOf(config: Any) {
  const used = FAMILIES.filter((k) => (config.families[k] ?? 0) > 0);
  let base = used.length === 1 && used[0] === "sea" ? `sea_x${config.families.sea}`
    : "families:" + used.map((k) => `${k}=${config.families[k]}`).join(",");
  const chars = CHARACTERS.filter((c) => config.characters.includes(c));
  if (chars.length) base += "+chars:" + chars.join(",");
  if (!config.objectives) return base;
  return base + (objectivesSuffix(config.objectivePool ?? OBJECTIVES.map((_, i) => i), OBJECTIVES.length,
    config.objectiveCount ?? null) || "+obj");
}

/** A computer player's own name: its AI's name, or "Greedy" / "Random" (translated). */
const aiOwnName = (s: Any) => s.kind === "ai" ? (s.aiName || view?.catalog?.find((a: Any) => a.id === s.ai)?.name || t("opp_ai"))
  : t("opp_" + s.kind);

/** Seats with no name typed (computer players) get their AI's own name, numbered when two
 *  would be the same ("Avido 1", "Avido 2"), as in the game window. */
function nameSeats(v: Any) {
  const unnamed = (v?.seats ?? []).filter((s: Any) => !s.name && s.kind !== "human");
  for (const s of unnamed) {
    const same = unnamed.filter((o: Any) => aiOwnName(o) === aiOwnName(s));
    s.name = same.length > 1 ? `${aiOwnName(s)} ${same.indexOf(s) + 1}` : aiOwnName(s);
  }
  return v;
}

function botLabel(b: Any) {
  if (b.kind !== "ai") return t("opp_" + b.kind);
  const ai = view.catalog.find((a: Any) => a.id === b.ai);
  return ai ? `${t("opp_ai")}: ${ai.name}` : t("opp_ai");
}

function configSummary() {
  const c = view.config;
  const used = FAMILIES.filter((k) => c.families[k]);
  // one symbol per copy: Sea ×2 + Sky ×1 -> 🌊🌊☁
  const fam = used.length ? used.flatMap((k) => Array.from({ length: c.families[k] }, () => icon(k))) : ["—"];
  return h("div", { class: "summary" },
    h("p", { class: "fam-line" }, h("b", {}, t("families") + ": "), ...fam),
    c.characters.length ? h("p", {}, h("b", {}, t("characters") + ": "), c.characters.join(", ")) : null,
    c.objectives ? h("p", {}, h("b", {}, t("setup_objectives"))) : null,
    h("p", {}, h("b", {}, t("computer_players") + ": "),
      c.bots.length ? c.bots.map((b: Any) => b.name ? `${b.name} (${aiOwnName(b)})` : aiOwnName(b)).join(", ") : "—"));
}

/** The admin's set-up: every change is sent at once, so the others see it too. */
function adminSetup(humans: number) {
  const c = structuredClone(view.config);
  const send = () => act({ op: "config", config: c });
  const total = humans + c.bots.length;
  // green = in the game, red = left out (like the game window's start screen)
  const families = h("div", { class: "grid families" }, ...FAMILIES.map((k) => {
    const row = stepper(icon(k), c.families[k] ?? 0, 0, 3, (v) => { c.families[k] = v; send(); });
    row.classList.add((c.families[k] ?? 0) > 0 ? "yes" : "no");
    return row;
  }));
  const chars = h("div", { class: "chips" }, ...CHARACTERS.map((name) => h("button", {
    type: "button", class: `chip pick ${c.characters.includes(name) ? "yes" : "no"}`,
    "aria-pressed": String(c.characters.includes(name)),
    onclick: () => {
      c.characters = c.characters.includes(name) ? c.characters.filter((x: string) => x !== name) : [...c.characters, name];
      send();
    },
  }, name)));
  const objectives = h("button", { type: "button", class: "chip" + (c.objectives ? " on" : ""),
    "aria-pressed": String(!!c.objectives), onclick: () => {
      c.objectives = !c.objectives;
      if (c.objectives) { c.objectivePool = null; c.objectiveCount = null; }   // all may come out; players + 1
      send();
    } },
    (c.objectives ? "✓ " : "") + t("setup_objectives"));
  const deck = deckOf(c);
  const fits = view.catalog.filter((a: Any) => a.universal   // a general AI: the games it learned
    ? (a.pool ?? []).some(([v, n]: [string, number]) => v === deck && n === total)
    : a.variant === deck && a.players === total);
  const bots = h("div", { class: "seats" }, ...c.bots.map((b: Any, i: number) => {
    const select = h("select", { "aria-label": t("computer_players") }, ...[
      ["random", t("opp_random")], ["greedy", t("opp_greedy")],
      ...fits.map((a: Any) => [`ai:${a.id}`, aiLabel(a)]),
      ...(b.kind === "ai" && !fits.some((a: Any) => a.id === b.ai) ? [[`ai:${b.ai}`, `⚠ ${botLabel(b)}`]] : []),
    ].map(([value, label]) => h("option", { value, selected: (b.kind === "ai" ? `ai:${b.ai}` : b.kind) === value }, label))) as HTMLSelectElement;
    select.addEventListener("change", () => {
      c.bots[i] = select.value.startsWith("ai:") ? { kind: "ai", ai: select.value.slice(3), name: b.name } : { kind: select.value, name: b.name };
      send();
    });
    const name = h("input", { value: b.name, placeholder: aiOwnName(b), maxlength: 20, "aria-label": t("rename") }) as HTMLInputElement;
    name.addEventListener("change", () => { c.bots[i].name = name.value; send(); });
    name.addEventListener("keydown", (e) => { if (e.key === "Enter") name.blur(); });
    return h("div", { class: "bot" }, select, name,
      h("button", { type: "button", class: "ghost", "aria-label": t("remove"), onclick: () => { c.bots.splice(i, 1); send(); } }, "✕"));
  }));
  const choose = (ai: Any) => {      // an AI's deck, and as many of it as seats are left
    const variant = String(ai.variant);
    const [, ch] = withoutObjectives(variant).split("+chars:");
    const fam = deckFamilies(variant);
    if (!fam) return toast(t("deck_not_here"));
    c.families = fam;
    c.characters = ch ? ch.split(",") : [];
    c.objectives = hasObjectives(variant);
    c.objectivePool = chosenObjectives(variant);
    c.objectiveCount = objectivesCount(variant);
    const n = Math.max(0, ai.players - humans);
    if (!n) return toast(t("no_seat_left"));
    c.bots = Array.from({ length: n }, (_, i) => ({ kind: "ai", ai: ai.id, name: n > 1 ? `${ai.name} ${i + 1}` : ai.name }));
    send();
  };
  return h("div", { class: "admin" },
    h("h3", {}, t("setup")),
    view.catalog.length ? aiPicker(choose) : null,
    h("h3", {}, t("families")), families,
    h("h3", {}, t("characters")), chars,
    h("h3", {}, t("objectives_title")), h("div", { class: "chips" }, objectives),
    c.objectives ? stepper(t("objectives_how_many"), c.objectiveCount ?? Math.min(OBJECTIVES.length, total + 1),
      1, Math.min(OBJECTIVES.length, (c.objectivePool ?? OBJECTIVES).length), (v) => {
        c.objectiveCount = v === total + 1 ? null : v; send(); }) : null,
    h("small", { class: "muted" }, t(c.objectives ? "objectives_which" : "setup_objectives_hint")),
    c.objectives ? objectiveChips(new Set<number>(c.objectivePool ?? OBJECTIVES.map((_, i) => i)), (i) => {
      const pool = new Set<number>(c.objectivePool ?? OBJECTIVES.map((_, j) => j));
      if (pool.has(i) && pool.size > 1) pool.delete(i); else pool.add(i);
      c.objectivePool = pool.size === OBJECTIVES.length ? null : [...pool].sort((a, b) => a - b);
      send();
    }) : null,
    h("h3", {}, t("computer_players")), bots,
    c.bots.length < 5 ? h("button", { type: "button", class: "btn", onclick: () => {
      c.bots.push({ kind: "greedy", name: "" }); send(); } }, t("add_bot")) : null);
}

/** The families of a deck with their copies ("families:sea=1,sky=2" -> {sea: 1, sky: 2}),
 *  or null for a deck that cannot be built here. */
function deckFamilies(variant: string): Record<string, number> | null {
  const base = withoutObjectives(String(variant)).split("+chars:")[0];
  if (/^sea_x\d+$/.test(base)) return { sea: Number(base.slice(5)) };
  if (!base.startsWith("families:")) return null;
  const fam: Record<string, number> = {};
  for (const part of base.slice(9).split(",")) fam[part.split("=")[0]] = Number(part.split("=")[1]);
  return fam;
}

// "Play against a trained AI": only the AIs trained with EVERY family and Character chosen
// here, for one of the chosen numbers of players (nothing chosen in a group: no limit).
// Kept while the page is open, so it survives the redraws.
const aiFilter = { families: new Set<string>(), characters: new Set<string>(), players: new Set<number>(),
  counts: new Set<number>(),   // counts: how many families the deck has
  objectives: false };   // only AIs trained with the Objectives expansion

function fitsFilter(a: Any) {
  const fam = deckFamilies(a.variant) ?? {};
  return [...aiFilter.families].every((k) => fam[k])
    && [...aiFilter.characters].every((n) => (a.characters ?? []).includes(n))
    && (!aiFilter.players.size || aiFilter.players.has(a.players))
    && (!aiFilter.counts.size || aiFilter.counts.has(Object.keys(fam).length))
    && objectivesFit(String(a.variant));
}

function objectivesFit(variant: string) {
  return !aiFilter.objectives || hasObjectives(variant);
}

/** A chip per Objective ("+6 all fam. ×2"), lit if in `on`. */
function objectiveChips(on: Set<number>, toggle: (i: number) => void) {
  return h("div", { class: "chips" }, ...OBJECTIVES.map((o, i) => h("button", {
    type: "button", class: "chip" + (on.has(i) ? " on" : ""), "aria-pressed": String(on.has(i)),
    title: t("objective_" + o.key), onclick: () => toggle(i),
  }, `+${o.points} ${t("objective_short_" + o.key)}`)));
}

function aiPicker(choose: (ai: Any) => void) {
  const toggle = <T,>(set: Set<T>, value: T) => () => {
    if (set.has(value)) set.delete(value); else set.add(value);
    render(true);
  };
  const any = aiFilter.families.size + aiFilter.characters.size + aiFilter.players.size + aiFilter.counts.size
    + (aiFilter.objectives ? 1 : 0) > 0;
  const chip = (label: string | Node, on: boolean, onclick: () => void, extra = "") =>
    h("button", { type: "button", class: `chip${on ? " on" : ""}${extra}`, "aria-pressed": String(on), onclick }, label);
  const fams = h("div", { class: "chips" }, ...FAMILIES.map((k) =>
    chip(icon(k), aiFilter.families.has(k), toggle(aiFilter.families, k),
      ` fam-chip${aiFilter.families.size && !aiFilter.families.has(k) ? " dim" : ""}`)));
  const players = h("div", { class: "chips" }, ...[2, 3, 4, 5, 6].map((n) =>
    chip(String(n), aiFilter.players.has(n), toggle(aiFilter.players, n))));
  const chars = h("div", { class: "chips" }, ...CHARACTERS.map((n) =>
    chip(n, aiFilter.characters.has(n), toggle(aiFilter.characters, n))));
  // how many families: only the numbers some AI has, and only when they differ
  const sizes = [...new Set<number>(view.catalog.map((a: Any) => Object.keys(deckFamilies(a.variant) ?? {}).length))]
    .filter((n) => n > 0).sort((a, b) => a - b);
  const counts = sizes.length > 1 ? h("div", { class: "chips" }, ...sizes.map((n) =>
    chip(String(n), aiFilter.counts.has(n), toggle(aiFilter.counts, n)))) : null;
  const fitting = view.catalog.filter((a: Any) => !a.universal && fitsFilter(a));   // (one deck each)
  const list = h("div", { class: "ai-list" }, ...(fitting.length ? fitting.map((a: Any) => {
    const fam = deckFamilies(a.variant);
    const deck = fam ? Object.entries(fam).flatMap(([k, n]) => [icon(k), h("span", { class: "x" }, `×${n}`)]) : ["?"];
    const names = (a.characters ?? []).join(", ") + (hasObjectives(String(a.variant)) ? (a.characters?.length ? " · " : "") + t("objectives_title") : "");
    return h("button", { type: "button", class: "ai-row", onclick: () => choose(a) },
      h("b", {}, aiLabel(a)),
      h("span", { class: "ai-deck" }, ...deck, ` · ${t("n_players", { n: a.players })}${names ? " · " + names : ""}`));
  }) : [h("p", { class: "muted" }, t("no_ai_fits"))]));
  return h("div", { class: "field ai-picker" },
    h("span", {}, t("play_ai"), " ", h("small", { class: "muted" },
      any ? `(${fitting.length}/${view.catalog.length})` : `(${view.catalog.length})`)),
    h("small", { class: "muted" }, t("filter_families")), fams,
    h("small", { class: "muted" }, t("players")), players,
    counts ? h("small", { class: "muted" }, t("n_families")) : null, counts,
    h("div", { class: "chips" }, chip(t("objectives_title"), aiFilter.objectives,
      () => { aiFilter.objectives = !aiFilter.objectives; render(true); })),
    h("small", { class: "muted" }, t("characters")), chars,
    any ? h("button", { type: "button", class: "ghost", onclick: () => {
      aiFilter.families.clear(); aiFilter.characters.clear(); aiFilter.players.clear(); aiFilter.counts.clear();
      aiFilter.objectives = false; render(true);
    } }, t("show_all")) : null,
    list);
}

function aiLabel(a: Any): string {
  const best = a.best ? Object.entries(a.best).map(([k, v]) => `${t("opp_" + k) || k} ${Math.round(Number(v) * 100)}%`).join(", ") : "";
  return best ? `${a.name} (${best})` : a.name;
}

function stepper(label: string | Node, value: number, min: number, max: number, set: (v: number) => void) {
  return h("div", { class: "stepper" }, h("span", {}, label),
    h("button", { type: "button", "aria-label": "−", onclick: () => set(Math.max(min, value - 1)) }, "−"),
    h("b", {}, String(value)),
    h("button", { type: "button", "aria-label": "+", onclick: () => set(Math.min(max, value + 1)) }, "+"));
}

function rename(seat: number) {
  const s = view.seats[seat];
  if (!(seat === view.me || s.kind !== "human")) return;
  const input = h("input", { value: s.name, maxlength: 20, "aria-label": t("rename") }) as HTMLInputElement;
  const save = () => {
    box.remove();
    if (input.value.trim() && input.value.trim() !== s.name) act({ op: "rename", seat, name: input.value });
  };
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") save(); });
  const box = h("div", { class: "overlay", onclick: (e: Event) => { if (e.target === box) box.remove(); } },
    h("div", { class: "sheet" }, h("p", {}, t("rename")), input,
      h("button", { class: "btn primary", type: "button", onclick: save }, t("save")),
      h("button", { class: "btn pass", type: "button", onclick: () => box.remove() }, t("close"))));
  document.body.append(box);
  input.focus();
  input.select();
}

// --- The game screen ---------------------------------------------------------------------------

function renderGame() {
  const g = replaying ? frameGame(view.game, replaying) : view.game;
  setDeck(view.game?.variant);
  const me = view.me;
  const over = view.phase === "over" && !replaying;
  const mine = g.decider === me && !replaying;
  const legal: Any[] = g.legal;
  const d = g.decision;

  // Which legal actions belong to a card you can see (it gets highlighted)
  const onHand = new Map<string, Any[]>(), onLine = new Map<string, Any[]>(), onPool = new Map<string, Any[]>();
  const add = (m: Map<string, Any[]>, name: string, a: Any) => m.set(name, [...(m.get(name) ?? []), a]);
  const panel: Any[] = [];
  // A card choice glows where that card really is; anything else becomes a button.
  const myHand: string[] = me >= 0 ? g.players[me].hand ?? [] : [];
  const kind = d?.kind;
  let drawX: Any = null;   // the Draw action: click the deck
  let stopX: Any = null;   // while drawing, "End turn": a button under the deck (not in the panel)
  placeAt = new Map();      // where the new card can go: a glowing slot by that collection
  specialAt = new Map();    // collections whose top card's special action you can use now
  for (const x of legal) {
    const a = x.a;
    const name = a.card?.name;
    if (a.t === "StartDraw") drawX = x;
    else if (a.t === "Pass" && kind === "draw" && mine) stopX = x;
    else if (a.t === "Place" && mine) placeAt.set(a.collection, x);
    else if (a.t === "UseSpecial" && mine) specialAt.set(a.source, x);   // its card glows (no button)
    else if (!name) panel.push(x);
    else if (a.t === "Take" && ["draw", "take", "take_or_play"].includes(kind) && g.line.includes(name)) add(onLine, name, x);
    else if (a.t === "PlayCard" && kind === "choose_play" && d.source === "line" && g.line.includes(name)) add(onLine, name, x);
    else if (a.t === "Discard" && kind === "replace_line" && g.line.includes(name)) add(onLine, name, x);
    else if (((a.t === "Take" && kind === "take_pool") || (a.t === "Discard" && kind === "discard_pool"))
      && g.pool.includes(name)) add(onPool, name, x);
    else if (["PlayCard", "Pay", "Discard", "Give"].includes(a.t) && myHand.includes(name)) add(onHand, name, x);
    else panel.push(x);
  }
  const hot = (m: Map<string, Any[]>, name: string) => (m.has(name) ? () => pickFrom(m.get(name)!) : undefined);
  // Your turn: a Draw Line card you could draw glows, and one click draws it (Draw, then take it)
  const quick = (c: string) => !!drawX && g.quickDraw > 0 && (deckFolds[c] ?? 99) <= g.quickDraw;
  const deckDraw = drawX && (g.characters ?? []).includes("Nobile giallo") && g.line.length ? drawX : null;
  const lineClick = (c: string) => onLine.has(c) ? hot(onLine, c) : quick(c) ? () => quickDraw(drawX.n, c) : undefined;

  // cards that just arrived in the Draw Line or in your hand slide in
  const newInLine = fresh(lastLine, g.line);
  const newInHand = fresh(lastHand, myHand);
  lastLine = [...g.line];
  lastHand = [...myHand];

  const desk = deskLayout();
  const n = view.seats.length;
  const others = me >= 0 ? view.seats.map((_: Any, i: number) => (me + i) % n).slice(1) : view.seats.map((_: Any, i: number) => i);
  // (table look, 2 players: the opponent laid out like you, name on the left and collections in rows)
  const opponents = h("section", { class: `opponents${others.length > 1 ? " many" : ""}` },
    ...others.map((i: number) => desk ? deskPlayer(i, g, false, others.length === 1) : playerBox(i, g)));

  const table = h("section", { class: "table" },
    h("div", { class: "piles" },
      // Drawing = clicking a Draw Line card. The deck is clicked only to draw with Nobile
      // giallo's "replace a line card first", which a card click skips (as in the game window)
      h("div", { class: "pile", "data-zone": "deck" }, card(null, { small: true, label: String(g.deck),
        hot: !!deckDraw, onClick: deckDraw ? () => choose(deckDraw.n) : () => {} }),
        // while drawing, "End turn" takes the place of the word "Deck" (so the table keeps its height)
        stopX ? h("button", { type: "button", class: "btn draw stop", onclick: () => choose(stopX.n) }, t("a_stop")) : h("small", {}, t("deck"))),
      h("div", { class: "pile", "data-zone": "discard" }, g.discard.length ? card(g.discard[g.discard.length - 1], { small: true, label: String(g.discard.length),
        onClick: () => showList(t("discard"), [...g.discard].reverse()) }) : h("div", { class: "empty small" }), h("small", {}, t("discard"))),
      g.rice ? h("div", { class: "pile" }, card("Carta di riso", { small: true, label: String(g.rice) }), h("small", {}, t("rice"))) : null,
      g.characters.length ? h("div", { class: "pile chars" }, ...g.characters.map((c: string) => card(c, { small: true }))) : null),
    desk ? null : lastTurns(g),   // right under the deck that ran out
    desk ? null : objectivesBox(g),
    h("div", { class: "line" }, ...g.line.map((c: string, i: number) => card(c, { hot: onLine.has(c) || quick(c), onClick: lineClick(c), enter: newInLine.has(i) }))),
    g.pool.length ? h("div", { class: "pool" }, h("small", {}, t("set_aside")),
      ...g.pool.map((c: string) => card(c === "?" ? null : c, { small: true, hot: onPool.has(c), onClick: hot(onPool, c) }))) : null,
    g.inPlay ? h("div", { class: "inplay" }, h("small", {}, t("in_play")), card(g.inPlay, { small: true })) : null);

  const myBox = me >= 0 ? (desk ? deskPlayer(me, g, true, true) : playerBox(me, g, true)) : null;
  const hand = me >= 0 ? h("section", { class: "hand" }, ...(g.players[me].hand ?? []).map((c: string, i: number) =>
    card(c, { hot: onHand.has(c), onClick: hot(onHand, c), enter: newInHand.has(i) }))) : null;

  // the table look: a question about your cards (which to pass, discard...) is written right of
  // your hand, as in the game window; "Your turn!" stays in the panel
  const asking = desk && mine && !replaying && !over && !!d && d.kind !== "main" && !!question(d, g);
  // ...and its few buttons ("Use the effect", "Don't use") with it, on the table (as in the game
  // window); a long list stays in the side panel
  const onTable = asking && panel.length <= 4;
  const ask = asking ? h("div", { class: "hand-ask" }, h("p", {}, ...rich(question(d, g) + causeText(d), familyName)),
    onTable && panel.length ? h("div", { class: "actions" }, ...panel.map((x) => actionButton(x, g))) : null) : null;
  const told = notices.length && !over ? h("section", { class: "notices" }, ...notices.map((n) => h("p", {}, "⚠ " + n))) : null;
  const prompt = replaying ? replayBox(g) : over ? finalRanking() : h("section", { class: `prompt${mine ? " mine" : ""}` },
    asking ? null : h("p", {}, ...(mine ? rich(question(d, g) + causeText(d), familyName) : [t("waiting_for", { name: view.seats[g.decider]?.name ?? "" })])),
    me < 0 ? h("small", { class: "muted" }, t("watching")) : null,
    mine ? h("div", { class: "actions" }, ...(onTable ? [] : panel.map((x) => actionButton(x, g))),
      g.canUndo ? h("button", { type: "button", class: "btn act undo", onclick: () => act({ op: "undo" }) }, t("undo")) : null) : null);

  const admin = view.you.admin && view.phase === "playing" && !replaying ? h("section", { class: "admin-bar" },
    ...view.seats.map((s: Any, i: number) => s.kind === "human" && !s.online
      ? h("button", { type: "button", class: "btn", onclick: () => act({ op: "bot", seat: i }) }, t("bot_for", { name: s.name })) : null),
    h("button", { type: "button", class: "btn pass", onclick: () => {
      if (confirmTwice()) act({ op: "lobby" }); } }, t("end_game"))) : null;

  const log = h("section", { class: "log" },
    h("h3", {}, t("show_log")),
    // the moves, newest first, each with its time (hh:mm, on this phone's clock); the table
    // look shows them all (the list scrolls), the phone the last 30
    h("ul", {}, ...view.log.slice(desk ? 0 : -30).reverse().map((e: Any) =>
      h("li", {}, h("time", {}, clock(e.at)), logLine(e)))));

  if (desk) {   // computer or tablet: like the desktop game (table on the left, panel on the right)
    app.replaceChildren(h("div", { class: "screen game desk" }, topBar(true),
      h("div", { class: "desk-grid" },
        h("div", { class: "felt" }, opponents, table, myBox, ask ? h("div", { class: "hand-row" }, hand, ask) : hand),
        h("aside", { class: "side" }, told, prompt, lastTurns(g), showArea, objectivesBox(g), admin, log)),
      replaying ? null : peekBox(g)));
    return;
  }
  // the demo on a phone: no top bar, the whole screen is the game
  const bar = topBar(true);   // (the demo too: sound, music, animations, leave)
  app.replaceChildren(h("div", { class: "screen game" }, bar, opponents, table, told, prompt, myBox, hand, admin, log,
    replaying ? null : peekBox(g)));
}

// --- Two looks: phone (one column) or table (computer/tablet, like the desktop game) -------------

const DESK_MIN_WIDTH = 900;   // narrower than this: always the phone look
const wantsDesk = () => localStorage.getItem("origami.layout") === "desk";
function deskLayout(): boolean {
  const on = wantsDesk() && window.innerWidth >= DESK_MIN_WIDTH;
  document.body.classList.toggle("desk", on);
  return on;
}
function toggleLayout() {
  localStorage.setItem("origami.layout", wantsDesk() ? "phone" : "desk");
  render(true);
}
let resizeTimer = 0;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = window.setTimeout(() => { if (view?.game) render(true); }, 150);
});

/** A player on the table look, as in the game window: the two collections in rows, every card
 *  overlapping the next with only its top strip showing, the top one whole. wide: you, or the only
 *  opponent: name, points and (an opponent's) face-down hand on the left, the rows on the right. */
/** The table look's show area (as in the local game): the card under the mouse, big, in the free
 *  space of the right panel. One element kept across renders; filled by the mouse, below. */
const showArea = h("div", { class: "show-area", "aria-hidden": "true" });
let hovered = "";
document.addEventListener("mouseover", (e) => {
  if (!document.body.classList.contains("desk")) return;
  const img = (e.target as Element).closest?.(".card")?.querySelector("img");
  // the deal's cards are not shown there (the deal is a sheet of its own, over the table)
  const src = (e.target as Element).closest?.(".overlay.deal") ? "" : img?.getAttribute("src") ?? "";
  if (src === hovered || (!src && (e.target as Element).closest?.(".show-area"))) return;
  hovered = src;
  showArea.replaceChildren(...(src ? [h("img", { src, alt: "" })] : []));
});

function deskPlayer(i: number, g: Any, me = false, wide = false) {
  const box = playerBox(i, g, me);
  if (wide) box.classList.add("wide");
  box.querySelector(".stacks")?.replaceWith(h("div", { class: "rows" },
    ...g.players[i].collections.map((col: string[], k: number) => h("div", { class: "crow" },
      // no zoom on the table look: the card under the mouse shows big in the panel
      ...col.map((c: string, j: number) => card(c, { onClick: () => {},
        ...(me && j === col.length - 1 ? special(k) ?? {} : {}) })),
      me ? placeSlot(k) : null))));
  if (wide && !me) {   // the opponent's hand, face down, under the name
    box.querySelector(".name")?.append(h("div", { class: "backs", "aria-hidden": "true" },
      ...Array.from({ length: g.players[i].handSize }, () => h("span", { class: "bk" }))));
  }
  return box;
}


// --- The opening deal, face up (RULES.md §2) ------------------------------------------------------
//
// The server deals the starting hands at once; the first time this page sees a new game it
// replays that deal card by card, face up, with each player's folds adding up, so everyone
// sees the rule at work: a player with 10 folds or more gets no more cards. Then: who starts.

const DEAL_MS = 370;
let dealing = false;

/** The deal one card at a time, rebuilt from the hands: seat after seat, each hand's next card,
 *  skipping hands already used up (those players had reached 10 folds). */
function dealOrder(hands: string[][]): [number, string][] {
  const given = hands.map(() => 0);
  const order: [number, string][] = [];
  for (let seat = 0; hands.some((hand, i) => given[i] < hand.length); seat = (seat + 1) % hands.length) {
    if (given[seat] < hands[seat].length) order.push([seat, hands[seat][given[seat]++]]);
  }
  return order;
}

function maybeDeal(v: Any) {
  const deal = v.game?.deal;
  if (dealing || !deal || v.phase !== "playing") return;
  const key = `origami.dealt.${ROOM}`;
  if (localStorage.getItem(key) === String(deal.id)) return;   // seen already
  localStorage.setItem(key, String(deal.id));
  // opened in the middle of a game: no deal to show
  // (the computer players may have moved already; your own move means the game is well on)
  if (v.me >= 0 ? v.log.some((e: Any) => e.seat === v.me) : v.log.length > 12) return;
  showDeal(deal, v);
}

function showDeal(deal: Any, v: Any) {
  dealing = true;
  setDeck(v.game.variant);
  const order = dealOrder(deal.hands);
  const folds: number[] = deal.hands.map(() => 0);
  const rows: HTMLElement[] = deal.hands.map(() => h("div", { class: "deal-cards" }));
  const counts: HTMLElement[] = deal.hands.map(() => h("b", { class: "deal-folds" }));
  const count = (i: number) => {
    counts[i].textContent = t("deal_folds", { n: folds[i], goal: STARTING_FOLDS });
    counts[i].classList.toggle("done", folds[i] >= STARTING_FOLDS);
  };
  deal.hands.forEach((_: Any, i: number) => count(i));
  const seat = (i: number) => h("div", { class: "deal-seat", style: `--seat:${v.seats[i]?.color ?? "#888"}` },
    h("div", { class: "deal-who" }, dot(v.seats[i]?.color ?? "#888"), h("span", {}, v.seats[i]?.name ?? ""), counts[i]), rows[i]);
  const foot = h("div", { class: "deal-foot" });
  const box = h("div", { class: "overlay deal" }, h("div", { class: "sheet deal-sheet" },
    h("h2", {}, t("deal_title")),
    ...deal.hands.map((_: Any, i: number) => seat(i)), foot));
  let k = 0;
  let timer = 0;
  const give = () => {
    const [i, name] = order[k++];
    folds[i] += deckFolds[name] ?? 0;
    rows[i].append(card(name, { small: true }));   // (each card simply appears, as in the game window)
    count(i);
  };
  const close = () => {
    clearTimeout(timer);
    box.remove();
    dealing = false;
    if (!replaying && queue.length) nextMove();
    render(true);
  };
  const end = () => foot.replaceChildren(
    h("p", { class: "deal-start" }, t(folds.filter((f) => f === Math.min(...folds)).length > 1 ? "deal_starts_tie" : "deal_starts",
      { name: v.seats[deal.starting]?.name ?? "" })),
    h("button", { type: "button", class: "btn primary", onclick: close }, t("deal_go")));
  const step = () => {
    if (k >= order.length) return end();
    give();
    play("take", 0.6);
    timer = window.setTimeout(step, DEAL_MS);
  };
  foot.append(h("button", { type: "button", class: "btn", onclick: () => {
    clearTimeout(timer);
    while (k < order.length) give();
    end();
  } }, t("deal_skip")));
  document.body.append(box);
  if (reduceMotion()) {           // animations off: the whole deal at once
    while (k < order.length) give();
    end();
    return;
  }
  timer = window.setTimeout(step, 300);
}

// --- Moving cards (see animate.ts) ------------------------------------------------------------------

let lastLine: string[] | null = null;   // what the last drawing showed, to spot new cards
let lastHand: string[] | null = null;

const q = (sel: string) => document.querySelector(sel);
const cardIn = (zone: string, name: string) =>
  [...document.querySelectorAll(`${zone} .card`)].reverse().find((el) => el.getAttribute("aria-label") === name) ?? null;
const count = (list: string[], name: string) => list.filter((c) => c === name).length;

/** Before a move is drawn: note which card moves, from where, to where. nextLine = the Draw Line after it. */
function planMove(seat: number, a: Any, nextLine?: string[]) {
  if (!view?.game || !a) return;
  const name: string | undefined = a.card?.name;
  const isMe = seat === view.me;
  const seatBox = () => q(`.player[data-seat="${seat}"]`);
  // another player's hand: their face-down cards (the table look), or their card count (phone)
  const theirHand = () => q(`.player[data-seat="${seat}"] .backs .bk:last-child`)
    ?? q(`.player[data-seat="${seat}"] .hand-count`) ?? seatBox();
  const toHand = (n?: string) => () => (n && cardIn(".hand", n)) || q(".hand .card:last-child") || q(".hand") || seatBox();
  const toMine = isMe ? toHand(name) : theirHand;     // into your hand, or into that player's
  const toDiscard = () => q('[data-zone="discard"] .card') ?? q('[data-zone="discard"]');
  const lineNow = [...document.querySelectorAll(".line .card")].map((el) => el.getAttribute("aria-label") ?? "");
  // did this card leave the Draw Line? (for a replayed move we know the line after it)
  const fromLine = name !== undefined && count(lineNow, name) > 0 && (nextLine ? count(nextLine, name) < count(lineNow, name) : true);
  const fromHand = () => (isMe && name ? cardIn(".hand", name) : null) ?? (isMe ? seatBox() : theirHand());
  // a played card goes to "In play" first (paid there), then onto a collection (Place)
  const inPlay = () => q(".inplay .card");
  const collection = (k: number) => () => {
    const box = `.player[data-seat="${seat}"]`;
    const top = [...document.querySelectorAll(`${box} .rows .crow:nth-child(${k + 1}) .card, ${box} .stacks .stack:nth-child(${k + 1}) .card`)].pop();
    return top
      ?? q(`${box} .rows .crow:nth-child(${k + 1})`) ?? q(`${box} .stacks .stack:nth-child(${k + 1})`) ?? seatBox();
  };
  const image = name ? cardUrl(name) : null;
  switch (a.t) {
    case "Take":
      return plan((fromLine ? cardIn(".line", name!) : null) ?? (name ? cardIn(".pool", name) : null), image, toMine);
    case "TakeTopDiscard": {
      const top = q('[data-zone="discard"] .card');
      return plan(top, top?.querySelector("img")?.getAttribute("src") ?? null, toMine);
    }
    case "FishDraw":
      return plan(q('[data-zone="deck"] .card'), null, isMe ? toHand() : theirHand);
    case "Discard":
    case "Pay": {
      const pool = a.t === "Discard" && name ? cardIn(".pool", name) : null;
      const src = (a.t === "Discard" && fromLine && !(isMe && name && cardIn(".hand", name)) ? cardIn(".line", name!) : null) ?? pool ?? fromHand();
      return plan(src, image, toDiscard);
    }
    case "PlayCard":
      return plan((fromLine && !(isMe && cardIn(".hand", name!)) ? cardIn(".line", name!) : null) ?? fromHand(), image,
        () => inPlay() ?? collection(0)());
    case "Place": {
      const from = inPlay();
      return plan(from, from?.querySelector("img")?.getAttribute("src") ?? null, collection(a.collection));
    }
  }
}

/** "5/8" followed by a little card: the cards in hand out of the most allowed (read aloud as "5/8 carte"). */
function handCount(p: Any) {
  const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  icon.setAttribute("viewBox", "0 0 12 16");
  icon.setAttribute("class", "hand-icon");
  icon.setAttribute("aria-hidden", "true");
  icon.innerHTML = '<rect x="1" y="1" width="10" height="14" rx="2" fill="none" stroke="currentColor" stroke-width="1.6"/>'
    + '<path d="M4 5.5h4M4 8h4M4 10.5h2.5" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/>';
  return h("span", { class: "hand-count", "aria-label": t("in_hand", { n: p.handSize, max: p.handLimit }), title: t("in_hand", { n: p.handSize, max: p.handLimit }) },
    `${p.handSize}/${p.handLimit}`, icon);
}

/** Your collections that can take the new card (Place), set by renderGame: collection -> action. */
let placeAt = new Map<number, Any>();
/** Your collections whose top card's special action can be used now (set by renderGame):
 *  collection -> action. That card glows; a click on it uses it (as in the game window). */
let specialAt = new Map<number, Any>();
const special = (k: number) => {
  const x = specialAt.get(k);
  return x ? { hot: true, onClick: (e?: Event) => { e?.stopPropagation?.(); choose(x.n); } } : null;
};

/** As in the local game: an empty glowing slot beside the collection; click it to put the card there. */
function placeSlot(k: number) {
  const x = placeAt.get(k);
  if (!x) return null;
  return h("button", { type: "button", class: "place-slot", "aria-label": describe(x.a, view.game),
    onclick: (e: Event) => { e.stopPropagation(); choose(x.n); } }, t("here"));
}

function playerBox(i: number, g: Any, me = false) {
  const p = g.players[i];
  const seat = view.seats[i];
  const turn = g.decider === i && (view.phase !== "over" || !!replaying);
  const canRename = !SOLO && (i === view.me || seat.kind !== "human");   // (the demo: names stay)
  // phone: a tap on the collections (and only there) opens them big
  // every card of the collection, overlapping: each shows its top strip, the top one whole
  const stack = (col: string[], k: number) => h("div", { class: `stack${me ? "" : " small"}`, onclick: () => inspect(i) },
    ...(col.length ? col.map((c, j) => card(c, { small: !me, onClick: () => inspect(i),
      ...(me && j === col.length - 1 ? special(k) ?? {} : {}) }))
      : [h("div", { class: `empty${me ? "" : " small"}` })]),
    me ? placeSlot(k) : null);
  return h("div", {
    class: `player${turn ? " turn" : ""}${me ? " me" : ""}${g.winners?.includes(i) ? " winner" : ""}${seat.online ? "" : " away"}`,
    style: `--seat:${seat.color}`, "data-seat": String(i),
  },
    h("div", { class: "name" },
      h("button", { type: "button", class: "ghost", onclick: canRename ? (e: Event) => { e.stopPropagation(); rename(i); } : undefined },
        dot(seat.color), seat.name + (canRename ? " ✎" : "") + (seat.online ? "" : ` · ${t("away")}`)),
      h("span", { class: "stats" }, `${p.score} ${t("pts")} · `, handCount(p))),
    h("div", { class: "stacks" }, stack(p.collections[0], 0), stack(p.collections[1], 1)));
}

// --- Zooming in: a player's collections, full screen -----------------------------------------------
//
// Tap a player: their two collections open as fanned columns (each card shows its top
// strip, the last one whole). Swipe left/right (or the arrows) for the next player,
// tap a card to see it large, swipe there to go through the pile.

let inspecting: number | null = null;
let inspector: HTMLElement | null = null;
let inspectorKey = "";   // what the inspector shows now (redrawn only when it changes)

function inspect(i: number) {
  inspecting = i;
  drawInspector();
}

function closeInspector() {
  inspecting = null;
  inspector?.remove();
  inspector = null;
  inspectorKey = "";
}

function swipe(el: HTMLElement, go: (step: number) => void) {
  let x0 = 0, y0 = 0;
  el.addEventListener("touchstart", (e) => { x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; }, { passive: true });
  el.addEventListener("touchend", (e) => {
    const dx = e.changedTouches[0].clientX - x0, dy = e.changedTouches[0].clientY - y0;
    if (Math.abs(dx) > 50 && Math.abs(dx) > 1.5 * Math.abs(dy)) go(dx < 0 ? 1 : -1);
  });
}

function drawInspector() {
  if (inspecting === null || !view?.game) return closeInspector();
  const g = view.game, n = view.seats.length, i = inspecting;
  const p = g.players[i], seat = view.seats[i];
  // The game sends news every few seconds: redraw only if this player changed, so a card
  // being tapped is not replaced under the finger and the scroll position stays.
  const key = JSON.stringify([i, p, view.seats.map((s: Any) => [s.name, s.color]), lang()]);
  if (inspector && key === inspectorKey) return;
  inspectorKey = key;
  const scrolled = inspector?.querySelector(".fans")?.scrollTop ?? 0;
  const step = (d: number) => { inspecting = (i + d + n) % n; drawInspector(); };
  const column = (col: string[], k: number) => h("div", { class: "fan-col" },
    h("p", { class: "label count", "aria-label": t(k ? "right" : "left") }, String(col.length)),
    col.length ? h("div", { class: "fan", style: `--count:${col.length}` },
      ...col.map((c, j) => h("button", { type: "button", class: "fan-card", style: `--j:${j}`, "aria-label": c,
        onclick: () => showCards(col, j) }, h("img", { src: bigUrl(c), alt: c }))))
      : h("div", { class: "empty" }));
  const box = h("div", { class: "inspector", role: "dialog", "aria-label": seat.name, style: `--seat:${seat.color}` },
    h("header", {},
      h("button", { type: "button", class: "ghost big", "aria-label": "previous", onclick: () => step(-1) }, "‹"),
      h("div", { class: "title" }, h("b", {}, dot(seat.color), seat.name),
        h("small", {}, `${p.score} ${t("pts")} · `, handCount(p))),
      h("button", { type: "button", class: "ghost big", "aria-label": "next", onclick: () => step(1) }, "›"),
      h("button", { type: "button", class: "ghost big", "aria-label": t("close"), onclick: closeInspector }, "✕")),
    h("div", { class: "fans" }, column(p.collections[0], 0), column(p.collections[1], 1)),
    i === view.me && p.hand?.length ? h("div", { class: "fan-hand" }, h("p", { class: "label" }, t("your_hand")),
      h("div", { class: "row" }, ...p.hand.map((c: string, j: number) => card(c, { small: true, onClick: () => showCards(p.hand, j) })))) : null,
    h("div", { class: "pager" }, ...view.seats.map((s: Any, j: number) => h("button", {
      type: "button", class: `pip${j === i ? " on" : ""}`, style: `background:${s.color}`, "aria-label": s.name,
      onclick: () => { inspecting = j; drawInspector(); } }))));
  swipe(box, step);
  const same = inspector !== null && inspector.dataset.seat === String(i);
  if (inspector) inspector.replaceWith(box);
  else document.body.append(box);
  box.dataset.seat = String(i);
  if (same) box.querySelector(".fans")!.scrollTop = scrolled;   // same player: stay where you were
  inspector = box;
}

/** Cards shown large, one at a time: swipe or arrows to go through them. */
function showCards(cards: string[], start: number) {
  let at = start;
  const img = h("img", { class: "zoom", alt: "" }) as HTMLImageElement;
  const picture = h("span", { class: "zoom-box" }, img);
  const count = h("span", { class: "count" });
  const draw = () => {
    img.src = bigUrl(cards[at]); img.alt = cards[at];
    picture.querySelector(".copies")?.remove();
    const copies = copiesBadge(cards[at]);
    if (copies) picture.append(copies);
    count.textContent = cards.length > 1 ? `${at + 1} / ${cards.length}` : "";
  };
  const go = (d: number) => { at = Math.min(cards.length - 1, Math.max(0, at + d)); draw(); };
  const box = h("div", { class: "overlay viewer", onclick: (e: Event) => { if (e.target === box || e.target === img) box.remove(); } },
    cards.length > 1 ? h("button", { type: "button", class: "nav prev", "aria-label": "previous", onclick: () => go(-1) }, "‹") : null,
    picture,
    cards.length > 1 ? h("button", { type: "button", class: "nav next", "aria-label": "next", onclick: () => go(1) }, "›") : null,
    count);
  swipe(box, go);
  draw();
  document.body.append(box);
}

let armed = 0;
/** Something you cannot undo: the first tap only arms it (for 3 seconds). */
function confirmTwice(): boolean {
  if (Date.now() - armed < 3000) return true;
  armed = Date.now();
  toast(t("tap_again"));
  return false;
}

document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  const top = [...document.querySelectorAll(".overlay")].pop();
  if (top) top.remove();
  else closeInspector();
});

function pickFrom(options: Any[]) {
  if (options.length === 1) return choose(options[0].n);
  showMenu(options.map((x) => [describe(x.a), () => choose(x.n)] as [string, () => void]));
}

function actionButton(x: Any, g: Any) {
  const a = x.a;
  const thumb = a.card?.name ?? (a.t === "UseSpecial" ? topOf(g, view.me, a.source) : a.t === "Pick" ? pickedCard(g, a) : null);
  return h("button", { type: "button", class: `btn act${a.t === "Pass" ? " pass" : ""}`, onclick: () => choose(x.n) },
    thumb ? h("img", { src: cardUrl(thumb), alt: "" }) : null, describe(a, g));
}

function topOf(g: Any, seat: number, col: number) {
  const c = g.players[seat].collections[col];
  return c[c.length - 1];
}

function pickedCard(g: Any, a: Any) {
  return g.players[(view.me + a.offset) % view.seats.length].collections[a.collection][a.index];
}

/** The words on an action button (or in the menu). */
function describe(a: Any, g: Any = view.game): string {
  const d = g?.decision;
  switch (a.t) {
    case "StartDraw": return t("a_draw");
    case "Pass": return d?.kind === "pay" ? t("a_done_paying") : d?.kind === "draw" ? t("a_stop")
      : d?.kind === "objective" ? t("dont_claim") : d?.kind === "use_effect" ? t("dont_use") : t("a_pass");
    case "UseEffect": return t("a_use_effect");
    case "PlayDiscard": return t("a_play_discard");
    case "FishDraw": return t("a_fish");
    case "TakeTopDiscard": return t("a_take_top_discard");
    case "PlayCard": return t("a_play", { card: a.card.name });
    case "Take": return t("a_take", { card: a.card.name });
    case "Pay": return t("a_pay", { card: a.card.name });
    case "Discard": return t("a_discard", { card: a.card.name });
    case "Give": return t("a_give", { card: a.card.name });
    case "CopyEffect": return t("a_copy", { card: a.card.name });
    case "UseSpecial": return t("a_special", { card: topOf(g, view.me, a.source) });
    case "Place": return t(a.collection ? "a_place_right" : "a_place_left");
    case "PlaceBottom": return t(a.collection ? "a_under_right" : "a_under_left");
    case "MoveTo": return t(`a_move_${a.bottom ? "under" : "on"}_${a.collection ? "right" : "left"}`);
    case "ChoosePlayer": return view.seats[(view.me + a.offset) % view.seats.length].name;
    case "ClaimObjective": return t("claim_objective", { text: objectiveText(a.objective), points: OBJECTIVES[a.objective].points });
    case "Pick": {
      const owner = (view.me + a.offset) % view.seats.length;
      return t("a_pick", { card: pickedCard(g, a), who: view.seats[owner].name, side: t(a.collection ? "right" : "left") });
    }
    default: return a.t;
  }
}

/** The question for a decision: the same words as the Python game (play.py). */
/** " (because of Mario's Zebra)": which card, and whose, the question comes from. */
/** Is this card name a Character ("Musicista rosso")? */
function isCharacter(name: string): boolean {
  const m = /^(.*) (giallo|rosso)$/.exec(name);
  return !!m && CHARACTERS.includes(m[1]);
}

function causeText(d: Any): string {
  if (d?.kind === "hand_limit") return handLimitWhy(view.game?.players?.[view.me]);
  // (the Objectives come at the end of a turn, not from a card)
  // (placing the card you play is not any card's effect: playing a card always ends so)
  if (!d?.cause || ["main", "hand_limit", "objective", "place"].includes(d.kind)) return "";
  const { seat, card } = d.cause;
  // the question already names that card of yours ("Use Rana dorata's effect?"): nothing to add
  if (seat === view.me && question(d, view.game).includes(card)) return "";
  // a Character belongs to nobody: its coming into play is the cause
  if (isCharacter(card)) return " " + t("cause_character", { card });
  return " " + (seat === view.me ? t("cause_yours", { card })
    : t("cause_other", { card, name: view.seats[seat]?.name ?? "" }));
}

/** " (limit: 8 -1 Mario's Spettro = 7)": the cards that changed your hand limit. */
function handLimitWhy(p: Any): string {
  const changes: [number | null, string, number][] = p?.handLimitBy ?? [];
  if (!changes.length) return "";
  const parts = changes.map(([owner, card, change]) => {
    const d = change > 0 ? `+${change}` : `-${-change}`;
    if (owner === null) return t("hl_middle", { d, card });
    if (owner === view.me) return t("hl_yours", { d, card });
    return t("hl_other", { d, card, name: view.seats[owner]?.name ?? "" });
  });
  const base = 8;   // (the rule's hand limit, engine/rules.ts HAND_SIZE_LIMIT)
  return " " + t("hand_limit_why", { base, changes: parts.join(" "), n: p.handLimit });
}

function question(d: Any, g: Any): string {
  if (!d) return "";
  const fam = d.family ? familyMarker(d.family) : "";   // shown as the family's symbol
  switch (d.kind) {
    case "main": return t("ask_main");
    case "draw":
      if (d.exact) return t("ask_draw_exact", { budget: d.budget });   // exact: Ragno
      // an ordinary draw needs no words (the Draw Line glows, "End turn" is under the deck);
      // a card's draw keeps them, followed by which card it is (Calamaro...)
      return d.cause ? t("ask_draw", { budget: d.budget }) : "";
    case "choose_play": {
      const what = d.card ? d.card : d.family ? t("an_family_origami", { family: fam }) : t("an_origami");
      let extra = d.cost !== null ? t("cost_extra", { n: d.cost }) : "";
      if (d.source === "line") extra += t("from_line_extra");
      if (d.exclude) extra += t("other_than_extra", { card: d.exclude });
      if (d.discount) extra += t("discount_extra", { n: d.discount });
      if (d.free) extra += t("free_extra");
      return t("ask_choose", { what, extra });
    }
    case "pay": {
      const [low, high] = d.pay;
      const need = low === high ? t("exactly", { n: high }) : t("between", { low, high });
      return t("ask_pay", { card: d.card, paid: d.paid, need });
    }
    case "place": return t("ask_place", { card: g.inPlay ?? d.card ?? "" });
    case "take": {
      const special: Record<string, string> = { folds1: "ask_take_folds1", most_folds: "ask_take_most", grillo: "ask_take_grillo" };
      if (special[d.rule]) return t(special[d.rule]);
      return d.family ? t("ask_take_family", { family: fam }) : t("ask_take");
    }
    case "discard":
      if (d.rule === "to_pool") return t("ask_discard_pool");
      if (d.family) return t("ask_discard_family", { family: fam });
      if (d.count) return t(d.optional ? "ask_discard_draw" : "ask_discard_then_draw", { n: d.count });   // Fenice: a must
      return t("ask_discard");
    case "hand_limit": return t("ask_hand_limit", { n: g.players[view.me].handLimit });
    case "use_effect": return t("ask_use_effect", { card: d.card });
    case "objective": return t("ask_objective");
    case "take_or_play": return t("ask_take_or_play", { family: fam });
    case "give": return t(d.direction === 1 ? "ask_give_left" : "ask_give_right");
    case "pick": return t(d.rule === "own" ? "ask_pick_own" : "ask_pick_any");
    case "copy": return t(d.rule === "own" ? "ask_copy_own" : "ask_copy");   // own: Unicorno
    default: {
      const simple: Record<string, string> = { take_pool: "ask_take_pool", discard_pool: "ask_choose_pool",
        take_back: "ask_take_back", take_discard: "ask_take_discard", copy: "ask_copy", move_to: "ask_move_to",
        choose_player: "ask_choose_player", wolf: "ask_wolf", replace_line: "ask_replace_line" };
      return simple[d.kind] ? t(simple[d.kind]) : d.kind;
    }
  }
}

const objectiveText = (i: number) => t("objective_" + OBJECTIVES[i].key);

/** Objectives expansion: the ones still on the table (glowing if I meet one) and who took which. */
function objectivesBox(g: Any) {
  const open: number[] = g.objectives ?? [];
  const taken: [number, number][] = [];
  (g.players ?? []).forEach((p: Any, seat: number) => { if (p.objective !== null && p.objective !== undefined) taken.push([seat, p.objective]); });
  if (!open.length && !taken.length) return null;
  const meets = new Set<number>(g.meets ?? []);
  // each Objective: its picture (from the real card), its points, and what it asks on hover
  const row = (i: number, extra: string, cls: string) => h("li", { class: "objective" + cls, title: objectiveText(i) },
    h("img", { src: `objectives/${OBJECTIVES[i].key}.jpg`, alt: objectiveText(i), loading: "lazy" }),
    h("b", { class: "pts" }, "+" + OBJECTIVES[i].points),
    extra ? h("small", {}, extra) : null);
  return h("div", { class: "objectives" }, h("small", {}, t("objectives_title")),
    h("ul", {}, ...open.map((i) => row(i, meets.has(i) ? t("objective_you_meet") : "", meets.has(i) ? " met" : "")),
      ...taken.map(([seat, i]) => row(i, t("objective_taken", { name: view.seats[seat]?.name ?? "?" }), " taken"))));
}

/** Who did what, with the card, while the moves are replayed. */
/** The deck ran out for the second time: this round is finished, then one more round, then the end. */
function lastTurns(g: Any) {
  if (!g || g.turnsLeft === null || g.turnsLeft === undefined || view.phase !== "playing") return null;
  // turnsLeft does not count the turn in which the end was triggered: add it back, so "left" includes this turn
  const left = g.turnsLeft + (g.triggerTurn ? 1 : 0);
  const np = g.players.length;
  const myLast = view.me >= 0 && g.current === view.me && left <= np;   // nobody comes back to me
  return h("section", { class: "last-turns", role: "status" },
    h("b", {}, "⏳ ", left === 1 ? t("last_turn") : t("last_turns", { n: left })),
    h("span", {}, myLast ? t("your_last_turn") : t("last_turns_why")));
}

function replayBox(g: Any) {
  const f = replaying;
  const seat = view.seats[f.seat];
  const a = f.a;
  const thumb = a.card?.name ?? (a.t === "UseSpecial" ? topOf(g, f.seat, a.source) : null);
  const text = a.t === "Look" ? t("l_look", { who: seat.name, target: view.seats[a.target]?.name })
    : a.t === "Give" && !a.card ? t("l_give_secret", { who: seat.name })
    : a.t === "UseSpecial" || a.t === "Pick" || a.t === "ChoosePlayer" ? t("l_" + a.t, { who: seat.name })
    : describe(a, { decision: null });
  return h("section", { class: "prompt replay", style: `--seat:${seat.color}` },
    h("div", { class: "move" },
      thumb ? card(thumb, { small: true }) : null,
      h("div", {}, h("b", {}, dot(seat.color), seat.name), h("p", {}, text))));
}

/** The end: everyone's place, points and origami; the admin can go back to the waiting room. */
function finalRanking() {
  const medal = ["🥇", "🥈", "🥉"];
  return h("section", { class: "prompt ranking" },
    h("h3", {}, t("final_ranking")),
    h("ol", {}, ...view.ranking.map((r: Any) => {
      const seat = view.seats[r.seat];
      return h("li", { class: `${r.place === 1 ? "first" : ""}${r.seat === view.me ? " me" : ""}`, style: `--seat:${seat.color}` },
        h("span", { class: "place" }, medal[r.place - 1] ?? `${r.place}°`),
        h("span", { class: "who" }, dot(seat.color), seat.name),
        h("span", { class: "pts" }, h("b", {}, String(r.points)), ` ${t("pts")}`),
        h("small", { class: "muted" }, t("rank_detail", { o: r.origami, h: r.hand })));
    })),
    view.you.admin ? h("button", { class: "btn primary", type: "button", onclick: () => act({ op: "lobby" }) }, t("back_to_lobby"))
      : h("small", { class: "muted" }, t("wait_admin_next")));
}

function resultText(g: Any): string {
  const names = g.winners.map((i: number) => view.seats[i].name).join(", ");
  return t(g.winners.length > 1 ? "result_tie" : "result", { names });
}

function logLine(e: Any): string {
  const who = view.seats[e.seat]?.name ?? "?";
  const a = e.a;
  if (a.t === "Look") return t("l_look", { who, target: view.seats[a.target]?.name });
  if (a.t === "Undo") return t("l_undo", { who });
  if (a.t === "Give" && !a.card) return t("l_give_secret", { who });
  if (a.t === "UseSpecial" || a.t === "Pick" || a.t === "ChoosePlayer") return t("l_" + a.t, { who });
  return `${who}: ${describe(a, { decision: null })}`;
}

function peekBox(g: Any) {
  const peek = g.peek;
  if (!peek) return null;
  if (peek.target === null) {
    return h("div", { class: "overlay" }, h("div", { class: "sheet" }, h("p", {}, t("look_choose")),
      ...view.seats.map((s: Any, i: number) => i === view.me ? null
        : h("button", { class: "btn", type: "button", onclick: () => act({ op: "look", target: i }) }, s.name))));
  }
  return h("div", { class: "overlay" }, h("div", { class: "sheet" },
    h("p", {}, t("look_hand", { name: view.seats[peek.target].name })),
    h("div", { class: "row" }, ...peek.hand.map((c: string) => card(c, { small: true }))),
    h("button", { class: "btn primary", type: "button", onclick: () => act({ op: "close_look" }) }, t("close"))));
}

function showList(_title: string, cards: string[]) {
  showCards(cards, 0);
}

function showMenu(items: [string, () => void][]) {
  const box = h("div", { class: "overlay", onclick: (e: Event) => { if (e.target === box) box.remove(); } },
    h("div", { class: "sheet" }, ...items.map(([label, go]) =>
      h("button", { class: "btn", type: "button", onclick: () => { box.remove(); go(); } }, label)),
    h("button", { class: "btn pass", type: "button", onclick: () => box.remove() }, t("close"))));
  document.body.append(box);
}

// --- Start: ask the server now, then every 2 seconds --------------------------------------------------

/** #/solo (the showcase page's "Play against the AI"): first the visitor chooses the game
 *  (2 families, and no or 2 Characters) among those an AI has learned; then the server
 *  makes a room with that AI already seated and the game started, and this page opens
 *  it as usual. #/solo/tavolo: the same, with the table view. */
type SoloGame = { families: string[]; characters: string[] };
let soloGames: SoloGame[] = [];
const soloPick = { families: new Set<string>(), characters: new Set<string>() };

async function soloPost(body: Record<string, unknown>) {
  const res = await fetch(`${API}/public/origami/solo`, { method: "POST",
    headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function soloFailed(err: unknown) {
  app.replaceChildren(h("div", { class: "lobby" }, h("p", {}, errorText(err)),
    h("button", { class: "btn", type: "button", onclick: () => location.reload() }, t("retry"))));
}

/** A spinner in the middle of the screen, while the demo loads (label read by screen readers). */
function showSpinner(label: string) {
  app.replaceChildren(h("div", { class: "solo-loading" },
    h("div", { class: "spinner", role: "status", "aria-label": label })));
}

async function soloChoose() {
  localStorage.setItem("origami.layout", location.hash.startsWith("#/solo/tavolo") ? "desk" : "phone");
  showSpinner(t("solo_loading"));
  try {
    // The demo: no Characters (and no Objectives), so only the games without them
    soloGames = ((await soloPost({ op: "solo_games" })).games ?? [])
      .filter((g: SoloGame) => !g.characters.length);
  } catch (err) {
    soloFailed(err);
    return;
  }
  if (!soloGames.length) return startSolo(null);   // nothing to choose: the showcase game
  if (soloGames.length === 1) {
    soloGames[0].families.forEach((f) => soloPick.families.add(f));
  }
  drawSoloChoice();
}

/** Some game an AI knows has these families and Characters (and maybe more). */
const soloPossible = (families: string[], characters: string[]) => soloGames.some((g) =>
  families.every((f) => g.families.includes(f)) && characters.every((c) => g.characters.includes(c)));

function drawSoloChoice() {
  const fams = [...soloPick.families], chars = [...soloPick.characters];
  const ready = fams.length === 2 && soloGames.some((g) => g.families.every((f) => soloPick.families.has(f))
    && g.characters.length === chars.length && g.characters.every((c) => soloPick.characters.has(c)));
  const toggle = (set: Set<string>, key: string) => () => {
    if (set.has(key)) set.delete(key); else set.add(key);
    drawSoloChoice();
  };
  const familyButton = (k: string) => {
    const on = soloPick.families.has(k);
    const ok = on || (fams.length < 2 && soloPossible([...fams, k], chars));
    return h("button", { type: "button", class: `solo-fam${on ? " on" : ""}`, disabled: ok ? null : "",
      "aria-pressed": on, onclick: toggle(soloPick.families, k) }, icon(k), h("span", {}, familyName(k)));
  };
  // Characters and Objectives: shown, but locked (not in the demo)
  const characterButton = (c: string) => h("button", { type: "button", class: "chip solo-char",
    disabled: "", "aria-disabled": "true" }, c);
  const objectivesSwitch = h("label", { class: "solo-lock" },
    h("span", { class: "toggle", "aria-hidden": "true" }, h("span", { class: "knob" })),
    h("span", {}, "🔒 " + t("objectives_title")));
  const hint = fams.length < 2 || ready ? "" : t("solo_no_ai");   // only when no AI knows the pair
  // back to the page that opened the demo (the proposal leaves its address in sessionStorage,
  // so the game never names it): shown only when the demo was opened from there
  const back = sessionStorage.getItem("origami.back");
  app.replaceChildren(h("div", { class: "lobby solo-choose" },
    back ? h("a", { class: "solo-back", href: back }, "← " + t("solo_back")) : null,
    h("p", { class: "muted" }, t("solo_choose_families")),
    h("div", { class: "solo-fams" }, ...FAMILIES.map(familyButton)),
    h("div", { class: "chips solo-chars locked" }, ...CHARACTERS.map(characterButton)),
    h("div", { class: "solo-locks" }, objectivesSwitch),
    h("p", { class: "muted center" }, t("solo_locked")),
    h("button", { class: "btn primary solo-play", type: "button", disabled: ready ? null : "",
      onclick: () => startSolo({ families: fams, characters: chars }) }, t("solo_play")),
    hint ? h("p", { class: "muted center" }, hint) : null));
}

/** Whose the game is: a small line at the bottom of every screen. */
function rights() {
  return h("footer", { class: "rights" }, t("rights_note"));
}

async function startSolo(choice: SoloGame | null) {
  showSpinner(t("solo_starting"));
  let data: Any;
  try {
    data = await soloPost({ op: "solo", name: t("solo_you"), color: profile.color,
      ...(choice ?? {}) });
    if (!data.room) throw new Error("no_ai");
  } catch (err) {
    soloFailed(err);
    return;
  }
  localStorage.setItem(`origami.token.${data.room}`, data.token);
  location.replace(`#/partita/${data.room}`);   // hashchange: reload into the new room
}

window.addEventListener("hashchange", () => location.reload());
if (location.hash.startsWith("#/solo")) {
  soloChoose().catch(soloFailed);
} else {
  refresh();
  setInterval(() => { if (!document.hidden && !busy) refresh(); }, 2000);
}
