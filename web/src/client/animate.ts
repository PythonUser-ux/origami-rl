// Moving cards. The page is redrawn from scratch after every move, so nothing would move by
// itself: a card would just vanish from one place and appear in another. To show the movement:
//   1. BEFORE the redraw we note where the card starts (its rectangle on the screen),
//   2. AFTER the redraw we find where it ended up,
//   3. a copy of the card flies between the two (the Web Animations API: el.animate()).
// Cards that are new in a row (the Draw Line refilling, a card arriving in your hand) also
// slide in, with the "enter" CSS class.

/** No moving cards: the player switched the animations off (the button at the top). Only that
 *  switch decides, as in the game window: the system's "reduce motion" (Windows with animation
 *  effects off, phones with animations removed) used to switch them all off without a word. */
export const reduceMotion = () => !animationsOn();

// The animations switch, remembered on this device; <body class="no-anim"> stops the CSS ones too.
let animations = localStorage.getItem("origami.animations") !== "off";
document.body.classList.toggle("no-anim", !animations);
export const animationsOn = () => animations;
export function toggleAnimations(): boolean {
  animations = !animations;
  localStorage.setItem("origami.animations", animations ? "on" : "off");
  document.body.classList.toggle("no-anim", !animations);
  return animations;
}
// The same timing as the game window (origami_rl/gui_flights.py FLY_MS, PAUSE_MS)
export const FLY_MS = 500;     // how long a card flies
export const PAUSE_MS = 200;   // between two flights, and before the next move after them
let busyUntil = 0;             // when the cards of the last move will have landed (+ the pause)

/** How long until the cards now moving have landed, plus the pause (0: nothing moving). */
export const busyMs = () => Math.max(0, busyUntil - performance.now());

interface Flight {
  from: DOMRect;
  image: string | null;          // the card's picture; null = face down (a hidden card)
  to: () => Element | null;      // where it lands, looked up after the redraw
}

let planned: Flight[] = [];

/** Note a card that is about to move (call it BEFORE the page is redrawn). */
export function plan(from: Element | null, image: string | null, to: () => Element | null) {
  if (!from || reduceMotion()) return;
  const rect = cardSized(from);
  if (!rect.width) return;
  planned.push({ from: rect, image, to });
}

/** Where a card is, or would be, on this element: the element itself if it is a card; else a
 *  card of the table's size in its middle (a player's area, a hand count...: a card there must
 *  not be stretched to the whole area, its picture cropped). */
function cardSized(el: Element): DOMRect {
  const rect = el.getBoundingClientRect();
  if (el.matches(".card")) return rect;
  if (el.matches(".bk")) {        // a face-down card in a hand: narrower; a real card's shape there
    const w = rect.height * 5 / 7;
    return new DOMRect(rect.left + rect.width / 2 - w / 2, rect.top, w, rect.height);
  }
  const ref = document.querySelector(".line .card")?.getBoundingClientRect();
  const w = ref?.width || 70, hgt = ref?.height || 98;
  return new DOMRect(rect.left + rect.width / 2 - w / 2, rect.top + rect.height / 2 - hgt / 2, w, hgt);
}

/** Fly the planned cards (call it AFTER the redraw). */
export function fly() {
  const flights = planned;
  planned = [];
  // a card shown big or a player being inspected covers the table: nothing flies over it
  const covered = !!document.querySelector(".inspector, .overlay.viewer");
  // one after the other, as in the game window: each flight starts when the one before
  // landed, plus the pause; the new cards (Draw Line refilled, drawn from the deck) come in last
  let wait = 0;
  const step = FLY_MS + PAUSE_MS;
  const flying = covered || reduceMotion() ? [] : flights;
  const entering = !reduceMotion() && document.querySelector(".card.enter") !== null;
  document.body.style.setProperty("--enter-delay", `${flying.length * step}ms`);
  busyUntil = performance.now() + flying.length * step + (entering ? step : 0);
  for (const f of flying) {
    const delay = wait;
    wait += step;
    const target = f.to();
    if (!target) continue;
    if (!target.getBoundingClientRect().width) continue;
    const to = cardSized(target);
    // the card where it lands (the discard pile's top, your hand's new card...) shows up only
    // when the flying copy gets there, not before
    if (target.matches(".card")) {
      landing.push({ x: to.left + to.width / 2, y: to.top + to.height / 2, label: target.getAttribute("aria-label") ?? "",
        until: performance.now() + delay + FLY_MS });
      keepLandingHidden();
      window.setTimeout(keepLandingHidden, delay + FLY_MS + 20);
    }
    // the flying copy is as big as the card was; it shrinks or grows to the landing spot
    const w = f.from.width, hgt = f.from.height;
    const ghost = document.createElement("div");
    ghost.className = `flying${f.image ? "" : " back"}`;
    if (delay) ghost.style.visibility = "hidden";   // (its turn has not come yet)
    Object.assign(ghost.style, { left: `${f.from.left}px`, top: `${f.from.top}px`, width: `${w}px`, height: `${hgt}px` });
    if (f.image) {
      const img = document.createElement("img");
      img.src = f.image;
      img.alt = "";
      ghost.append(img);
    }
    document.body.append(ghost);
    // aim at the middle of the landing spot, at the size of a card there (at most the spot's size)
    const scale = Math.min(2.5, Math.max(0.35, Math.min(to.width / w, to.height / hgt)));   // (both card-sized)
    const dx = to.left + to.width / 2 - (f.from.left + w / 2);
    const dy = to.top + to.height / 2 - (f.from.top + hgt / 2);
    const lift = Math.min(60, Math.hypot(dx, dy) / 4);   // a small arc: up a little in the middle
    ghost.animate([
      { transform: "translate(0, 0) scale(1) rotate(0deg)", opacity: 1 },
      { transform: `translate(${dx / 2}px, ${dy / 2 - lift}px) scale(${(1 + scale) / 2}) rotate(${dx > 0 ? 6 : -6}deg)`, opacity: 1, offset: 0.5 },
      { transform: `translate(${dx}px, ${dy}px) scale(${scale}) rotate(0deg)`, opacity: 1 },
    ], { duration: FLY_MS, delay, easing: "cubic-bezier(.3,.7,.3,1)" }).finished.finally(() => ghost.remove());
    if (delay) window.setTimeout(() => { ghost.style.visibility = ""; }, delay);
  }
}

/** The cards where a flight is landing: hidden until it gets there. Remembered by place and
 *  name, not as elements: the page may be redrawn meanwhile (a new element, the same card). */
let landing: { x: number; y: number; label: string; until: number }[] = [];
export function keepLandingHidden() {
  const now = performance.now();
  landing = landing.filter((l) => l.until > now);
  for (const el of document.querySelectorAll<HTMLElement>(".card")) {
    if (el.classList.contains("landing")) el.classList.remove("landing");
  }
  for (const l of landing) {
    const el = document.elementFromPoint(l.x, l.y)?.closest<HTMLElement>(".card");
    if (el && (el.getAttribute("aria-label") ?? "") === l.label) el.classList.add("landing");
  }
}

/** Which positions of `now` hold cards that were not in `before` (counting copies: two Gatto, one new). */
export function fresh(before: string[] | null, now: string[]): Set<number> {
  const out = new Set<number>();
  if (!before || reduceMotion()) return out;   // the first drawing: nothing "arrives"
  const left = new Map<string, number>();
  for (const c of before) left.set(c, (left.get(c) ?? 0) + 1);
  now.forEach((c, i) => {
    const n = left.get(c) ?? 0;
    if (n > 0) left.set(c, n - 1);
    else out.add(i);
  });
  return out;
}
