// The game's sounds: the same ones as the game window (origami_rl/sounds.py saved them
// as .wav files in frontend/origami/sounds). Phones only allow sound after a first tap,
// so the player is created on the first touch, then each sound is loaded once.

const NAMES = ["card", "take", "pay", "place", "discard", "draw", "special", "pass", "objective", "turn", "win", "lose"];

// Sounds replaced by a recorded file (the same as assets/sounds/<name>.mp3 in the game window)
const MP3 = new Set(["place"]);

let audio: AudioContext | null = null;
const buffers = new Map<string, AudioBuffer>();
let enabled = localStorage.getItem("origami.sound") !== "off";

export const soundOn = () => enabled;

export function toggleSound(): boolean {
  enabled = !enabled;
  localStorage.setItem("origami.sound", enabled ? "on" : "off");
  if (enabled) unlock();
  return enabled;
}

function unlock() {
  if (!audio) {
    const Ctx = window.AudioContext ?? (window as any).webkitAudioContext;
    if (!Ctx) return;
    audio = new Ctx();
    for (const name of NAMES) {
      fetch(`sounds/${name}.${MP3.has(name) ? "mp3" : "wav"}`).then((r) => r.arrayBuffer()).then((b) => audio!.decodeAudioData(b))
        .then((buffer) => buffers.set(name, buffer)).catch(() => { /* no sound: the game still works */ });
    }
  }
  if (audio.state === "suspended") audio.resume();
}

for (const event of ["pointerdown", "keydown"]) window.addEventListener(event, unlock, { passive: true });

export function play(name: string, volume = 1) {
  const buffer = buffers.get(name);
  if (!enabled || !audio || !buffer) return;
  const source = audio.createBufferSource();
  const gain = audio.createGain();
  gain.gain.value = volume;
  source.buffer = buffer;
  source.connect(gain).connect(audio.destination);
  source.start();
}

/** Which sound goes with which move (as in sounds.py's sound_for). */
export function soundFor(t: string): string | null {
  switch (t) {
    case "PlayCard": case "PlayDiscard": return "card";
    case "Take": case "TakeTopDiscard": case "FishDraw": return "take";
    case "Pay": return "pay";
    case "Place": case "PlaceBottom": case "MoveTo": return "place";
    case "Discard": case "Give": return "discard";
    case "UseSpecial": case "UseEffect": case "CopyEffect": return "special";
    case "StartDraw": case "Pick": case "ChoosePlayer": return "draw";
    case "Pass": return "pass";
    case "ClaimObjective": return "objective";
    default: return null;   // e.g. a Butterfly look: no sound
  }
}

/** A move's sound; other players' moves a little quieter, as in the game window. */
export function playMove(t: string, byOther: boolean) {
  const name = soundFor(t);
  if (name) play(name, byOther ? 0.6 : 1);
}
