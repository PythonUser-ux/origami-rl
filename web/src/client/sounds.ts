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

// --- Music while a game is played (as in the game window: sounds.py Sounds.music) -----------
// These tracks (frontend/origami/music): one chosen at random for each game, then in turn.
const TRACKS = ["music/andriig-soft-soft-music-507175.mp3", "music/andriig-soft-soft-music-551410.mp3",
  "music/andriig-soft-soft-music-568206.mp3", "music/andriig-soft-soft-music-633094.mp3"];
const MUSIC_VOLUME = 0.35;   // (quiet: the game's own sounds stay clear over it)
let track: HTMLAudioElement | null = null;
let fading: number | undefined;
let fadingTrack: HTMLAudioElement | null = null;
let musicWanted = false;
let musicEnabled = localStorage.getItem("origami.music") !== "off";   // the 🎵 button
export const musicOn = () => musicEnabled;
export function toggleMusic(): boolean {
  musicEnabled = !musicEnabled;
  localStorage.setItem("origami.music", musicEnabled ? "on" : "off");
  music(musicWanted);
  return musicEnabled;
}
let trackIndex = 0;   // which of TRACKS is playing: when it ends, the next one plays

/** Call it after every change of the page: true while a game is being played. The music
 *  starts when it becomes true and fades out when it becomes false (game over, left, sound off). */
export function music(wanted: boolean) {
  musicWanted = wanted;
  wanted = wanted && enabled && musicEnabled;
  if (wanted === (track !== null)) return;
  clearInterval(fading);
  fadingTrack?.pause();     // (a track still fading out stops now)
  fadingTrack = null;
  if (wanted) {
    trackIndex = Math.floor(Math.random() * TRACKS.length);   // the first: at random
    const t = new Audio(TRACKS[trackIndex]);
    t.volume = MUSIC_VOLUME;
    t.addEventListener("ended", () => {     // then the other one, round and round
      if (track !== t) return;
      trackIndex = (trackIndex + 1) % TRACKS.length;
      t.src = TRACKS[trackIndex];
      t.play().catch(() => {});
    });
    track = t;
    // (a browser plays sound only after a first click or key on the page: then it retries)
    t.play().catch(() => { if (track === t) track = null; });
  } else {
    const t = fadingTrack = track!;
    track = null;
    fading = window.setInterval(() => {     // fade out in about a second
      t.volume = Math.max(0, t.volume - MUSIC_VOLUME / 12);
      if (t.volume === 0) { t.pause(); clearInterval(fading); fadingTrack = null; }
    }, 100);
  }
}
// the browser said "not before a click": the first click or key starts it
for (const event of ["pointerdown", "keydown"]) {
  window.addEventListener(event, () => { if (musicWanted && !track) music(true); }, { passive: true });
}
