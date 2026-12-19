// The game state and the set-up: a copy of origami_rl/engine/state.py.

import { buildDeck, Card, chosenObjectives, hasObjectives, objectivesCount, POLAR, RICE_DECK_SIZE, RICE_PAPER } from "./cards.ts";
import { NUM_OBJECTIVES } from "./objectives.ts";
import { PyRandom } from "./random.ts";

export const MIN_PLAYERS = 2, MAX_PLAYERS = 6;
export const STARTING_FOLDS = 10;
export const DRAW_LINE_SIZE = 4;

export const MAIN = "main", DRAW = "draw", CHOOSE_PLAY = "choose_play", PAY = "pay",
  PLACE = "place", TAKE = "take", DISCARD = "discard", HAND_LIMIT = "hand_limit",
  USE_EFFECT = "use_effect", TAKE_OR_PLAY = "take_or_play", TAKE_POOL = "take_pool",
  DISCARD_POOL = "discard_pool", TAKE_BACK = "take_back", TAKE_DISCARD = "take_discard",
  GIVE = "give", COPY = "copy", PICK = "pick", MOVE_TO = "move_to",
  CHOOSE_PLAYER = "choose_player", WOLF = "wolf", REPLACE_LINE = "replace_line", AUTO = "auto",
  OBJECTIVE = "objective";

export const DECISION_KINDS = [MAIN, DRAW, CHOOSE_PLAY, PAY, PLACE, TAKE, DISCARD, HAND_LIMIT,
  USE_EFFECT, TAKE_OR_PLAY, TAKE_POOL, DISCARD_POOL, TAKE_BACK, TAKE_DISCARD, GIVE, COPY, PICK,
  MOVE_TO, CHOOSE_PLAYER, WOLF];
export const CHARACTER_DECISION_KINDS = [REPLACE_LINE];
export const OBJECTIVE_DECISION_KINDS = [OBJECTIVE];

/** One step still to do (only the fields its kind needs are used). */
export interface Decision {
  kind: string;
  player: number | null;
  card: Card | null;
  family: number | null;
  discount: number;
  optional: boolean;
  budget: number;
  paid: number;
  count: number;
  free: boolean;
  exact: boolean;
  source: string;
  cost: number | null;
  exclude: string | null;
  rule: string;
  direction: number;
  cards: Card[];
  // [seat, card name] whose effect asks this, when the game's `cause` may have moved on
  // by the time it is answered (Unicorno asks everyone; their effects come in between)
  cause?: [number, string] | null;
}

/** A Decision with Python's default values for every field not given. */
export function decision(kind: string, fields: Partial<Decision> = {}): Decision {
  return { kind, player: null, card: null, family: null, discount: 0, optional: false,
    budget: 0, paid: 0, count: 0, free: false, exact: false, source: "hand", cost: null,
    exclude: null, rule: "", direction: 0, cards: [], ...fields };
}

export interface PlayerState {
  hand: Card[];
  collections: [Card[], Card[]];  // in each, the LAST card is on top
  objective: number | null;       // Objectives expansion: the one taken
  declined: Set<number>;          // ...and the ones passed on while still met
}

export function handFolds(p: PlayerState): number {
  return p.hand.reduce((sum, c) => sum + c.folds, 0);
}

export interface GameState {
  rng: PyRandom;
  deck: Card[];                 // the LAST card is the top
  drawLine: Card[];
  discard: Card[];
  players: PlayerState[];
  startingPlayer: number;
  currentPlayer: number;
  deckRunouts: number;
  turnsLeft: number | null;
  endTriggeredThisTurn: boolean;
  pending: Decision[];          // to-do list: the LAST one is done first
  inPlay: Card | null;
  inPlayPaid: Card[];
  variant: string;
  rice: number;
  pool: Card[];
  gives: [number, number, Card][];
  picked: [number, number, number] | null;
  // [seat, card name] whose effect the questions now come from (only for the screens:
  // "because of X's Zebra"); null while nothing is being resolved. No effect on play.
  cause: [number, string] | null;
  placedThisTurn: Set<string>;  // "player,collection"
  specialsUsed: Set<string>;
  characters: Card[];
  monkUsed: boolean;
  lookRequest: number | null;
  known: Card[][][] | null;     // known[viewer][owner]: cards seen going into that hand
  objectives: number[];         // Objectives expansion: face up, not taken yet
}

export function decider(s: GameState): number {
  const top = s.pending[s.pending.length - 1];
  return top && top.player !== null ? top.player : s.currentPlayer;
}

export function gameOver(s: GameState): boolean {
  return s.turnsLeft === 0;
}

export function newGame(seed: number, variant: string, numPlayers = 2): GameState {
  if (numPlayers < MIN_PLAYERS || numPlayers > MAX_PLAYERS) {
    throw new Error(`players must be between ${MIN_PLAYERS} and ${MAX_PLAYERS}`);
  }
  const rng = new PyRandom(seed);
  const deck = buildDeck(variant);
  rng.shuffle(deck);
  const players: PlayerState[] = Array.from({ length: numPlayers }, () => ({ hand: [], collections: [[], []], objective: null, declined: new Set() }));
  let player = 0;
  while (players.some((p) => handFolds(p) < STARTING_FOLDS)) {
    if (handFolds(players[player]) < STARTING_FOLDS) {
      if (deck.length <= DRAW_LINE_SIZE) {
        throw new Error(`the deck ${variant} is too small for ${numPlayers} players`);
      }
      players[player].hand.push(deck.pop()!);
    }
    player = (player + 1) % numPlayers;
  }
  const fewest = Math.min(...players.map(handFolds));
  const candidates = players.map((p, i) => [p, i] as const).filter(([p]) => handFolds(p) === fewest).map(([, i]) => i);
  const startingPlayer = rng.choice(candidates);
  const drawLine: Card[] = [];
  for (let i = 0; i < DRAW_LINE_SIZE; i++) drawLine.push(deck.pop()!);
  // Objectives expansion: (players + 1) at random, face up; done last, so a game without
  // it deals exactly the same cards as before.
  let objectives: number[] = [];
  if (hasObjectives(variant)) {
    objectives = chosenObjectives(variant) ?? Array.from({ length: NUM_OBJECTIVES }, (_, i) => i);
    rng.shuffle(objectives);
    objectives = objectives.slice(0, objectivesCount(variant) ?? numPlayers + 1).sort((a, b) => a - b);
  }
  return {
    rng, deck, drawLine, discard: [], players, startingPlayer, currentPlayer: startingPlayer,
    deckRunouts: 0, turnsLeft: null, endTriggeredThisTurn: false, pending: [decision(MAIN)],
    inPlay: null, inPlayPaid: [], variant,
    rice: buildDeck(variant).some((c) => c.family === POLAR) ? RICE_DECK_SIZE : 0,
    pool: [], gives: [], picked: null, cause: null, placedThisTurn: new Set(), specialsUsed: new Set(),
    characters: [], monkUsed: false, lookRequest: null, known: null, objectives,
  };
}

export function allCards(s: GameState): Card[] {
  const cards = [...s.deck, ...s.drawLine, ...s.discard, ...s.pool, ...s.characters];
  for (let i = 0; i < s.rice; i++) cards.push(RICE_PAPER);
  for (const [, , c] of s.gives) cards.push(c);
  if (s.inPlay) cards.push(s.inPlay);
  for (const p of s.players) cards.push(...p.hand, ...p.collections[0], ...p.collections[1]);
  return cards;
}
