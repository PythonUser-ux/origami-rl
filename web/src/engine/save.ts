// A game as plain JSON (cards by name) and back: the server keeps games in DynamoDB
// between two requests.

import { Card, cardNamed } from "./cards.ts";
import { Decision, GameState } from "./state.ts";
import { PyRandom } from "./random.ts";

const names = (cards: Card[]) => cards.map((c) => c.name);
const cards = (list: string[]) => list.map(cardNamed);

export type SavedGame = ReturnType<typeof saveGame>;

export function saveGame(s: GameState) {
  return {
    rng: s.rng.save(),
    deck: names(s.deck), drawLine: names(s.drawLine), discard: names(s.discard),
    players: s.players.map((p) => ({ hand: names(p.hand), collections: p.collections.map(names),
      objective: p.objective, declined: [...p.declined] })),
    startingPlayer: s.startingPlayer, currentPlayer: s.currentPlayer, deckRunouts: s.deckRunouts,
    turnsLeft: s.turnsLeft, endTriggeredThisTurn: s.endTriggeredThisTurn,
    pending: s.pending.map((d) => ({ ...d, card: d.card?.name ?? null, cards: names(d.cards) })),
    inPlay: s.inPlay?.name ?? null, inPlayPaid: names(s.inPlayPaid), variant: s.variant,
    rice: s.rice, pool: names(s.pool),
    gives: s.gives.map(([a, b, c]) => [a, b, c.name] as [number, number, string]),
    picked: s.picked, cause: s.cause, placedThisTurn: [...s.placedThisTurn], specialsUsed: [...s.specialsUsed],
    characters: names(s.characters), monkUsed: s.monkUsed, lookRequest: s.lookRequest,
    known: s.known ? s.known.map((row) => row.map(names)) : null,
    objectives: s.objectives,
  };
}

export function loadGame(g: SavedGame): GameState {
  return {
    rng: PyRandom.load(g.rng),
    deck: cards(g.deck), drawLine: cards(g.drawLine), discard: cards(g.discard),
    players: g.players.map((p) => ({ hand: cards(p.hand),
      collections: [cards(p.collections[0]), cards(p.collections[1])] as [Card[], Card[]],
      objective: p.objective ?? null, declined: new Set(p.declined ?? []) })),
    startingPlayer: g.startingPlayer, currentPlayer: g.currentPlayer, deckRunouts: g.deckRunouts,
    turnsLeft: g.turnsLeft, endTriggeredThisTurn: g.endTriggeredThisTurn,
    pending: g.pending.map((d) => ({ ...d, card: d.card ? cardNamed(d.card) : null,
      cards: cards(d.cards) }) as Decision),
    inPlay: g.inPlay ? cardNamed(g.inPlay) : null, inPlayPaid: cards(g.inPlayPaid),
    variant: g.variant, rice: g.rice, pool: cards(g.pool),
    gives: g.gives.map(([a, b, c]) => [a, b, cardNamed(c)] as [number, number, Card]),
    picked: g.picked, cause: g.cause ?? null, placedThisTurn: new Set(g.placedThisTurn),
    specialsUsed: new Set(g.specialsUsed), characters: cards(g.characters), monkUsed: g.monkUsed,
    lookRequest: g.lookRequest, known: g.known ? g.known.map((row) => row.map(cards)) : null,
    objectives: g.objectives ?? [],   // (games saved before the expansion: none)
  };
}
