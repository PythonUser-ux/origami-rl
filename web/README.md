# Origami on the web

The phone/computer version of Origami, part of the anki site. The Lab (training) stays
in the Python program on your computer; the web only *plays*.

## How it works

- **One shared game**, like the quiz match: open `https://<site>/origami/index.html`
  (or draw the Origami pattern on the anki lock screen). Pick a nickname and a colour.
- **Admins** join with the **Admin** switch on: turning it on asks for the site's Origami
  pattern (the one that opens Origami on the lock screen, `ORIGAMI_SECRET`), checked by the
  server; a wrong pattern leaves the switch off. A nickname alone never makes an admin.
  In the waiting room they choose families, Characters and computer players (Random,
  Greedy, or a trained AI with a name), then press **Start**: everyone in the room gets a
  seat (2–6 players in all). Later arrivals watch; with the same nickname you get your
  seat back. During a game an admin can let the computer play for someone who left, or
  end the game.
- **Zoom**: tap a player to see their collections fanned out; swipe for the next player,
  tap a card to see it large and swipe through the pile.
- **Secrets stay secret**: the game runs on the server (`src/server/rooms.ts`), so a phone
  only ever receives its own hand.

## Files

| Path | What it is |
|---|---|
| `src/engine/*.ts` | the rules, a TypeScript copy of `origami_rl/engine` (same random numbers: same game) |
| `src/engine/ai.ts` | observations, the action menu and the network forward pass of the trained AIs |
| `src/server/rooms.ts` | the shared room: joining, admins, starting, moves, what each person may see |
| `src/client/*.ts` | the page (built into `frontend/origami/origami.js`) |
| `ais/` | the AIs exported by `origami_rl/export_web.py` (not in git) |
| `test/` | parity with Python, network vs PyTorch, whole online games |
| `dev-server.ts` | play locally without AWS (`ORIGAMI_SECRET=01258` sets an Admin pattern to try) |

The game window (`origami_rl/gui_online.py`, the **Multiplayer** button) is a client of the
same room: `ORIGAMI_SERVER=http://localhost:5180` points it at the dev server.

## Commands (from the anki folder)

    npm run test:origami        # all checks
    npm run bundle:origami      # build the page
    npx tsx origami/web/dev-server.ts   # then open http://localhost:5180/origami/index.html
    npm run deploy              # builds everything and publishes (anki-dev account)

New AIs trained in the Lab: run `origami_rl/export_web.py` (from the Python project),
then `npm run deploy`.
