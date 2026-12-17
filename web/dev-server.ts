// Play the web version on your own computer, without AWS:
//
//     npm run bundle:origami
//     npx tsx origami/web/dev-server.ts
//
// then open http://localhost:5180/origami/index.html (and http://127.0.0.1:5180/origami/index.html
// in another window: a different address = a different "device"). The room lives in memory
// (gone when you stop it) and the AIs are read from origami/web/ais.

import { createServer } from "node:http";
import { readFileSync, existsSync, statSync } from "node:fs";
import { extname, join, normalize } from "node:path";
import { handle, Deps, Room, RoomError, AiInfo } from "./src/server/rooms.ts";

const ROOT = join(import.meta.dirname, "..", "..", "frontend");
const AIS = join(import.meta.dirname, "ais");
const PORT = Number(process.env.PORT || 5180);

const rooms = new Map<string, string>();
const catalog: AiInfo[] = existsSync(join(AIS, "index.json")) ? JSON.parse(readFileSync(join(AIS, "index.json"), "utf8")) : [];
const deps: Deps = {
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
    const raw = readFileSync(join(AIS, `${id}.bin`));
    return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
  },
};

const TYPES: Record<string, string> = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css",
  ".jpg": "image/jpeg", ".png": "image/png", ".json": "application/json" };

createServer(async (req, res) => {
  const url = new URL(req.url ?? "/", "http://x");
  const send = (status: number, body: unknown) => {
    res.writeHead(status, { "content-type": "application/json" });
    res.end(JSON.stringify(body));
  };
  try {
    let body: any = {};
    if (req.method === "POST") {
      let text = "";
      for await (const chunk of req) text += chunk;
      body = text ? JSON.parse(text) : {};
    }
    if (url.pathname === "/config.js") {
      res.writeHead(200, { "content-type": "text/javascript" });
      return res.end(`window.ANKI_CONFIG = {apiUrl: ""};`);
    }
    const m = /^\/public\/origami\/([\w-]+)$/.exec(url.pathname);
    if (m) return send(200, await handle(deps, m[1], body));
    let file = normalize(join(ROOT, decodeURIComponent(url.pathname)));
    if (!file.startsWith(ROOT)) return send(403, {});
    if (existsSync(file) && statSync(file).isDirectory()) file = join(file, "index.html");
    if (!existsSync(file)) return send(404, { error: "not_found" });
    res.writeHead(200, { "content-type": TYPES[extname(file)] ?? "application/octet-stream" });
    res.end(readFileSync(file));
  } catch (err) {
    if (err instanceof RoomError) return send(err.status, { error: err.message });
    console.error(err);
    send(500, { error: "server" });
  }
}).listen(PORT, () => console.log(`Origami: http://localhost:${PORT}/origami/`));
