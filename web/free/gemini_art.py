"""Paint the free edition's card art with Gemini (one picture per animal / Character).

    GEMINI_API_KEY=... python web/free/gemini_art.py [name ...]

Pictures already in web/free/art/ are kept (delete one to paint it again). The prompt
describes only the subject in this edition's own style: a photographed paper sculpture
on a soft plain background, no text. The key is read from the environment only."""

import base64
import io
import json
import os
import sys
import urllib.request
from pathlib import Path

from PIL import Image

MODEL = "gemini-3.1-flash-image"
HERE = Path(__file__).resolve().parent
ART = HERE / "art"
SUBJECTS = json.loads((HERE / "subjects.json").read_text(encoding="utf-8"))

STYLE = ("A studio photograph of a single handmade paper sculpture of {subject}, folded from "
         "{paper} paper with crisp creases and visible paper texture, standing on a plain "
         "{background} background, soft daylight from the left, gentle shadow, centred, the "
         "whole sculpture visible with space around it. No text, no letters, no border, "
         "no hands, no other objects.")


def paint(name: str) -> None:
    s = SUBJECTS[name]
    prompt = STYLE.format(**s)
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["IMAGE"],
                                 "imageConfig": {"aspectRatio": "1:1"}}}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode(), method="POST",
        headers={"content-type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    with urllib.request.urlopen(req, timeout=180) as res:
        data = json.load(res)
    for part in data["candidates"][0]["content"]["parts"]:
        inline = part.get("inlineData") or part.get("inline_data")
        if inline:
            image = Image.open(io.BytesIO(base64.b64decode(inline["data"]))).convert("RGB")
            image.thumbnail((640, 640))
            image.save(ART / f"{name}.jpg", quality=86)
            return
    raise RuntimeError(f"{name}: no image in the answer")


def main() -> None:
    ART.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(SUBJECTS)
    for name in names:
        if (ART / f"{name}.jpg").exists():
            continue
        try:
            paint(name)
            print("painted", name, flush=True)
        except Exception as err:   # one failure must not stop the others
            print("FAILED", name, type(err).__name__, str(err)[:200], flush=True)


if __name__ == "__main__":
    main()
