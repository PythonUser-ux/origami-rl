// The family symbols printed on the cards (under the fold number, on the family's
// coloured strip), redrawn as small icons: white on the strip's colour.

// The colours and drawings live in family-symbols.json, shared with the Python window.
import symbols from "./family-symbols.json";

const COLORS: Record<string, string> = symbols.colors;
// 24×24 drawings; "s:" = a line (stroke), anything else = a filled shape
const DRAWINGS: Record<string, string[]> = symbols.drawings;

const SVG = "http://www.w3.org/2000/svg";

/** The symbol of a family (e.g. "sky"), with the family's name for screen readers. */
export function familyIcon(key: string, name: string): HTMLElement {
  const box = document.createElement("span");
  box.className = "fam";
  box.style.background = COLORS[key] ?? "#777";
  box.setAttribute("role", "img");
  box.setAttribute("aria-label", name);
  box.title = name;
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  for (const d of DRAWINGS[key] ?? []) {
    const path = document.createElementNS(SVG, "path");
    const line = d.startsWith("s:");
    path.setAttribute("d", line ? d.slice(2) : d);
    path.setAttribute("fill", line ? "none" : "currentColor");
    if (line) {
      path.setAttribute("stroke", "currentColor");
      path.setAttribute("stroke-width", "2");
      path.setAttribute("stroke-linecap", "round");
      path.setAttribute("stroke-linejoin", "round");
    }
    svg.append(path);
  }
  box.append(svg);
  return box;
}

// Inside a sentence a family is written as a marker (\u0001sky\u0001); rich() turns the
// markers into icons, so "Prendi una carta \u0001sky\u0001" shows the cloud symbol.
export const familyMarker = (key: string) => `\u0001${key}\u0001`;

export function rich(text: string, nameOf: (key: string) => string): (Node | string)[] {
  return text.split(/\u0001(\w+)\u0001/).map((part, i) => (i % 2 ? familyIcon(part, nameOf(part)) : part)).filter((x) => x !== "");
}
