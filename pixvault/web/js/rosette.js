/** Draws the fine-line pattern for a seal. The numbers come from its signature, so each seal gets its own. */
import { calm, gsap } from "./motion.js";

const NS = "http://www.w3.org/2000/svg";
const TURN = Math.PI * 2;

function bytesOf(signature) {
  try {
    return Uint8Array.from(atob(signature), (c) => c.charCodeAt(0));
  } catch {
    return new Uint8Array(0);
  }
}

export function rosette(holder, signature, { animate = true } = {}) {
  const bytes = bytesOf(signature);
  if (bytes.length < 24) return void holder.replaceChildren();
  const pick = (i, low, high) => low + (bytes[i] % (high - low + 1));
  const part = (i) => bytes[i] / 255;
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "-100 -100 200 200");
  // Each band: middle radius, swing, waves around, slower swing, strands.
  const bands = [
    [82, 9 + part(0) * 6, pick(1, 14, 26), part(2) * 4, pick(3, 6, 8)],
    [56, 10 + part(4) * 9, pick(5, 9, 17), 2 + part(6) * 6, pick(7, 6, 9)],
    [29, 8 + part(8) * 12, pick(9, 5, 11), 1 + part(10) * 5, pick(11, 5, 8)],
  ];
  bands.forEach(([radius, swing, waves, drift, strands], b) => {
    const group = document.createElementNS(NS, "g");
    const slow = pick(12 + b, 2, 5), start = part(16 + b) * TURN;
    for (let s = 0; s < strands; s++) {
      const shift = (s / strands) * TURN, count = 420;
      let d = "";
      for (let i = 0; i <= count; i++) {
        const a = (i / count) * TURN;
        const r = radius + swing * Math.sin(waves * a + shift) * (0.72 + 0.28 * Math.cos(slow * a + start)) + drift * Math.sin(slow * a + start + shift);
        d += `${i ? "L" : "M"}${(r * Math.cos(a)).toFixed(1)} ${(r * Math.sin(a)).toFixed(1)}`;
      }
      const path = document.createElementNS(NS, "path");
      path.setAttribute("d", `${d}Z`);
      group.append(path);
    }
    svg.append(group);
  });
  holder.replaceChildren(svg);
  if (animate && !calm()) {
    gsap.from(svg.querySelectorAll("path"), { drawSVG: "0%", duration: 1.6, ease: "power2.inOut", stagger: 0.04 });
    gsap.from(svg.children, { rotation: (i) => (i % 2 ? 50 : -50), svgOrigin: "0 0", duration: 2.2, ease: "power3.out" });
  }
  return svg;
}
