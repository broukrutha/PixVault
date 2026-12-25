/** Shared motion. Everything here ends in the plain, readable state, and does nothing for people who ask for less motion. */
import { $ } from "./util.js";
import { createFace } from "./face.js";

export const { gsap, ScrollTrigger, SplitText, DrawSVGPlugin } = window;
gsap.registerPlugin(ScrollTrigger, SplitText, DrawSVGPlugin);
gsap.defaults({ ease: "power3.out", duration: 0.6 });

const less = matchMedia("(prefers-reduced-motion: reduce)");
export const calm = () => less.matches || document.hidden;

let wiping = null;
/** The engraved lines thicken until they cover the page, the page changes, and they thin out again. */
export function wipe(swap) {
  wiping?.progress(1);
  if (calm()) return swap();
  const bars = $("wipe").children;
  wiping = gsap.timeline({ onComplete: () => (wiping = null) })
    .set($("wipe"), { visibility: "visible" })
    .fromTo(bars, { scaleY: 0 }, { scaleY: 1, duration: 0.3, ease: "power3.in", stagger: { amount: 0.1, from: "center" } })
    .add(swap)
    .to(bars, { scaleY: 0, duration: 0.42, stagger: { amount: 0.12, from: "edges" } })
    .set($("wipe"), { visibility: "hidden" });
}

/** Lines of a heading rise into place. The original text is put back afterwards. */
export function rise(heading, options = {}) {
  if (calm() || !heading) return null;
  const split = new SplitText(heading, { type: "lines", mask: "lines", linesClass: "line" });
  return gsap.from(split.lines, { yPercent: 115, duration: 0.85, ease: "expo.out", stagger: 0.07, onComplete: () => split.revert(), ...options });
}

export function enter(page) {
  if (calm()) return;
  rise(page.querySelector("h1"));
  const parts = [...page.querySelectorAll(".lead, .points li, .drop, .urgent, form > *, .prose > *")].filter((n) => n.offsetParent && n.getBoundingClientRect().top < innerHeight);
  gsap.from(parts, { y: 26, opacity: 0, duration: 0.6, stagger: 0.035, delay: 0.12, clearProps: "transform,opacity" });
}

/** A result panel arriving. */
export function arrive(nodes) {
  if (!calm()) gsap.from(nodes, { y: 30, opacity: 0, stagger: 0.06, clearProps: "transform,opacity" });
}

export function count(node, to, format = (v) => v.toFixed(2)) {
  const from = Number(node.dataset.now ?? 0);
  node.dataset.now = to;
  const now = { v: from };
  gsap.killTweensOf(node);
  if (calm()) return void (node.textContent = format(to));
  gsap.to(now, { v: to, duration: 0.8, ease: "power2.out", overwrite: true, onUpdate: () => node.dataset.now === String(to) && (node.textContent = format(now.v)) });
}

let facing;
/** There is one engraved face. It moves to whichever page is showing it. */
export async function faceIn(host) {
  const canvas = $("face");
  host.prepend(canvas);
  facing ??= createFace(canvas).catch(() => null);
  const face = await facing;
  document.documentElement.classList.toggle("no-gl", !face);
  return face;
}

/** Before-and-after slider. Returns a function that sets the position. */
export function slider(figure) {
  const input = figure.querySelector("input");
  const set = (value) => {
    input.value = value;
    figure.style.setProperty("--at", `${value}%`);
  };
  input.addEventListener("input", () => {
    gsap.killTweensOf(input);
    set(input.value);
  });
  return (to, from = null) => {
    if (from === null || calm()) return set(to);
    const at = { v: from };
    set(from);
    const tween = gsap.to(at, { v: to, duration: 1.5, ease: "expo.inOut", onUpdate: () => set(at.v) });
    input.addEventListener("pointerdown", () => tween.kill(), { once: true });
  };
}
