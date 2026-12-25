import { $, api, dropTarget, el, imageProblem, shared } from "./util.js";
import { ScrollTrigger, count, faceIn, gsap, rise, slider } from "./motion.js";
import { rosette } from "./rosette.js";

const REST = { x: 0, y: 0, scale: 1, yaw: 0, pitch: 0, lines: 1, dark: 0, mesh: 0, sweep: -0.12, spread: 2.2, lamp: 0, lampX: 0, lampY: 0, lampSize: 0.36, lightX: -0.55, lightY: 0.5, leanX: 0, leanY: 0 };
// Where the face stands in each part of the story, for wide and for narrow screens.
const POSES = {
  wide: { hero: { x: 0.4, y: 0, yaw: -0.3, pitch: 0.02, scale: 1.24 }, numbers: { x: 0.42, yaw: -0.62, pitch: 0.08, scale: 1.12 }, cloak: { x: -0.4, yaw: 0.34, pitch: 0, scale: 1.16 }, same: { x: 0.4, yaw: -0.16, pitch: 0, scale: 1.24 } },
  narrow: { hero: { x: 0.05, y: 0.46, yaw: -0.26, pitch: 0, scale: 0.72 }, numbers: { x: 0, y: 0.24, yaw: -0.5, scale: 0.84 }, cloak: { x: 0, y: 0.24, yaw: 0.3, scale: 0.86 }, same: { x: 0, y: 0.24, yaw: -0.1, scale: 0.9 } },
};

let demo = null;
let context = null;
let slideDemo;

/** 512 bars. `t` moves them from one list to another. */
function bars(canvas) {
  const pen = canvas.getContext("2d");
  const css = getComputedStyle(document.documentElement);
  const pale = css.getPropertyValue("--gl-pale").trim(), glow = css.getPropertyValue("--gl-glow").trim();
  return (from, to, t) => {
    const ratio = Math.min(devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w) return;
    if (canvas.width !== Math.round(w * ratio)) Object.assign(canvas, { width: Math.round(w * ratio), height: Math.round(h * ratio) });
    pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    pen.clearRect(0, 0, w, h);
    const rows = w > 420 ? 4 : 8, across = 512 / rows, dx = w / across, dy = h / rows;
    for (let i = 0; i < 512; i++) {
      const v = from[i] + (to[i] - from[i]) * t, moved = Math.min(1, (Math.abs(to[i] - from[i]) / 45) * t);
      const x = (i % across) * dx, y = (Math.floor(i / across) + 0.5) * dy, size = (v / 100) * dy * 0.62;
      pen.globalAlpha = 0.55 + 0.45 * moved;
      pen.fillStyle = moved > 0.35 ? glow : pale;
      pen.fillRect(x, Math.min(y, y - size), Math.max(1, dx - 1.6), Math.max(1, Math.abs(size)));
    }
  };
}

function story(face, wide) {
  const s = face.state, pose = wide ? POSES.wide : POSES.narrow;
  Object.assign(s, REST, pose.hero, { lines: 0 });
  face.start();
  gsap.to(s, { lines: 1, duration: 1.7, ease: "power2.out" });
  gsap.from(s, { yaw: pose.hero.yaw - 0.9, duration: 2, ease: "expo.out" });

  const moved = { t: 0 };
  const after = bars($("s-numbers-after")), last = demo.rows.at(-1).numbers;
  const paint = () => after(demo.original, last, moved.t);
  bars($("s-numbers"))(demo.original, demo.original, 0);
  paint();

  // The timeline is as long as the scroll, in hundredths of a screen, so chapters and motion stay in step.
  const total = (($("story").offsetHeight - $("scene").offsetHeight) / $("scene").offsetHeight) * 100;
  const at = (id) => ($(id).offsetTop / $("scene").offsetHeight) * 100;
  const numbers = at("ch-numbers"), cloak = at("ch-cloak"), same = at("ch-same");
  // On a phone the text card slides over the face, so the cloak passes before the card arrives.
  const [begin, length] = wide ? [cloak - 20, same - cloak - 145] : [cloak - 48, 62];
  gsap.timeline({ defaults: { ease: "power1.inOut", immediateRender: false }, scrollTrigger: { trigger: "#story", start: "top top", end: "bottom bottom", scrub: 0.7 } })
    .to(s, { lampSize: 0, duration: 30 }, 0)
    .fromTo(s, pose.hero, { ...pose.numbers, duration: numbers - 10 }, 5)
    .to(s, { mesh: 1, dark: 1, duration: numbers * 0.5 }, numbers * 0.4)
    .to(s, { yaw: pose.numbers.yaw + 0.16, duration: cloak - numbers - 110, ease: "none" }, numbers)
    .to(s, { ...pose.cloak, duration: 48 }, wide ? cloak - 100 : cloak - 92)
    .fromTo(s, { sweep: -0.12 }, { sweep: 1.12, duration: length, ease: "none" }, begin)
    .to(moved, { t: 1, duration: length, ease: "none", onUpdate: paint }, wide ? begin : cloak)
    .to(s, { ...pose.same, duration: 50 }, same - 98)
    .to(s, { mesh: 0.12, dark: 0, spread: 5.5, duration: 45 }, same - 80)
    .to({}, { duration: 0.01 }, total);
  return lamp(face);
}

/** The light that shows the software's view. It follows a mouse, and wanders by itself on touch screens. */
function lamp(face) {
  const s = face.state, scene = $("scene"), ring = $("ring");
  const drift = gsap.timeline({ repeat: -1, yoyo: true, delay: 1.2, defaults: { ease: "sine.inOut", duration: 2.6 } })
    .fromTo(s, { lampX: s.x + 0.16, lampY: s.y + 0.12 }, { lampX: s.x - 0.1, lampY: s.y + 0.18 })
    .to(s, { lampX: s.x + 0.02, lampY: s.y - 0.24 });
  gsap.to(s, { lamp: 1, duration: 0.8, delay: 1.2 });
  const to = Object.fromEntries(["lampX", "lampY", "lightX", "lightY", "leanX", "leanY"].map((key) => [key, gsap.quickTo(s, key, { duration: key.startsWith("lamp") ? 0.35 : 1, ease: "power3.out" })]));
  const follow = (event) => {
    if (event.pointerType === "touch") return;
    drift.kill();
    const box = scene.getBoundingClientRect(), x = ((event.clientX - box.left) / box.width) * 2 - 1, y = 1 - ((event.clientY - box.top) / box.height) * 2;
    to.lampX(x), to.lampY(y), to.lightX((x - s.x) * 1.5), to.lightY(y * 0.9 + 0.2), to.leanX(x * 0.12), to.leanY(-y * 0.07);
  };
  const place = () => {
    const size = s.lampSize * scene.clientHeight * s.lamp;
    gsap.set(ring, { width: size, height: size, x: ((s.lampX + 1) / 2) * scene.clientWidth, y: ((1 - s.lampY) / 2) * scene.clientHeight, xPercent: -50, yPercent: -50, opacity: size > 40 ? s.lamp : 0 });
  };
  $("story").addEventListener("pointermove", follow);
  gsap.ticker.add(place);
  return () => {
    $("story").removeEventListener("pointermove", follow);
    gsap.ticker.remove(place);
  };
}

/** Everything still works with motion off: the face stands still and the chapters are plain text. */
function still(face) {
  if (face) {
    face.stop();
    Object.assign(face.state, REST, innerWidth > 900 ? POSES.wide.hero : POSES.narrow.hero);
    face.draw(0);
  }
  $("ring").style.opacity = 0;
  bars($("s-numbers"))(demo.original, demo.original, 0);
  bars($("s-numbers-after"))(demo.original, demo.rows.at(-1).numbers, 1);
}

export async function openHome() {
  if (!demo) return;
  const face = await faceIn($("scene"));
  await document.fonts.ready;
  if ($("page-home").hidden) return;
  closeHome();
  context = gsap.matchMedia();
  context.add({ less: "(prefers-reduced-motion: reduce)", wide: "(min-width: 900px)", any: "all" }, ({ conditions }) => {
    if (conditions.less || !face) return still(face);
    const tidy = story(face, conditions.wide);
    rise($("h-home"), { delay: 0.25 });
    gsap.from("#page-home .opening .lead, #page-home .opening .actions, #page-home .cue", { y: 24, opacity: 0, stagger: 0.09, delay: 0.7 });
    for (const heading of document.querySelectorAll("#page-home [data-split]"))
      ScrollTrigger.create({ trigger: heading, start: "top 84%", once: true, onEnter: () => rise(heading) });
    ScrollTrigger.create({ trigger: "#d-slider", start: "top 70%", once: true, onEnter: () => slideDemo(50, 100) });
    gsap.from(".tool", { yPercent: 40, opacity: 0, stagger: 0.09, scrollTrigger: { trigger: ".tool", start: "top 90%" } });
    const rings = $("h-rosette").querySelectorAll("g");
    gsap.fromTo(rings, { rotation: (i) => (i % 2 ? 60 : -60), svgOrigin: "0 0" }, { rotation: (i) => (i % 2 ? -60 : 60), ease: "none", scrollTrigger: { trigger: "#seals", start: "top bottom", end: "bottom top", scrub: 1 } });
    gsap.from("#h-rosette path", { drawSVG: "0%", ease: "none", stagger: 0.02, scrollTrigger: { trigger: "#seals", start: "top 80%", end: "center 55%", scrub: 1 } });
    gsap.from("#h-dots i", { scale: 0, ease: "back.out(2)", duration: 0.45, stagger: 0.025, scrollTrigger: { trigger: "#h-dots", start: "top 78%" } });
    return tidy;
  });
  ScrollTrigger.refresh();
}

export function closeHome() {
  context?.revert();
  context = null;
}

function handOver(file) {
  const problem = imageProblem(file, shared.status.max_upload_mb);
  $("h-file-error").textContent = problem;
  if (problem) return void $("h-drop").scrollIntoView({ block: "center" });
  shared.photo = file;
  location.hash = "#/protect";
}

function strengths(names) {
  const draw = $("d-score"), holder = $("d-strengths");
  const show = (row) => {
    for (const button of holder.children) button.setAttribute("aria-pressed", String(button.dataset.key === row.strength));
    $("d-after").src = `demo/${row.strength}.jpg`;
    count(draw, row.score);
    const matched = row.score >= demo.threshold;
    $("d-says").textContent = matched ? (row.score - demo.threshold < 0.05 ? "Only just still matched" : "Still matched") : "No longer matched";
    $("d-says").className = matched ? "bad" : "good";
    $("d-meter").style.setProperty("--v", row.score);
  };
  holder.replaceChildren(...demo.rows.map((row) => {
    const button = el("button", { type: "button", "data-key": row.strength }, names[row.strength]);
    button.addEventListener("click", () => show(row));
    return button;
  }));
  $("d-meter").style.setProperty("--limit", `${demo.threshold * 100}%`);
  show(demo.rows.at(-1));
}

/** One dot per portrait. Filled means the recogniser still matched it. */
export function dots(holder, bench, names) {
  const row = (label, matched) => el("div", { class: "dots" }, el("span", {}, label),
    el("span", { class: "dot-row", "aria-hidden": "true" }, ...Array.from({ length: bench.portraits }, (_, i) => el("i", { class: i < matched ? "on" : "" }))),
    el("b", {}, `${matched} of ${bench.portraits}`));
  holder.replaceChildren(...bench.judges.map((judge, j) => el("div", { class: "judge" }, el("h3", {}, judge.replace(" ArcFace", "")), ...bench.rows.map((r) => row(names[r.strength], r.results[j].matched)))));
}

export async function startHome() {
  const names = Object.fromEntries(shared.status.strengths.map((s) => [s.key, s.name]));
  const [sample, bench] = await Promise.all(["demo/demo.json", "benchmark.json"].map(async (path) => (await api(path)).json()));
  demo = sample;
  slideDemo = slider($("d-slider"));
  slideDemo(50);
  strengths(names);
  dots($("h-dots"), bench, names);
  rosette($("h-rosette"), demo.seal, { animate: false });
  dropTarget($("h-drop"), handOver);
  window.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files[0];
    if (file && !$("page-home").hidden && !$("h-drop").contains(event.target)) handOver(file);
  });
  if (!$("page-home").hidden) await openHome();
}
