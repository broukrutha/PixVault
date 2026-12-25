import { $, api, choices, chosen, dropTarget, el, facts, formData, icon, imageProblem, shared, tabs, verdict } from "./util.js";
import { arrive, calm, faceIn, gsap, slider } from "./motion.js";
import { rosette } from "./rosette.js";
import { createEngraving } from "./engraving.js";

const OUTCOMES = {
  hidden: ["good", "check", "No longer matches"],
  weakened: ["warn", "warn", "Weak match"],
  matched: ["bad", "cross", "Still matches"],
};
const VERDICTS = {
  strong: ["good", "Well hidden", "No recogniser tested here comes close to matching the protected photo to your original, even after a typical upload."],
  good: ["good", "Hidden from the recognisers tested here", "Newer ones can be harder to fool and may still see a likeness."],
  partial: ["warn", "Partly hidden", "At least one recogniser still sees a likeness."],
  weak: ["bad", "Still recognisable", "Recognisers still match this photo to your original."],
};

let file = null;
let urls = [];
let job = null;
let showView;
let slide;
let engraving;
let ready = false;

const url = (blob) => {
  const u = URL.createObjectURL(blob);
  urls.push(u);
  return u;
};
const show = (panel) => {
  $("p-form").hidden = panel !== "form";
  $("p-progress").hidden = panel !== "progress";
  $("p-done").hidden = panel !== "done";
  $("p-photo").hidden = panel === "done";
  $("p-compare").hidden = panel !== "done";
};

const working = (on) => {
  $("p-work").hidden = !on;
  for (const id of ["p-empty", "p-lead", "p-points"]) $(id).hidden = on;
  $("page-protect").classList.toggle("idle", !on);
  $("page-protect").classList.toggle("working", on);
};

function drop(id) {
  if (id) fetch(`/api/jobs/${id}`, { method: "DELETE", keepalive: true }).catch(() => {});
}

function reset() {
  drop(job);
  job = file = null;
  urls.forEach(URL.revokeObjectURL);
  urls = [];
  engraving?.stop();
  working(false);
  openProtect();
  $("p-file-error").textContent = "";
  $("p-file").focus();
}

async function choose(next) {
  const problem = imageProblem(next, shared.status.max_upload_mb);
  $("p-file-error").textContent = problem;
  if (problem) return;
  drop(job);
  job = null;
  urls.forEach(URL.revokeObjectURL);
  urls = [];
  file = next;
  $("p-img").src = url(file);
  $("p-faces").replaceChildren();
  $("p-meta").replaceChildren();
  $("p-found").replaceChildren(el("p", { class: "found" }, "Looking for faces"));
  $("p-error").textContent = "";
  $("p-start").disabled = true;
  $("p-options").hidden = false;
  working(true);
  show("form");
  const mine = file;
  if (!calm()) gsap.from("#p-photo", { scale: 0.94, opacity: 0, duration: 0.7, ease: "expo.out", clearProps: "transform,opacity" });
  engraving ??= createEngraving($("p-engraving"));
  engraving?.photo($("p-img")).then(() => mine === file && $("p-start").disabled && engraving.search());
  try {
    const seen = await (await api("/api/inspect", { method: "POST", body: formData({ file }) })).json();
    if (mine !== file) return;
    engraving?.stop();
    describe(seen);
  } catch (error) {
    if (mine !== file) return;
    engraving?.stop();
    $("p-found").replaceChildren();
    $("p-options").hidden = true;
    $("p-error").textContent = error.message;
  }
}

let boxes = [];
function describe(seen) {
  boxes = seen.faces;
  const limit = shared.status.max_faces;
  const many = seen.faces.length;
  const buttons = seen.faces.map(([x1, y1, x2, y2], i) => {
    const face = el("button", { type: "button", class: "face", "aria-pressed": String(i < limit), "aria-label": `Protect face ${i + 1}` });
    if (many > 1) face.append(el("span", {}, `Face ${i + 1}`));
    const place = (x, y, w, h) => Object.entries({ x, y, w, h }).forEach(([k, v]) => face.style.setProperty(`--${k}`, `${v * 100}%`));
    place(0, 0, 1, 1);
    requestAnimationFrame(() => requestAnimationFrame(() => place(x1, y1, x2 - x1, y2 - y1)));
    face.addEventListener("click", () => {
      if (many === 1) return;
      const on = face.getAttribute("aria-pressed") !== "true";
      if (on && selected().length >= limit) {
        $("p-error").textContent = `You can protect up to ${limit} faces at a time. Turn one off first.`;
        return;
      }
      face.setAttribute("aria-pressed", String(on));
      $("p-error").textContent = "";
      $("p-start").disabled = selected().length === 0;
    });
    return face;
  });
  $("p-faces").replaceChildren(...buttons);
  const title = many === 0 ? "No clear face found" : many === 1 ? "1 face found" : `${many} faces found`;
  const note = many === 0 ? "Try a photo where the face is larger, better lit, or facing the camera."
    : many === 1 ? "" : "Select a face on the photo to leave it out or put it back.";
  $("p-found").replaceChildren(el("p", { class: "found" }, title), ...(note ? [el("p", {}, note)] : []));
  $("p-options").hidden = many === 0;
  $("p-start").hidden = many === 0;
  $("p-start").disabled = false;
  if (seen.metadata.length)
    $("p-meta").replaceChildren(
      el("p", {}, el("strong", {}, seen.location ? "This file shows where it was taken" : "Hidden details in this file")),
      el("ul", { class: "meta-list" }, ...seen.metadata.map((m) => el("li", {}, m))),
      el("p", { class: "hint" }, "These are removed from the protected photo."));
}

const selected = () => [...$("p-faces").children].flatMap((f, i) => (f.getAttribute("aria-pressed") === "true" ? [i] : []));

async function start(strength) {
  $("p-error").textContent = "";
  $("p-stage").textContent = "Starting";
  gsap.killTweensOf($("p-bar"));
  progress(0);
  show("progress");
  $("p-cancel").focus({ preventScroll: true });
  if ($("p-work").getBoundingClientRect().top < 0) $("p-work").scrollIntoView({ block: "start" });
  const faces = selected();
  engraving?.work(faces.map((i) => boxes[i]));
  try {
    const body = formData({ file, strength, method: $("p-method").value, faces: faces.join(",") });
    const first = await (await api("/api/protect", { method: "POST", body })).json();
    job = first.id;
    const mine = job;
    for (;;) {
      await new Promise((r) => setTimeout(r, 400));
      if (job !== mine) return;
      const state = await (await api(`/api/jobs/${mine}`)).json();
      if (job !== mine) return;
      if ($("p-stage").textContent !== state.stage) $("p-stage").textContent = state.stage;
      gsap.to($("p-bar"), { value: state.progress, duration: calm() ? 0 : 0.5, ease: "none", overwrite: true, onUpdate: () => progress($("p-bar").value) });
      engraving?.progress(state.progress);
      if (state.state === "failed") throw new Error(state.error);
      if (state.state === "done") return await finish(mine, state.result);
    }
  } catch (error) {
    drop(job);
    job = null;
    engraving?.stop();
    show("form");
    $("p-error").textContent = error.message;
  }
}

async function finish(id, result) {
  const get = async (name) => (await api(`/api/jobs/${id}/${name}`)).blob();
  const [png, jpg, change, seal] = await Promise.all(["photo.png", "photo.jpg", "change.png", "seal"].map(get));
  if (job !== id) return;
  drop(id); // The page has everything now, so the server can forget the photo.
  job = null;

  const stem = file.name.replace(/\.[^.]+$/, "") || "photo";
  for (const [link, blob, name] of [["p-save", png, `${stem}-protected.png`], ["p-save-jpg", jpg, `${stem}-protected.jpg`], ["p-seal", seal, `${stem}-protected.png.seal.json`]])
    Object.assign($(link), { href: url(blob), download: name });
  $("p-after").src = $("p-save").href;
  $("p-before").src = $("p-img").src;
  $("p-change-img").src = url(change);
  showView("slider");

  const [tone, title, text] = VERDICTS[result.verdict];
  const strengths = shared.status.strengths;
  const at = strengths.findIndex((s) => s.key === result.strength);
  const next = result.verdict !== "strong" ? strengths[at + 1] : null;
  $("p-verdict").replaceChildren(verdict(tone, title, el("p", {}, text)));
  $("p-checks").replaceChildren(...result.faces.map((person, i) =>
    el("div", { class: "person" }, result.faces.length > 1 ? el("h3", {}, `Face ${i + 1}`) : null, ...person.checks.map(meter))));
  $("p-stronger").hidden = !next;
  if (next) {
    $("p-stronger").textContent = `Try again with ${next.name}`;
    $("p-stronger").onclick = () => {
      document.querySelector(`input[name=strength][value=${next.key}]`).checked = true;
      start(next.key);
    };
  }
  const q = result.quality;
  facts($("p-quality"), [
    ["Similarity to original (SSIM)", `${q.ssim} out of 1`],
    ["Signal to noise (PSNR)", q.psnr === null ? "Identical" : `${q.psnr} dB`],
    [`Pixels changed by more than ${q.threshold}`, `${q.changed_percent}%`],
    ["Largest change", `${q.max_change} out of 255`],
  ]);
  show("done");
  engraving?.stop();
  gsap.killTweensOf($("p-bar"));
  const signature = JSON.parse(await seal.text()).signature;
  rosette($("p-rosette"), signature);
  slide(50, 100);
  if (!calm()) {
    arrive([...$("p-done").children]);
    gsap.from("#p-checks .meter i", { scaleX: 0, transformOrigin: "0 50%", duration: 1, ease: "expo.out", stagger: 0.12, delay: 0.25 });
  }
  const heading = $("p-verdict").querySelector("h2");
  heading.tabIndex = -1;
  heading.focus({ preventScroll: true });
  $("p-work").scrollIntoView({ block: "start" });
}

function meter(check) {
  const [tone, mark, label] = OUTCOMES[check.outcome];
  const score = Math.max(check.score, check.score_after_upload);
  const bar = el("div", { class: "meter", "aria-hidden": "true" }, el("i"), el("b"));
  bar.style.setProperty("--v", `${Math.max(0, Math.min(1, score)) * 100}%`);
  bar.style.setProperty("--limit", `${check.threshold * 100}%`);
  return el("div", { class: `check ${tone}` },
    el("div", { class: "check-row" }, el("span", {}, check.name), el("span", { class: "outcome" }, icon(mark), label)),
    bar,
    el("p", { class: "hint" }, `Similarity ${Math.max(0, score).toFixed(2)}. It says “same person” from ${check.threshold.toFixed(2)}. ${check.detail}`));
}

function progress(value) {
  $("p-bar").value = value;
  $("p-percent").textContent = Math.round(value * 100);
}

/** Runs each time the page is shown: takes a photo handed over from the home page, or shows the engraved face. */
export async function openProtect() {
  if (!ready) return;
  if (shared.photo) {
    const photo = shared.photo;
    shared.photo = null;
    return choose(photo);
  }
  if ($("p-empty").hidden) return;
  const face = await faceIn($("p-face"));
  if (!face || $("page-protect").hidden) return;
  gsap.killTweensOf(face.state);
  Object.assign(face.state, { x: 0, y: 0.1, scale: 1.02, yaw: -0.22, pitch: 0, lines: 1, dark: 0, mesh: 0, sweep: -0.12, spread: 2.2, lamp: 0, leanX: 0, leanY: 0, lightX: -0.55, lightY: 0.5 });
  if (calm()) return face.stop(), face.draw(0);
  face.start();
  gsap.from(face.state, { lines: 0, yaw: 0.5, duration: 1.4, ease: "power3.out" });
}

/** Dragging a photo over the target plays the cloak across the face. */
function preview(on) {
  faceIn($("p-face")).then((face) => {
    if (face && !calm()) gsap.to(face.state, { sweep: on ? 1.12 : -0.12, mesh: on ? 0.8 : 0, dark: on ? 0.7 : 0, duration: on ? 1.2 : 0.5, overwrite: true });
  });
}

export function startProtect() {
  const { strengths, methods, models_ready: loaded, download_mb: mb } = shared.status;
  choices($("p-strengths"), "strength", strengths, "medium");
  $("p-method").replaceChildren(...methods.map((m) => el("option", { value: m.key }, m.name)));
  const note = () => ($("p-method-note").textContent = methods.find((m) => m.key === $("p-method").value).summary);
  $("p-method").addEventListener("change", note);
  note();
  if (!loaded) {
    $("p-models").hidden = false;
    $("p-models").textContent = `The first photo takes longer: PixVault downloads its recognition models once (about ${mb} MB).`;
  }

  showView = tabs(document.querySelector("#p-compare .tabs"), { slider: $("p-slider"), change: $("p-change") });
  dropTarget($("p-drop"), choose);
  slide = slider($("p-slider"));
  const target = $("p-drop");
  target.addEventListener("dragenter", () => preview(true));
  for (const type of ["dragleave", "drop"]) target.addEventListener(type, (event) => (type === "drop" || !target.contains(event.relatedTarget)) && preview(false));
  target.addEventListener("pointermove", (event) => {
    if (event.pointerType === "touch" || calm()) return;
    const box = target.getBoundingClientRect(), x = ((event.clientX - box.left) / box.width) * 2 - 1, y = 1 - ((event.clientY - box.top) / box.height) * 2;
    faceIn($("p-face")).then((face) => face && gsap.to(face.state, { leanX: x * 0.4, leanY: -y * 0.16, lightX: x * 1.3, lightY: y + 0.2, duration: 0.8, overwrite: "auto" }));
  });
  $("p-form").addEventListener("submit", (event) => {
    event.preventDefault();
    start(chosen("strength"));
  });
  $("p-cancel").addEventListener("click", () => {
    drop(job);
    job = null;
    engraving?.stop();
    show("form");
    $("p-start").focus();
  });
  document.querySelectorAll("[data-reset]").forEach((b) => b.addEventListener("click", reset));
  document.addEventListener("paste", (event) => {
    const pasted = [...event.clipboardData.files].find((f) => f.type.startsWith("image/"));
    if (pasted && !$("page-protect").hidden && $("p-progress").hidden) choose(pasted);
  });
  window.addEventListener("pagehide", () => drop(job));
  ready = true;
  if (!$("page-protect").hidden) openProtect();
}
