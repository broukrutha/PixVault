import { $, api, choices, chosen, dropTarget, el, facts, formData, icon, imageProblem, shared, tabs, verdict } from "./util.js";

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
  $("page-protect").classList.toggle("hero", !on);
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
  working(false);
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
  try {
    const seen = await (await api("/api/inspect", { method: "POST", body: formData({ file }) })).json();
    if (mine === file) describe(seen);
  } catch (error) {
    if (mine !== file) return;
    $("p-found").replaceChildren();
    $("p-options").hidden = true;
    $("p-error").textContent = error.message;
  }
}

function describe(seen) {
  const limit = shared.status.max_faces;
  const many = seen.faces.length;
  const boxes = seen.faces.map(([x1, y1, x2, y2], i) => {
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
  $("p-faces").replaceChildren(...boxes);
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
  $("p-bar").value = 0;
  show("progress");
  $("p-cancel").focus();
  const faces = selected();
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
      $("p-bar").value = state.progress;
      if (state.state === "failed") throw new Error(state.error);
      if (state.state === "done") return await finish(mine, state.result);
    }
  } catch (error) {
    drop(job);
    job = null;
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
  slide(50);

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

function slide(value) {
  $("p-range").value = value;
  $("p-slider").style.setProperty("--at", `${value}%`);
}

export function startProtect() {
  const { strengths, methods, models_ready: ready, download_mb: mb } = shared.status;
  choices($("p-strengths"), "strength", strengths, "medium");
  $("p-method").replaceChildren(...methods.map((m) => el("option", { value: m.key }, m.name)));
  const note = () => ($("p-method-note").textContent = methods.find((m) => m.key === $("p-method").value).summary);
  $("p-method").addEventListener("change", note);
  note();
  if (!ready) {
    $("p-models").hidden = false;
    $("p-models").textContent = `The first photo takes longer: PixVault downloads its recognition models once (about ${mb} MB).`;
  }

  showView = tabs(document.querySelector("#p-compare .tabs"), { slider: $("p-slider"), change: $("p-change") });
  dropTarget($("p-drop"), choose);
  $("p-range").addEventListener("input", (event) => slide(event.target.value));
  $("p-form").addEventListener("submit", (event) => {
    event.preventDefault();
    start(chosen("strength"));
  });
  $("p-cancel").addEventListener("click", () => {
    drop(job);
    job = null;
    show("form");
    $("p-start").focus();
  });
  document.querySelectorAll("[data-reset]").forEach((b) => b.addEventListener("click", reset));
  document.addEventListener("paste", (event) => {
    const pasted = [...event.clipboardData.files].find((f) => f.type.startsWith("image/"));
    if (pasted && !$("page-protect").hidden && $("p-progress").hidden) choose(pasted);
  });
  window.addEventListener("pagehide", () => drop(job));
}
