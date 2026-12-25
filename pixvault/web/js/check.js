import { $, api, dropTarget, el, facts, formData, imageProblem, save, shared, tabs, verdict } from "./util.js";
import { arrive, calm, gsap } from "./motion.js";
import { rosette } from "./rosette.js";

const TONES = { exact: "good", resaved: "good", edited: "bad", different: "warn", mismatch: "warn", broken_seal: "bad" };
const SIGNED = {
  yours: "Valid. Made on this computer.",
  other: "Valid. Made on another computer.",
  broken: "Not valid. The file was changed.",
};

let copy = null;
let reference = null;
let result = null;
let showView;

function pick(kind, file) {
  const isImage = file.type.startsWith("image/");
  const seal = kind === "ref" && !isImage;
  const problem = seal ? (file.size > 1_000_000 ? "That does not look like a seal file." : "") : imageProblem(file, shared.status.max_upload_mb);
  $(`c-${kind}-error`).textContent = problem;
  if (problem) return;
  if (kind === "copy") copy = file;
  else reference = file;
  const drop = $(`c-${kind}-drop`);
  drop.querySelector(".chosen").textContent = file.name;
  const img = drop.querySelector("img");
  if (img.src) URL.revokeObjectURL(img.src);
  img.hidden = seal;
  if (!seal) img.src = URL.createObjectURL(file);
  drop.classList.add("filled");
  if (kind === "ref") pattern(seal ? file : null);
}

/** A seal file shows the same pattern it had when it was made. */
async function pattern(file) {
  const holder = $("c-rosette");
  holder.hidden = true;
  if (!file) return;
  const signature = await file.text().then((text) => JSON.parse(text).signature).catch(() => null);
  if (!signature || file !== reference) return;
  holder.hidden = false;
  rosette(holder, signature);
}

function body() {
  const image = reference?.type.startsWith("image/");
  return formData({
    photo: copy, original: image ? reference : null, seal_file: reference && !image ? reference : null,
    digest: reference ? null : $("c-digest").value.trim(), threshold: $("c-threshold").value,
  });
}

async function compare() {
  $("c-error").textContent = "";
  $("c-copy-error").textContent = copy ? "" : "Add the copy you want to check.";
  $("c-ref-error").textContent = reference || $("c-digest").value.trim() ? "" : "Add your original photo or its seal file.";
  if ($("c-copy-error").textContent) return $("c-copy").focus();
  if ($("c-ref-error").textContent) return $("c-ref").focus();
  $("c-start").disabled = true;
  $("c-start").textContent = "Comparing";
  $("c-form").classList.add("busy");
  try {
    result = await (await api("/api/check", { method: "POST", body: body() })).json();
    render();
  } catch (error) {
    $("c-error").textContent = error.message;
  } finally {
    $("c-start").disabled = false;
    $("c-start").textContent = "Compare";
    $("c-form").classList.remove("busy");
  }
}

function render() {
  const [first, ...rest] = result.summary;
  const lines = [first.slice(result.title.length + 2), ...rest];
  if (result.verdict === "mismatch" && reference?.name.endsWith(".sha256"))
    lines.push("PixVault 1 made this hash before the photo was saved, so it often fails to match even an untouched photo. This is not evidence of editing.");
  $("c-verdict").replaceChildren(verdict(TONES[result.verdict], result.title, el("ul", {}, ...lines.map((l) => el("li", {}, l)))));

  $("c-img").src = $("c-copy-drop").querySelector("img").src;
  $("c-regions").replaceChildren(...result.regions.map(([x1, y1, x2, y2]) => {
    const box = el("div", { class: "region" });
    Object.entries({ x: x1, y: y1, w: x2 - x1, h: y2 - y1 }).forEach(([k, v]) => box.style.setProperty(`--${k}`, `${v * 100}%`));
    return box;
  }));
  $("c-img").alt = result.regions.length ? `The copy being checked, with ${result.regions.length} changed area${result.regions.length > 1 ? "s" : ""} marked` : "The copy being checked";
  $("c-tabs").hidden = !result.change_map;
  if (result.change_map) $("c-map").src = result.change_map;
  if (!result.change_map || $("c-result").hidden) showView("marked");

  const rows = [];
  if (result.match !== null) rows.push(["Overall content match", `${(result.match * 100).toFixed(1)}%`]);
  if (SIGNED[result.signature]) rows.push(["Seal signature", SIGNED[result.signature]]);
  if (result.created) rows.push(["Sealed on", `${new Date(result.created).toLocaleString()} (by that computer's clock)`]);
  const p = result.pixels;
  if (p) rows.push(["Similarity (SSIM)", `${p.ssim} out of 1`], ["Signal to noise (PSNR)", p.psnr === null ? "Identical" : `${p.psnr} dB`],
    [`Pixels changed by more than ${p.threshold}`, `${p.changed_percent}% (${p.changed_pixels.toLocaleString()})`], ["Largest change", `${p.max_change} out of 255`]);
  facts($("c-facts"), rows);
  $("c-takedown").hidden = ["different", "broken_seal"].includes(result.verdict);
  $("c-report-error").textContent = "";
  $("c-result").hidden = false;
  $("c-verdict").focus({ preventScroll: true });
  $("c-result").scrollIntoView({ block: "start" });
  arrive([...$("c-result").querySelector(".panel").children]);
  if (!calm()) gsap.from("#c-regions .region", { scale: 2.2, opacity: 0, duration: 0.8, ease: "expo.out", stagger: 0.12, delay: 0.2 });
}

export function startCheck() {
  showView = tabs($("c-tabs"), { marked: $("c-marked"), pixels: $("c-pixels") });
  dropTarget($("c-copy-drop"), (f) => pick("copy", f));
  dropTarget($("c-ref-drop"), (f) => pick("ref", f));
  $("c-form").addEventListener("submit", (event) => {
    event.preventDefault();
    compare();
  });
  $("c-threshold").addEventListener("input", () => ($("c-threshold-out").textContent = $("c-threshold").value));
  $("c-report").addEventListener("click", async () => {
    $("c-report").disabled = true;
    $("c-report-error").textContent = "";
    try {
      save(await (await api("/api/report", { method: "POST", body: body() })).blob(), "pixvault-evidence-report.html");
    } catch (error) {
      $("c-report-error").textContent = error.message;
    }
    $("c-report").disabled = false;
  });
  $("c-takedown").addEventListener("click", () => {
    shared.findings = result.summary;
    location.hash = "#/takedown";
  });
}
