import { $, api, shared } from "./util.js";
import { startProtect } from "./protect.js";
import { startCheck } from "./check.js";
import { openTakedown, startTakedown } from "./takedown.js";
import { startHow } from "./how.js";

const PAGES = { protect: "Protect a photo", check: "Check a copy", takedown: "Take down", how: "How it works" };

function route(moveFocus) {
  const wanted = location.hash.replace(/^#\//, "");
  const page = wanted in PAGES ? wanted : "protect";
  for (const key of Object.keys(PAGES)) {
    $(`page-${key}`).hidden = key !== page;
    const link = document.querySelector(`nav a[href="#/${key}"]`);
    if (key === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = `${PAGES[page]} · PixVault`;
  if (page === "takedown") openTakedown();
  if (moveFocus) {
    window.scrollTo(0, 0);
    $(`h-${page}`).focus({ preventScroll: true });
  }
}

const fill = (attribute, text) => document.querySelectorAll(`[${attribute}]`).forEach((node) => (node.textContent = text));

window.addEventListener("hashchange", () => location.hash.startsWith("#/") && route(true));
// A photo dropped beside the target should not make the browser leave the page.
for (const type of ["dragover", "drop"]) window.addEventListener(type, (event) => event.preventDefault());

route(false);
try {
  shared.status = await (await api("/api/status")).json();
  const s = shared.status;
  fill("data-max-mb", s.max_upload_mb);
  fill("data-max-faces", s.max_faces);
  fill("data-version", `Version ${s.version}`);
  fill("data-privacy", s.local
    ? "Everything runs on this computer. Your photos are not sent anywhere."
    : "Photos are processed on the server you are connected to, kept in memory only, and never saved to disk.");
  startProtect();
  startCheck();
  startTakedown();
  startHow();
} catch (error) {
  $("p-file-error").textContent = error.message;
}
