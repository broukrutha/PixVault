import { $, api, shared } from "./util.js";
import { calm, enter, wipe } from "./motion.js";
import { closeHome, openHome, startHome } from "./home.js";
import { openProtect, startProtect } from "./protect.js";
import { startCheck } from "./check.js";
import { openTakedown, startTakedown } from "./takedown.js";
import { startHow } from "./how.js";

const PAGES = { home: "PixVault", protect: "Protect a photo", check: "Check a copy", takedown: "Take down", how: "How it works" };
const OPEN = { home: openHome, protect: openProtect, takedown: openTakedown };
let current = "";

function wanted() {
  const name = location.hash.replace(/^#\//, "");
  return name in PAGES ? name : "home";
}

function show(moveFocus) {
  const page = wanted();
  if (page === current) return;
  if (current === "home") closeHome();
  current = page;
  document.body.dataset.page = page;
  for (const key of Object.keys(PAGES)) {
    $(`page-${key}`).hidden = key !== page;
    const link = document.querySelector(`nav a[href="#/${key}"]`);
    if (key === page) link?.setAttribute("aria-current", "page");
    else link?.removeAttribute("aria-current");
  }
  document.title = page === "home" ? "PixVault" : `${PAGES[page]} · PixVault`;
  if (moveFocus) {
    window.scrollTo(0, 0);
    $(`h-${page}`).focus({ preventScroll: true });
  }
  OPEN[page]?.();
  if (page !== "home") enter($(`page-${page}`));
}

const fill = (attribute, text) => document.querySelectorAll(`[${attribute}]`).forEach((node) => (node.textContent = text));

window.addEventListener("hashchange", () => location.hash.startsWith("#/") && wanted() !== current && wipe(() => show(true)));
// A photo dropped beside the target should not make the browser leave the page.
for (const type of ["dragover", "drop"]) window.addEventListener(type, (event) => event.preventDefault());
document.querySelector(".micro").textContent = "PEOPLE SEE YOU SOFTWARE SHOULDN’T ".repeat(60);

// Buttons lean towards the pointer a little.
if (matchMedia("(hover: hover)").matches)
  document.addEventListener("pointermove", (event) => {
    const button = event.target.closest?.(".btn.primary");
    if (!button || calm()) return;
    const box = button.getBoundingClientRect();
    button.style.setProperty("--px", `${event.clientX - box.left}px`);
    button.style.setProperty("--py", `${event.clientY - box.top}px`);
  });

show(false);
try {
  shared.status = await (await api("/api/status")).json();
  const s = shared.status;
  fill("data-max-mb", s.max_upload_mb);
  fill("data-max-faces", s.max_faces);
  fill("data-privacy", s.local
    ? "Everything runs on this computer. Your photos are not sent anywhere."
    : "Photos are processed on the server you are connected to, kept in memory only, and never saved to disk.");
  startProtect();
  startCheck();
  startTakedown();
  await Promise.all([startHow(), startHome()]);
  fill("data-version", `Version ${s.version}`);
} catch (error) {
  for (const id of ["p-file-error", "h-file-error"]) $(id).textContent = error.message;
}
