import { $, api, choices, chosen, el, save, shared } from "./util.js";
import { arrive } from "./motion.js";

const FIELDS = ["name", "email", "platform", "links", "original", "confirmed"];

function errors(fields) {
  for (const key of FIELDS) {
    $(`t-${key}-error`).textContent = fields[key] ?? "";
    $(`t-${key}`).setAttribute("aria-invalid", String(key in fields));
  }
  $("t-route-error").textContent = fields.route ?? "";
  const names = Object.keys(fields);
  $("t-summary").hidden = !names.length;
  if (!names.length) return;
  $("t-summary").replaceChildren(
    el("h2", {}, names.length === 1 ? "One detail needs fixing" : `${names.length} details need fixing`),
    el("ul", {}, ...names.map((key) => {
      const target = key === "route" ? document.querySelector("input[name=route]") : $(`t-${key}`);
      const link = el("a", { href: `#${target.id}` }, fields[key]);
      link.addEventListener("click", (event) => {
        event.preventDefault();
        target.focus();
      });
      return el("li", {}, link);
    })));
  $("t-summary").focus();
}

async function write() {
  $("t-error").textContent = "";
  const value = (key) => $(`t-${key}`).value.trim();
  const request = {
    route: chosen("route"), name: value("name"), email: value("email"), platform: value("platform"), links: value("links"),
    original: value("original"), details: value("details"), representing: value("representing"), confirmed: $("t-confirmed").checked,
    findings: $("t-findings-on").checked ? shared.findings : [],
  };
  $("t-start").disabled = true;
  try {
    const response = await api("/api/takedown", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request) });
    const letter = await response.json();
    errors({});
    $("t-text").value = letter.text;
    $("t-deadline").textContent = letter.deadline;
    $("t-next").textContent = letter.next;
    $("t-copied").textContent = "";
    $("t-result").hidden = false;
    $("t-result-title").focus({ preventScroll: true });
    $("t-result").scrollIntoView({ block: "start" });
    arrive([...$("t-result").children]);
  } catch (error) {
    if (error.fields && Object.keys(error.fields).length) errors(error.fields);
    else $("t-error").textContent = error.message;
  } finally {
    $("t-start").disabled = false;
  }
}

export function openTakedown() {
  $("t-findings").hidden = !shared.findings.length;
  $("t-findings").querySelector("ul").replaceChildren(...shared.findings.map((f) => el("li", {}, f)));
}

export function startTakedown() {
  choices($("t-routes"), "route", shared.status.routes.map((r) => ({ ...r, note: r.use_when })), "general");
  $("t-routes").addEventListener("change", () => ($("t-original-optional").hidden = chosen("route") === "copyright"));
  $("t-form").addEventListener("submit", (event) => {
    event.preventDefault();
    write();
  });
  $("t-copy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("t-text").value);
      $("t-copied").textContent = "Copied.";
    } catch {
      $("t-text").select();
      $("t-copied").textContent = "Your browser blocked copying. The text is selected, so press Ctrl+C or Cmd+C.";
    }
  });
  $("t-save").addEventListener("click", () => save(new Blob([$("t-text").value], { type: "text/plain" }), "removal-request.txt"));
}
