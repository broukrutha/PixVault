import { $, api, el, facts, shared } from "./util.js";

export async function startHow() {
  facts($("h-methods"), shared.status.methods.map((m) => [m.name, m.after ? `${m.summary} Based on ${m.after}.` : m.summary]));
  const bench = await (await api("benchmark.json")).json();
  document.querySelector("[data-bench=count]").textContent = bench.portraits;
  const names = Object.fromEntries(shared.status.strengths.map((s) => [s.key, s.name]));
  const cell = (r) => `${r.matched} of ${bench.portraits}`;
  $("h-bench").replaceChildren(el("div", { class: "table-scroll", tabIndex: 0, role: "region", "aria-label": "Measured results" },
    el("table", {},
      el("thead", {}, el("tr", {}, ...["Setting", ...bench.judges.map((j) => `${j} still matched`)].map((t) => el("th", { scope: "col" }, t)))),
      el("tbody", {}, ...bench.rows.map((row) => el("tr", {}, el("th", { scope: "row" }, names[row.strength]), ...row.results.map((r) => el("td", {}, cell(r)))))))));
}
