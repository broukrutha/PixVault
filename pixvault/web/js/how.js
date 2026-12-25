import { $, api, facts, shared } from "./util.js";
import { dots } from "./home.js";

export async function startHow() {
  facts($("h-methods"), shared.status.methods.map((m) => [m.name, m.after ? `${m.summary} Based on ${m.after}.` : m.summary]));
  const bench = await (await api("benchmark.json")).json();
  document.querySelectorAll("[data-bench=count]").forEach((node) => (node.textContent = bench.portraits));
  dots($("h-bench"), bench, Object.fromEntries(shared.status.strengths.map((s) => [s.key, s.name])));
}
