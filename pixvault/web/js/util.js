export const $ = (id) => document.getElementById(id);

/** Build an element. Text is always set as text, never as HTML. */
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key in node && !key.startsWith("aria")) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

export class ApiError extends Error {
  constructor(message, status, fields = {}) {
    super(message);
    this.status = status;
    this.fields = fields;
  }
}

export async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError("PixVault is not answering. Check that it is still running, then try again.", 0);
  }
  if (response.ok) return response;
  const body = await response.json().catch(() => ({}));
  const message = typeof body.detail === "string" ? body.detail : "That did not work. Check what you entered and try again.";
  throw new ApiError(message, response.status, body.fields);
}

export function formData(values) {
  const data = new FormData();
  for (const [key, value] of Object.entries(values)) if (value !== null && value !== undefined && value !== "") data.append(key, value);
  return data;
}

export function save(blob, name) {
  const link = el("a", { href: URL.createObjectURL(blob), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

export function facts(list, rows) {
  list.replaceChildren(...rows.map(([term, detail]) => el("div", {}, el("dt", {}, term), el("dd", {}, detail))));
}

export function verdict(tone, title, body) {
  const mark = { good: "check", warn: "warn", bad: "cross" }[tone];
  return el("div", { class: tone }, el("h2", { class: "verdict-title" }, icon(mark), el("span", {}, title)), body);
}

/** Radio cards. `items` need key, name and note. */
export function choices(holder, group, items, selected) {
  holder.replaceChildren(
    ...items.map((item) =>
      el("label", { class: "choice" }, el("input", { type: "radio", name: group, value: item.key, checked: item.key === selected }),
        el("span", {}, item.name), el("small", {}, item.note))),
  );
}
export const chosen = (group) => document.querySelector(`input[name="${group}"]:checked`)?.value ?? "";

/** Two or more buttons that switch between figures. */
export function tabs(holder, views) {
  const show = (name) => {
    for (const button of holder.children) button.setAttribute("aria-pressed", String(button.dataset.view === name));
    for (const [key, node] of Object.entries(views)) node.hidden = key !== name;
  };
  holder.addEventListener("click", (event) => event.target.dataset.view && show(event.target.dataset.view));
  return show;
}

/** File input plus drag and drop on its label. */
export function dropTarget(label, onFile) {
  const input = label.querySelector("input");
  input.addEventListener("change", () => {
    if (input.files[0]) onFile(input.files[0]);
    input.value = "";
  });
  for (const type of ["dragenter", "dragover"])
    label.addEventListener(type, (event) => {
      event.preventDefault();
      label.classList.add("over");
    });
  for (const type of ["dragleave", "drop"]) label.addEventListener(type, () => label.classList.remove("over"));
  label.addEventListener("drop", (event) => {
    event.preventDefault();
    if (event.dataTransfer.files[0]) onFile(event.dataTransfer.files[0]);
  });
}

export const IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp"];

export function imageProblem(file, maxMb) {
  if (!IMAGE_TYPES.includes(file.type)) return "Choose a JPG, PNG or WebP photo. If yours is HEIC, export it as JPG first.";
  if (file.size > maxMb * 1024 * 1024) return `That photo is over ${maxMb} MB. Choose a smaller one.`;
  return "";
}

/** Passed from one page to another: findings go from a check into a removal request. */
export const shared = { findings: [], status: { max_upload_mb: 25 } };
