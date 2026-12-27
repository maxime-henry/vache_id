export const ACTIVE = ["queued", "running"];
export const FALLBACK_THRESHOLD = 0.6;
// Lead the best cow needs over the runner-up: on the herd, every wrong top answer led by 0.036 or less.
export const DEFAULT_MARGIN = 0.05;
// Phones and tablets: no drag and drop, no hover, no folder picker.
export const TOUCH = matchMedia("(hover: none) and (pointer: coarse)").matches;
export const MEDIA_ACCEPT = ".jpg,.jpeg,.png,.webp,.bmp,.mp4,.mov,.m4v,.avi";
export const MEDIA_PATTERN = /\.(jpe?g|png|webp|bmp|mp4|mov|m4v|avi)$/i;

export async function failure(response) {
  // Signed out (only when the server has a password): back to the login page.
  if (response.status === 401) location.assign("/login");
  try {
    const { detail } = await response.json();
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map((item) => item.msg).join(", ");
  } catch {}
  return response.statusText || `Échec de la requête (${response.status})`;
}

export async function api(path, { method = "GET", body, form } = {}) {
  const response = await fetch(`/api${path}`, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : form,
  });
  if (!response.ok) throw Object.assign(new Error(await failure(response)), { status: response.status });
  // sw.js answers with the latest kept copy, so flagged, when the server is off or out of reach.
  const offline = response.headers.has("X-Vache-Id-Offline");
  if (offline !== store.offline) {
    store.offline = offline;
    store.emit();
  }
  return response.status === 204 ? null : response.json();
}

// "known" when the best cow clears both the threshold and the margin over the runner-up.
// Mirrored by vache_id/census.py decide(), which settles the cows of a herd census: keep them in sync.
export function decide(matches, threshold, margin) {
  const [best, second] = matches;
  if (!best || best.score < threshold) return "unknown";
  return second && best.score - second.score < margin ? "unsure" : "known";
}

// Give a cow its name (its ear tag number). When another cow already has that name, both are the same cow
// recorded twice: once confirmed they become one. Resolves to the named cow, or null if the user backs out.
export async function nameCow(cow, name) {
  try {
    return await api(`/cows/${cow.id}`, { method: "PATCH", body: { name } });
  } catch (error) {
    if (error.status !== 409) throw error;
    const taken = name.trim();
    if (!confirm(`« ${taken} » existe déjà dans le troupeau. Est-ce la même vache ?\n\nOK réunit les photos de ${cow.name} avec celles de « ${taken} ».`)) return null;
    return api(`/cows/${cow.id}`, { method: "PATCH", body: { name, merge: true } });
  }
}

export async function* ndjson(path, form) {
  const response = await fetch(`/api${path}`, { method: "POST", body: form });
  if (!response.ok) throw new Error(await failure(response));
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.type === "error") throw new Error(event.message);
        yield event;
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

const present = (children) => children.flat(Infinity).filter((child) => child != null && child !== false);

export function put(node, ...children) {
  node.replaceChildren(...present(children));
  return node;
}

export function h(tag, props, ...children) {
  const node = document.createElement(tag);
  node.append(...present(children));
  for (const [key, value] of Object.entries(props ?? {})) {
    if (value == null || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2).toLowerCase(), value);
    else if (key === "class") node.className = value;
    else if (key === "style") for (const [name, style] of Object.entries(value)) node.style.setProperty(name, style);
    else if (key in node && !["list", "form"].includes(key)) node[key] = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  return node;
}

export const store = {
  status: null,
  cows: [],
  models: [],
  job: null,
  // The server is off or out of reach: the app runs on kept copies (see sw.js).
  offline: false,
  listeners: new Set(),
  subscribe(listener) {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  },
  emit() {
    for (const listener of [...this.listeners]) listener(this);
  },
};

export async function refresh(...keys) {
  const values = await Promise.all(keys.map((key) => api(`/${key}`)));
  keys.forEach((key, index) => { store[key] = values[index]; });
  store.emit();
}

let jobSource;
export function watchJob(job) {
  store.job = job;
  store.emit();
  jobSource?.close();
  jobSource = null;
  if (!job || !ACTIVE.includes(job.status)) return;
  jobSource = new EventSource(`/api/training/${job.id}/events`);
  jobSource.onmessage = (message) => {
    store.job = JSON.parse(message.data);
    store.emit();
    if (!ACTIVE.includes(store.job.status)) {
      jobSource.close();
      jobSource = null;
      refresh("models", "status").catch(() => {});
    }
  };
}

export function toast(message, kind = "info") {
  const item = h("div", { class: `toast ${kind}` }, message);
  document.getElementById("toasts").append(item);
  requestAnimationFrame(() => item.classList.add("shown"));
  setTimeout(() => {
    item.classList.remove("shown");
    setTimeout(() => item.remove(), 300);
  }, kind === "error" ? 6000 : 3200);
}

export function button(label, onClick, kind = "primary", extra = {}) {
  return h("button", { type: "button", class: `button ${kind}`, onClick, ...extra }, label);
}

export async function busy(element, task, label) {
  const original = [...element.childNodes];
  element.disabled = true;
  element.setAttribute("aria-busy", "true");
  put(element, waitingMark(), label ?? original);
  try {
    return await task();
  } catch (error) {
    toast(error.message, "error");
  } finally {
    element.disabled = false;
    element.removeAttribute("aria-busy");
    put(element, original);
  }
}

export function segmented(options, value, onChange) {
  const control = h("div", { class: "segmented", role: "radiogroup" });
  const render = (selected) => {
    put(control, ...options.map((option) => h("button", {
      type: "button",
      role: "radio",
      "aria-checked": String(option.value === selected),
      class: option.value === selected ? "active" : "",
      onClick: () => { render(option.value); onChange(option.value); },
    }, option.label)));
  };
  render(value);
  return control;
}

export function slider({ label, help, min, max, step, value, format = String, onInput }) {
  const output = h("output", {}, format(value));
  const input = h("input", {
    type: "range", min, max, step, value,
    onInput: () => { output.textContent = format(Number(input.value)); onInput(Number(input.value)); },
  });
  return h("label", { class: "field" }, h("span", { class: "field-label" }, label, help && tip(help), output), input);
}

export function field(label, control, hint, help) {
  return h("label", { class: "field" }, h("span", { class: "field-label" }, label, help && tip(help)), control,
    hint && h("span", { class: "hint" }, hint));
}

// A "?" badge that reveals an explanation on hover, keyboard focus or tap. Positioned in viewport
// coordinates so it never gets clipped by cards or pushed off-screen.
export function tip(...content) {
  const body = h("span", { class: "tip-body", role: "tooltip" }, content);
  let touched = false;
  const icon = h("span", {
    class: "tip", tabIndex: 0, role: "button", "aria-label": "Aide",
    onPointerdown: (event) => { touched = event.pointerType !== "mouse"; },
    onClick: (event) => {
      event.preventDefault();
      event.stopPropagation();
      if (touched) (body.classList.contains("shown") ? hide : show)();
    },
  }, "?", body);
  const place = () => {
    const anchor = icon.getBoundingClientRect();
    const width = Math.min(320, window.innerWidth - 24);
    body.style.width = `${width}px`;
    body.style.left = `${Math.min(Math.max(12, anchor.left + anchor.width / 2 - width / 2), window.innerWidth - width - 12)}px`;
    const height = body.offsetHeight;
    const above = anchor.top - 8 - height;
    body.style.top = `${anchor.bottom + 8 + height > window.innerHeight - 12 && above > 12 ? above : anchor.bottom + 8}px`;
  };
  const outside = (event) => { if (!icon.contains(event.target)) hide(); };
  const hide = () => {
    body.classList.remove("shown");
    window.removeEventListener("scroll", place, true);
    document.removeEventListener("pointerdown", outside, true);
  };
  const show = () => {
    body.classList.add("shown");
    place();
    window.addEventListener("scroll", place, { capture: true, passive: true });
    document.addEventListener("pointerdown", outside, true);
  };
  icon.addEventListener("pointerenter", (event) => { if (event.pointerType === "mouse") show(); });
  icon.addEventListener("pointerleave", (event) => { if (event.pointerType === "mouse" && document.activeElement !== icon) hide(); });
  icon.addEventListener("focus", () => { if (icon.matches(":focus-visible")) show(); });
  icon.addEventListener("blur", hide);
  return icon;
}

export function hero(title, lead, ...actions) {
  return h("header", { class: "hero" },
    h("div", {}, h("h1", {}, title), lead && h("p", { class: "lead" }, lead)),
    actions.length ? h("div", { class: "hero-actions" }, actions) : null);
}

export function empty(title, text, ...actions) {
  return h("div", { class: "empty" }, h("h3", {}, title), h("p", {}, text), h("div", { class: "row" }, actions));
}

function waitingMark() {
  return h("span", { class: "waiting-mark", "aria-hidden": "true" }, "\u{1F42E}");
}

export function waiting(label) {
  return h("span", { class: "waiting" }, waitingMark(), h("span", {}, label));
}

export function progress(value, label, active = true) {
  return h("div", { class: "progress-block" },
    label && h("div", { class: "progress-label" }, active ? waiting(label) : label),
    h("div", { class: "progress" }, h("span", { style: { width: `${Math.round(value * 100)}%` } })));
}

export const percent = (value) => (value == null ? "—" : `${Math.round(value * 100)}%`);
export const score = (value) => (value == null ? "—" : value.toFixed(3));
export const photoUrl = (id, thumbnail = true) => `/api/photos/${id}/image${thumbnail ? "?thumbnail=true" : ""}`;
export const cowColor = (id, alpha = 1) => `hsl(${(id * 137.508) % 360} 62% 52% / ${alpha})`;
export const date = (value) => new Date(value).toLocaleDateString("fr-FR", { day: "numeric", month: "short", year: "numeric" });

export function dropTarget(element, onFiles) {
  let depth = 0;
  element.addEventListener("dragenter", (event) => { event.preventDefault(); depth += 1; element.classList.add("dragging"); });
  element.addEventListener("dragover", (event) => event.preventDefault());
  element.addEventListener("dragleave", () => { depth -= 1; if (depth <= 0) { depth = 0; element.classList.remove("dragging"); } });
  element.addEventListener("drop", (event) => {
    event.preventDefault();
    depth = 0;
    element.classList.remove("dragging");
    const files = [...event.dataTransfer.files].filter((file) => MEDIA_PATTERN.test(file.name));
    if (files.length) onFiles(files);
    else toast("Déposez des photos JPG, PNG, WEBP, BMP ou des vidéos MP4, MOV, M4V, AVI.", "error");
  });
}

export function filePicker({ multiple = false, directory = false, onFiles }) {
  const input = h("input", { type: "file", accept: directory ? null : MEDIA_ACCEPT, multiple, hidden: true });
  if (directory) input.setAttribute("webkitdirectory", "");
  input.addEventListener("change", () => {
    const files = [...input.files];
    input.value = "";
    if (files.length) onFiles(files);
  });
  return input;
}
