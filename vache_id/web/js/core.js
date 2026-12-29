export const ACTIVE = ["queued", "running"];
export const FALLBACK_THRESHOLD = 0.6;
// Lead the best cow needs over the runner-up: on the herd, every wrong top answer led by 0.036 or less.
export const DEFAULT_MARGIN = 0.05;
// Phones and tablets: no drag and drop, no hover.
export const TOUCH = matchMedia("(hover: none) and (pointer: coarse)").matches;
// "image/*" matters on iPhone: Safari then hands over the original clips (re-encoded at full resolution) instead of
// 360×480 copies, and photos as HEIC, which media() turns into JPEG.
export const MEDIA_ACCEPT = "image/*,video/*,.jpg,.jpeg,.png,.webp,.bmp,.heic,.heif,.mp4,.mov,.m4v,.avi";
export const MEDIA_PATTERN = /\.(jpe?g|png|webp|bmp|mp4|mov|m4v|avi)$/i;
const HEIC = /\.(heic|heif)$/i;
// Most iPhones' canvases stop at 16.7 million pixels; larger photos are scaled down to fit.
const CANVAS_PIXELS = 16_000_000;
const NETWORK_LOST = "La connexion au serveur a été coupée (réseau perdu, écran verrouillé ou Safari mis en arrière-plan).";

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
  }).catch(() => { throw Object.assign(new Error("Le serveur ne répond pas. Réessayez quand il sera de nouveau joignable."), { network: true }); });
  if (!response.ok) throw Object.assign(new Error(await failure(response)), { status: response.status });
  // sw.js answers with the latest kept copy, so flagged, when the server is off or out of reach.
  const offline = response.headers.has("X-Vache-Id-Offline");
  if (offline !== store.offline) {
    store.offline = offline;
    store.emit();
  }
  return response.status === 204 ? null : response.json();
}

// "known" when the best cow clears both the threshold and the margin over the runner-up and, given the side of her
// that was seen (`view`, "head" or "flank"), has herd photos of that side: a head is only named from heads.
// Mirrored by vache_id/census.py decide(), which settles the cows of a herd census: keep them in sync.
export function decide(matches, threshold, margin, view) {
  const [best, second] = matches;
  if (!best || best.score < threshold) return "unknown";
  if (second && best.score - second.score < margin) return "unsure";
  return view && best.views?.length && !best.views.includes(view) ? "unsure" : "known";
}

// What her coat (`outcome` of decide() and its `best` cow) and her ear tag (`tag`, the cow it names) say together:
// "tag" or "known" with the cow, "disagree" when each names another cow, else no cow. Same rule as census.py identify().
export function identify(outcome, best, tag) {
  const coat = outcome === "known" ? best : null;
  if (tag != null) return coat != null && coat !== tag ? { how: "disagree", id: null } : { how: "tag", id: tag };
  return coat != null ? { how: "known", id: coat } : { how: null, id: null };
}

export const VIEW_NAMES = { head: "de face", flank: "de côté" };
// A short buzz when a cow is named, a long one when her milk must stay out of the tank (where the phone can buzz:
// Safari on iPhone cannot).
export const buzz = (alert) => navigator.vibrate?.(alert ? [220, 90, 220, 90, 220] : 40);

export const cowLabel = (cow) => cow.label ?? cow.name;
export const isCowNumber = (value) => /^[0-9]{1,80}$/.test(value);

function cachedCow(cow) {
  if (Object.hasOwn(cow, "number")) return cow;
  // A phone can still have a pre-migration herd list in its offline cache.
  const number = !cow.unnamed && isCowNumber(cow.name) ? cow.name : null;
  const name = !cow.unnamed && number === null ? cow.name : null;
  return { ...cow, number, name, unnamed: number === null,
    label: `${number ?? `Sans numéro #${cow.id}`}${name ? ` · ${name}` : ""}` };
}

export function cowNumberInput(props) {
  return h("input", { inputMode: "numeric", pattern: "[0-9]+", maxLength: 80, placeholder: "N° de boucle", ...props });
}

// Merge records with the same tag only after the operator confirms they are the same cow.
export async function numberCow(cow, number) {
  try {
    return await api(`/cows/${cow.id}`, { method: "PATCH", body: { number } });
  } catch (error) {
    if (error.status !== 409) throw error;
    if (!confirm(`Le numéro « ${number} » est déjà attribué. Est-ce la même vache ?\n\nOK réunit la fiche de ${cowLabel(cow)} avec celle de « ${number} ».`)) return null;
    return api(`/cows/${cow.id}`, { method: "PATCH", body: { number, merge: true } });
  }
}

// Streamed NDJSON events of a POST. With onUpload, the upload is followed (onUpload(fraction sent)): it goes over
// XMLHttpRequest, as fetch cannot tell. Errors from a lost connection carry `network: true`.
export async function* ndjson(path, form, { onUpload } = {}) {
  const chunks = onUpload ? xhrText(`/api${path}`, form, onUpload) : fetchText(`/api${path}`, form);
  let pending = "";
  for await (const value of chunks) {
    const lines = (pending + value).split("\n");
    pending = lines.pop();
    for (const line of lines) {
      if (!line) continue;
      const event = JSON.parse(line);
      if (event.type === "error") throw new Error(event.message);
      yield event;
    }
  }
}

const lost = () => Object.assign(new Error(NETWORK_LOST), { network: true });

async function* fetchText(url, form) {
  let response;
  try {
    response = await fetch(url, { method: "POST", body: form });
  } catch {
    throw lost();
  }
  if (!response.ok) throw Object.assign(new Error(await failure(response)), { status: response.status });
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  try {
    for (;;) {
      let next;
      try {
        next = await reader.read();
      } catch {
        throw lost();
      }
      if (next.done) break;
      yield next.value;
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

async function* xhrText(url, form, onUpload) {
  const xhr = new XMLHttpRequest();
  const queue = [];
  let seen = 0;
  let ended = false;
  let wake = null;
  const notify = () => { wake?.(); wake = null; };
  const take = () => {
    if (xhr.status !== 200 || xhr.responseText.length <= seen) return;
    queue.push(xhr.responseText.slice(seen));
    seen = xhr.responseText.length;
  };
  xhr.open("POST", url);
  xhr.upload.addEventListener("progress", (event) => { if (event.lengthComputable) onUpload(event.loaded / event.total); });
  xhr.upload.addEventListener("load", () => onUpload(1));
  xhr.addEventListener("progress", () => { take(); notify(); });
  xhr.addEventListener("loadend", () => { take(); ended = true; notify(); });
  xhr.send(form);
  try {
    for (;;) {
      if (queue.length) yield queue.shift();
      else if (ended) break;
      else await new Promise((resolve) => { wake = resolve; });
    }
    if (!xhr.status) throw lost();
    if (xhr.status !== 200) {
      const response = new Response(xhr.responseText, { status: xhr.status, statusText: xhr.statusText,
        headers: { "Content-Type": xhr.getResponseHeader("Content-Type") ?? "text/plain" } });
      throw Object.assign(new Error(await failure(response)), { status: xhr.status });
    }
  } finally {
    if (!ended) xhr.abort();
  }
}

// Keeps the screen on (when the browser allows it) until the returned function is called: a phone that locks
// suspends the page and cuts its uploads. The lock is lost whenever the page is hidden, so it is taken again.
export function keepAwake() {
  let lock = null;
  let held = true;
  const take = async () => {
    if (!held || lock || document.visibilityState !== "visible" || !navigator.wakeLock) return;
    const taken = await navigator.wakeLock.request("screen").catch(() => null);
    if (!held) return taken?.release().catch(() => {});
    lock = taken;
    lock?.addEventListener("release", () => { lock = null; });
  };
  document.addEventListener("visibilitychange", take);
  take();
  return () => {
    held = false;
    document.removeEventListener("visibilitychange", take);
    lock?.release().catch(() => {});
    lock = null;
  };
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
  modelOptions: [],
  job: null,
  // The server is off or out of reach: the app runs on kept copies (see sw.js).
  offline: false,
  // Answers kept on the phone until the server is back (see outbox.js).
  outbox: 0,
  // Whether the server itself gave `cows` since the app opened; until then they are the kept copy (see hydrate).
  confirmed: false,
  listeners: new Set(),
  subscribe(listener) {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  },
  emit() {
    for (const listener of [...this.listeners]) listener(this);
  },
};

export const localTools = () => store.status?.local_tools === true && !store.offline;

const pathOf = (key) => (key === "modelOptions" ? "/model-options" : `/${key}`);
export const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// Unchanged data keeps its identity, so that views only draw again what changed.
function keep(key, value) {
  const next = key === "cows" ? value.map(cachedCow) : value;
  if (!same(store[key], next)) store[key] = next;
}

export async function refresh(...keys) {
  const values = await Promise.all(keys.map((key) => api(pathOf(key))));
  keys.forEach((key, index) => keep(key, values[index]));
  if (keys.includes("cows") && !store.offline) store.confirmed = true;
  store.emit();
}

// The latest answer to a GET that sw.js keeps for offline use, read without waiting for the server; null when none.
export async function kept(path) {
  try {
    const hit = await (await caches.open("vache-id-offline")).match(`/api${path}`);
    return hit ? await hit.json() : null;
  } catch {
    return null;
  }
}

// Fill the store with the kept copies, so the app opens on the herd instead of a waiting message. Each view then
// asks the server as usual.
export async function hydrate() {
  await Promise.all(["status", "cows", "modelOptions"].map(async (key) => {
    const value = await kept(pathOf(key));
    if (value) keep(key, value);
  }));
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

// `action`, { label, run }, adds a button and leaves the message up long enough to use it.
export function toast(message, kind = "info", action = null) {
  const item = h("div", { class: `toast ${kind}` }, message, action && button(action.label, action.run, "plain small"));
  document.getElementById("toasts").append(item);
  requestAnimationFrame(() => item.classList.add("shown"));
  setTimeout(() => {
    item.classList.remove("shown");
    setTimeout(() => item.remove(), 300);
  }, action ? 15000 : kind === "error" ? 6000 : 3200);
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

// Controls show up once they can be used instead of waiting grayed out, and slide in when they do.
export function reveal(element, shown) {
  if (shown && element.hidden) element.classList.add("appear");
  element.hidden = !shown;
  return element;
}

// reveal() kept in step with the fields `ready` reads. Call the returned check after setting a field from code.
export function revealWhen(element, ready, ...fields) {
  const check = () => reveal(element, ready());
  // Some pickers (dates on iOS) only report on "change".
  for (const source of fields) for (const type of ["input", "change"]) source.addEventListener(type, check);
  check();
  return check;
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
// A herd photo's thumbnail, or a dash when there is none (or, offline, when it was never shown before).
export function thumb(photoId, blank = "herd-thumb") {
  const none = () => h("span", { class: blank, "aria-hidden": "true" }, "—");
  return photoId ? h("img", { src: photoUrl(photoId), alt: "", loading: "lazy", decoding: "async",
    onError: (event) => event.target.replaceWith(none()) }) : none();
}
export const cowColor = (id, alpha = 1) => `hsl(${(id * 137.508) % 360} 62% 52% / ${alpha})`;
export const date = (value) => new Date(value).toLocaleDateString("fr-FR", { day: "numeric", month: "short", year: "numeric" });

export function dropTarget(element, onFiles) {
  let depth = 0;
  element.addEventListener("dragenter", (event) => { event.preventDefault(); depth += 1; element.classList.add("dragging"); });
  element.addEventListener("dragover", (event) => event.preventDefault());
  element.addEventListener("dragleave", () => { depth -= 1; if (depth <= 0) { depth = 0; element.classList.remove("dragging"); } });
  element.addEventListener("drop", async (event) => {
    event.preventDefault();
    depth = 0;
    element.classList.remove("dragging");
    const files = await media([...event.dataTransfer.files]);
    if (files.length) onFiles(files);
  });
}

// The day on this device's calendar, as YYYY-MM-DD.
export function localDay(time = Date.now()) {
  const day = new Date(time);
  return [day.getFullYear(), String(day.getMonth() + 1).padStart(2, "0"), String(day.getDate()).padStart(2, "0")].join("-");
}

const EXIF_BYTES = 1024 * 1024;
const shotDays = new WeakMap();
// Remember the day a file was shot when the file itself does not say it (a camera frame, a converted photo).
export function stampDay(file, day) {
  if (day) shotDays.set(file, day);
  return file;
}

// The day in a photo's EXIF, written near its start as "2026:12:28 10:00:00"; the earliest one, since an
// edited photo also carries the day it was edited.
async function exifDay(file) {
  try {
    const text = new TextDecoder("latin1").decode(await file.slice(0, EXIF_BYTES).arrayBuffer());
    const days = [...text.matchAll(/((?:19|20)\d\d):([01]\d):([0-3]\d) [0-2]\d:[0-5]\d:[0-5]\d/g)]
      .map(([, year, month, day]) => `${year}-${month}-${day}`).sort();
    return days[0] ?? null;
  } catch {
    return null;
  }
}

// When a file was taken, for the server (media.capture_day, which reads the file's own metadata first): a day this
// device is sure of, or "~" and the file's date, an estimate.
export async function dayOf(file) {
  const sure = shotDays.get(file) ?? (/^video\//.test(file.type) || /\.(mp4|mov|m4v|avi)$/i.test(file.name) ? null : await exifDay(file));
  return sure ?? `~${localDay(file.lastModified)}`;
}

// A HEIC photo (iPhone) as a JPEG, through the browser's own decoder (Safari has one; others refuse).
async function jpeg(file) {
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const scale = Math.min(1, Math.sqrt(CANVAS_PIXELS / (image.naturalWidth * image.naturalHeight)));
    const canvas = h("canvas", { width: Math.round(image.naturalWidth * scale), height: Math.round(image.naturalHeight * scale) });
    canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
    if (!blob) throw new Error("conversion impossible");
    // The canvas drops the photo's metadata: keep its day aside.
    return stampDay(new File([blob], file.name.replace(HEIC, ".jpg"), { type: "image/jpeg", lastModified: file.lastModified }),
      await exifDay(file));
  } finally {
    URL.revokeObjectURL(url);
  }
}

// The chosen files the app can send: HEIC photos become JPEG, other types are left out (and reported).
export async function media(files) {
  const kept = [];
  const refused = [];
  for (const file of files) {
    if (MEDIA_PATTERN.test(file.name)) kept.push(file);
    else if (HEIC.test(file.name) || /^image\/hei[cf]/.test(file.type)) {
      try {
        kept.push(await jpeg(file));
      } catch {
        refused.push(file.name);
      }
    } else refused.push(file.name);
  }
  if (refused.length) {
    toast(`${refused.length === 1 ? `${refused[0]} ignoré` : `${refused.length} fichiers ignorés`} : illisible ou format non pris en charge (photos JPG, PNG, WEBP, BMP, HEIC ; vidéos MP4, MOV, M4V, AVI).`, "error");
  }
  return kept;
}

export function filePicker({ multiple = false, onFiles }) {
  const input = h("input", { type: "file", accept: MEDIA_ACCEPT, multiple, hidden: true });
  input.addEventListener("change", async () => {
    const chosen = [...input.files];
    input.value = "";
    const files = await media(chosen);
    if (files.length) onFiles(files);
  });
  return input;
}
