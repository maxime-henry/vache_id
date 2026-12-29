import { ACTIVE, TOUCH, h, hydrate, localTools, refresh, store, toast, watchJob, put } from "./core.js";
import herdView from "./herd.js";
import identifyView from "./identify.js";
import modelsView from "./models.js";
import { count, flush } from "./outbox.js";
import trainView from "./train.js";

const VIEWS = { identify: identifyView, herd: herdView, models: modelsView, train: trainView };
const LOCAL_VIEWS = new Set(["models", "train"]);
const localTabs = document.querySelectorAll('[data-tab="models"], [data-tab="train"]');
const view = document.getElementById("view");
const navStatus = document.getElementById("nav-status");
const banner = h("div", { class: "offline-banner", role: "status", hidden: true });
view.before(banner);
let cleanup;
let showLocalTools = false;
const routeParts = () => location.hash.replace(/^#\/?/, "").split("/");
// How often a server that stopped answering is asked again (sw.js answers from its copies for 30 s after a failure).
const RETRY_MS = 35_000;
// Where the herd list was scrolled to when one of its cows was opened: coming back finds the same place.
let shown = null;
let listScroll = 0;
history.scrollRestoration = "manual";

function route() {
  const target = location.hash;
  const intoCow = /^#\/herd\/?$/.test(shown) && /^#\/herd\/./.test(target);
  const backToList = /^#\/herd\/./.test(shown) && /^#\/herd\/?$/.test(target);
  if (intoCow) listScroll = window.scrollY;
  shown = target;
  const [name, param] = routeParts();
  const key = Object.hasOwn(VIEWS, name) && (!LOCAL_VIEWS.has(name) || showLocalTools) ? name : "identify";
  cleanup?.();
  const page = h("div", { class: "page" });
  put(view, page);
  cleanup = VIEWS[key](page, param && (key === name || name === "live") ? decodeURIComponent(param) : undefined,
    name === "live" ? "live" : undefined);
  for (const tab of document.querySelectorAll("[data-tab]")) {
    const current = tab.dataset.tab === key;
    tab.classList.toggle("active", current);
    if (current) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  window.scrollTo({ top: backToList ? listScroll : 0 });
}

// The tab already open goes back to the top of its page.
for (const tab of document.querySelectorAll("[data-tab]")) {
  tab.addEventListener("click", () => { if (tab.getAttribute("href") === location.hash) window.scrollTo({ top: 0, behavior: "smooth" }); });
}

function renderStatus() {
  const job = store.job;
  const running = showLocalTools && job && ACTIVE.includes(job.status);
  const suggested = showLocalTools && !running && store.status?.retraining?.ready;
  navStatus.hidden = !running && !suggested;
  put(navStatus, running ? h("a", { class: "pill running", href: "#/train" }, h("i"),
    `Entraînement ${job.steps ? Math.round((job.step / job.steps) * 100) : 0}%`)
    : suggested ? h("a", { class: "pill suggested", href: "#/train" }, "Réentraînement conseillé") : null);
}

function renderOffline() {
  banner.hidden = !store.offline && !store.outbox;
  const waiting = store.outbox ? ` ${store.outbox === 1 ? "1 réponse attend" : `${store.outbox} réponses attendent`} sur ${TOUCH ? "ce téléphone" : "cet appareil"} d'être ${store.outbox === 1 ? "envoyée" : "envoyées"} au serveur.` : "";
  if (store.offline) {
    put(banner, h("span", {}, h("strong", {}, "Hors ligne. "), `Troupeau et consignes de lait : dernière copie enregistrée.${waiting} `),
      h("a", { href: "/offline" }, "Démarrer le serveur"));
  } else if (store.outbox) {
    put(banner, h("span", {}, waiting.trim()));
  }
}

// Answers given while the server was out of reach leave as soon as it answers again.
let wasOffline = store.offline;
store.subscribe(() => {
  const back = wasOffline && !store.offline;
  wasOffline = store.offline;
  if (!back) return;
  flush();
  refresh("cows", "modelOptions").catch(() => {});
});
const retry = () => { if (store.offline && !document.hidden) refresh("status").catch(() => {}); };
setInterval(retry, RETRY_MS);
window.addEventListener("online", () => { retry(); flush(); });

store.subscribe(() => {
  const available = localTools();
  if (available === showLocalTools) return;
  showLocalTools = available;
  for (const tab of localTabs) tab.hidden = !available;
  if (LOCAL_VIEWS.has(routeParts()[0])) route();
});
store.subscribe(renderStatus);
store.subscribe(renderOffline);
window.addEventListener("hashchange", route);
// The herd as last seen comes first, then the server's answer (each view asks for what it shows).
await hydrate();
store.emit();
route();
if (globalThis.indexedDB) count();
refresh("status").then(() => {
  if (localTools() && store.status.training) watchJob(store.status.training);
  if (!store.offline) flush();
}).catch(() => {});

// Shows the offline page (with its start button) instead of the browser's error when the server is off, and keeps
// the app itself, the herd lists and the on-device runtime so that identification works without the server.
navigator.serviceWorker?.register("/sw.js").catch(() => {});
navigator.serviceWorker?.addEventListener("message", (event) => {
  if (event.data === "updated") toast("Nouvelle version disponible.", "info", { label: "Actualiser", run: () => location.reload() });
});
// Asks the phone not to clear the kept herd and models when it runs short of space (granted to installed apps).
if (TOUCH) navigator.storage?.persist?.().catch(() => {});

// The server switches itself off after 30 idle minutes, and the herd may have changed on another device: back from a
// long break, ask again. Without an answer the app goes on with its kept copies and says so.
let hiddenAt = 0;
document.addEventListener("visibilitychange", () => {
  if (document.hidden) hiddenAt = Date.now();
  else if (hiddenAt && Date.now() - hiddenAt >= 5 * 60_000) refresh("status", "cows").catch(() => {});
});
