import { ACTIVE, TOUCH, h, localTools, refresh, store, watchJob, put } from "./core.js";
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

function route() {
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
  window.scrollTo({ top: 0 });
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
    put(banner, h("span", {}, `Serveur éteint ou hors de portée. Dans Identifier, les photos et le mode En direct peuvent toujours reconnaître les vaches sur ${TOUCH ? "ce téléphone" : "cet appareil"} avec le troupeau enregistré.${waiting} `),
      h("a", { href: "/offline" }, "Démarrer le serveur"));
  } else if (store.outbox) {
    put(banner, h("span", {}, waiting.trim()));
  }
}

// Answers given while the server was out of reach leave as soon as it answers again.
let wasOffline = store.offline;
store.subscribe(() => {
  if (wasOffline && !store.offline) flush();
  wasOffline = store.offline;
});
window.addEventListener("online", () => flush());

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
route();
if (globalThis.indexedDB) count();
refresh("status").then(() => {
  if (localTools() && store.status.training) watchJob(store.status.training);
  if (!store.offline) flush();
}).catch(() => {});

// Shows the offline page (with its start button) instead of the browser's error when the server is off, and keeps
// the app itself, the herd lists and the on-device runtime so that identification works without the server.
navigator.serviceWorker?.register("/sw.js").catch(() => {});

// The server switches itself off after 30 idle minutes. Back from a long break, a server that no longer
// answers reloads the page, which the service worker turns into the offline page.
let hiddenAt = 0;
document.addEventListener("visibilitychange", async () => {
  if (document.hidden) {
    hiddenAt = Date.now();
    return;
  }
  if (!hiddenAt || Date.now() - hiddenAt < 5 * 60_000) return;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8000);
  try {
    await fetch("/manifest.json", { cache: "no-store", signal: controller.signal });
  } catch {
    location.reload();
  } finally {
    clearTimeout(timer);
  }
});
