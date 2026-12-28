import { ACTIVE, TOUCH, h, localTools, refresh, store, watchJob, put } from "./core.js";
import barnView from "./barn.js";
import herdView from "./herd.js";
import identifyView from "./identify.js";
import modelsView from "./models.js";
import trainView from "./train.js";

const VIEWS = { barn: barnView, identify: identifyView, herd: herdView, models: modelsView, train: trainView };
const LOCAL_VIEWS = new Set(["models", "train"]);
const DEFAULT_VIEW = TOUCH ? "barn" : "identify";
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
  const key = Object.hasOwn(VIEWS, name) && (!LOCAL_VIEWS.has(name) || showLocalTools) ? name : DEFAULT_VIEW;
  cleanup?.();
  const page = h("div", { class: key === "barn" ? "page barn-root" : "page" });
  put(view, page);
  cleanup = VIEWS[key](page, param && (key === name || name === "live") ? decodeURIComponent(param) : undefined,
    name === "live" ? "live" : undefined);
  for (const tab of document.querySelectorAll("[data-tab]")) {
    const current = tab.dataset.tab === key;
    tab.classList.toggle("active", current);
    if (current) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  document.body.classList.toggle("on-barn", key === "barn");
  window.scrollTo({ top: 0 });
}

function renderStatus() {
  const job = store.job;
  const running = showLocalTools && job && ACTIVE.includes(job.status);
  navStatus.hidden = !running;
  put(navStatus, running ? h("a", { class: "pill running", href: "#/train" }, h("i"),
    `Entraînement ${job.steps ? Math.round((job.step / job.steps) * 100) : 0}%`) : null);
}

function renderOffline() {
  banner.hidden = !store.offline;
  if (store.offline) {
    put(banner, h("span", {}, `Serveur éteint ou hors de portée. L’Étable et l’analyse photo peuvent toujours reconnaître les vaches sur ${TOUCH ? "ce téléphone" : "cet appareil"} avec le troupeau enregistré. `),
      h("a", { href: "/offline" }, "Démarrer le serveur"));
  }
}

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
refresh("status").then(() => { if (localTools() && store.status.training) watchJob(store.status.training); }).catch(() => {});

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
