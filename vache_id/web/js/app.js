import { ACTIVE, TOUCH, h, refresh, store, watchJob, put } from "./core.js";
import herdView from "./herd.js";
import identifyView from "./identify.js";
import modelsView from "./models.js";
import trainView from "./train.js";

const VIEWS = { identify: identifyView, herd: herdView, models: modelsView, train: trainView };
const view = document.getElementById("view");
const banner = h("div", { class: "offline-banner", role: "status", hidden: true });
view.before(banner);
let cleanup;

function route() {
  const [name, param] = location.hash.replace(/^#\/?/, "").split("/");
  const key = Object.hasOwn(VIEWS, name) ? name : "identify";
  cleanup?.();
  const page = h("div", { class: "page" });
  put(view, page);
  cleanup = VIEWS[key](page, param ? decodeURIComponent(param) : undefined, name === "live" ? "live" : undefined);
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
  const running = job && ACTIVE.includes(job.status);
  put(document.getElementById("nav-status"), 
    running
      ? h("a", { class: "pill running", href: "#/train" }, h("i"),
        `Entraînement ${job.steps ? Math.round((job.step / job.steps) * 100) : 0}%`)
      : null,
    store.status ? h("span", { class: "pill quiet", title: "Matériel sur lequel tournent les modèles (CPU ou GPU)" }, store.status.device.toUpperCase()) : null,
  );
}

function renderOffline() {
  banner.hidden = !store.offline;
  if (store.offline) {
    put(banner, h("span", {}, `Serveur éteint ou hors de portée. Dans Identifier, les photos et le mode En direct peuvent toujours reconnaître les vaches sur ${TOUCH ? "ce téléphone" : "cet appareil"} avec le troupeau enregistré. `),
      h("a", { href: "/offline" }, "Démarrer le serveur"));
  }
}

store.subscribe(renderStatus);
store.subscribe(renderOffline);
window.addEventListener("hashchange", route);
route();
refresh("status").then(() => { if (store.status.training) watchJob(store.status.training); }).catch(() => {});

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
