import { ACTIVE, h, refresh, store, watchJob, put } from "./core.js";
import herdView from "./herd.js";
import liveView from "./live.js";
import modelsView from "./models.js";
import testView from "./test.js";
import trainView from "./train.js";

const VIEWS = { test: testView, live: liveView, herd: herdView, models: modelsView, train: trainView };
const view = document.getElementById("view");
let cleanup;

function route() {
  const [name, param] = location.hash.replace(/^#\/?/, "").split("/");
  const key = name in VIEWS ? name : "test";
  cleanup?.();
  const page = h("div", { class: "page" });
  put(view, page);
  cleanup = VIEWS[key](page, param ? decodeURIComponent(param) : undefined);
  for (const tab of document.querySelectorAll("[data-tab]")) {
    tab.classList.toggle("active", tab.dataset.tab === key);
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

store.subscribe(renderStatus);
window.addEventListener("hashchange", route);
route();
refresh("status").then(() => { if (store.status.training) watchJob(store.status.training); }).catch(() => {});
