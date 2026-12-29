import {
  TOUCH, api, busy, button, cowLabel, cowNumberInput, date, dayOf, dropTarget, empty, field, filePicker, h, hero,
  keepAwake, kept, localDay, localTools, ndjson, numberCow, photoUrl,
  progress, refresh, reveal, revealWhen, same, score, store, thumb, tip, toast, put, waiting } from "./core.js";
import { activeMilkExclusions, cowProfileEditor, milkStatus, profileDate } from "./cow-profile.js";
import { openPhoto } from "./lightbox.js";
import { cowQuestion } from "./question.js";

const UPLOAD_CHUNK = 8;
// A cow with fewer photos is flagged by the herd check: one side, the other side and the head at least.
const HEALTHY_PHOTOS = 3;
// What a cow's herd photos still lack (Library._cow "missions"), most useful first.
const MISSIONS = {
  none: ["Aucune photo", "Elle ne peut pas être reconnue : filmez-la de côté et de face."],
  few: ["Peu de photos", "Filmez-la quelques secondes, de côté et de face."],
  one_day: ["Un seul jour", "Toutes ses photos datent du même jour : filmez-la un autre jour, sous une autre lumière."],
  no_flank: ["Jamais de côté", "Aucune vue de son flanc : filmez-la de côté, entière."],
  no_head: ["Jamais de face", "Aucune vue de sa tête : filmez-la de face, au cornadis par exemple."],
  no_left: ["Flanc gauche manquant", "Seul son flanc droit est connu : filmez son côté gauche, entier."],
  no_right: ["Flanc droit manquant", "Seul son flanc gauche est connu : filmez son côté droit, entier."],
  side_unknown: ["Côté à préciser", "Sur ses photos de côté, dites vers où pointe sa tête : on saura quel flanc filmer."],
  low_res: ["Basse résolution", "Ses photos sont petites ou lointaines : filmez-la de plus près, en pleine résolution."],
  set_aside: ["Photos à vérifier", "Des photos ne lui ressemblent pas et ont été mises de côté : gardez-les ou déplacez-les."],
};
const MISSION_ORDER = Object.keys(MISSIONS);
const SHOWN_MISSIONS = 6;
// Wide enough for the herd's side column (styles.css .herd-layout): its sections then start open.
const WIDE = matchMedia("(min-width: 1000px)");
// The latest herd census, kept while moving between the herd and its cows so its report stays visible, and the
// herd list currently shown, which the running census keeps up to date.
let lastCensus = null;
let censusView = null;
let herdQuery = "";
let herdFilter = "all";
// Photos the latest herd check found out of place in their cow (photo id → that check's suspect entry), marked on
// the cow page where they can be moved or removed.
const suspicious = new Map();

const plural = (count, one, many) => `${count} ${count === 1 ? one : many}`;
const isClip = (file) => /\.(mp4|mov|m4v|avi)$/i.test(file.name);
const searchKey = (value) => value.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().trim().replace(/\s+/g, " ");
const ORIGINS = { manual: "ajoutée à la main", census: "recensement", confirmed: "confirmée", tag: "boucle lue" };
// When a photo was taken, which flank it shows and how it joined (the file name, often an iPhone's temporary one, is left to the tooltip).
const SIDES = { left: "flanc gauche", right: "flanc droit" };
const shotOn = ({ captured_on: day, captured_known: known }) => `${profileDate(day)}${known ? "" : " (date estimée)"}`;
const photoCaption = (photo) => [photo.captured_on ? shotOn(photo) : date(photo.created_at), SIDES[photo.side], ORIGINS[photo.origin]]
  .filter(Boolean).join(" · ");

// Which flank a side view shows, in one tap: her head points to the left of the picture when it is her left flank.
// Tapping the chosen side again clears it. `save(side)` stores it.
function sidePicker(item, save) {
  const root = h("div", { class: "side-pick", role: "group", "aria-label": "Vers où pointe sa tête ?" });
  const render = () => put(root, [["left", "← Tête"], ["right", "Tête →"]].map(([side, label]) => h("button", {
    type: "button", "aria-pressed": String(item.side === side), title: `Sa tête pointe vers la ${side === "left" ? "gauche" : "droite"} : ${SIDES[side]}`,
    "aria-label": `Tête vers la ${side === "left" ? "gauche" : "droite"}, ${SIDES[side]}`,
    onClick: async () => {
      const before = item.side;
      item.side = before === side ? null : side;
      render();
      try {
        await save(item.side);
      } catch (error) {
        item.side = before;
        render();
        toast(error.message, "error");
      }
    },
  }, label)));
  render();
  return root;
}

// Photos go by batches; a clip goes alone, and the upload then the server tell how far it is (the server reads one
// image a second, each searched for the cow), reported to onProgress(files done, detail).
async function upload(cowId, files, onProgress) {
  const totals = { added: 0, duplicates: 0, failed: [] };
  const release = keepAwake();
  try {
    for (let start = 0; start < files.length;) {
      const batch = [files[start]];
      while (!isClip(batch[0]) && batch.length < UPLOAD_CHUNK && start + batch.length < files.length && !isClip(files[start + batch.length])) {
        batch.push(files[start + batch.length]);
      }
      const form = new FormData();
      for (const file of batch) {
        form.append("files", file);
        form.append("taken", await dayOf(file));
      }
      const onUpload = (sent) => {
        if (isClip(batch[0]) && sent < 1) onProgress(start, `Envoi de ${batch[0].name} · ${Math.round(sent * 100)} %`);
      };
      let result = null;
      for await (const event of ndjson(`/cows/${cowId}/media?stream=true`, form, { onUpload })) {
        if (event.type === "done") result = event;
        else if (isClip(batch[0])) onProgress(start, `${event.file} · ${plural(event.frames, "image lue", "images lues")}`);
      }
      if (!result) throw new Error("La connexion a été coupée avant la fin de l'ajout.");
      totals.added += result.added;
      totals.duplicates += result.duplicates;
      totals.failed.push(...result.files.filter((item) => item.error));
      start += batch.length;
      onProgress(start);
    }
  } finally {
    release();
  }
  return totals;
}

function summarize({ added, duplicates, failed }) {
  const parts = [`${added} ${added === 1 ? "photo ajoutée" : "photos ajoutées"}`];
  if (duplicates) parts.push(`${duplicates} déjà dans le troupeau`);
  if (failed.length) parts.push(`${failed.length} ${failed.length === 1 ? "illisible" : "illisibles"}`);
  toast(`${parts.join(" · ")}.`, failed.length && !added ? "error" : "info");
}

export default function herdView(root, cowParam) {
  return cowParam ? cowView(root, Number(cowParam)) : listView(root);
}

function listView(root) {
  const report = h("div");
  const initial = h("div", { class: "card loading-card", role: "status" }, waiting("Chargement du troupeau…"));
  const rows = h("ul", { class: "herd-rows", role: "list", hidden: true });
  const search = h("input", {
    type: "search", placeholder: "Rechercher : nom ou numéro", value: herdQuery, enterKeyHint: "search",
    "aria-label": "Rechercher une vache par nom ou numéro de boucle",
    onInput: () => setQuery(search.value),
  });
  const found = h("p", { class: "caption", role: "status" });
  const filters = [
    ["all", "Toutes", () => true],
    ["pending", "Sans numéro", (cow) => cow.unnamed],
    ["milk", "Lait à écarter", (_cow, exclusions) => exclusions.length > 0],
  ].map(([key, label, matches]) => ({ key, label, matches, control: button(label, () => {
    herdFilter = key;
    renderCows();
  }, "secondary small") }));
  const filterGroup = h("div", { class: "row herd-filters", role: "group", "aria-label": "Filtrer le troupeau", hidden: true },
    filters.map(({ control }) => control));
  const directory = h("section", { class: "herd-directory", "aria-labelledby": "herd-directory-title", tabIndex: -1 },
    h("h2", { id: "herd-directory-title", class: "sr-only" }, "Registre du troupeau"),
    search, filterGroup, found, rows);
  const films = filePicker({ multiple: true, onFiles: census });
  const number = cowNumberInput({ "aria-label": "Numéro de boucle", required: true });
  const name = h("input", { placeholder: "Nom (facultatif)", "aria-label": "Nom (facultatif)", maxLength: 80 });
  const saveCow = h("button", { class: "button primary", type: "submit" }, "Créer la fiche");
  revealWhen(saveCow, () => Boolean(number.value), number);
  const create = h("form", {
    class: "row herd-create", hidden: true,
    onSubmit: (event) => {
      event.preventDefault();
      if (saveCow.disabled) return;
      busy(saveCow, async () => {
        const cow = await api("/cows", { method: "POST", body: { number: number.value, name: name.value.trim() || null } });
        location.hash = `#/herd/${cow.id}`;
      }, "Création…");
    },
  }, number, name, saveCow);
  const censusButton = button("Choisir des vidéos ou des photos", () => films.click());
  const newCow = button(["Ajouter", h("span", { class: "wide" }, " une vache")], () => {
    create.hidden = !create.hidden;
    newCow.setAttribute("aria-expanded", String(!create.hidden));
    if (!create.hidden) number.focus();
  }, "primary", { "aria-expanded": "false", "aria-label": "Ajouter une vache", title: "Ajouter une vache" });
  const count = h("p", { class: "caption herd-count", role: "status" });
  const censusAction = h("div", { class: "herd-start-action" });
  // Empty, each file's own date is used. A date typed here is for the next census only.
  const filmedOn = h("input", { type: "date", max: localDay() });
  const setup = h("section", { class: "card herd-start", "aria-labelledby": "herd-start-title", tabIndex: -1, hidden: true },
    h("h2", { id: "herd-start-title" }, "Recenser le troupeau"),
    h("p", {}, "Filmez les vaches entières, de côté et d'assez près, et leur tête au cornadis. Chaque vache reconnue (ou dont la boucle est lue) reçoit ses nouvelles photos ; les autres vous attendent dans « À identifier »."),
    field("Filmé le (facultatif)", filmedOn, "Vide : la date est lue dans chaque fichier."),
    censusAction);
  const openCensus = button("Recenser", () => {
    setup.hidden = !setup.hidden;
    openCensus.setAttribute("aria-expanded", String(!setup.hidden));
    if (!setup.hidden) setup.focus();
  }, "secondary", { "aria-expanded": "false" });
  const header = hero("Troupeau", "", openCensus, newCow, films);
  header.classList.add("herd-hero");
  header.firstChild.append(count);
  // Beside the register on a computer, folded above it on a phone.
  const fold = (name, ...title) => {
    const body = h("div", { class: "fold-body" });
    const root = h("details", { class: `card fold ${name}`, hidden: true, open: WIDE.matches }, h("summary", {}, title), body);
    return { root, body };
  };
  const health = fold("herd-health", h("h2", {}, "Qualité", h("span", { class: "wide" }, " du troupeau"),
    tip("Repère ce qui peut gêner la reconnaissance de chaque vache : trop peu de photos, des vues toutes tirées d'une même vidéo, des photos qui ressemblent plus à une autre vache qu'à elle-même, des photos qui détonnent parmi les siennes, ou des photos où aucune vache n'a été repérée.",
      h("br"), h("br"), "Chaque photo n'est comparée qu'aux photos des autres vidéos, comme le serait une capture d'un autre jour. Une photo détonne quand sa similarité moyenne avec les autres photos de la vache est inférieure d'au moins 0,1 à l'habituelle (médiane, vaches d'au moins 4 photos) : souvent une autre vache suivie par erreur pendant un recensement.",
      h("br"), h("br"), "Corriger ces points améliore la reconnaissance tout de suite, sans ré-entraîner le modèle.")));
  // Cows a census could not settle, waiting for the operator to say who they are.
  const queue = h("section", { class: "card queue", id: "herd-queue", tabIndex: -1, hidden: true });
  // What to film next for the cows the herd knows too little of.
  const dueCount = h("span", { class: "count" });
  const missions = fold("missions", h("h2", {}, "À filmer ", dueCount,
    tip("Ce qui manque aux photos de chaque vache pour qu'elle soit reconnue sûrement : des photos d'autres jours (une autre lumière), des deux côtés et de face (une tête n'est nommée que si le troupeau l'a déjà vue de face, un flanc de côté), assez nettes et grandes. Calculé à partir de ses photos, sans modèle.")));
  initial.hidden = store.cows.length > 0;
  root.append(header, create, setup, report, queue, initial,
    h("div", { class: "herd-layout" }, h("aside", { class: "herd-side", "aria-label": "Suivi du troupeau" }, missions.root, health.root), directory));
  const navInner = document.querySelector(".nav-inner");
  const nav = navInner.closest(".nav");
  const dock = h("div", { class: "nav-cow-search", hidden: true });
  navInner.append(dock);
  const dockSearch = h("input", {
    type: "search", placeholder: "Rechercher une vache", value: herdQuery, enterKeyHint: "search",
    "aria-label": "Rechercher une vache par nom ou numéro de boucle",
    onInput: () => {
      setQuery(dockSearch.value);
      revealResults();
    },
  });
  const top = button("↑", () => {
    window.scrollTo({ top: 0 });
    showDock(false);
    nav.querySelector(".brand").focus({ preventScroll: true });
  }, "plain", { class: "nav-cow-top", "aria-label": "Revenir en haut de page" });
  put(dock, h("form", { role: "search", onSubmit: (event) => {
    event.preventDefault();
    revealResults();
  } },
    top, h("div", { class: "nav-cow-field" }, h("span", { class: "nav-cow-icon", "aria-hidden": "true" }), dockSearch)));

  function showDock(show) {
    if (show === !dock.hidden) return;
    dock.hidden = !show;
    nav.classList.toggle("with-cow-search", show);
  }

  function updateDock() {
    if (!root.isConnected) return;
    const active = document.activeElement;
    const hasFocus = dock.contains(active);
    const navFocused = nav.contains(active) && !hasFocus;
    showDock(hasFocus || (!navFocused && header.getBoundingClientRect().bottom <= nav.getBoundingClientRect().bottom));
  }

  function revealResults() {
    const area = search.getBoundingClientRect();
    if (area.top < nav.getBoundingClientRect().bottom || area.bottom > window.innerHeight / 2) {
      directory.scrollIntoView({ block: "start" });
    }
  }

  function setQuery(value) {
    herdQuery = value;
    if (search.value !== value) search.value = value;
    if (dockSearch.value !== value) dockSearch.value = value;
    renderCows();
  }

  // Phones: slide the bottom tabs away while scrolling down the herd, back on the way up.
  let lastScroll = window.scrollY;
  function updateTabs() {
    if (!root.isConnected) return;
    const y = Math.max(0, window.scrollY);
    const delta = y - lastScroll;
    if (Math.abs(delta) < 8) return;
    lastScroll = y;
    nav.classList.toggle("tabs-away", delta > 0 && !dock.hidden);
  }

  // Keep the search mounted while it has focus, even if filtering shortens the page.
  function afterNavBlur() { queueMicrotask(updateDock); }
  window.addEventListener("scroll", updateDock, { passive: true });
  window.addEventListener("scroll", updateTabs, { passive: true });
  window.addEventListener("resize", updateDock);
  nav.addEventListener("focusout", afterNavBlur);
  dropTarget(root, census);
  // The latest herd check while this page is open: { running, stage, cows, error }.
  let checkup = null;
  let loadingModels = true;
  let modelError = null;
  const defaultModel = () => store.modelOptions.find((model) => model.default) ?? store.modelOptions.at(-1);

  const install = button("Installer DINOv2", () => busy(install, async () => {
    await api("/models", { method: "POST", body: { backbone: "dinov2" } });
    await loadModels();
    if (document.activeElement === document.body) censusButton.focus();
  }, "Installation…"));

  function renderSetup() {
    if (loadingModels) return put(censusAction, h("p", { class: "caption", role: "status" }, waiting("Vérification du modèle…")));
    if (modelError) return put(censusAction, h("p", { class: "notice error", role: "alert" }, `Impossible de vérifier les modèles : ${modelError}`),
      button("Réessayer", loadModels, "secondary"));
    if (!defaultModel()) return put(censusAction, h("p", { class: "caption" }, localTools()
      ? "Pour le premier recensement, installez le modèle recommandé (environ 88 Mo, une seule fois). Vous pouvez aussi ajouter une vache à la main sans modèle."
      : "Aucun modèle disponible pour le recensement. Vous pouvez ajouter une vache à la main sans modèle."),
      localTools() ? install : null);
    put(censusAction, censusButton, TOUCH ? null : h("p", { class: "caption" }, "Vous pouvez aussi déposer les fichiers sur cette page."));
  }

  async function loadModels() {
    loadingModels = true;
    modelError = null;
    renderSetup();
    try {
      await refresh("modelOptions", "status");
    } catch (error) {
      modelError = error.message;
    } finally {
      loadingModels = false;
      renderSetup();
    }
  }

  async function checkHerd() {
    try {
      await refresh("modelOptions");
    } catch (error) {
      return toast(error.message, "error");
    }
    const model = defaultModel();
    if (!model) return toast("Aucun modèle disponible pour comparer les photos.", "error");
    const form = new FormData();
    form.append("model_id", model.id);
    checkup = { running: true, stage: null, cows: null, error: null, model };
    renderHealth();
    try {
      for await (const event of ndjson("/herd/health", form)) {
        if (event.type === "health") {
          checkup.cows = event.cows;
          suspicious.clear();
          for (const item of event.cows) for (const suspect of item.suspects ?? []) suspicious.set(suspect.photo_id, suspect);
        } else checkup.stage = event;
        renderHealth();
      }
    } catch (error) {
      checkup.error = error.message;
    } finally {
      checkup.running = false;
      renderHealth();
    }
  }

  // What to do for one cow, most useful first. The server compares each photo only with photos of other clips.
  function advice(item) {
    const name = (id) => {
      const cow = store.cows.find((item) => item.id === id);
      return cow ? cowLabel(cow) : "une autre vache";
    };
    return [
      item.suspects?.length ? `${plural(item.suspects.length, "photo détonne", "photos détonnent")} parmi les siennes (encadrées en orange sur sa fiche) : autre vache prise par erreur pendant un recensement, vue coupée ou trop sombre ? Déplacez-${item.suspects.length === 1 ? "la" : "les"} ou retirez-${item.suspects.length === 1 ? "la" : "les"}.` : null,
      item.misses ? `${plural(item.misses, "photo ressemble", "photos ressemblent")} plus à ${name(item.confused_with)} qu'à ses autres photos : vérifiez ${item.misses === 1 ? "qu'elle est" : "qu'elles sont"} bien d'elle, sinon déplacez-${item.misses === 1 ? "la" : "les"}.` : null,
      item.photos < HEALTHY_PHOTOS ? `Seulement ${plural(item.photos, "photo", "photos")} : ajoutez-en, des deux côtés et de la tête.` : null,
      item.clips === 1 && item.photos > 1 ? "Toutes ses vues viennent d'une même vidéo : ajoutez des photos ou une vidéo d'un autre jour, sous une autre lumière." : null,
      item.not_found ? `${plural(item.not_found, "photo", "photos")} sans vache repérée : la photo entière, décor compris, sert d'empreinte. Remplacez-${item.not_found === 1 ? "la" : "les"} par une vue où la vache est entière.` : null,
    ].filter(Boolean);
  }

  function renderHealth() {
    health.root.hidden = !store.cows.length;
    if (!store.cows.length) return put(health.body);
    const run = checkup;
    const check = run?.running ? null : button(run ? "Vérifier à nouveau" : "Vérifier", checkHerd, "secondary small");
    if (!run) return put(health.body,
      h("p", { class: "caption" }, "Vérifiez si chaque vache a assez de photos, et des photos assez variées, pour être bien reconnue."), check);
    const stage = run.running && run.stage && !run.cows
      ? progress(run.stage.done / Math.max(run.stage.total, 1), `${run.stage.type === "locating" ? "Détection des vaches sur les photos" : "Calcul des embeddings"} · ${run.stage.done} sur ${run.stage.total}`)
      : run.running ? waiting("Comparaison des photos…") : null;
    const flagged = (run.cows ?? []).map((item) => ({ item, lines: advice(item) })).filter(({ lines }) => lines.length)
      .sort((a, b) => (b.item.suspects?.length ?? 0) + b.item.misses - (a.item.suspects?.length ?? 0) - a.item.misses
        || a.item.photos - b.item.photos);
    const empty = store.cows.filter((cow) => !cow.photos);
    put(health.body, stage,
      run.error ? h("p", { class: "notice error" }, run.error) : null,
      run.cows ? h("p", {}, flagged.length || empty.length
        ? `${plural(flagged.length + empty.length, "vache à revoir", "vaches à revoir")} sur ${store.cows.length}, avec le modèle « ${run.model.name} ».`
        : `Rien à signaler sur les ${plural(store.cows.length, "vache", "vaches")} : chacune a des vues variées et ressemble d'abord à elle-même.`) : null,
      run.cows ? h("div", { class: "health-list" },
        empty.map((cow) => h("a", { class: "health-cow", href: `#/herd/${cow.id}` }, h("span", { class: "census-thumb" }),
          h("div", {}, h("strong", {}, cowLabel(cow)), h("ul", {}, h("li", {}, "Aucune photo : elle ne peut pas être reconnue."))))),
        flagged.map(({ item, lines }) => {
          const cow = store.cows.find((entry) => entry.id === item.cow_id);
          const closest = store.cows.find((entry) => entry.id === item.closest);
          return h("a", { class: "health-cow", href: `#/herd/${item.cow_id}` },
            thumb(cow?.cover_id, "census-thumb"),
            h("div", {}, h("strong", {}, cow ? cowLabel(cow) : `Vache ${item.cow_id}`),
              h("ul", {}, lines.map((line) => h("li", {}, line))),
              item.suspects?.length ? h("div", { class: "health-suspects" }, item.suspects.map((suspect) =>
                h("img", { src: photoUrl(suspect.photo_id), alt: "Photo à vérifier", loading: "lazy", decoding: "async" }))) : null,
              closest ? h("span", { class: "caption" }, `La plus ressemblante : ${cowLabel(closest)} (${score(item.closest_score)})`) : null));
        })) : null, check);
  }

  // The cows waiting to be identified ({id, source, created_at, reason, views, matches, tags}), and for each the
  // views the operator left out (another cow caught by the census).
  let pending = null;
  const leftOut = new Map();
  let allMissions = false;

  async function loadQueue() {
    try {
      pending = await api("/pending");
    } catch (error) {
      if (!store.offline) toast(error.message, "error");
      pending = null;
    }
    renderQueue();
  }

  function renderQueue() {
    queue.hidden = !pending?.length;
    if (!pending?.length) return put(queue);
    put(queue,
      h("div", { class: "card-head" },
        h("h2", {}, "À identifier ", h("span", { class: "count" }, pending.length),
          tip("Les vaches qu'un recensement n'a pas pu nommer avec certitude : inconnues du troupeau, trop proches de deux vaches, jamais vues sous cet angle, dont deux boucles différentes ont été lues, ou dont la boucle et la robe désignent deux vaches. Leurs meilleures vues attendent ici.",
            h("br"), h("br"), "Touchez une vue pour l'écarter (une autre vache prise par erreur), ⤢ pour l'agrandir, indiquez vers où pointe sa tête sur les vues de côté (← ou →), puis dites qui c'est : les vues gardées rejoignent sa fiche et la rendent plus facile à reconnaître.")),
        pending.length > 1 ? h("button", { type: "button", class: "button secondary small danger", onClick: dismissAll }, "Tout ignorer") : null),
      h("div", { class: "queue-items" }, pending.map(queueItem)));
  }

  async function dismissAll() {
    const ids = pending.map((item) => item.id);
    if (!confirm(`Ignorer les ${ids.length} vaches à identifier ? Leurs vues seront effacées.`)) return;
    try {
      await api("/pending/dismiss", { method: "POST", body: { ids } });
    } catch (error) {
      return toast(error.message, "error");
    }
    pending = pending.filter((entry) => !ids.includes(entry.id));
    renderQueue();
    refresh("status").catch(() => {});
  }

  function queueItem(item) {
    const off = leftOut.get(item.id) ?? new Set();
    leftOut.set(item.id, off);
    const enlarge = (index) => openPhoto(item.views.map((view, at) => ({
      url: `/api/pending/views/${view.id}/image`,
      caption: `Vue ${at + 1} sur ${item.views.length}${off.has(view.id) ? " · écartée" : ""}`,
    })), index);
    const views = item.views.map((view, index) => {
      const tile = h("button", {
        type: "button", class: `queue-view${off.has(view.id) ? " off" : ""}`, "aria-pressed": String(!off.has(view.id)),
        title: "Écarter cette vue, ou la garder",
        onClick: () => {
          if (off.has(view.id)) off.delete(view.id);
          else off.add(view.id);
          tile.classList.toggle("off", off.has(view.id));
          tile.setAttribute("aria-pressed", String(!off.has(view.id)));
        },
      }, h("img", { src: `/api/pending/views/${view.id}/image?thumbnail=true`, alt: "", loading: "lazy", decoding: "async" }));
      return h("div", { class: "queue-tile" }, tile,
        h("button", { type: "button", class: "zoom-button", "aria-label": "Agrandir la vue", title: "Agrandir",
          onClick: () => enlarge(index) }, "⤢"),
        view.view === "flank" ? sidePicker(view, (side) => api(`/pending/views/${view.id}`, { method: "PATCH", body: { side } })) : null);
    });
    return h("article", { class: "queue-item" },
      h("div", { class: "queue-views" }, views),
      h("p", { class: "caption" }, `${item.reason} · ${item.source} · ${item.views[0] ? shotOn(item.views[0]) : profileDate(item.created_at.slice(0, 10))}`),
      cowQuestion({
        matches: item.matches, tags: item.tags, skipLabel: "Ignorer",
        answer: (choice) => answerItem(item, choice),
        skip: () => dismiss(item),
      }));
  }

  async function answerItem(item, choice) {
    const keep = item.views.map((view) => view.id).filter((id) => !leftOut.get(item.id)?.has(id));
    const result = await api(`/pending/${item.id}/answer`, { method: "POST", body: { ...choice, keep } });
    pending = pending.filter((entry) => entry.id !== item.id);
    renderQueue();
    toast(`${plural(result.added, "vue ajoutée", "vues ajoutées")} à ${cowLabel(result.cow)}${result.created ? " (nouvelle fiche)" : ""}.`);
    await refresh("cows", "status").catch(() => {});
  }

  async function dismiss(item) {
    if (!confirm("Ignorer cette vache ? Ses vues seront effacées.")) return;
    try {
      await api(`/pending/${item.id}`, { method: "DELETE" });
    } catch (error) {
      if (error.status !== 404) return toast(error.message, "error");
    }
    pending = pending.filter((entry) => entry.id !== item.id);
    renderQueue();
    refresh("status").catch(() => {});
  }

  // The cows to film next, most urgent first: without photos, with few, seen a single day, never from one side.
  function renderMissions() {
    const due = store.cows.filter((cow) => cow.missions?.length)
      .sort((a, b) => MISSION_ORDER.indexOf(a.missions[0]) - MISSION_ORDER.indexOf(b.missions[0]) || a.photos - b.photos);
    missions.root.hidden = !due.length;
    dueCount.textContent = due.length;
    if (!due.length) return put(missions.body);
    const counts = MISSION_ORDER.map((key) => [key, due.filter((cow) => cow.missions.includes(key)).length])
      .filter(([, total]) => total);
    put(missions.body,
      h("div", { class: "chips" }, counts.map(([key, total]) => h("span", { class: `chip mission ${key}` }, `${MISSIONS[key][0]} · ${total}`))),
      h("ul", { class: "mission-rows", role: "list" }, (allMissions ? due : due.slice(0, SHOWN_MISSIONS)).map((cow) => h("li", {},
        h("a", { class: "mission-row", href: `#/herd/${cow.id}` },
          thumb(cow.cover_id, "mission-thumb"),
          h("span", { class: "mission-body" }, h("strong", {}, cowLabel(cow)), h("span", { class: "caption" }, MISSIONS[cow.missions[0]][1])),
          h("span", { class: "mission-chevron", "aria-hidden": "true" }, "›"))))),
      due.length > SHOWN_MISSIONS ? button(allMissions ? "Voir moins" : `Voir les ${due.length} vaches`, () => {
        allMissions = !allMissions;
        renderMissions();
      }, "plain small") : null);
  }

  // Film the herd (or photograph it): the server follows every cow and saves her best views to the herd cow her
  // ear tag or her coat clearly names; the others wait in the queue above for the operator. Files go one at a time:
  // a phone can follow each upload, and a lost connection costs only the file being sent (the census can resume
  // from it). A cow saved from one file is already in the herd for the next.
  function census(files) {
    if (lastCensus && !lastCensus.done) return toast("Un recensement est déjà en cours.", "error");
    if (loadingModels) return toast("Attendez la fin de la vérification du modèle.", "error");
    if (modelError) return toast("Réessayez de vérifier les modèles avant de déposer des fichiers.", "error");
    const model = defaultModel();
    if (!model) return toast("Aucun modèle disponible pour le recensement.", "error");
    if (!filmedOn.validity.valid) return toast("La date « Filmé le » n'est pas valide.", "error");
    lastCensus = { model, filmedOn: filmedOn.value, files: files.length, pending: [...files], cows: [], unreadable: [], stage: null,
      done: false, error: null };
    filmedOn.value = "";
    return analyse(lastCensus);
  }

  async function analyse(run) {
    run.done = false;
    run.error = null;
    censusView?.update();
    const release = keepAwake();
    try {
      while (run.pending.length) {
        const file = run.pending[0];
        const number = run.files - run.pending.length + 1;
        run.stage = { type: "sending", file: file.name, number, sent: 0 };
        censusView?.stage();
        const form = new FormData();
        form.append("files", file);
        form.append("model_id", run.model.id);
        form.append("taken", await dayOf(file));
        if (run.filmedOn) form.append("filmed_on", run.filmedOn);
        const onUpload = (sent) => {
          if (run.stage?.type !== "sending") return;
          run.stage.sent = sent;
          censusView?.stage();
        };
        let finished = false;
        try {
          for await (const event of ndjson("/census", form, { onUpload })) {
            if (["locating", "indexing", "reading"].includes(event.type)) {
              run.stage = { ...event, number };
              censusView?.stage();
              continue;
            }
            if (event.type === "cow") run.cows.push(event);
            else if (event.type === "unreadable") run.unreadable.push(event);
            else if (event.type === "done") finished = true;
            censusView?.update();
          }
        } catch (error) {
          // A file the server turns away (too big, wrong type) is skipped; anything else stops the census.
          if (![413, 415].includes(error.status)) throw error;
          run.unreadable.push({ file: file.name, message: error.message });
          finished = true;
        }
        if (!finished) throw Object.assign(new Error("La connexion a été coupée avant la fin de l'analyse."), { network: true });
        run.pending.shift();
      }
    } catch (error) {
      run.error = error.network && run.pending.length
        ? `${error.message} Les vaches déjà affichées sont enregistrées ; reprenez pour ${run.pending.length === 1 ? "le fichier restant" : `les ${run.pending.length} fichiers restants`}.`
        : error.message;
    } finally {
      release();
      run.stage = { type: "refreshing" };
      censusView?.stage();
      try {
        await refresh("cows", "status");
      } catch (error) {
        toast(`Impossible d'actualiser le troupeau : ${error.message}`, "error");
      }
      await censusView?.queue();
      run.done = true;
      if (lastCensus === run) censusView?.update();
    }
  }

  const slots = {};
  const view = {
    update: () => {
      // A running census reports below; the setup comes back once it is over.
      const running = Boolean(lastCensus && !lastCensus.done);
      if (running && !setup.hidden) {
        setup.hidden = true;
        openCensus.setAttribute("aria-expanded", "false");
      }
      reveal(openCensus, !running);
      renderReport();
    },
    stage: () => renderStage(),
    queue: () => loadQueue(),
  };
  censusView = view;

  function renderStage() {
    const run = lastCensus;
    if (!run || run.done || !slots.stage) return;
    const event = run.stage;
    const which = run.files > 1 ? `Fichier ${event?.number} sur ${run.files} · ` : "";
    if (!event) return put(slots.stage, waiting("Préparation…"));
    if (event.type === "refreshing") return put(slots.stage, waiting("Mise à jour du troupeau…"));
    if (event.type === "sending") {
      return put(slots.stage, event.sent < 1
        ? progress(event.sent, `${which}Envoi de ${event.file} · ${Math.round(event.sent * 100)} %`)
        : waiting(`${which}${event.file} envoyé, analyse…`));
    }
    if (event.type !== "reading") {
      const label = event.type === "locating" ? "Détection des vaches sur les photos du troupeau" : "Indexation des photos du troupeau";
      return put(slots.stage, progress(event.done / Math.max(event.total, 1), `${which}${label} · ${event.done} sur ${event.total}`));
    }
    put(slots.stage, waiting(
      `${which}${plural(event.frames, "image analysée", "images analysées")} · ${plural(event.cows, "vache suivie", "vaches suivies")}`));
  }

  function renderReport() {
    const run = lastCensus;
    if (!run) return put(report);
    const by = (action) => run.cows.filter((item) => item.action === action);
    const [known, tagged, queued, skipped] = ["known", "tag", "queued", "skipped"].map(by);
    const added = [...known, ...tagged].reduce((sum, item) => sum + item.added, 0);
    const waiting = new Set(queued.map((item) => item.pending_id));
    const parts = [
      `${plural(known.length + tagged.length, "vache reconnue", "vaches reconnues")}${tagged.length ? ` (dont ${tagged.length} à sa boucle)` : ""}${added ? ` · +${plural(added, "photo", "photos")}` : ""}`,
      waiting.size ? plural(waiting.size, "vache à identifier", "vaches à identifier") : null,
      skipped.length ? plural(skipped.length, "mal vue", "mal vues") : null,
    ].filter(Boolean);
    slots.stage = h("div", { class: "stage-line", role: "status" });
    put(report, h("section", { class: "card census" },
      h("div", { class: "card-head" },
        h("h2", {}, run.done ? (run.error ? "Recensement interrompu" : "Recensement terminé") : "Recensement en cours",
          tip("Chaque vache repérée est suivie d'une image à l'autre. Sa boucle, lue sur au moins deux vues avec le numéro d'une vache du troupeau, la nomme, sauf si sa robe désigne sûrement une autre vache ; sinon elle est comparée au troupeau avec le modèle « ", run.model.name,
            " ». Reconnue sûrement (score au-dessus du threshold, avec la marge, et déjà vue sous cet angle) : ses meilleures vues s'ajoutent à ses photos. Sinon elle attend dans « À identifier » que vous disiez qui c'est. Mal vue : elle est laissée de côté.",
            h("br"), h("br"), "Une même vache vue dans plusieurs fichiers n'attend qu'une fois. Une vidéo est lue sur toute sa longueur : jusqu'à 3 images par seconde, la plus nette de chaque instant (60 au plus). Filmez lentement, bien éclairé, en pleine résolution.")),
        run.done ? button("Fermer", () => { lastCensus = null; view.update(); }, "plain small") : slots.stage),
      run.error ? h("p", { class: "notice error", role: "alert" }, run.error) : null,
      run.done && run.pending.length && lastCensus === run
        ? button(`Reprendre · ${plural(run.pending.length, "fichier restant", "fichiers restants")}`, () => analyse(run))
        : null,
      run.done && !run.error && !run.cows.length
        ? h("p", {}, run.unreadable.length === run.files
          ? "Aucun fichier n'a pu être lu. Essayez avec une autre vidéo ou photo."
          : "Aucune vache repérée. Essayez une vidéo où les vaches sont entières, de côté et d'assez près.")
        : run.cows.length ? h("p", { role: run.done ? "status" : null }, `${parts.join(" · ")}.`) : null,
      run.done ? null : h("p", { class: "caption" }, TOUCH
        ? "Gardez cette page ouverte et l'écran allumé jusqu'à la fin : verrouiller le téléphone ou changer d'application interrompt l'envoi."
        : "Gardez cette page ouverte jusqu'à la fin de l'analyse."),
      run.done && waiting.size && pending?.length
        ? button(`Identifier ${waiting.size === 1 ? "la vache" : `les ${waiting.size} vaches`}`, () => {
          queue.focus({ preventScroll: true });
          queue.scrollIntoView({ block: "start", behavior: "smooth" });
        })
        : null,
      run.unreadable.map((item) => h("p", { class: "caption" }, `${item.file} : ${item.message}`)),
      run.model.threshold == null && run.cows.length
        ? h("p", { class: "caption" }, `Le threshold du modèle « ${run.model.name} » n'est pas encore calibré (0.60 par défaut) : vérifiez les vaches reconnues.`)
        : null,
      run.cows.length ? h("div", { class: "census-cows" }, run.cows.map(censusCow)) : null));
    renderStage();
  }

  function censusCow(item) {
    const current = store.cows.find((cow) => cow.id === item.cow_id);
    const photos = item.added ? `+${plural(item.added, "photo", "photos")}` : "déjà à jour";
    const detail = {
      known: `Reconnue ${score(item.score)} · ${photos}`,
      tag: `Boucle lue · ${photos}`,
      queued: `À identifier · ${item.reason}`,
    }[item.action] ?? `${item.reason}${item.match ? ` · proche de ${item.match} (${score(item.score)})` : ""}`;
    const tag = current ? "a" : "div";
    return h(tag, { class: `census-cow ${item.action}`, href: current ? `#/herd/${current.id}` : null, title: item.file },
      item.preview ? h("img", { src: `data:image/jpeg;base64,${item.preview}`, alt: "" }) : h("span", { class: "census-thumb" }),
      h("strong", {}, item.action === "skipped" ? "Mal vue" : item.action === "queued" ? "À identifier" : current ? cowLabel(current) : item.name),
      h("span", { class: "caption" }, detail));
  }
  function numberForm(cow) {
    const input = cowNumberInput({ required: true, enterKeyHint: "done", "aria-label": `Numéro de ${cowLabel(cow)}` });
    const save = h("button", { class: "button primary small", type: "submit" }, "Valider");
    revealWhen(save, () => Boolean(input.value), input);
    return h("form", {
      class: "name-form",
      onSubmit: (event) => {
        event.preventDefault();
        if (save.disabled) return;
        busy(save, async () => {
          const named = await numberCow(cow, input.value);
          if (!named) return;
          toast(named.id === cow.id ? `${cowLabel(named)} enregistrée.` : `Réunie avec ${cowLabel(named)}.`);
          await refresh("cows");
        });
      },
    }, input, save);
  }

  function cowRow(cow, exclusions) {
    return h("li", {},
      h("a", { class: "herd-row", href: `#/herd/${cow.id}` },
        thumb(cow.cover_id),
        h("span", { class: "herd-identity" },
          h("strong", {}, cow.number ?? `Sans numéro #${cow.id}`),
          cow.name ? h("span", {}, cow.name) : null),
        h("span", { class: "herd-birth caption" }, cow.birth_date ? `Née le ${profileDate(cow.birth_date)}` : null),
        h("span", { class: "herd-milk caption" }, exclusions.length
          ? [h("strong", {}, "Lait à écarter"), ...exclusions.map(([key, end]) => h("span", {}, `${key} · jusqu’au ${profileDate(end)}`))]
          : !cow.milk_exclusions ? "Consignes indisponibles" : null),
        h("span", { class: "herd-photos caption" }, plural(cow.photos, "photo", "photos")),
        h("span", { class: "herd-chevron", "aria-hidden": "true" }, "›")),
      herdFilter === "pending" ? numberForm(cow) : null);
  }

  function renderCount() {
    const photos = store.cows.reduce((sum, cow) => sum + cow.photos, 0);
    // In place of the photos, not after them: a longer line would push the buttons down on a phone.
    const detail = store.offline ? "hors ligne" : store.confirmed ? plural(photos, "photo", "photos") : "mise à jour…";
    count.textContent = store.cows.length
      ? `${plural(store.cows.length, "vache", "vaches")} · ${detail}`
      : store.confirmed ? "Votre troupeau est vide." : "";
  }

  function render() {
    renderReport();
    renderMissions();
    renderHealth();
    renderCows();
  }

  function renderCows() {
    const query = searchKey(herdQuery);
    const cows = store.cows.map((cow) => [cow, activeMilkExclusions(cow)]);
    let results = [];
    for (const { key, label, matches, control } of filters) {
      const included = cows.filter(([cow, exclusions]) => matches(cow, exclusions));
      const selected = herdFilter === key;
      control.textContent = `${label} · ${included.length}`;
      control.setAttribute("aria-pressed", String(selected));
      // An empty filter only stays while selected, to step back from it.
      control.hidden = !included.length && !selected;
      if (selected) results = query ? included.filter(([cow]) => searchKey(cowLabel(cow)).includes(query)) : included;
    }
    directory.hidden = !store.cows.length;
    filterGroup.hidden = filters.every(({ key, control }) => key === "all" || control.hidden);
    found.textContent = !results.length
      ? query ? "Aucune vache ne correspond à cette recherche." : "Aucune vache dans cette liste."
      : query || herdFilter !== "all" ? plural(results.length, "vache affichée", "vaches affichées") : "";
    rows.hidden = !results.length;
    put(rows, results.map(([cow, exclusions]) => cowRow(cow, exclusions)));
  }

  let shown = store.cows;
  const unsubscribe = store.subscribe(() => {
    renderCount();
    if (store.cows === shown) return;
    shown = store.cows;
    render();
  });
  view.update();
  renderCount();
  renderMissions();
  renderHealth();
  renderCows();
  loadModels();
  loadQueue();
  refresh("cows").catch((error) => toast(error.message, "error")).finally(() => initial.remove());
  return () => {
    unsubscribe();
    window.removeEventListener("scroll", updateDock);
    window.removeEventListener("scroll", updateTabs);
    window.removeEventListener("resize", updateDock);
    nav.removeEventListener("focusout", afterNavBlur);
    nav.classList.remove("tabs-away");
    showDock(false);
    dock.remove();
    if (censusView === view) censusView = null;
  };
}

function cowView(root, cowId) {
  let cow = store.cows.find((item) => item.id === cowId) ?? null;
  // null until a kept or fresh list is there.
  let photos = null;
  const title = h("h1");
  const lead = h("p", { class: "caption" });
  const cover = h("div", { class: "cow-cover" });
  const milk = h("div");
  const initial = h("div", { class: "card loading-card", role: "status" }, waiting("Chargement des photos…"));
  const grid = h("div", { class: "photo-grid" }, initial);
  const profile = h("div");
  const status = h("div");
  const picker = filePicker({ multiple: true, onFiles: add });
  const tag = cowNumberInput({ required: true, "aria-label": "Numéro de boucle" });
  const saveTag = h("button", { type: "submit", class: "button primary small" }, "Enregistrer le numéro");
  const checkTag = revealWhen(saveTag, () => Boolean(tag.value) && tag.value !== cow?.number, tag);
  const editTag = h("form", { class: "inline-form", hidden: true, onSubmit: (event) => {
    event.preventDefault();
    if (saveTag.hidden || saveTag.disabled) return;
    busy(saveTag, async () => {
      const numbered = await numberCow(cow, tag.value);
      if (!numbered) return;
      if (numbered.id !== cowId) {
        toast(`Réunie avec ${cowLabel(numbered)}.`);
        location.hash = `#/herd/${numbered.id}`;
        return;
      }
      cow = numbered;
      editTag.hidden = true;
      editNumber.setAttribute("aria-expanded", "false");
      render();
      editNumber.focus();
      await refresh("cows");
    });
  } }, tag, saveTag);
  const editNumber = button("Modifier le numéro", () => {
    editTag.hidden = !editTag.hidden;
    editNumber.setAttribute("aria-expanded", String(!editTag.hidden));
    if (!editTag.hidden) {
      tag.value = cow.number ?? "";
      tag.select();
      checkTag();
    }
  }, "secondary", { "aria-expanded": "false" });
  const target = h("select");
  const mergeSubmit = h("button", { class: "button primary small", type: "submit" }, "Fusionner");
  const merge = h("form", {
    class: "inline-form", hidden: true,
    onSubmit: (event) => { event.preventDefault(); mergeInto(); },
  }, target, mergeSubmit);
  const checkMerge = revealWhen(mergeSubmit, () => Boolean(target.value), target);
  const mergeButton = button("Fusionner avec…", () => { merge.hidden = !merge.hidden; if (!merge.hidden) target.focus(); }, "secondary",
    { title: "La même vache enregistrée deux fois : réunir ses photos dans une seule fiche." });
  const remove = button("Supprimer la vache", () => busy(remove, async () => {
    if (!confirm(`Supprimer ${cowLabel(cow)} et ses ${cow.photos} photos ? Cette action est irréversible.`)) return;
    await api(`/cows/${cowId}`, { method: "DELETE" });
    toast(`${cowLabel(cow)} a été supprimée.`);
    location.hash = "#/herd";
  }), "destructive");
  // Without hover, the move and remove controls of every photo would crowd the grid: they show up on request,
  // except on the photos the herd check flagged.
  let managing = false;
  const manage = button("Gérer les photos", () => {
    managing = !managing;
    manage.textContent = managing ? "Terminé" : "Gérer les photos";
    renderPhotos();
  }, "secondary small");
  const photoCount = h("span", { class: "muted" });
  const photoHead = h("div", { class: "row between photo-head" }, h("h2", {}, "Photos ", photoCount,
    tip(TOUCH ? "Ajoutez des photos ou de courtes vidéos depuis l'appareil photo ou la photothèque." : "Déposez des photos ou de courtes vidéos n'importe où sur cette page.",
      " Les vidéos ajoutent environ une image par seconde (30 au maximum).")), manage);
  // What her photos cover (days, sides) and what to film next.
  const coverage = h("section", { class: "coverage", "aria-label": "Couverture de ses photos" });
  // Rarely needed, or impossible to undo: one tap further.
  const rare = h("div", { class: "row cow-rare", hidden: true }, mergeButton, remove);
  const more = button("⋯", () => {
    rare.hidden = !rare.hidden;
    if (rare.hidden) merge.hidden = true;
    more.setAttribute("aria-expanded", String(!rare.hidden));
  }, "secondary cow-more", { "aria-expanded": "false", "aria-label": "Autres actions : fusionner, supprimer", title: "Fusionner, supprimer" });
  root.append(
    h("a", { class: "back", href: "#/herd" }, "‹ Troupeau"),
    h("header", { class: "cow-head" }, cover, h("div", { class: "cow-title" }, title, lead, milk)),
    h("div", { class: "row cow-actions" }, button("Ajouter des photos", () => picker.click()), editNumber, more, picker),
    rare, editTag, merge, status,
    h("div", { class: "cow-layout" },
      h("div", { class: "cow-side" }, coverage, profile),
      h("section", { class: "cow-photos", "aria-label": "Photos" }, photoHead, grid)),
  );
  dropTarget(root, add);

  function renderProfile(focus = false) {
    put(profile, cowProfileEditor(cow, (updated) => {
      cow = updated;
      renderHead();
      renderProfile(true);
    }));
    if (focus && profile.isConnected) profile.querySelector("h2").focus();
  }

  async function mergeInto() {
    const into = store.cows.find((item) => item.id === Number(target.value));
    if (!into) return toast("Choisissez la vache avec laquelle fusionner.", "error");
    if (!confirm(`Réunir ${cowLabel(cow)} et ${cowLabel(into)} ? Les ${plural(cow.photos, "photo", "photos")} passent sur la fiche de ${cowLabel(into)}.`)) return;
    try {
      const merged = await api(`/cows/${cowId}/merge`, { method: "POST", body: { into: into.id } });
      toast(`Réunie avec ${cowLabel(merged)}.`);
      location.hash = `#/herd/${merged.id}`;
    } catch (error) {
      toast(error.message, "error");
    }
  }

  async function add(files) {
    put(status, h("div", { class: "card" }, progress(0, `Ajout de ${files.length} ${files.length === 1 ? "fichier" : "fichiers"}`)));
    try {
      summarize(await upload(cowId, files, (count, detail) => {
        put(status, h("div", { class: "card" }, progress(count / files.length, detail ? `Ajout de ${detail}` : `Ajout de ${count} sur ${files.length} fichiers`)));
      }));
    } catch (error) {
      toast(error.message, "error");
    } finally {
      put(status);
      await load();
    }
  }

  function leave(photo, tile) {
    tile.classList.add("leaving");
    photos = photos.filter((item) => item.id !== photo.id);
    cow = { ...cow, photos: cow.photos - 1 };
    setTimeout(render, 160);
    // Also brings the copies kept for the next opening up to date.
    api(`/cows/${cowId}/photos`).catch(() => {});
    refresh("cows").catch(() => {});
  }

  async function deletePhoto(photo, tile) {
    tile.classList.add("leaving");
    try {
      await api(`/photos/${photo.id}`, { method: "DELETE" });
      leave(photo, tile);
    } catch (error) {
      tile.classList.remove("leaving");
      toast(error.message, "error");
    }
  }

  // A photo of another cow (a wrong match): give it to the right cow, or to a new cow without number.
  async function movePhoto(photo, tile, choice) {
    try {
      const destination = choice === "new"
        ? await api("/cows", { method: "POST", body: {} })
        : store.cows.find((item) => item.id === Number(choice));
      await api(`/photos/${photo.id}`, { method: "PATCH", body: { cow_id: destination.id } });
      leave(photo, tile);
      toast(`Photo déplacée vers ${cowLabel(destination)}.`);
    } catch (error) {
      toast(error.message, "error");
      render();
    }
  }

  function renderHead() {
    put(title, cow.number ?? `Sans numéro #${cow.id}`, cow.name ? h("span", {}, cow.name) : null);
    title.classList.toggle("unnamed-title", cow.unnamed);
    put(cover, thumb(cow.cover_id));
    put(milk, milkStatus(cow));
  }

  function render() {
    const others = store.cows.filter((item) => item.id !== cowId);
    renderHead();
    editNumber.textContent = cow.unnamed ? "Donner un numéro" : "Modifier le numéro";
    mergeButton.hidden = !others.length;
    put(target, h("option", { value: "" }, "Même vache que…"), others.map((item) => h("option", { value: item.id }, cowLabel(item))));
    checkMerge();
    lead.textContent = cow.unnamed ? "Donnez-lui le numéro de sa boucle. S'il existe déjà, les deux fiches sont réunies."
      : cow.birth_date ? `Née le ${profileDate(cow.birth_date)}` : "";
    renderCoverage();
    renderPhotos();
  }

  function renderCoverage() {
    if (!cow.missions) return put(coverage);
    put(coverage,
      h("p", { class: "coverage-line" }, [
        plural(cow.days, "jour de photos", "jours de photos"), `${cow.views.head} de face`, `${cow.views.flank} de côté`,
        ...(cow.views.flank && cow.sides ? [["left", "flanc gauche"], ["right", "flanc droit"], ["unknown", "côté à préciser"]]
          .filter(([side]) => cow.sides[side]).map(([side, label]) => `${cow.sides[side]} ${label}`) : []),
        cow.set_aside ? plural(cow.set_aside, "mise de côté", "mises de côté") : null,
      ].filter(Boolean).join(" · ")),
      cow.missions.length
        ? h("ul", { class: "mission-list" }, cow.missions.map((key) => h("li", {},
          h("span", { class: `chip mission ${key}` }, MISSIONS[key][0]), h("span", {}, MISSIONS[key][1]))))
        : h("p", { class: "caption" }, "Ses photos couvrent plusieurs jours, de face et des deux côtés : rien de plus à filmer pour l'instant."));
  }

  async function keepPhoto(photo, control) {
    await busy(control, async () => {
      await api(`/photos/${photo.id}/keep`, { method: "POST" });
      photo.set_aside = false;
      photo.redundant = false;
      cow = await api(`/cows/${cowId}`);
      render();
      toast("Photo gardée : elle compte de nouveau pour sa reconnaissance.");
      refresh("cows").catch(() => {});
    });
  }

  async function saveSide(photo, side) {
    await api(`/photos/${photo.id}`, { method: "PATCH", body: { side } });
    photo.side = side;
    cow = await api(`/cows/${cowId}`);
    renderCoverage();
    renderPhotos();
    refresh("cows").catch(() => {});
  }

  function renderPhotos() {
    const others = store.cows.filter((item) => item.id !== cowId);
    photoCount.textContent = cow.photos || "";
    manage.hidden = !TOUCH || !photos?.length;
    grid.classList.toggle("managing", managing);
    if (!photos) return;
    if (!photos.length) {
      put(grid, empty("Aucune photo", "Ajoutez plusieurs photos prises sous différents angles, à des jours et sous des éclairages différents."));
      return;
    }
    put(grid, ...photos.map((photo) => {
      const suspect = suspicious.get(photo.id);
      const near = suspect && store.cows.find((item) => item.id === suspect.closest);
      const aside = photo.set_aside;
      const repeat = !aside && photo.redundant;
      const keep = aside || repeat ? button("Garder", () => keepPhoto(photo, keep), "secondary small") : null;
      const tile = h("figure", { class: aside ? "photo set-aside" : repeat ? "photo redundant" : suspect ? "photo suspect" : "photo" },
        h("a", { href: photoUrl(photo.id, false), title: photo.source, onClick: (event) => {
          if (event.ctrlKey || event.metaKey || event.shiftKey || event.button !== 0) return;
          event.preventDefault();
          openPhoto(photos.map((item) => ({ id: item.id, source: item.source, caption: photoCaption(item) })), photos.indexOf(photo));
        } },
          h("img", { src: photoUrl(photo.id), alt: photo.source, loading: "lazy", decoding: "async" })),
        h("figcaption", suspect ? {
          title: `Détonne parmi ses photos : ${score(suspect.fit)} de similarité moyenne, contre ${score(suspect.usual)} d'habitude · ${photo.source}`,
        } : { title: photo.source, class: aside || repeat ? null : "plain" },
        aside ? "Mise de côté : ne lui ressemble pas"
          : repeat ? "Doublon : une vue presque identique de la même vidéo est gardée"
          : suspect ? `À vérifier${near ? ` · proche de ${cowLabel(near)}` : ""}` : photoCaption(photo)),
        keep,
        photo.view === "flank" && !aside && !repeat && (!photo.side || !TOUCH || managing) ? sidePicker(photo, (side) => saveSide(photo, side)) : null);
      if (TOUCH && !managing && !suspect && !aside) return tile;
      const move = h("select", {
        class: "photo-move", title: "Déplacer vers une autre vache", "aria-label": "Déplacer vers une autre vache",
        onChange: () => { if (move.value) movePhoto(photo, tile, move.value); },
      }, h("option", { value: "" }, "Déplacer…"), others.map((item) => h("option", { value: item.id }, cowLabel(item))),
      h("option", { value: "new" }, "Nouvelle vache sans numéro"));
      tile.append(move, h("button", { type: "button", class: "photo-remove", title: "Retirer la photo", "aria-label": "Retirer la photo",
        onClick: () => deletePhoto(photo, tile) }, "×"));
      return tile;
    }));
  }

  // The kept copy first, then the server's answer; what did not change stays as it is, with anything being typed.
  async function load() {
    if (cow) {
      render();
      renderProfile();
      const list = await kept(`/cows/${cowId}/photos`);
      if (list && !photos) {
        photos = list;
        renderPhotos();
      }
    }
    const [list] = await Promise.allSettled([api(`/cows/${cowId}/photos`), refresh("cows")]);
    if (!root.isConnected) return;
    const current = store.cows.find((item) => item.id === cowId);
    if (!current || list.reason?.status === 404) {
      toast(list.reason?.message ?? "Cette vache n'existe plus.", "error");
      location.hash = "#/herd";
      return;
    }
    const profileChanged = !same([cow?.name, cow?.birth_date, cow?.milk_exclusions], [current.name, current.birth_date, current.milk_exclusions]);
    const photosChanged = list.value && !same(photos, list.value);
    const changed = !same(cow, current);
    cow = current;
    if (photosChanged) photos = list.value;
    if (changed || photosChanged) render();
    else renderHead();
    if (profileChanged) renderProfile();
    if (!photos) put(grid, h("p", { class: "caption" }, store.offline
      ? "Les photos de cette vache n'ont pas encore été ouvertes sur cet appareil : elles s'afficheront avec le serveur."
      : `Photos indisponibles : ${list.reason?.message}`));
  }

  load().finally(() => initial.remove());
  return store.subscribe(() => { if (cow) put(milk, milkStatus(store.cows.find((item) => item.id === cowId) ?? cow)); });
}
