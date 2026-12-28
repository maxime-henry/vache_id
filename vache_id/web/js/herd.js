import {
  TOUCH, api, busy, button, cowLabel, cowNumberInput, dropTarget, empty, field, filePicker, h, hero,
  keepAwake, localTools, ndjson, numberCow, photoUrl,
  progress, refresh, reveal, revealWhen, score, store, tip, toast, put, waiting } from "./core.js";
import { confirmSheet } from "./confirm.js";
import { activeMilkExclusions, cowProfileEditor, profileDate } from "./cow-profile.js";

const UPLOAD_CHUNK = 8;
// A cow with fewer photos is flagged by the herd check: one side, the other side and the head at least.
const HEALTHY_PHOTOS = 3;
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
      for (const file of batch) form.append("files", file);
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
    type: "search", placeholder: "Nom ou numéro de boucle", value: herdQuery, enterKeyHint: "search",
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
    h("h2", { id: "herd-directory-title" }, "Registre du troupeau"),
    filterGroup,
    field("Rechercher une vache", search), found, initial, rows);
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
  const newCow = button("Ajouter une vache", () => {
    create.hidden = !create.hidden;
    newCow.setAttribute("aria-expanded", String(!create.hidden));
    if (!create.hidden) number.focus();
  }, "primary", { "aria-expanded": "false" });
  const count = h("p", { class: "lead", hidden: true });
  const header = hero("Troupeau", "");
  header.firstChild.append(count);
  const censusAction = h("div", { class: "herd-start-action" });
  const setup = h("section", { class: "card herd-start", "aria-labelledby": "herd-start-title", tabIndex: -1, hidden: true },
    h("h2", { id: "herd-start-title" }, "Recenser le troupeau"),
    h("p", {}, "Filmez les vaches entières, de côté et d'assez près, idéalement en 4K. Les vaches reconnues reçoivent de nouvelles photos ; pour les autres, l’app demande confirmation (C'est 7960 ?) au lieu de créer une fiche toute seule."),
    censusAction);
  const openCensus = button("Recenser", () => {
    setup.hidden = !setup.hidden;
    openCensus.setAttribute("aria-expanded", String(!setup.hidden));
    if (!setup.hidden) setup.focus();
  }, "secondary", { "aria-expanded": "false" });
  const actions = h("div", { class: "row herd-actions" }, newCow, openCensus, films);
  const tasks = h("div", { class: "herd-tasks" });
  const learning = h("div", { class: "herd-learning" });
  const confirmHost = h("div", { class: "confirm-host" });
  const health = h("div", { class: "herd-health" });
  root.append(header, actions, create, setup, report, tasks, learning, directory, health, confirmHost);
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

  // Keep the search mounted while it has focus, even if filtering shortens the page.
  function afterNavBlur() { queueMicrotask(updateDock); }
  window.addEventListener("scroll", updateDock, { passive: true });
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
    if (!store.cows.length) return put(health);
    const run = checkup;
    const head = h("div", { class: "card-head" },
      h("h2", {}, "Qualité du troupeau",
        tip("Repère ce qui peut gêner la reconnaissance de chaque vache : trop peu de photos, des vues toutes tirées d'une même vidéo, des photos qui ressemblent plus à une autre vache qu'à elle-même, des photos qui détonnent parmi les siennes, ou des photos où aucune vache n'a été repérée.",
          h("br"), h("br"), "Chaque photo n'est comparée qu'aux photos des autres vidéos, comme le serait une capture d'un autre jour. Une photo détonne quand sa similarité moyenne avec les autres photos de la vache est inférieure d'au moins 0,1 à l'habituelle (médiane, vaches d'au moins 4 photos) : souvent une autre vache suivie par erreur pendant un recensement.",
          h("br"), h("br"), "Corriger ces points améliore la reconnaissance tout de suite, sans ré-entraîner le modèle.")),
      run?.running ? null : button(run ? "Vérifier à nouveau" : "Vérifier", checkHerd, "secondary small"));
    if (!run) return put(health, h("section", { class: "card" }, head,
      h("p", { class: "caption" }, "Vérifiez si chaque vache a assez de photos, et des photos assez variées, pour être bien reconnue.")));
    const stage = run.running && run.stage && !run.cows
      ? progress(run.stage.done / Math.max(run.stage.total, 1), `${run.stage.type === "locating" ? "Détection des vaches sur les photos" : "Calcul des embeddings"} · ${run.stage.done} sur ${run.stage.total}`)
      : run.running ? waiting("Comparaison des photos…") : null;
    const flagged = (run.cows ?? []).map((item) => ({ item, lines: advice(item) })).filter(({ lines }) => lines.length)
      .sort((a, b) => (b.item.suspects?.length ?? 0) + b.item.misses - (a.item.suspects?.length ?? 0) - a.item.misses
        || a.item.photos - b.item.photos);
    const empty = store.cows.filter((cow) => !cow.photos);
    put(health, h("section", { class: "card" }, head, stage,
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
            cow?.cover_id ? h("img", { src: photoUrl(cow.cover_id), alt: "", loading: "lazy", decoding: "async" }) : h("span", { class: "census-thumb" }),
            h("div", {}, h("strong", {}, cow ? cowLabel(cow) : `Vache ${item.cow_id}`),
              h("ul", {}, lines.map((line) => h("li", {}, line))),
              item.suspects?.length ? h("div", { class: "health-suspects" }, item.suspects.map((suspect) =>
                h("img", { src: photoUrl(suspect.photo_id), alt: "Photo à vérifier", loading: "lazy", decoding: "async" }))) : null,
              closest ? h("span", { class: "caption" }, `La plus ressemblante : ${cowLabel(closest)} (${score(item.closest_score)})`) : null));
        })) : null));
  }

  // Film the herd (or photograph it): the server follows every cow and saves its best views, to the herd cow it
  // clearly is or to a new cow without number. Mistakes are fixed afterwards by naming, merging or moving photos.
  // Files go one at a time: a phone can follow each upload, and a lost connection costs only the file being sent
  // (the census can resume from it). A cow saved from one file is already in the herd for the next.
  function census(files) {
    if (lastCensus && !lastCensus.done) return toast("Un recensement est déjà en cours.", "error");
    if (loadingModels) return toast("Attendez la fin de la vérification du modèle.", "error");
    if (modelError) return toast("Réessayez de vérifier les modèles avant de déposer des fichiers.", "error");
    const model = defaultModel();
    if (!model) return toast("Aucun modèle disponible pour le recensement.", "error");
    lastCensus = { model, files: files.length, pending: [...files], cows: [], unreadable: [], stage: null,
      done: false, error: null };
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
        await refresh("cows");
      } catch (error) {
        toast(`Impossible d'actualiser le troupeau : ${error.message}`, "error");
      }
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
    const asked = run.cows.filter((item) => item.action === "ask" && !item.answered);
    const known = run.cows.filter((item) => item.action === "known");
    const skipped = run.cows.filter((item) => item.action === "skipped");
    const added = known.reduce((sum, item) => sum + item.added, 0);
    const parts = [
      `${plural(known.length, "vache reconnue", "vaches reconnues")}${added ? ` (+${plural(added, "photo", "photos")})` : ""}`,
      asked.length ? plural(asked.length, "à confirmer", "à confirmer") : null,
      skipped.length ? plural(skipped.length, "ignorée", "ignorées") : null,
    ].filter(Boolean);
    slots.stage = h("div", { class: "stage-line", role: "status" });
    put(report, h("section", { class: "card census" },
      h("div", { class: "card-head" },
        h("h2", {}, run.done ? (run.error ? "Recensement interrompu" : "Recensement terminé") : "Recensement en cours",
          tip("Chaque vache est suivie puis comparée au troupeau (moyenne de ses 3 meilleures photos). Reconnue : ses vues s'ajoutent. Incertaine ou inconnue : l'app demande « C'est 7960 ? » au lieu de créer une fiche seule. La boucle jaune, quand elle est lue, oriente les candidats.",
            h("br"), h("br"), "Filmez en pleine résolution quand c'est possible. Une vidéo est lue sur toute sa longueur (jusqu'à 3 images/s, 60 au plus).")),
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
      run.done && asked.length
        ? h("p", { class: "notice" }, "Touchez une vache « à confirmer » pour répondre en un tap.")
        : null,
      run.unreadable.map((item) => h("p", { class: "caption" }, `${item.file} : ${item.message}`)),
      run.model.threshold == null && run.cows.length
        ? h("p", { class: "caption" }, `Le threshold du modèle « ${run.model.name} » n'est pas encore calibré (0.60 par défaut) : vérifiez les vaches reconnues.`)
        : null,
      run.cows.length ? h("div", { class: "census-cows" }, run.cows.map(censusCow)) : null));
    renderStage();
  }

  function askCensusCow(item) {
    if (item.answered) return;
    confirmSheet(confirmHost, {
      candidates: item.candidates?.length ? item.candidates : item.matches ?? [],
      preview: item.preview,
      capture: item.capture,
      track: item.track,
      source: "census",
      title: item.tag?.number ? `C'est ${item.tag.number} ?` : (item.match ? `C'est ${item.match} ?` : undefined),
      onNew: async () => {
        item.answered = true;
        item.action = "created";
        await refresh("cows").catch(() => {});
        view.update();
        loadLearning();
      },
      onDone: async (_result, candidate) => {
        item.answered = true;
        item.action = "known";
        item.cow_id = candidate.cow_id;
        item.name = candidate.name;
        await refresh("cows").catch(() => {});
        view.update();
        loadLearning();
      },
    });
  }

  function censusCow(item) {
    const current = store.cows.find((cow) => cow.id === item.cow_id);
    const waitingAsk = item.action === "ask" && !item.answered;
    const detail = item.action === "created" || (item.answered && item.action === "known" && !current)
      ? `Nouvelle · confirmée`
      : item.action === "known"
        ? `Reconnue ${score(item.score)} · ${item.added ? `+${plural(item.added, "photo", "photos")}` : "déjà à jour"}`
        : waitingAsk
          ? `${item.reason}${item.tag?.number ? ` · boucle ${item.tag.number}` : ""}${item.mixed_tags?.length ? ` · suivi mélangé (${item.mixed_tags.join(", ")})` : ""}`
          : `${item.reason}${item.match ? ` · proche de ${item.match} (${score(item.score)})` : ""}`;
    const label = waitingAsk
      ? (item.tag?.number ? `C'est ${item.tag.number} ?` : item.match ? `C'est ${item.match} ?` : "À confirmer")
      : item.action === "skipped" ? "Ignorée" : current ? cowLabel(current) : item.name;
    if (waitingAsk) {
      return h("button", {
        type: "button", class: "census-cow ask", title: item.file, onClick: () => askCensusCow(item),
      },
        item.preview ? h("img", { src: `data:image/jpeg;base64,${item.preview}`, alt: "" }) : h("span", { class: "census-thumb" }),
        h("strong", {}, label),
        h("span", { class: "caption" }, detail));
    }
    const tag = current ? "a" : "div";
    return h(tag, { class: `census-cow ${item.action}`, href: current ? `#/herd/${current.id}` : null, title: item.file },
      item.preview ? h("img", { src: `data:image/jpeg;base64,${item.preview}`, alt: "" }) : h("span", { class: "census-thumb" }),
      h("strong", {}, label),
      h("span", { class: "caption" }, detail));
  }

  async function loadLearning() {
    if (store.offline) return put(tasks), put(learning);
    try {
      const data = await api("/learning");
      put(tasks, data.film_tasks?.length
        ? h("section", { class: "card herd-tasks-card" },
          h("div", { class: "card-head" },
            h("h2", {}, "À filmer", tip("Comparez face avec face et flanc avec flanc. Plus une vache a de jours et d’angles, plus la reconnaissance est fiable."))),
          h("ul", { class: "film-tasks" }, data.film_tasks.map((task) =>
            h("li", {}, h("a", { href: `#/herd/${task.cow_id}` }, task.text)))))
        : null);
      const bits = [];
      if (data.pending_recalibrate) bits.push("étalonnage à relancer");
      if (data.retrain_ready) bits.push("assez de confirmations pour réentraîner");
      else if (data.confirmations_since > 0) {
        bits.push(`${data.confirmations_since}/${data.auto_retrain_at} confirmations avant réentraînement`);
      }
      put(learning, bits.length || localTools()
        ? h("section", { class: "card" },
          h("div", { class: "card-head" }, h("h2", {}, "Apprentissage",
            tip("Chaque confirmation du jour compte. Après un changement, réétalonnez le threshold. Quand assez de confirmations sont accumulées, réentraînez sur le PC."))),
          bits.length ? h("p", {}, bits.join(" · "), ".") : h("p", { class: "caption" }, "En attente de confirmations."),
          localTools() ? h("div", { class: "row" },
            data.pending_recalibrate
              ? button("Réétalonner", (event) => busy(event.currentTarget, async () => {
                for await (const step of ndjson("/learning/recalibrate")) {
                  if (step.type === "recalibrated") {
                    toast(`Threshold ${step.threshold}.`);
                    await refresh("models", "modelOptions", "status").catch(() => {});
                    loadLearning();
                  }
                }
              }), "primary")
              : null,
            data.retrain_ready
              ? h("a", { class: "button secondary", href: "#/train" }, "Réentraîner")
              : null)
            : h("p", { class: "caption" }, "Réétalonnage et entraînement : sur le PC (vue expert)."))
        : null);
    } catch {
      put(tasks);
      put(learning);
    }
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
        cow.cover_id ? h("img", { src: photoUrl(cow.cover_id), alt: "", loading: "lazy", decoding: "async" })
          : h("span", { class: "herd-thumb", "aria-hidden": "true" }, "—"),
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

  function render() {
    const photos = store.cows.reduce((sum, cow) => sum + cow.photos, 0);
    count.hidden = false;
    count.textContent = store.cows.length
      ? `${plural(store.cows.length, "vache", "vaches")} · ${plural(photos, "photo", "photos")}`
      : "Votre troupeau est vide.";
    renderReport();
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
    if (store.cows === shown) return;
    shown = store.cows;
    render();
  });
  view.update();
  if (store.cows.length) renderCows();
  loadModels();
  loadLearning();
  refresh("cows").catch((error) => toast(error.message, "error")).finally(() => initial.remove());
  return () => {
    unsubscribe();
    window.removeEventListener("scroll", updateDock);
    window.removeEventListener("resize", updateDock);
    nav.removeEventListener("focusout", afterNavBlur);
    showDock(false);
    dock.remove();
    if (censusView === view) censusView = null;
  };
}

function cowView(root, cowId) {
  let cow = null;
  let photos = [];
  const title = h("h1");
  const lead = h("p", { class: "lead" });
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
  const photoHead = h("div", { class: "row between photo-head", hidden: true }, h("h2", {}, "Photos"), manage);
  root.append(
    h("a", { class: "back", href: "#/herd" }, "‹ Troupeau"),
    h("header", { class: "hero" }, h("div", {}, title, lead),
      h("div", { class: "hero-actions" }, button("Ajouter des photos ou une vidéo", () => picker.click()), editNumber, mergeButton, remove, picker)),
    editTag, merge, profile, status, photoHead, grid,
  );
  dropTarget(root, add);

  function renderProfile(focus = false) {
    put(profile, cowProfileEditor(cow, (updated) => {
      cow = updated;
      put(title, cowLabel(cow));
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
    cow.photos -= 1;
    setTimeout(render, 160);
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
      refresh("cows").catch(() => {});
    } catch (error) {
      toast(error.message, "error");
      render();
    }
  }

  function render() {
    const others = store.cows.filter((item) => item.id !== cowId);
    put(title, cowLabel(cow));
    title.classList.toggle("unnamed-title", cow.unnamed);
    editNumber.textContent = cow.unnamed ? "Donner un numéro" : "Modifier le numéro";
    mergeButton.hidden = !others.length;
    put(target, h("option", { value: "" }, "Même vache que…"), others.map((item) => h("option", { value: item.id }, cowLabel(item))));
    checkMerge();
    lead.textContent = `${cow.photos} photo${cow.photos > 1 ? "s" : ""} · ${cow.unnamed
      ? "Cette vache n'a pas encore de numéro : donnez-lui celui de sa boucle. S'il existe déjà, les deux fiches sont réunies."
      : TOUCH
        ? "Ajoutez des photos ou de courtes vidéos depuis l'appareil photo ou la photothèque."
        : "Déposez des photos ou de courtes vidéos n'importe où sur cette page."} Les vidéos ajoutent environ une image par seconde (30 au maximum).`;
    renderPhotos();
  }

  function renderPhotos() {
    const others = store.cows.filter((item) => item.id !== cowId);
    photoHead.hidden = !TOUCH || !photos.length;
    if (!photos.length) {
      put(grid, empty("Aucune photo", "Ajoutez plusieurs photos prises sous différents angles, à des jours et sous des éclairages différents."));
      return;
    }
    put(grid, ...photos.map((photo) => {
      const suspect = suspicious.get(photo.id);
      const near = suspect && store.cows.find((item) => item.id === suspect.closest);
      const tile = h("figure", { class: suspect ? "photo suspect" : "photo" },
        h("a", { href: photoUrl(photo.id, false), target: "_blank", rel: "noopener" },
          h("img", { src: photoUrl(photo.id), alt: photo.source, loading: "lazy", decoding: "async" })),
        h("figcaption", suspect ? {
          title: `Détonne parmi ses photos : ${score(suspect.fit)} de similarité moyenne, contre ${score(suspect.usual)} d'habitude · ${photo.source}`,
        } : {}, suspect ? `À vérifier${near ? ` · proche de ${cowLabel(near)}` : ""}` : photo.source));
      if (TOUCH && !managing && !suspect) return tile;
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

  async function load() {
    try {
      [cow, photos] = await Promise.all([api(`/cows/${cowId}`), api(`/cows/${cowId}/photos`), refresh("cows")]);
      render();
      renderProfile();
    } catch (error) {
      toast(error.message, "error");
      location.hash = "#/herd";
    }
  }

  load().finally(() => initial.remove());
}
