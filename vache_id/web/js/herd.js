import {
  MEDIA_PATTERN, TOUCH, api, busy, button, dropTarget, empty, filePicker, h, hero, keepAwake, nameCow, ndjson, photoUrl,
  progress, refresh, score, store, tip, toast, put, waiting } from "./core.js";

const UPLOAD_CHUNK = 8;
// A cow with fewer photos is flagged by the herd check: one side, the other side and the head at least.
const HEALTHY_PHOTOS = 3;
// The latest herd census, kept while moving between the herd and its cows so its report stays visible, and the
// herd list currently shown, which the running census keeps up to date.
let lastCensus = null;
let censusView = null;
// Photos the latest herd check found out of place in their cow (photo id → that check's suspect entry), marked on
// the cow page where they can be moved or removed.
const suspicious = new Map();

const plural = (count, one, many) => `${count} ${count === 1 ? one : many}`;
const isClip = (file) => /\.(mp4|mov|m4v|avi)$/i.test(file.name);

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
  const status = h("div");
  const report = h("div");
  const pending = h("section", { class: "herd-section", tabIndex: -1, hidden: true, "aria-labelledby": "herd-identify-heading" });
  const namedHead = h("div");
  const initial = h("div", { class: "card loading-card", role: "status" }, waiting("Chargement du troupeau…"));
  const grid = h("div", { class: "cow-grid" }, initial);
  const folder = filePicker({ multiple: true, directory: true, onFiles: importFolder });
  const films = filePicker({ multiple: true, onFiles: census });
  const name = h("input", { placeholder: "Nom ou numéro de boucle", "aria-label": "Nom ou numéro de boucle",
    maxLength: 80, required: true, enterKeyHint: "done" });
  const saveCow = h("button", { class: "button primary", type: "submit" }, "Créer la fiche");
  const create = h("form", {
    class: "inline-form", hidden: true,
    onSubmit: (event) => {
      event.preventDefault();
      if (saveCow.disabled) return;
      busy(saveCow, async () => {
        const cow = await api("/cows", { method: "POST", body: { name: name.value } });
        location.hash = `#/herd/${cow.id}`;
      }, "Création…");
    },
  }, name, saveCow);
  const censusButton = button("Choisir des vidéos ou des photos", () => films.click());
  const newCow = button("Ajouter une vache", () => {
    create.hidden = !create.hidden;
    newCow.setAttribute("aria-expanded", String(!create.hidden));
    if (!create.hidden) name.focus();
  }, "secondary", { "aria-expanded": "false" });
  // Mobile browsers (iOS Safari included) cannot pick a folder.
  const importButton = TOUCH ? null : button("Importer un dossier", () => folder.click(), "secondary",
    { title: "Un sous-dossier par vache : le nom du sous-dossier devient le nom de la vache." });
  const count = h("p", { class: "lead", hidden: true });
  const header = hero("Troupeau", "");
  header.firstChild.append(count);
  const censusAction = h("div", { class: "herd-start-action" });
  const setup = h("section", { class: "card herd-start", "aria-labelledby": "herd-start-title" },
    h("h2", { id: "herd-start-title" }, "Recenser le troupeau"),
    h("p", {}, "Filmez les vaches entières, de côté et d'assez près. Les nouvelles vaches repérées seront ajoutées sans numéro ; vous pourrez saisir leur numéro de boucle ensuite."),
    censusAction);
  const actions = h("div", { class: "row herd-actions" }, newCow, importButton, folder, films);
  const health = h("div", { class: "herd-health" });
  root.append(header, setup, actions, create, status, report, pending, health, namedHead, grid);
  dropTarget(root, census);
  // The latest herd check while this page is open: { running, stage, cows, error }.
  let checkup = null;
  let loadingModels = true;
  let modelError = null;
  const defaultModel = () => store.models.find((model) => model.default) ?? store.models.at(-1);

  const install = button("Installer DINOv2", () => busy(install, async () => {
    await api("/models", { method: "POST", body: { backbone: "dinov2" } });
    await loadModels();
    if (document.activeElement === document.body) censusButton.focus();
  }, "Installation…"));

  function renderSetup() {
    if (loadingModels) return put(censusAction, h("p", { class: "caption", role: "status" }, waiting("Vérification du modèle…")));
    if (modelError) return put(censusAction, h("p", { class: "notice error", role: "alert" }, `Impossible de vérifier les modèles : ${modelError}`),
      button("Réessayer", loadModels, "secondary"));
    if (!defaultModel()) return put(censusAction, h("p", { class: "caption" }, "Pour le premier recensement, installez le modèle recommandé (environ 88 Mo, une seule fois). Vous pouvez aussi ajouter une vache à la main sans modèle."),
      install);
    put(censusAction, censusButton, TOUCH ? null : h("p", { class: "caption" }, "Vous pouvez aussi déposer les fichiers sur cette page."));
  }

  async function loadModels() {
    loadingModels = true;
    modelError = null;
    renderSetup();
    try {
      await refresh("models");
    } catch (error) {
      modelError = error.message;
    } finally {
      loadingModels = false;
      renderSetup();
    }
  }

  async function checkHerd() {
    try {
      await refresh("models");
    } catch (error) {
      return toast(error.message, "error");
    }
    const model = defaultModel();
    if (!model) return toast("Ajoutez d'abord un modèle (onglet Modèles) : c'est lui qui compare les photos.", "error");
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
    const name = (id) => store.cows.find((cow) => cow.id === id)?.name ?? "une autre vache";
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
          h("div", {}, h("strong", {}, cow.name), h("ul", {}, h("li", {}, "Aucune photo : elle ne peut pas être reconnue."))))),
        flagged.map(({ item, lines }) => {
          const cow = store.cows.find((entry) => entry.id === item.cow_id);
          const closest = store.cows.find((entry) => entry.id === item.closest);
          return h("a", { class: "health-cow", href: `#/herd/${item.cow_id}` },
            cow?.cover_id ? h("img", { src: photoUrl(cow.cover_id), alt: "", loading: "lazy", decoding: "async" }) : h("span", { class: "census-thumb" }),
            h("div", {}, h("strong", {}, cow?.name ?? `Vache ${item.cow_id}`),
              h("ul", {}, lines.map((line) => h("li", {}, line))),
              item.suspects?.length ? h("div", { class: "health-suspects" }, item.suspects.map((suspect) =>
                h("img", { src: photoUrl(suspect.photo_id), alt: "Photo à vérifier", loading: "lazy", decoding: "async" }))) : null,
              closest ? h("span", { class: "caption" }, `La plus ressemblante : ${closest.name} (${score(item.closest_score)})`) : null));
        })) : null));
  }

  async function importFolder(files) {
    const groups = new Map();
    for (const file of files) {
      const parts = file.webkitRelativePath.split("/");
      if (!MEDIA_PATTERN.test(file.name) || parts.length < 2) continue;
      const cow = parts.at(-2);
      if (!groups.has(cow)) groups.set(cow, []);
      groups.get(cow).push(file);
    }
    if (!groups.size) return toast("Aucune photo ni vidéo trouvée dans ce dossier.", "error");
    const total = [...groups.values()].reduce((sum, list) => sum + list.length, 0);
    let done = 0;
    const totals = { added: 0, duplicates: 0, failed: [] };
    importButton.disabled = true;
    try {
      const existing = new Map(store.cows.map((cow) => [cow.name.toLowerCase(), cow]));
      for (const [cowName, list] of groups) {
        put(status, h("div", { class: "card" }, progress(done / total, `Import de ${cowName} · ${done} sur ${total} fichiers`)));
        const cow = existing.get(cowName.toLowerCase()) ?? await api("/cows", { method: "POST", body: { name: cowName } });
        const result = await upload(cow.id, list, (count, detail) => {
          put(status, h("div", { class: "card" }, progress((done + count) / total, `Import de ${cowName} · ${detail ?? `${done + count} sur ${total} fichiers`}`)));
        });
        done += list.length;
        totals.added += result.added;
        totals.duplicates += result.duplicates;
        totals.failed.push(...result.failed);
        await refresh("cows");
      }
      summarize(totals);
    } catch (error) {
      toast(error.message, "error");
    } finally {
      importButton.disabled = false;
      put(status);
      await refresh("cows", "status").catch(() => {});
    }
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
    if (!model) return toast("Installez d'abord DINOv2 ou ajoutez un modèle dans l'onglet Modèles.", "error");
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
    update: () => { censusButton.disabled = Boolean(lastCensus && !lastCensus.done); renderReport(); },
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
    const created = run.cows.filter((item) => item.action === "created");
    const known = run.cows.filter((item) => item.action === "known");
    const skipped = run.cows.filter((item) => item.action === "skipped");
    const added = known.reduce((sum, item) => sum + item.added, 0);
    const parts = [
      plural(created.length, "nouvelle vache sans numéro", "nouvelles vaches sans numéro"),
      `${plural(known.length, "vache reconnue", "vaches reconnues")}${added ? ` (+${plural(added, "photo", "photos")})` : ""}`,
      skipped.length ? plural(skipped.length, "ignorée", "ignorées") : null,
    ].filter(Boolean);
    slots.stage = h("div", { class: "stage-line", role: "status" });
    put(report, h("section", { class: "card census" },
      h("div", { class: "card-head" },
        h("h2", {}, run.done ? (run.error ? "Recensement interrompu" : "Recensement terminé") : "Recensement en cours",
          tip("Chaque vache repérée est suivie d'une image à l'autre, puis comparée au troupeau avec le modèle « ", run.model.name,
            " ». Reconnue (score au-dessus du threshold, avec la marge) : ses meilleures vues s'ajoutent à ses photos. Une inconnue devient une vache sans numéro si elle est bien visible (au moins deux bonnes vues pour une vidéo qui fournit plusieurs images). Incertaine ou mal vue : elle est ignorée.",
            h("br"), h("br"), "Une même vache vue dans plusieurs fichiers n'est enregistrée qu'une fois. Une vidéo est lue sur toute sa longueur : jusqu'à 3 images par seconde, la plus nette de chaque instant (60 au plus). Filmez lentement, bien éclairé ; 1080p suffit.")),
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
      run.done && created.length && store.cows.some((cow) => cow.unnamed)
        ? button("Numéroter les nouvelles vaches", () => {
          pending.focus({ preventScroll: true });
          pending.scrollIntoView({ block: "start" });
        })
        : null,
      run.unreadable.map((item) => h("p", { class: "caption" }, `${item.file} : ${item.message}`)),
      run.model.threshold == null && run.cows.length
        ? h("p", { class: "caption" }, `Le threshold du modèle « ${run.model.name} » n'est pas encore calibré (0.60 par défaut) : vérifiez les vaches reconnues, ou calibrez-le (Modèles → Évaluer sur le troupeau).`)
        : null,
      run.cows.length ? h("div", { class: "census-cows" }, run.cows.map(censusCow)) : null));
    renderStage();
  }

  function censusCow(item) {
    const current = store.cows.find((cow) => cow.id === item.cow_id);
    const detail = item.action === "created"
      ? `Nouvelle · ${plural(item.added, "photo", "photos")}`
      : item.action === "known"
        ? `Reconnue ${score(item.score)} · ${item.added ? `+${plural(item.added, "photo", "photos")}` : "déjà à jour"}`
        : `${item.reason}${item.match ? ` · proche de ${item.match} (${score(item.score)})` : ""}`;
    const tag = current ? "a" : "div";
    return h(tag, { class: `census-cow ${item.action}`, href: current ? `#/herd/${current.id}` : null, title: item.file },
      item.preview ? h("img", { src: `data:image/jpeg;base64,${item.preview}`, alt: "" }) : h("span", { class: "census-thumb" }),
      h("strong", {}, item.action === "skipped" ? "Ignorée" : current?.name ?? item.name),
      h("span", { class: "caption" }, detail));
  }

  function unnamedCard(cow) {
    const input = h("input", { placeholder: "N° de boucle", maxLength: 80, required: true, enterKeyHint: "done", "aria-label": `Numéro de ${cow.name}` });
    const save = h("button", { class: "button primary small", type: "submit" }, "Valider");
    const form = h("form", {
      class: "name-form",
      onSubmit: (event) => {
        event.preventDefault();
        if (save.disabled) return;
        busy(save, async () => {
          const named = await nameCow(cow, input.value);
          if (!named) return;
          toast(named.id === cow.id ? `${named.name} enregistrée.` : `Réunie avec ${named.name}.`);
          await refresh("cows");
        });
      },
    }, input, save);
    return h("div", { class: "cow-card unnamed" },
      h("a", { href: `#/herd/${cow.id}` },
        cow.cover_id ? h("img", { src: photoUrl(cow.cover_id), alt: "", loading: "lazy", decoding: "async" }) : h("div", { class: "cover-empty" }, "Aucune photo")),
      h("div", { class: "cow-card-body" }, h("strong", {}, cow.name),
        h("span", { class: "muted" }, plural(cow.photos, "photo", "photos"))),
      form);
  }

  function render() {
    const photos = store.cows.reduce((sum, cow) => sum + cow.photos, 0);
    const unnamed = store.cows.filter((cow) => cow.unnamed);
    const named = store.cows.filter((cow) => !cow.unnamed);
    count.hidden = false;
    count.textContent = store.cows.length
      ? `${plural(store.cows.length, "vache", "vaches")} · ${plural(photos, "photo", "photos")}`
      : "Votre troupeau est vide.";
    renderReport();
    renderHealth();
    pending.hidden = !unnamed.length;
    put(pending, unnamed.length ? [
      h("div", { class: "card-head" }, h("h2", { id: "herd-identify-heading" }, `À identifier · ${unnamed.length}`,
        tip("Ces vaches ont été trouvées par un recensement ou par un test, mais n'ont pas encore de numéro. Elles servent déjà à la reconnaissance. Avant d'entraîner un modèle, numérotez-les ou fusionnez les doublons : une vache enregistrée deux fois apprend au modèle à la distinguer d'elle-même."))),
      h("p", { class: "caption" }, "Saisissez le numéro de boucle de chaque vache. Si le numéro existe déjà, vous pourrez confirmer la fusion des fiches."),
      h("div", { class: "cow-grid" }, unnamed.map(unnamedCard)),
    ] : null);
    put(namedHead, unnamed.length && named.length ? h("div", { class: "card-head" }, h("h2", {}, `Identifiées · ${named.length}`)) : null);
    put(grid, ...named.map((cow) => h("a", { class: "cow-card", href: `#/herd/${cow.id}` },
      cow.cover_id ? h("img", { src: photoUrl(cow.cover_id), alt: "", loading: "lazy", decoding: "async" }) : h("div", { class: "cover-empty" }, "Aucune photo"),
      h("div", { class: "cow-card-body" }, h("strong", {}, cow.name),
        h("span", { class: "muted" }, `${cow.photos} photo${cow.photos > 1 ? "s" : ""}`)))));
  }

  let shown = store.cows;
  const unsubscribe = store.subscribe(() => {
    if (store.cows === shown) return;
    shown = store.cows;
    render();
  });
  view.update();
  loadModels();
  refresh("cows").catch((error) => toast(error.message, "error")).finally(() => initial.remove());
  return () => {
    unsubscribe();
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
  const status = h("div");
  const picker = filePicker({ multiple: true, onFiles: add });
  const rename = button("Renommer", startRename, "secondary");
  const target = h("select");
  const merge = h("form", {
    class: "inline-form", hidden: true,
    onSubmit: (event) => { event.preventDefault(); mergeInto(); },
  }, target, h("button", { class: "button primary small", type: "submit" }, "Fusionner"));
  const mergeButton = button("Fusionner avec…", () => { merge.hidden = !merge.hidden; if (!merge.hidden) target.focus(); }, "secondary",
    { title: "La même vache enregistrée deux fois : réunir ses photos dans une seule fiche." });
  const remove = button("Supprimer la vache", () => busy(remove, async () => {
    if (!confirm(`Supprimer ${cow.name} et ses ${cow.photos} photos ? Cette action est irréversible.`)) return;
    await api(`/cows/${cowId}`, { method: "DELETE" });
    toast(`${cow.name} a été supprimée.`);
    location.hash = "#/herd";
  }), "destructive");
  root.append(
    h("a", { class: "back", href: "#/herd" }, "‹ Troupeau"),
    h("header", { class: "hero" }, h("div", {}, title, lead),
      h("div", { class: "hero-actions" }, button("Ajouter des photos ou une vidéo", () => picker.click()), rename, mergeButton, remove, picker)),
    merge, status, grid,
  );
  dropTarget(root, add);

  function startRename() {
    const input = h("input", { value: cow.unnamed ? "" : cow.name, placeholder: "N° de boucle", maxLength: 80, class: "title-input" });
    const save = async () => {
      if (input.value.trim() && input.value !== cow.name) {
        try {
          const named = await nameCow(cow, input.value);
          if (named && named.id !== cowId) {
            toast(`Réunie avec ${named.name}.`);
            location.hash = `#/herd/${named.id}`;
            return;
          }
          cow = named ?? cow;
        } catch (error) {
          toast(error.message, "error");
        }
      }
      render();
    };
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") input.blur();
      if (event.key === "Escape") { input.value = cow.unnamed ? "" : cow.name; input.blur(); }
    });
    input.addEventListener("blur", save, { once: true });
    put(title, input);
    input.select();
  }

  async function mergeInto() {
    const into = store.cows.find((item) => item.id === Number(target.value));
    if (!into) return toast("Choisissez la vache avec laquelle fusionner.", "error");
    if (!confirm(`Réunir ${cow.name} et ${into.name} ? Les ${plural(cow.photos, "photo", "photos")} de ${cow.name} passent à ${into.name}.`)) return;
    try {
      const merged = await api(`/cows/${cowId}/merge`, { method: "POST", body: { into: into.id } });
      toast(`Réunie avec ${merged.name}.`);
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
      toast(`Photo déplacée vers ${destination.name}.`);
      refresh("cows").catch(() => {});
    } catch (error) {
      toast(error.message, "error");
      render();
    }
  }

  function render() {
    const others = store.cows.filter((item) => item.id !== cowId);
    put(title, cow.name);
    title.classList.toggle("unnamed-title", cow.unnamed);
    rename.textContent = cow.unnamed ? "Donner un numéro" : "Renommer";
    mergeButton.hidden = !others.length;
    put(target, h("option", { value: "" }, "Même vache que…"), others.map((item) => h("option", { value: item.id }, item.name)));
    lead.textContent = `${cow.photos} photo${cow.photos > 1 ? "s" : ""} · ${cow.unnamed
      ? "Cette vache n'a pas encore de numéro : donnez-lui celui de sa boucle. S'il existe déjà, les deux fiches sont réunies."
      : TOUCH
        ? "Ajoutez des photos ou de courtes vidéos depuis l'appareil photo ou la photothèque."
        : "Déposez des photos ou de courtes vidéos n'importe où sur cette page."} Les vidéos ajoutent environ une image par seconde (30 au maximum).`;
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
        } : {}, suspect ? `À vérifier${near ? ` · proche de ${near.name}` : ""}` : photo.source));
      const move = h("select", {
        class: "photo-move", title: "Déplacer vers une autre vache", "aria-label": "Déplacer vers une autre vache",
        onChange: () => { if (move.value) movePhoto(photo, tile, move.value); },
      }, h("option", { value: "" }, "Déplacer…"), others.map((item) => h("option", { value: item.id }, item.name)),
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
    } catch (error) {
      toast(error.message, "error");
      location.hash = "#/herd";
    }
  }

  load().finally(() => initial.remove());
}
