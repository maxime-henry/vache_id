import { fingerprint, scatter } from "./charts.js";
import { milkStatus } from "./cow-profile.js";
import {
  DEFAULT_MARGIN, FALLBACK_THRESHOLD, TOUCH, VIEW_NAMES, api, busy, button, cowColor, cowLabel, date, dayOf,
  decide as rule, dropTarget, empty, filePicker, h, identify, localTools, percent, progress, refresh, reveal,
  score, segmented, store, tip, toast, ndjson, photoUrl, put, waiting } from "./core.js";
import { COMPUTE_KEY, DEVICE_LABEL, HERE, openLocal, preferredCompute } from "./ondevice.js";
import { confirm, forget } from "./outbox.js";
import { answered, cowQuestion, tagChip } from "./question.js";

const TOP_FEATURES = 20;
const isVideo = (file) => file.type.startsWith("video/") || /\.(mp4|mov|m4v|avi)$/i.test(file.name);

const signed = (value) => `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(4)}`;
const sum = (values) => values.reduce((total, value) => total + value, 0);
const plural = (count, one, many) => `${count} ${count === 1 ? one : many}`;

export default function photoView(root, modelParam) {
  const state = { modelId: null, threshold: FALLBACK_THRESHOLD, margin: DEFAULT_MARGIN, compute: preferredCompute(),
    run: null, timer: null, sorted: false, fingerprint: null };
  const initial = h("div", { class: "card loading-card", role: "status" }, waiting("Chargement des modèles…"));
  const results = h("div", { class: "results" }, initial);
  // Model, threshold and margin are expert settings: only on the PC running Vache ID. Elsewhere the default model
  // decides with its own threshold. Where photos are computed (this phone or the server) is everyone's choice.
  const computeChoice = h("div", { class: "card compute-choice", hidden: true });
  const settings = h("div", { class: "toolbar" });
  const toolbar = h("details", { class: "card expert", hidden: true },
    h("summary", {}, "Réglages experts", h("span", { class: "caption" }, " · modèle, seuil")), settings);
  const picker = filePicker({ onFiles: ([file]) => start(file) });
  const drop = h("label", { class: "dropzone", hidden: true }, picker,
    h("strong", {}, TOUCH ? "Prendre ou choisir une photo ou une vidéo" : "Déposez une photo ou une vidéo"),
    h("span", {}, TOUCH
      ? "Appareil photo ou photothèque · chaque vache visible est repérée et reconnue séparément"
      : "ou cliquez pour choisir · chaque vache visible est repérée et reconnue séparément"));
  dropTarget(drop, ([file]) => start(file));

  root.append(drop, computeChoice, toolbar, results);

  const model = () => store.modelOptions.find((item) => item.id === state.modelId);
  // The threshold and the margin only change the verdicts: they show up with the first capture.
  let tuning = [];
  const renderTuning = () => tuning.forEach((element) => reveal(element, Boolean(state.run && !state.run.error)));

  function renderToolbar() {
    const current = model();
    toolbar.hidden = !localTools();
    const select = h("select", {
      onChange: () => { choose(select.value); start(state.run?.file); },
    }, store.modelOptions.map((item) => h("option", { value: item.id, selected: item.id === state.modelId }, item.name)));
    const value = h("output", {}, state.threshold.toFixed(2));
    const save = button("Enregistrer pour ce modèle", () => busy(save, async () => {
      await api(`/models/${state.modelId}`, { method: "PATCH", body: { threshold: state.threshold } });
      await refresh("modelOptions");
      renderToolbar();
      toast("Threshold enregistré.");
    }), "plain small");
    const showSave = () => localTools() && (current?.threshold == null || Math.abs(current.threshold - state.threshold) >= 0.0005);
    save.hidden = !showSave();
    const range = h("input", {
      type: "range", min: 0, max: 1, step: 0.005, value: state.threshold,
      onInput: () => {
        state.threshold = Number(range.value);
        value.textContent = state.threshold.toFixed(2);
        save.hidden = !showSave();
        renderVerdicts();
      },
    });
    const marginValue = h("output", {}, state.margin.toFixed(2));
    const marginRange = h("input", {
      type: "range", min: 0, max: 0.2, step: 0.005, value: state.margin,
      onInput: () => {
        state.margin = Number(marginRange.value);
        marginValue.textContent = state.margin.toFixed(2);
        renderVerdicts();
      },
    });
    tuning = [
      h("label", { class: "field grow" },
        h("span", { class: "field-label" }, "Threshold de décision",
          tip(h("b", {}, "Score de similarité minimum"), " pour accepter la vache la plus proche. En dessous, la capture est déclarée « vache inconnue ».",
            h("br"), h("br"), "Plus haut : moins de fausses identifications, mais plus de vraies vaches rejetées. Plus bas : l'inverse.",
            h("br"), h("br"), "« Calibré » indique que le modèle a un threshold enregistré. Glisser ici change la décision pour cette analyse.",
            localTools() ? " Enregistrez le threshold pour l'appliquer aux prochaines analyses." : null),
          h("span", { class: "muted" }, current?.threshold != null ? " · calibré" : " · pas encore calibré"), value),
        range),
      h("label", { class: "field" },
        h("span", { class: "field-label" }, "Marge",
          tip(h("b", {}, "Avance minimum"), " de la vache la plus proche sur la deuxième. En dessous, la réponse est « incertaine » plutôt qu'un nom, même au-dessus du threshold.",
            h("br"), h("br"), "Sur les photos du troupeau, toutes les mauvaises réponses avaient une avance de 0.036 au plus : 0.05 les écarte toutes, au prix de quelques bonnes réponses. Mettez 0 pour décider sur le threshold seul."),
          marginValue),
        marginRange),
      h("div", { class: "toolbar-action" }, save),
    ];
    put(settings,
      h("label", { class: "field grow" }, h("span", { class: "field-label" }, "Modèle",
        tip("Le réseau qui transforme chaque image en embedding (une liste de 512 nombres). Chaque modèle a son propre threshold et son propre index des photos du troupeau : changer de modèle relance l'analyse.")),
      select),
      tuning,
    );
    renderTuning();
    renderCompute();
  }

  function renderCompute() {
    computeChoice.hidden = !store.modelOptions.length;
    put(computeChoice, h("div", { class: "field" },
      h("span", { class: "field-label" }, "Calcul des photos",
        tip(`Sur ${HERE} : la photo reste ici et le modèle utilise le dernier troupeau enregistré sur l'appareil. `,
          "Le serveur est nécessaire pour les vidéos, la lecture des boucles et l'analyse détaillée.")),
      store.offline ? h("span", {}, `${DEVICE_LABEL} · hors ligne`)
        : segmented([{ value: "device", label: DEVICE_LABEL }, { value: "server", label: "Serveur" }], state.compute, (value) => {
          if (state.compute === value) return;
          state.compute = value;
          localStorage.setItem(COMPUTE_KEY, value);
          if (state.run && !isVideo(state.run.file)) start(state.run.file);
        })));
  }

  function choose(modelId) {
    state.modelId = modelId;
    state.threshold = model()?.threshold ?? FALLBACK_THRESHOLD;
    renderToolbar();
  }

  async function start(file) {
    if (!file) return;
    if (!state.modelId) return toast("Ajoutez d'abord un modèle.", "error");
    pause();
    const video = isVideo(file);
    const run = state.run = {
      file, frames: [], tracks: new Map(), track: null, gallery: null, indexing: null,
      selected: 0, follow: true, complete: false, error: null, device: !video && state.compute === "device", step: null, kept: null,
      // The server keeps each cow's good views under `capture`; `tags` holds what her ear tag said; `saved` maps
      // tracks to the answers given, `correcting` the named cows the operator says are someone else.
      capture: null, tags: new Map(), saved: new Map(), correcting: new Set(), skipped: new Set(),
    };
    renderResults();
    try {
      // Whether the server is there decides where the photo goes.
      if (!run.device) await ready;
      if (run !== state.run) return;
      run.device ||= !video && store.offline;
      if (run.device) return await analyzePhoto(run);
      if (store.offline) throw new Error("L’analyse des vidéos nécessite le serveur. Choisissez une photo pour identifier une vache hors ligne.");
      const form = new FormData();
      form.append("file", file);
      form.append("model_id", state.modelId);
      form.append("taken", await dayOf(file));
      for await (const event of ndjson("/recognize", form)) {
        if (run !== state.run) return;
        if (event.type === "model") {
          run.capture = event.capture;
        } else if (event.type === "locating" || event.type === "indexing") {
          run.indexing = event;
          renderStage();
        } else if (event.type === "gallery") {
          run.gallery = event;
          run.indexing = null;
          renderStage();
        } else if (event.type === "frame") {
          run.frames.push(event);
          for (const cow of event.cows) run.tracks.set(cow.track, cow);
          run.track ??= event.cows[0]?.track ?? null;
          if (run.follow) run.selected = run.frames.length - 1;
          if (run.frames.length === 1) renderResults();
          else { renderFilm(); renderSelected(); }
        } else if (event.type === "tags") {
          run.tags.set(event.track, event);
          if (run.frames.length) renderVerdicts();
        } else if (event.type === "done") {
          run.complete = true;
          renderSelected();
          renderStage();
        }
      }
      if (!run.complete) throw new Error("La connexion a été coupée avant la fin de l’analyse.");
    } catch (error) {
      if (run !== state.run) return;
      run.error = error.message;
      renderResults();
    }
  }

  async function analyzePhoto(run) {
    const active = () => run === state.run && root.isConnected;
    const step = (label, fraction) => {
      if (!active()) return;
      run.step = { label, fraction };
      renderStage();
    };
    const loaded = await openLocal(state.modelId, step, { preferKept: true, active });
    if (!loaded || !active()) return;
    step(`Analyse de la photo sur ${HERE}`, null);
    const frame = await loaded.local.photo(run.file);
    if (!active()) return;
    run.kept = loaded.kept;
    run.frames.push(frame);
    for (const cow of frame.cows) run.tracks.set(cow.track, cow);
    run.track = frame.cows[0]?.track ?? null;
    run.complete = true;
    renderResults();
  }

  const slots = {};

  function cardHead(title, help, ...extra) {
    return h("div", { class: "card-head" }, h("h2", {}, title, help && tip(help)), ...extra);
  }

  function renderResults() {
    const run = state.run;
    drop.classList.toggle("compact", Boolean(run));
    renderTuning();
    for (const key of Object.keys(slots)) delete slots[key];
    if (!run) return put(results);
    if (run.error) {
      return put(results, h("div", { class: "card notice error" }, h("strong", {}, "Impossible de traiter cette capture. "), run.error));
    }
    slots.stage = h("div", { class: "stage-line", role: "status" });
    if (!run.frames.length) {
      put(results, h("div", { class: "card loading-card" }, slots.stage));
      return renderStage();
    }
    slots.scene = h("div", { class: "scene" });
    slots.tracks = h("div", { class: "tracks" });
    slots.film = h("div", { class: "film" });
    slots.frameLabel = h("span", { class: "muted" });
    slots.play = button("Lecture", togglePlay, "secondary small");
    slots.decision = h("div", { class: "decision" });
    const overview = h("div", { class: "grid two" },
      h("section", { class: "card" },
        cardHead("Vaches repérées", `Chaque vache trouvée par le détecteur est encadrée puis reconnue séparément. Pour une vidéo, environ une image par seconde est analysée (20 au maximum) et chaque vache est suivie d'une image à l'autre : ses embeddings sont moyennés pour elle seule. ${TOUCH ? "Touchez" : "Cliquez sur"} un cadre ou une vache pour afficher son analyse.`, slots.stage),
        slots.scene,
        slots.tracks,
        h("div", { class: "row between" }, slots.frameLabel, slots.play),
        slots.film),
      h("section", { class: "card" }, cardHead("Décision", "Le score d'une vache du troupeau est la moyenne de ses deux photos les plus ressemblantes. La vache au meilleur score est nommée si ce score atteint le threshold, devance la deuxième d'au moins la marge, et si le troupeau l'a déjà vue sous cet angle (de face ou de côté) ; sinon l'application vous demande qui c'est. Une boucle lue sur plusieurs vues nomme la vache, sauf si sa robe désigne sûrement une autre : l'application vous demande alors. Pour une vidéo, les embeddings de la vache suivie sont moyennés au fil de la lecture, en ignorant les vues médiocres (vache coupée par le bord, trop petite ou mal détectée) : la décision « Final » combine toutes les bonnes vues."), slots.decision));
    // The scores, fingerprints and embedding map are for the PC running Vache ID.
    if (!localTools()) {
      put(results, overview);
      renderStage();
      renderFilm();
      renderSelected();
      return;
    }
    slots.matches = h("div", { class: "matches" });
    const matches = h("section", { class: "card" }, cardHead("Vaches les plus proches", "Les 5 vaches du troupeau qui ressemblent le plus à la vache sélectionnée (moyenne de leurs deux photos les plus proches). La barre montre le score de similarité, le trait noir le threshold. « Cette image seule » est le score de l'image affichée, sans la moyenne avec les autres images de la vidéo."), slots.matches);
    if (run.device) {
      put(results, overview, matches);
      renderStage();
      renderFilm();
      renderSelected();
      return;
    }
    slots.compare = h("div", { class: "compare" });
    slots.canvas = h("canvas", {
      class: "fingerprint",
      onPointerdown: probe,
      onPointermove: probe,
      onPointerleave: (event) => { if (event.pointerType === "mouse") probe(null); },
    });
    new ResizeObserver(() => { if (state.fingerprint) fingerprint(slots.canvas, state.fingerprint.rows); }).observe(slots.canvas);
    slots.cursor = h("i", { class: "fingerprint-cursor", hidden: true });
    slots.probe = h("p", { class: "fingerprint-probe" });
    slots.fingerprintStats = h("div", { class: "fingerprint-stats" });
    slots.map = h("div", { class: "map-wrap" });
    slots.mapNote = h("p", { class: "caption" });
    put(results,
      overview,
      h("div", { class: "grid two" }, matches,
        h("section", { class: "card" }, cardHead("Côte à côte", "À gauche, le recadrage que le modèle a reçu (redimensionné en 224 × 224 pixels) ; à droite, la photo du troupeau dont l'embedding est le plus proche, recadrée de la même façon. C'est cette paire qui est comparée feature par feature ci-dessous."), slots.compare)),
      fingerprintCard(),
      h("section", { class: "card" },
        cardHead("Carte des embeddings", "Projection en 2D (PCA, analyse en composantes principales) des embeddings du troupeau. Deux points proches se ressemblent pour le modèle. Des nuages bien séparés par couleur indiquent un modèle qui distingue bien les vaches ; des couleurs mélangées, des vaches qu'il confond."),
        slots.map, slots.mapNote),
    );
    renderStage();
    renderFilm();
    renderSelected();
  }

  function fingerprintCard() {
    const dir = store.status?.data_dir ?? "data/library";
    const sep = dir.includes("\\") ? "\\" : "/";
    const path = (...parts) => h("code", {}, [dir, ...parts].join(sep));
    return h("section", { class: "card" },
      cardHead("Comparaison des fingerprints",
        "Le « fingerprint » est l'embedding dessiné : 512 nombres qui résument une image pour le modèle. On compare ici celui de la capture avec celui de la photo du troupeau la plus proche."),
      h("p", { class: "caption" },
        "Chaque colonne est l'une des 512 features apprises par le modèle, dans le même ordre pour les trois lignes. ",
        h("b", { class: "blue-text" }, "Bleu"), " = valeur positive, ", h("b", { class: "orange-text" }, "orange"),
        " = valeur négative ; plus la couleur est intense, plus la valeur est grande (chaque ligne est mise à l'échelle de son propre maximum). ",
        TOUCH ? "Touchez une colonne pour lire ses valeurs exactes." : "Survolez une colonne pour lire ses valeurs exactes."),
      h("div", { class: "fingerprint-tools" },
        segmented([{ value: false, label: "Ordre du modèle" }, { value: true, label: "Trié par contribution" }], state.sorted, (value) => {
          state.sorted = value;
          const view = current();
          if (view) renderFingerprint(view.cow);
        }),
        h("span", { class: "caption" }, "Ordre d'affichage",
          tip(h("b", {}, "Ordre du modèle"), " : feature n° 1 à gauche, n° 512 à droite. Utile pour comparer visuellement les deux lignes du haut.",
            h("br"), h("br"), h("b", {}, "Trié par contribution"), " : les colonnes sont rangées de la feature qui fait le plus monter le score (à gauche) à celle qui le fait le plus baisser (à droite). On voit d'un coup d'œil la part du bleu et de l'orange."))),
      h("div", { class: "fingerprint-rows" },
        h("div", { class: "fingerprint-labels" },
          h("span", {}, "Cette vache", tip("L'embedding de la vache sélectionnée. Pour une vidéo, c'est la moyenne des embeddings de cette vache sur les images lues jusqu'ici, renormalisée : elle se stabilise au fil des images.")),
          h("span", {}, "Photo la plus proche", tip("L'embedding de la photo du troupeau la plus ressemblante, calculé une fois puis mis en cache. C'est cette photo qui donne son score à la vache retenue.")),
          h("span", {}, "Accord (produit)", tip("Pour chaque feature : valeur de la capture × valeur de la photo.", h("br"), h("br"),
            h("b", {}, "Bleu"), " : les deux ont le même signe, la feature fait monter le score. ",
            h("b", {}, "Orange"), " : signes opposés, elle le fait baisser. La somme de cette ligne est exactement le score de similarité."))),
        h("div", { class: "fingerprint-canvas" }, slots.canvas, slots.cursor)),
      slots.probe,
      slots.fingerprintStats,
      h("div", { class: "fingerprint-guide" },
        h("div", {},
          h("h3", {}, "Qu'est-ce qu'un embedding ?"),
          h("p", {}, "Le modèle ne garde pas l'image : il la résume en 512 nombres. Deux photos de la même vache doivent donner des listes proches, deux vaches différentes des listes éloignées."),
          h("p", {}, "Les features sont abstraites : la n° 137 ne veut pas dire « tache sur l'épaule », c'est une combinaison apprise de motifs de robe, de formes et de textures.")),
        h("div", {},
          h("h3", {}, "Comment le score est calculé"),
          h("p", {}, "Chaque embedding est normalisé (longueur 1). Le score est leur produit scalaire, c'est-à-dire la cosine similarity : on multiplie feature par feature (ligne Accord) puis on additionne."),
          h("p", {}, "1 = identiques, 0 = sans rapport, négatif = opposés. Le threshold fixe à partir de quel score on considère que c'est la même vache.")),
        h("div", {},
          h("h3", {}, "Comment le lire"),
          h("p", {}, "Même vache : les deux lignes du haut ont les mêmes zones bleues et orange, et la ligne Accord est surtout bleue."),
          h("p", {}, "Autre vache : les motifs se décalent, de l'orange apparaît dans l'Accord et le score chute. Si quelques features seulement portent tout le score, la correspondance est fragile."))),
      h("details", { class: "storage" },
        h("summary", {}, "Où sont stockées ces données ?"),
        h("ul", {},
          h("li", {}, h("b", {}, "Embeddings des photos du troupeau"), " : calculés une fois par modèle, puis mis en cache dans la base SQLite ",
            path("library.sqlite3"), ", table ", h("code", {}, "embeddings"), " (colonnes ", h("code", {}, "model_id"), ", ",
            h("code", {}, "photo_id"), ", ", h("code", {}, "vector"), "). Chaque vector est un BLOB de 512 float32, soit 2 048 octets. Les nouvelles photos sont indexées automatiquement ; les embeddings sont supprimés avec leur photo ou leur modèle."),
          h("li", {}, h("b", {}, "Cadre de la vache sur chaque photo"), " : colonne ", h("code", {}, "box"), " de la table ", h("code", {}, "photos"),
            ". Il est trouvé par le détecteur à l'ajout de la photo (la plus grande vache visible), ou à la première indexation pour les photos plus anciennes. Les embeddings sont calculés sur ce recadrage ; sans vache détectée, la photo entière est utilisée."),
          h("li", {}, h("b", {}, "Embedding de la capture testée"), " : calculé en mémoire et envoyé au navigateur, jamais enregistré. Les meilleures vues de chaque vache repérée restent en mémoire une demi-heure : elles ne rejoignent le troupeau que lorsque vous dites quelle vache c'est (ou confirmez celle qui est proposée)."),
          h("li", {}, h("b", {}, "Photos"), " : ", path("photos", "<id>.jpg"), " (et ", h("code", {}, "<id>_thumb.jpg"), " pour les vignettes). ",
            h("b", {}, "Poids des modèles"), " : ", path("models", "<id>.pth"), ". ",
            h("b", {}, "Thresholds et métriques"), " : table ", h("code", {}, "models"), " de la même base."))));
  }

  function renderStage() {
    const run = state.run;
    if (!run || !slots.stage) return;
    if (run.device && run.complete) {
      put(slots.stage, h("span", { class: "muted" }, `Analyse sur ${HERE}${run.kept ? ` · troupeau enregistré le ${date(run.kept)}` : ""}`));
    } else if (run.step) {
      const { label, fraction } = run.step;
      put(slots.stage, fraction == null ? waiting(`${label}…`) : progress(fraction, label));
    } else if (run.indexing) {
      const { type, done, total } = run.indexing;
      const label = type === "locating" ? "Détection des vaches sur les photos du troupeau" : "Indexation des photos du troupeau pour ce modèle";
      put(slots.stage, progress(done / Math.max(total, 1), `${label} · ${done} sur ${total}`));
    } else if (!run.complete) {
      put(slots.stage, waiting(run.frames.length ? `Traitement · ${run.frames.length} images` : "Lecture de la capture…"));
    } else {
      put(slots.stage, h("span", { class: "muted" }, `${run.frames.length} ${run.frames.length === 1 ? "image" : "images"}`));
    }
  }

  function renderFilm() {
    const run = state.run;
    if (!slots.film) return;
    slots.film.hidden = run.frames.length < 2 && run.complete;
    while (slots.film.children.length < run.frames.length) {
      const index = slots.film.children.length;
      slots.film.append(h("button", {
        type: "button", class: "film-frame", title: `Image ${index + 1}`,
        onClick: () => { run.follow = false; pause(); select(index); },
      }, h("img", { src: `data:image/jpeg;base64,${run.frames[index].preview}`, alt: "" })));
    }
    [...slots.film.children].forEach((child, index) => child.classList.toggle("active", index === run.selected));
    slots.play.hidden = run.frames.length < 2;
  }

  function select(index) {
    state.run.selected = index;
    renderFilm();
    renderSelected();
  }

  function togglePlay() {
    if (state.timer) return pause();
    const run = state.run;
    run.follow = false;
    if (run.selected >= run.frames.length - 1) select(0);
    slots.play.textContent = "Pause";
    state.timer = setInterval(() => {
      if (run.selected >= run.frames.length - 1) return pause();
      select(run.selected + 1);
    }, 700);
  }

  function pause() {
    clearInterval(state.timer);
    state.timer = null;
    if (slots.play) slots.play.textContent = "Lecture";
  }

  function current() {
    const run = state.run;
    const frame = run?.frames[run.selected];
    if (!frame) return null;
    let cow = frame.cows.find((item) => item.track === run.track);
    const visible = Boolean(cow);
    for (let index = run.selected - 1; !cow && index >= 0; index -= 1) {
      cow = run.frames[index].cows.find((item) => item.track === run.track);
    }
    return cow ? { frame, cow, visible } : { frame, cow: frame.cows[0], visible: true };
  }

  function chooseTrack(track) {
    state.run.track = track;
    renderSelected();
  }

  function decide(cow) {
    return rule(cow.matches, state.threshold, state.margin, cow.view);
  }

  // Her ear tag and her coat together. Two herd tags read on her settle nothing either.
  function identity(cow) {
    const tags = state.run?.tags.get(cow.track);
    if (tags?.conflict) return { how: "disagree", id: null };
    return identify(decide(cow), cow.matches[0]?.cow_id, tags?.cow_id);
  }

  // The herd cow named for a followed cow: by her ear tag read on several views, else by her coat when sure.
  function named(cow) {
    const { how, id } = identity(cow);
    if (id == null) return null;
    const known = store.cows.find((item) => item.id === id);
    return { id, label: known ? cowLabel(known) : cow.matches.find((match) => match.cow_id === id)?.name ?? "?",
      cow: known, byTag: how === "tag" };
  }

  function verdict(cow) {
    const answer = state.run?.saved.get(cow.track);
    if (answer?.cow) return cowLabel(answer.cow);
    const found = named(cow);
    if (found) return found.label;
    return identity(cow).how === "disagree" ? "À confirmer" : decide(cow) === "unsure" ? "Incertaine" : "Inconnue";
  }

  function renderSelected() {
    const run = state.run;
    const view = current();
    if (!view || !slots.scene) return;
    const { frame, cow } = view;
    slots.frameLabel.textContent = `Image ${frame.index} sur ${run.frames.length}${frame.time ? ` · ${frame.time.toFixed(1)} s` : ""}`;
    if (!cow) {
      renderScene(view);
      put(slots.decision, h("p", { class: "muted" }, "Aucune vache repérée. Approchez-vous et cadrez une vache entière."));
      if (slots.matches) put(slots.matches, h("p", { class: "muted" }, "Aucune vache à comparer."));
      return;
    }
    if (slots.matches) renderMatches(cow);
    if (slots.compare) {
      renderCompare(cow);
      renderFingerprint(cow);
      renderMap(cow);
    }
    renderVerdicts();
  }

  function renderVerdicts() {
    const view = current();
    if (!view?.cow || !slots.scene) return;
    renderScene(view);
    renderTracks(view);
    renderDecision();
  }

  function renderScene({ frame, cow }) {
    put(slots.scene,
      h("img", { src: `data:image/jpeg;base64,${frame.preview}`, alt: "Image analysée" }),
      frame.cows.filter((item) => item.detected)
        .sort((a, b) => (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]) - (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]))
        .map((item) => {
        const [x1, y1, x2, y2] = item.box;
        return h("button", {
          type: "button", class: `box${item.track === cow?.track ? " active" : ""}`, title: `Afficher l'analyse de la vache n° ${item.track}`,
          style: {
            left: `${x1 * 100}%`, top: `${y1 * 100}%`, width: `${(x2 - x1) * 100}%`, height: `${(y2 - y1) * 100}%`,
            "--track": cowColor(item.track),
          },
          onClick: () => chooseTrack(item.track),
        }, h("span", {}, `${item.track} · ${verdict(item)}`));
      }));
  }

  function renderTracks({ frame, cow }) {
    const run = state.run;
    const shown = new Set(frame.cows.map((item) => item.track));
    put(slots.tracks,
      [...run.tracks.values()].map((item) => h("button", {
        type: "button", class: `track${item.track === cow.track ? " active" : ""}${shown.has(item.track) ? "" : " away"}`,
        title: shown.has(item.track) ? "" : "Absente de l'image affichée",
        onClick: () => chooseTrack(item.track),
      },
      h("i", { style: { background: cowColor(item.track) } }),
      h("strong", {}, `Vache ${item.track}`),
      h("span", {}, `${verdict(item)} · ${score(item.matches[0]?.score)} · ${item.frames} ${item.frames === 1 ? "image" : "images"}`))),
      frame.cows.some((item) => !item.detected)
        ? h("p", { class: "caption" }, store.status?.detection === false
          ? "Détection désactivée : l'image entière est analysée comme une seule vache."
          : "Aucune vache détectée sur cette image : elle est analysée en entier, comme une seule vache.")
        : null);
  }

  function renderMatches(cow) {
    if (!cow.matches.length) {
      return put(slots.matches, h("p", { class: "muted" }, "Aucune photo du troupeau à comparer pour l'instant."));
    }
    const frameScores = cow.frame_matches && new Map(cow.frame_matches.map((match) => [match.cow_id, match.score]));
    put(slots.matches, ...cow.matches.map((match, rank) => h("a", { class: "match", href: `#/herd/${match.cow_id}` },
      h("img", { src: photoUrl(match.photo_id), alt: "", loading: "lazy", decoding: "async",
        onError: state.run.device ? (event) => { event.target.hidden = true; } : null }),
      h("div", { class: "match-body" },
        h("div", { class: "row between" }, h("strong", {}, match.name), h("span", { class: "score" }, score(match.score))),
        h("div", { class: "bar" }, h("span", { style: { width: `${Math.max(0, match.score) * 100}%`, background: rank ? "var(--gray)" : "var(--blue)" } }), h("i", { class: "bar-threshold" })),
        frameScores && h("span", { class: "caption" }, frameScores.has(match.cow_id) ? `Cette image seule : ${score(frameScores.get(match.cow_id))}` : "Hors du top 5 pour cette image")),
    )));
  }

  function renderCompare(cow) {
    const best = cow.matches[0];
    put(slots.compare,
      h("figure", {}, h("img", { src: `data:image/jpeg;base64,${cow.preview}`, alt: "" }), h("figcaption", {}, `Vache ${cow.track}, telle que le modèle la voit`)),
      best
        ? h("figure", {}, h("img", { src: photoUrl(best.photo_id, false), alt: "" }), h("figcaption", {}, `Photo la plus proche : ${best.name}`))
        : h("figure", { class: "placeholder" }, h("div", {}), h("figcaption", {}, "Aucune correspondance")),
    );
  }

  function renderFingerprint(cow) {
    const query = cow.clip_embedding;
    const match = cow.match_embedding;
    const agreement = match ? query.map((value, index) => value * match[index]) : null;
    const key = agreement ?? query;
    const byContribution = [...key.keys()].sort((a, b) => key[b] - key[a]);
    const order = state.sorted ? byContribution : [...key.keys()];
    state.fingerprint = { query, match, agreement, order, rank: new Map(byContribution.map((feature, position) => [feature, position + 1])) };
    const rows = [query, match, agreement].map((row) => row && order.map((index) => row[index]));
    state.fingerprint.rows = rows;
    requestAnimationFrame(() => fingerprint(slots.canvas, rows));
    probe(null);
    renderFingerprintStats(cow);
  }

  function renderFingerprintStats(cow) {
    const { agreement } = state.fingerprint;
    if (!agreement) {
      return put(slots.fingerprintStats, h("p", { class: "muted" }, "Ajoutez des photos au troupeau pour comparer les features."));
    }
    const best = cow.matches[0];
    const positive = agreement.filter((value) => value > 0);
    const negative = agreement.filter((value) => value < 0);
    const gain = sum(positive);
    const top = sum([...positive].sort((a, b) => b - a).slice(0, TOP_FEATURES));
    put(slots.fingerprintStats,
      h("p", {}, "Score de similarité avec ", h("b", {}, best.name), " = somme de la ligne Accord = ", h("b", {}, score(sum(agreement))), "."),
      h("p", {}, h("b", { class: "blue-text" }, `${positive.length} features`), ` sur ${agreement.length} vont dans le même sens et ajoutent ${signed(gain)} ; `,
        h("b", { class: "orange-text" }, `${negative.length}`), ` vont en sens opposé et retirent ${signed(sum(negative))}.`),
      gain > 0 ? h("p", { class: "caption" }, `Les ${TOP_FEATURES} features les plus favorables apportent à elles seules ${percent(top / gain)} de la partie positive. `,
        top / gain > 0.5 ? "La ressemblance repose sur peu de features : à confirmer avec une autre image." : "La ressemblance est répartie sur beaucoup de features : c'est bon signe.") : null);
  }

  function probe(event) {
    const data = state.fingerprint;
    if (!event || !data) {
      slots.cursor.hidden = true;
      put(slots.probe, TOUCH
        ? "Touchez le fingerprint, ou glissez le doigt dessus, pour lire les valeurs d'une feature."
        : "Survolez le fingerprint pour lire les valeurs d'une feature.");
      return;
    }
    const width = slots.canvas.clientWidth;
    const count = data.order.length;
    const column = Math.min(count - 1, Math.max(0, Math.floor(event.offsetX / (width / count))));
    const feature = data.order[column];
    slots.cursor.hidden = false;
    slots.cursor.style.left = `${((column + 0.5) * width) / count}px`;
    const product = data.agreement?.[feature];
    put(slots.probe,
      h("b", {}, `Feature n° ${feature + 1}`), ` · capture ${signed(data.query[feature])}`,
      data.match ? [` · photo ${signed(data.match[feature])} · produit `,
        h("b", { class: product >= 0 ? "blue-text" : "orange-text" }, signed(product)),
        ` · rang ${data.rank.get(feature)} sur ${count} par contribution`] : null);
  }

  function renderMap(cow) {
    const points = state.run.gallery?.points ?? [];
    if (!points.length || !cow.xy) {
      put(slots.map);
      slots.mapNote.textContent = "La carte apparaît dès que le troupeau compte au moins trois photos.";
      return;
    }
    const names = new Map(store.cows.map((item) => [item.id, cowLabel(item)]));
    const best = cow.matches[0]?.cow_id;
    put(slots.map, scatter({
      points: [
        ...points.map((point) => ({
          x: point.xy[0], y: point.xy[1], fill: cowColor(point.cow_id, point.cow_id === best ? 0.95 : 0.35),
          r: point.cow_id === best ? 5.5 : 4, title: names.get(point.cow_id) ?? "Vache",
        })),
        { x: cow.xy[0], y: cow.xy[1], r: 7, stroke: "var(--text)", title: "Cette image" },
        { x: cow.clip_xy[0], y: cow.clip_xy[1], r: 6, fill: "var(--text)", title: "Cette vache, toutes images jusqu'ici" },
      ],
    }));
    slots.mapNote.textContent = "Chaque point est une photo du troupeau, colorée par vache. L'anneau est la vache sélectionnée sur l'image affichée, le point noir la même vache sur toutes les images jusqu'ici. Cette vue 2D est une simplification : la reconnaissance utilise les 512 features.";
  }

  function renderDecision() {
    const run = state.run;
    const view = current();
    if (!view || !slots.decision) return;
    const { frame, cow, visible } = view;
    results.style.setProperty("--threshold", `${Math.max(0, state.threshold) * 100}%`);
    const [best, second] = cow.matches;
    const outcome = decide(cow);
    const found = named(cow);
    const tags = run.tags.get(cow.track);
    const final = run.complete && run.selected === run.frames.length - 1;
    const images = `${cow.frames} ${cow.frames === 1 ? "image" : "images"}`;
    const stage = run.frames.length === 1 && final ? "Photo unique" : final ? `Final · ${images} combinées` : `${images} · image ${frame.index} sur ${run.frames.length}${run.complete ? "" : "+"}`;
    const lead = best && second ? best.score - second.score : null;
    let reason;
    const disagree = identity(cow).how === "disagree";
    if (disagree) {
      reason = tags.conflict ? `Plusieurs boucles ont été lues sur elle (${tags.conflict.join(" et ")}) : dites qui c'est.`
        : `Sa boucle dit ${cowLabel(store.cows.find((item) => item.id === tags.cow_id) ?? { label: "une autre vache" })}, sa robe dit ${best.name} : dites qui c'est.`;
    } else if (!best) reason = "Le troupeau n'a aucune photo à comparer pour ce modèle.";
    else if (found?.byTag) reason = `Sa boucle ${found.cow?.number ?? ""} a été lue sur plusieurs vues.`;
    else if (outcome === "known") reason = `${best.name} obtient ${score(best.score)}, soit ${(best.score - state.threshold).toFixed(3)} au-dessus du threshold.${second ? ` La suivante, ${second.name}, a un score inférieur de ${lead.toFixed(3)}.` : ""}`;
    else if (outcome === "unsure" && lead != null && lead < state.margin) reason = `${best.name} (${score(best.score)}) et ${second.name} sont trop proches (${lead.toFixed(3)} d'écart) pour choisir : dites laquelle c'est.`;
    else if (outcome === "unsure") reason = `Elle ressemble à ${best.name} (${score(best.score)}), mais le troupeau ne l'a jamais vue ${VIEW_NAMES[cow.view]} : confirmez.`;
    else reason = `La plus ressemblante, ${best.name}, n'obtient que ${score(best.score)}, sous le threshold de ${state.threshold.toFixed(2)}.`;
    const set = cow.frames - cow.good_frames;
    put(slots.decision,
      h("span", { class: "eyebrow" }, run.tracks.size > 1 ? `Vache ${cow.track} · ${stage}` : stage),
      h("div", { class: `verdict ${found ? "known" : "unknown"}` }, found ? found.label : disagree ? "À confirmer" : outcome === "unsure" ? "Incertaine" : "Vache inconnue"),
      tags && !found?.byTag ? tagChip(tags) : null,
      found?.cow ? h("div", { class: "row verdict-meta" }, milkStatus(found.cow, { large: true }),
        h("a", { href: `#/herd/${found.id}` }, "Fiche")) : null,
      h("div", { class: "gauge" },
        h("span", { class: "gauge-fill", style: { width: `${Math.max(0, best?.score ?? 0) * 100}%` } }),
        h("i", { class: "bar-threshold" })),
      h("div", { class: "row between caption" }, h("span", {}, `Similarité ${score(best?.score)}`), h("span", {}, `Threshold ${state.threshold.toFixed(2)}`)),
      h("p", {}, reason),
      cow.weakness && visible ? h("p", { class: "caption" }, `Sur cette image, la vache est ${cow.weakness} : cette vue ne compte pas dans son identité.`) : null,
      !cow.weakness && cow.flaw && visible ? h("p", { class: "caption" }, `Sur cette image, la vue est ${cow.flaw} : elle ne sera pas ajoutée au troupeau.`) : null,
      set && cow.good_frames ? h("p", { class: "caption" }, `${set} ${set === 1 ? "vue mise" : "vues mises"} de côté (vache coupée par le bord, trop petite ou mal détectée) : la décision repose sur ${cow.good_frames} ${cow.good_frames === 1 ? "bonne vue" : "bonnes vues"}.`) : null,
      set && !cow.good_frames ? h("p", { class: "caption" }, "Aucune bonne vue de cette vache (coupée par le bord, trop petite ou mal détectée) : la décision repose sur des vues médiocres, à confirmer.") : null,
      visible ? null : h("p", { class: "caption" }, "Cette vache n'apparaît pas sur l'image affichée : sa dernière décision connue est conservée."),
      frame.duplicates?.length ? h("p", { class: "caption" }, "Cette image exacte est déjà dans le troupeau : cette photo a été exclue de la comparaison.") : null,
      answerArea(cow, found, tags),
    );
  }

  // Once she is named, one tap confirms it; otherwise (or when it is not her) the operator says who she is. Each
  // answer adds her best views to that cow, photos of another day that the herd learns from.
  function answerArea(cow, found, tags) {
    const run = state.run;
    if (!run.complete) return null;
    const saved = run.saved.get(cow.track);
    if (saved) return answeredLine(cow, saved);
    const canAdd = run.device ? Boolean(cow.crop) : cow.views > 0;
    if (!canAdd) {
      return h("p", { class: "enroll hint" }, "Aucune bonne vue de cette vache (coupée par le bord, trop petite, mal détectée, sombre, floue ou mêlée à une autre vache) : rien à ajouter au troupeau depuis cette capture.");
    }
    if (run.skipped.has(cow.track)) {
      return h("div", { class: "enroll" }, button("Dire qui c'est", () => { run.skipped.delete(cow.track); renderDecision(); }, "plain small"));
    }
    if (found && !run.correcting.has(cow.track)) {
      const yes = button(`Oui, c'est ${found.label}`, () => busy(yes, () => answer(cow, { cow_id: found.id })), "secondary small");
      return h("div", { class: "enroll confirm" },
        h("span", { class: "field-label" }, "C'est bien elle ?",
          tip("Confirmer ajoute ses meilleures vues à sa fiche : des photos d'un autre jour, sous une autre lumière, qui rendent la reconnaissance plus sûre et servent au prochain entraînement.")),
        h("div", { class: "row" }, yes,
          button("Non", () => { run.correcting.add(cow.track); renderDecision(); }, "plain small")));
    }
    return h("div", { class: "enroll" }, cowQuestion({
      matches: cow.matches.slice(0, 3), tags, chip: false,
      answer: (choice) => answer(cow, choice),
      skip: () => { run.skipped.add(cow.track); renderDecision(); },
    }));
  }

  function choiceLabel({ cow_id: cowId, number }) {
    if (cowId != null) return cowLabel(store.cows.find((item) => item.id === cowId) ?? { label: "cette vache" });
    return number ?? "une nouvelle vache sans numéro";
  }

  async function answer(cow, choice) {
    const run = state.run;
    if (run.device) {
      const sent = await confirm({ cow_id: choice.cow_id, number: choice.number, source: run.file.name || "photo.jpg",
        crops: [cow.crop], taken: await dayOf(run.file) });
      run.saved.set(cow.track, sent.kept ? { kept: sent.kept, label: choiceLabel(choice) } : sent.result);
    } else {
      run.saved.set(cow.track, await api(`/captures/${run.capture}/save`, { method: "POST", body: { track: cow.track, ...choice } }));
    }
    await refresh("cows", "status").catch(() => {});
    if (run === state.run) renderVerdicts();
  }

  async function undo(cow) {
    const run = state.run;
    const saved = run.saved.get(cow.track);
    if (saved.kept) {
      await forget(saved.kept);
    } else {
      for (const id of saved.photos) await api(`/photos/${id}`, { method: "DELETE" });
      if (saved.created) await api(`/cows/${saved.cow.id}`, { method: "DELETE" });
    }
    run.saved.delete(cow.track);
    await refresh("cows", "status").catch(() => {});
    if (run === state.run) renderVerdicts();
  }

  function answeredLine(cow, saved) {
    if (saved.kept) {
      return answered(`Réponse gardée sur ${HERE} pour ${saved.label} : elle partira au serveur dès qu'il répondra.`, () => undo(cow));
    }
    const label = cowLabel(saved.cow);
    const text = saved.added
      ? `${plural(saved.added, "vue ajoutée", "vues ajoutées")} à ${label}${saved.created ? " (nouvelle fiche)" : ""}.`
      : `${label} a déjà ces vues.`;
    return h("div", { class: "enroll" }, answered(text, saved.added ? () => undo(cow) : null),
      saved.cow.unnamed ? h("a", { href: `#/herd/${saved.cow.id}` }, "Lui donner son numéro") : null);
  }
  function render() {
    if (!store.modelOptions.length) {
      toolbar.hidden = drop.hidden = computeChoice.hidden = true;
      put(results, empty("Aucun modèle", localTools() ? "Ajoutez un modèle pré-entraîné pour commencer les tests. Le téléchargement prend environ une minute."
        : "Aucun modèle disponible pour la reconnaissance.",
      localTools() ? h("a", { class: "button primary", href: "#/models" }, "Ajouter un modèle") : null));
      return;
    }
    drop.hidden = false;
    const preferred = [modelParam, state.modelId, store.status?.default_model, store.modelOptions.at(-1)?.id]
      .find((id) => store.modelOptions.some((item) => item.id === id));
    choose(preferred);
    if (!store.status?.photos && !state.run) {
      put(results, h("div", { class: "card notice" }, "Votre troupeau est vide : il n'y a encore rien à comparer. ",
        h("a", { href: "#/herd" }, "Ajouter des vaches au troupeau"), "."));
    }
  }

  // The kept copies are enough to choose a photo; the server's answer then only updates what changed.
  const early = store.modelOptions.length > 0;
  const ready = refresh("modelOptions", "cows", "status").then(() => {
    if (early && model()) renderToolbar();
    else render();
    return true;
  }).catch((error) => {
    toast(error.message, "error");
    return false;
  })
    .finally(() => initial.remove());
  if (early) {
    initial.remove();
    render();
  }
  return {
    pause,
    async capture(file, modelId, compute) {
      if ((!early && !await ready) || !root.isConnected) return;
      if (!store.modelOptions.some((item) => item.id === modelId)) throw new Error("Le modèle utilisé en direct n’est plus disponible.");
      state.compute = compute;
      choose(modelId);
      return start(file);
    },
  };
}
