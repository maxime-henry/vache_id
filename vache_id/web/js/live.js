import {
  DEFAULT_MARGIN, FALLBACK_THRESHOLD, TOUCH, api, busy, button, buzz, cowColor, cowLabel, date, decide, empty, h, identify,
  localDay, localTools, ndjson, photoUrl, progress, put, refresh, reveal, score, segmented, stampDay, store, tip, toast, waiting } from "./core.js";
import { COMPUTE_KEY, DEVICE_LABEL, HERE, cropCow, openLocal, preferredCompute, release } from "./ondevice.js";
import { activeMilkExclusions, milkStatus } from "./cow-profile.js";
import { tagChip } from "./question.js";

// Frames are shrunk before upload: plenty for the detector, light on Wi-Fi.
const MAX_SIDE = 720;
const QUALITY = 0.8;
// The next frame leaves as soon as the previous answer arrives, but never faster than this.
const MIN_INTERVAL = 150;
// On the phone itself nothing travels: only leave the page a moment to breathe between frames.
const DEVICE_INTERVAL = 40;
const RETRIES = 3;
const LISTED = 12;
// Guidance on the video: "no cow" only after this many empty frames in a row, so a missed frame does not flicker it,
// and "keep filming" until a cow not yet named has this many good views.
const MISSED_FRAMES = 3;
const STEADY_FRAMES = 5;
// Her coat names a cow (and says her milk is fine) only once this many good views agree: one frame can mislead.
const NAMED_FRAMES = 3;
// Ear tags are read by the server, aside from the live loop: one crop at a time, this many per cow at most, a moment
// apart so they differ, and only frames about as sharp as her sharpest so far. A server that does not answer is left
// alone for a while: coats are recognized without it.
const TAG_CROPS = 8;
const TAG_INTERVAL = 700;
const TAG_SHARPNESS = 0.7;
const TAG_SIDE = 240;
const TAG_TIMEOUT = 20000;
const TAG_PAUSE = 30000;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function cameraError(error) {
  if (error.name === "NotAllowedError") {
    return TOUCH
      ? "Accès à la caméra refusé. Autorisez-le pour ce site (Safari : aA dans la barre d'adresse → Réglages du site web → Caméra), puis réessayez."
      : "Accès à la caméra refusé. Autorisez-le pour ce site dans le navigateur, puis réessayez.";
  }
  if (error.name === "NotFoundError" || error.name === "OverconstrainedError") return "Aucune caméra disponible sur cet appareil.";
  if (error.name === "NotReadableError") return "La caméra est déjà utilisée par une autre application.";
  return error.message;
}

export default function liveView(root, modelParam, onCapture) {
  const state = {
    modelId: null, facing: "environment", running: false, generation: 0, session: null, gallery: null,
    stream: null, wakeLock: null, tracks: new Map(), visible: new Set(), rate: null, elapsed: null, error: null, missed: 0,
    // When the herd comes from the phone itself (server off): when it was kept.
    kept: null,
    // Where frames are analyzed: "device" (this phone, see ondevice.js) or "server". WebGPU makes the phone fast.
    compute: preferredCompute(), local: null,
    // Cows already announced by a buzz.
    buzzed: new Set(),
    // What the ear tag of each followed cow said: track -> { sent, at, sharpest, done, result }.
    tags: new Map(), reading: null, readAfter: 0,
  };
  const video = h("video", { playsInline: true, muted: true, autoplay: true, onLoadeddata: () => renderControls() });
  video.setAttribute("playsinline", "");
  video.setAttribute("muted", "");
  const canvas = document.createElement("canvas");
  // The full-size picture of the frame the server is analyzing.
  const full = document.createElement("canvas");
  const small = document.createElement("canvas");
  const boxes = h("div", { class: "live-boxes" });
  const boxNodes = new Map();
  const badge = h("div", { class: "live-badge" });
  const hint = h("div", { class: "live-hint", role: "status" });
  const cover = h("div", { class: "live-cover" });
  const flip = h("button", { type: "button", class: "live-flip", "aria-label": "Changer de caméra", hidden: !TOUCH,
    onClick: () => {
      state.facing = state.facing === "environment" ? "user" : "environment";
      if (state.running) { stop(); start(); }
    } }, flipIcon());
  const stage = h("div", { class: "live-stage idle" }, video, boxes, badge, flip, hint, cover);
  // The answer for the cow in front of the camera, big enough to read at arm's length: her number and her milk.
  const answer = h("div", { class: "barn-answer", "aria-live": "polite", hidden: true });
  const toolbar = h("details", { class: "card expert live-toolbar", hidden: true });
  const controls = h("div", { class: "row" });
  const rate = h("span", { class: "caption live-rate" });
  const footer = h("div", { class: "row between live-controls" }, controls, rate);
  const list = h("div", { class: "live-cows" });
  // Shows up once several cows were seen, and keeps them once the camera stops.
  const seen = h("section", { class: "card", hidden: true },
    h("div", { class: "card-head" }, h("h2", {}, "Vaches en vue",
      tip("Chaque vache repérée est suivie d'une image à l'autre ; ses embeddings sont moyennés au fil des images, en ignorant les vues médiocres (coupée par le bord, trop petite ou mal détectée), donc sa reconnaissance se stabilise en la filmant quelques secondes. Le score est la moyenne de ses deux photos du troupeau les plus proches.           Les cadres arrivent avec un léger retard : le temps d'analyser l'image, sur ", HERE, " ou sur le serveur."))),
    list);
  const initial = h("div", { class: "card loading-card", role: "status" }, waiting("Chargement des modèles…"));
  const content = h("div", {}, initial);

  root.append(content);

  const model = () => store.modelOptions.find((item) => item.id === state.modelId);
  const threshold = () => model()?.threshold ?? FALLBACK_THRESHOLD;
  const outcome = (cow) => decide(cow.matches, threshold(), DEFAULT_MARGIN, cow.view);

  const cowName = (id, cow) => {
    const known = store.cows.find((item) => item.id === id);
    return known ? cowLabel(known) : cow.matches.find((match) => match.cow_id === id)?.name ?? state.tags.get(cow.track)?.result?.name ?? "?";
  };

  // Who a followed cow is, from her coat and her ear tag: { state, id }, with an id only when "known". "disagree":
  // they name different cows, or two herd tags were read on her; "steadying": her coat is known, on too few views yet.
  function identity(cow) {
    const coat = outcome(cow);
    const tags = state.tags.get(cow.track)?.result;
    if (tags?.conflict) return { state: "disagree", id: null };
    const { how, id } = identify(coat, cow.matches[0]?.cow_id, tags?.cow_id);
    if (how === "disagree") return { state: how, id };
    if (how === "known" && cow.good_frames < NAMED_FRAMES) return { state: "steadying", id: null };
    return how ? { state: "known", id } : { state: coat, id: null };
  }

  function label(cow) {
    const who = identity(cow);
    if (who.state === "known") return cowName(who.id, cow);
    return { disagree: "À confirmer", steadying: "Reconnaissance…", unsure: `Incertaine · ${cow.matches[0]?.name} ?` }[who.state] ?? "Inconnue";
  }

  function flipIcon() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    svg.innerHTML = '<path d="M3 8.5A2.5 2.5 0 0 1 5.5 6h1.8l1.4-2h6.6l1.4 2h1.8A2.5 2.5 0 0 1 21 8.5v8a2.5 2.5 0 0 1-2.5 2.5h-13A2.5 2.5 0 0 1 3 16.5z"/><path d="M15.4 11.6a3.5 3.5 0 0 0-6.2-1.7M8.6 13.4a3.5 3.5 0 0 0 6.2 1.7"/><path d="M9.1 8.2v1.9H11M14.9 16.8v-1.9H13"/>';
    return svg;
  }

  function computeField() {
    return h("div", { class: "field" },
      h("span", { class: "field-label" }, "Calcul",
        tip(`Sur ${HERE} : la détection, les embeddings, le suivi et la reconnaissance tournent ici même (la détection sur le CPU, les embeddings sur WebGPU si disponible). Quand votre serveur répond, quelques recadrages nets de chaque vache (${TAG_CROPS} au plus) lui sont envoyés pour lire sa boucle ; sans lui, la robe suffit. `,
          "Le serveur fournit aussi le modèle et les embeddings du troupeau ; le modèle (environ 40 à 90 Mo) est téléchargé une seule fois puis gardé en cache. ",
          "Sur le serveur : chaque image est envoyée à l'ordinateur, qui l'analyse. Si le calcul local échoue, le direct bascule tout seul sur le serveur.")),
      segmented([{ value: "device", label: DEVICE_LABEL }, { value: "server", label: "Serveur" }],
        state.compute, (value) => {
          if (state.compute === value) return;
          state.compute = value;
          localStorage.setItem(COMPUTE_KEY, value);
          renderToolbar();
          if (state.running) reset();
        }));
  }

  function renderToolbar() {
    const current = model();
    // The model is an expert setting, for the PC running Vache ID; where frames are computed is everyone's choice.
    toolbar.hidden = false;
    if (!localTools()) {
      put(toolbar, h("summary", { class: "compute-summary" }, "Calcul",
        h("span", { class: "caption" }, ` · ${state.compute === "device" ? DEVICE_LABEL : "Serveur"}`)),
      h("div", { class: "toolbar" }, computeField()));
      return;
    }
    const select = h("select", {
      onChange: () => {
        state.modelId = select.value;
        renderToolbar();
        if (state.running) reset();
      },
    }, store.modelOptions.map((item) => h("option", { value: item.id, selected: item.id === state.modelId }, item.name)));
    put(toolbar,
      h("summary", {}, "Réglages experts", h("span", { class: "caption" }, " · modèle, calcul")),
      h("div", { class: "toolbar" },
        h("label", { class: "field grow live-model" },
          h("span", { class: "field-label" }, "Modèle",
            tip("Le réseau qui reconnaît les vaches. Le direct utilise son threshold enregistré et une marge de ",
              DEFAULT_MARGIN.toFixed(2), " : une vache n'est nommée que si son score atteint le threshold, devance la deuxième d'au moins la marge et si le troupeau l'a déjà vue sous cet angle. Changer de modèle remet le suivi à zéro."),
            h("span", { class: "muted" }, ` · threshold ${threshold().toFixed(2)}${current?.threshold != null ? "" : " (par défaut)"}`)),
          select),
        computeField()));
  }

  function renderControls() {
    stage.classList.toggle("idle", !state.stream);
    footer.hidden = !state.running;
    // Until the picture arrives, stopping is the only thing to do.
    const snapshot = button("Prendre une photo", () => busy(snapshot, capture), "primary",
      { hidden: !state.stream || !video.videoWidth });
    put(controls,
      snapshot,
      button("Arrêter", stop, "secondary"),
      state.stream ? button("Réinitialiser le suivi", reset, "plain") : null);
    if (state.running && !state.stream) {
      put(cover, h("div", { role: "status" }, waiting("Ouverture de la caméra…")));
      renderRate();
      return;
    }
    put(cover,
      state.error ? h("p", { class: "live-error" }, state.error) : null,
      cameraIcon(),
      button(state.error ? "Réessayer" : "Démarrer la caméra", start),
      h("p", {}, TOUCH
        ? "Tenez le téléphone face aux vaches : les cadres et les noms s'affichent sur l'image."
        : "Utilise la webcam de cet ordinateur. Sur un téléphone, ouvrez cette page pour filmer le troupeau."));
    renderRate();
  }

  function cameraIcon() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("class", "live-icon");
    svg.setAttribute("aria-hidden", "true");
    svg.innerHTML = '<rect x="3" y="6.5" width="12.5" height="11" rx="2"/><path d="M15.5 10.5 21 7.5v9l-5.5-3"/>';
    return svg;
  }

  function renderRate() {
    const where = state.local ? `sur ${HERE} (${state.local.hardware})` : "sur le serveur";
    rate.textContent = state.running && state.rate
      ? `${state.rate.toFixed(1)} ${state.rate < 2 ? "image" : "images"}/s · analyse ${state.elapsed} ms ${where}${state.kept ? ` · troupeau enregistré le ${date(state.kept)}` : ""}`
      : "";
  }

  function setBadge(...children) {
    put(badge, ...children);
  }

  function renderBadge() {
    const count = state.visible.size;
    setBadge(h("span", { class: "live" }, h("i"), "En direct"),
      ` · ${count ? `${count} ${count === 1 ? "vache" : "vaches"}` : "aucune vache repérée"}`);
  }

  function renderBoxes(cows) {
    const seen = new Set();
    for (const cow of cows) {
      if (!cow.detected) continue;
      seen.add(cow.track);
      let node = boxNodes.get(cow.track);
      if (!node) {
        node = h("div", { class: "box", style: { "--track": cowColor(cow.track) } }, h("span"));
        boxNodes.set(cow.track, node);
        boxes.append(node);
      }
      const [x1, y1, x2, y2] = cow.box;
      Object.assign(node.style, { left: `${x1 * 100}%`, top: `${y1 * 100}%`, width: `${(x2 - x1) * 100}%`, height: `${(y2 - y1) * 100}%` });
      node.classList.toggle("known", identity(cow).state === "known");
      node.firstChild.textContent = `${label(cow)} · ${score(cow.matches[0]?.score)}`;
    }
    for (const [track, node] of boxNodes) {
      if (!seen.has(track)) { node.remove(); boxNodes.delete(track); }
    }
  }

  function renderList() {
    reveal(seen, state.tracks.size > 1);
    if (!state.tracks.size) return put(list);
    const rows = [...state.tracks.values()]
      .sort((a, b) => Number(state.visible.has(b.cow.track)) - Number(state.visible.has(a.cow.track)) || b.last - a.last)
      .slice(0, LISTED);
    put(list,
      state.gallery && !state.gallery.photos
        ? h("p", { class: "caption" }, "Le troupeau est vide : toutes les vaches restent « inconnues ». ", h("a", { href: "#/herd" }, "Ajouter des vaches"), ".")
        : null,
      rows.map(({ cow }) => {
        const visible = state.visible.has(cow.track);
        const best = cow.matches[0];
        const who = identity(cow);
        const known = who.id != null ? store.cows.find((item) => item.id === who.id) : null;
        const shown = who.id != null && who.id !== best?.cow_id
          ? cow.matches.find((match) => match.cow_id === who.id)?.photo_id ?? known?.cover_id : best?.photo_id;
        return h("div", { class: `live-cow ${who.state}${visible ? "" : " away"}` },
          h("i", { style: { background: cowColor(cow.track) } }),
          // Offline, a thumbnail never shown before is not on the phone.
          shown ? h("img", { src: photoUrl(shown), alt: "", onError: (event) => event.target.replaceWith(h("span", { class: "live-thumb" })) })
            : h("span", { class: "live-thumb" }),
          h("div", { class: "live-cow-body" },
            h("strong", {}, label(cow)),
            h("span", { class: "caption" },
              `Vache ${cow.track} · ${score(best?.score)} · ${cow.frames} ${cow.frames === 1 ? "image" : "images"}`,
              visible ? (cow.weakness ? ` · ${cow.weakness}` : "") : " · hors champ"),
            known ? milkStatus(known) : null));
      }));
  }

  // The cow in front of the camera is the biggest in view, recognized or not: "Lait OK" for a named neighbour must
  // never be read as the answer for her. A named cow buzzes once (longer when her milk must stay out of the tank).
  function renderAnswer(cows) {
    const area = ({ box }) => (box[2] - box[0]) * (box[3] - box[1]);
    const main = cows.filter((cow) => cow.detected || store.status?.detection === false)
      .sort((a, b) => area(b) - area(a))[0];
    answer.hidden = !main;
    if (!main) return;
    const who = identity(main);
    const best = main.matches[0];
    const tags = state.tags.get(main.track)?.result;
    if (who.state !== "known") {
      answer.className = "barn-answer";
      const [title, detail, text] = {
        steadying: ["Reconnaissance…", null, `Restez sur elle : ${main.good_frames} ${main.good_frames === 1 ? "bonne vue" : "bonnes vues"} sur ${NAMED_FRAMES}.`],
        disagree: ["À confirmer", null, tags?.conflict ? "Deux boucles différentes ont été lues sur elle : vérifiez son numéro."
          : `Sa boucle dit ${cowName(tags?.cow_id, main)}, sa robe dit ${best?.name} : vérifiez son numéro.`],
        unsure: ["À confirmer", `${best?.name} ?`],
      }[who.state] ?? ["Inconnue", null];
      return put(answer,
        h("div", { class: "barn-name" }, h("strong", {}, title), detail ? h("span", {}, detail) : null),
        tagChip(tags),
        h("p", { class: "caption" }, text ?? "Prenez une photo pour dire qui c'est : elle sera mieux reconnue ensuite."));
    }
    const cow = store.cows.find((item) => item.id === who.id);
    const alert = Boolean(cow && activeMilkExclusions(cow).length);
    const announced = `${main.track}:${who.id}`;
    if (!state.buzzed.has(announced)) {
      state.buzzed.add(announced);
      buzz(alert);
    }
    answer.className = `barn-answer known${alert ? " alert" : ""}`;
    put(answer,
      h("div", { class: "barn-name" }, h("strong", {}, cow?.number ?? cowName(who.id, main)), cow?.name ? h("span", {}, cow.name) : null),
      cow ? milkStatus(cow, { large: true }) : null,
      h("a", { class: "barn-link", href: `#/herd/${who.id}` }, "Fiche ›"));
  }

  // What to do so the cows in view can be recognized: the weaknesses come from detection.weakness() (or ondevice.js).
  function advice(cows) {
    if (!cows.length) return state.missed >= MISSED_FRAMES ? "Aucune vache repérée : approchez-vous et cadrez une vache entière." : null;
    if (cows.some((cow) => !cow.weakness)) {
      const waiting = cows.filter((cow) => !cow.weakness && identity(cow).state !== "known" && cow.good_frames < STEADY_FRAMES);
      return waiting.length ? "Restez sur la vache quelques secondes : sa reconnaissance se précise." : null;
    }
    const flaws = new Set(cows.map((cow) => cow.weakness));
    if (flaws.has("trop petite")) return "Approchez-vous : la vache est trop petite dans l'image.";
    if (flaws.has("coupée par le bord")) return "Reculez ou recentrez : la vache sort de l'image.";
    return "Vue difficile : filmez la vache de côté, entière, avec plus de lumière.";
  }

  function show(result) {
    state.elapsed = result.elapsed;
    state.visible = new Set(result.cows.map((cow) => cow.track));
    state.missed = result.cows.length ? 0 : state.missed + 1;
    for (const cow of result.cows) state.tracks.set(cow.track, { cow, last: result.index });
    renderBoxes(result.cows);
    renderBadge();
    renderAnswer(result.cows);
    renderList();
    hint.textContent = advice(result.cows) ?? "";
  }

  // How sharp a cow is in the picture (variance of the Laplacian on a small grey copy, as census._sharpness).
  function sharpness(picture, [x1, y1, x2, y2]) {
    const width = (x2 - x1) * picture.width, height = (y2 - y1) * picture.height;
    const scale = Math.min(1, TAG_SIDE / Math.max(width, height, 1));
    const w = small.width = Math.max(3, Math.round(width * scale)), hgt = small.height = Math.max(3, Math.round(height * scale));
    const context = small.getContext("2d", { willReadFrequently: true });
    context.drawImage(picture, x1 * picture.width, y1 * picture.height, width, height, 0, 0, w, hgt);
    const { data } = context.getImageData(0, 0, w, hgt);
    const grey = new Float32Array(w * hgt);
    for (let i = 0; i < grey.length; i += 1) grey[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
    let sum = 0, squares = 0, count = 0;
    for (let y = 1; y < hgt - 1; y += 1) {
      for (let x = 1, i = y * w + 1; x < w - 1; x += 1, i += 1) {
        const value = grey[i - 1] + grey[i + 1] + grey[i - w] + grey[i + w] - 4 * grey[i];
        sum += value;
        squares += value * value;
        count += 1;
      }
    }
    return squares / count - (sum / count) ** 2;
  }

  // Hand the ear tag of the biggest cow still unread to the server, without waiting: the loop goes on meanwhile.
  function readTag(cows, picture) {
    const now = Date.now();
    if (state.reading || store.offline || now < state.readAfter || !picture?.width) return;
    const area = ({ box }) => (box[2] - box[0]) * (box[3] - box[1]);
    const cow = cows.filter((item) => !item.weakness && (item.detected || store.status?.detection === false))
      .filter(({ track }) => {
        const entry = state.tags.get(track);
        return !entry || (!entry.done && entry.sent < TAG_CROPS && now - entry.at >= TAG_INTERVAL);
      }).sort((a, b) => area(b) - area(a))[0];
    if (!cow) return;
    const entry = state.tags.get(cow.track) ?? { sent: 0, at: 0, sharpest: 0, done: false, result: null };
    state.tags.set(cow.track, entry);
    const sharp = sharpness(picture, cow.box);
    if (sharp < TAG_SHARPNESS * entry.sharpest) {
      // Forget slowly: after a move, no frame may be as sharp again.
      entry.sharpest *= 0.97;
      return;
    }
    entry.sharpest = Math.max(entry.sharpest, sharp);
    entry.at = now;
    const crop = cropCow(picture, cow.box, cows.map((item) => item.box), picture.width, picture.height);
    const controller = state.reading = new AbortController();
    sendTag(entry, crop, controller).catch(() => {
      if (!controller.signal.aborted || controller.signal.reason === "timeout") state.readAfter = Date.now() + TAG_PAUSE;
    }).finally(() => { if (state.reading === controller) state.reading = null; });
  }

  async function sendTag(entry, pending, controller) {
    const crop = await pending;
    if (!crop || controller.signal.aborted) return;
    const form = new FormData();
    form.append("file", crop, "vache.jpg");
    form.append("reads", JSON.stringify(entry.result?.reads ?? []));
    form.append("view", entry.sent);
    const timer = setTimeout(() => controller.abort("timeout"), TAG_TIMEOUT);
    try {
      // Not api(): a lost session or server must not take the page away from the camera.
      const response = await fetch("/api/tags/read", { method: "POST", body: form, signal: controller.signal });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      entry.result = await response.json();
      entry.sent += 1;
      entry.done = entry.result.cow_id != null || Boolean(entry.result.conflict);
    } finally {
      clearTimeout(timer);
    }
  }

  function stopReading() {
    state.reading?.abort("stopped");
    state.reading = null;
    state.readAfter = 0;
  }

  function clearTracks() {
    stopReading();
    state.tags.clear();
    state.tracks.clear();
    state.visible.clear();
    state.buzzed.clear();
    state.missed = 0;
    hint.textContent = "";
    answer.hidden = true;
    renderBoxes([]);
    renderList();
  }

  function draw(target, source, width, height, maxSide = Infinity) {
    const scale = Math.min(1, maxSide / Math.max(width, height));
    target.width = Math.round(width * scale);
    target.height = Math.round(height * scale);
    target.getContext("2d").drawImage(source, 0, 0, target.width, target.height);
  }

  function encode(target) {
    return new Promise((resolve, reject) => target.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error("Impossible de lire l'image de la caméra."))), "image/jpeg", QUALITY));
  }

  async function capture() {
    const { generation, modelId } = state;
    const picture = document.createElement("canvas");
    draw(picture, video, video.videoWidth, video.videoHeight);
    const blob = await encode(picture);
    if (generation === state.generation) {
      await onCapture(stampDay(new File([blob], "capture.jpg", { type: blob.type }), localDay()), modelId, state.local ? "device" : state.compute);
    }
  }

  // Index the herd for the chosen model (once per model) and open a fresh tracking session on the server.
  async function openSession(generation) {
    setBadge(waiting("Connexion au serveur…"));
    const form = new FormData();
    form.append("model_id", state.modelId);
    for await (const event of ndjson("/live", form)) {
      if (generation !== state.generation) {
        if (event.type === "session") closeSession(event.id);
        return false;
      }
      if (event.type === "locating" || event.type === "indexing") {
        const text = event.type === "locating" ? "Détection sur les photos du troupeau" : "Indexation du troupeau";
        setBadge(progress(event.done / Math.max(event.total, 1), `${text} · ${event.done} sur ${event.total}`));
      } else if (event.type === "session") {
        state.session = event.id;
        state.gallery = event;
      }
    }
    if (generation !== state.generation) return false;
    setBadge(waiting("Analyse des premières images…"));
    renderList();
    return true;
  }

  function closeSession(id = state.session) {
    if (id === state.session) state.session = null;
    if (id) fetch(`/api/live/${id}`, { method: "DELETE", keepalive: true }).catch(() => {});
  }

  async function openDevice(generation) {
    const active = () => generation === state.generation;
    state.kept = null;
    const loaded = await openLocal(state.modelId, (label, fraction) => {
      if (active()) setBadge(fraction == null ? waiting(`${label}…`) : progress(fraction, label));
    }, { active });
    if (!loaded || !active()) return false;
    const { local, kept } = loaded;
    state.local = local;
    state.kept = kept;
    state.gallery = { photos: local.photos };
    setBadge(waiting("Analyse des premières images…"));
    renderList();
    return true;
  }

  // Analyze on the phone when asked, and fall back to the server when the phone cannot. Without the server, the
  // phone is the only option.
  async function connect(generation) {
    state.local = null;
    // The camera opens on the kept copies; whether the server is there decides where frames go.
    setBadge(waiting("Connexion…"));
    await checked;
    if (generation !== state.generation) return false;
    if (state.compute === "device" || store.offline) {
      try {
        return await openDevice(generation);
      } catch (error) {
        if (generation !== state.generation) return false;
        if (store.offline) throw error;
        toast(`Analyse sur ${HERE} impossible (${error.message}) : les images partent au serveur.`, "error");
        state.compute = "server";
        renderToolbar();
      }
    }
    return openSession(generation);
  }

  async function fallBack(generation, error) {
    if (store.offline) {
      fail(`Analyse sur ${HERE} interrompue : ${error.message}`);
      return false;
    }
    toast(`Analyse sur ${HERE} interrompue (${error.message}) : les images partent au serveur.`, "error");
    state.local = null;
    state.compute = "server";
    renderToolbar();
    clearTracks();
    try {
      return await openSession(generation);
    } catch (reopen) {
      if (generation === state.generation) fail(reopen.message);
      return false;
    }
  }

  async function analyze(generation) {
    if (state.local) return state.local.frame(video);
    // The full-size picture stays until the answer, to cut the ear tags from the very frame the boxes were found on.
    draw(full, video, video.videoWidth, video.videoHeight);
    draw(canvas, full, full.width, full.height, MAX_SIDE);
    const blob = await encode(canvas);
    if (generation !== state.generation) return null;
    const form = new FormData();
    form.append("file", blob, "frame.jpg");
    return api(`/live/${state.session}/frame`, { method: "POST", form });
  }

  async function loop(generation) {
    let failures = 0;
    let last = null;
    while (generation === state.generation) {
      const began = performance.now();
      if (video.readyState < 2 || !video.videoWidth) {
        await sleep(100);
        continue;
      }
      const local = state.local;
      try {
        const result = await analyze(generation);
        if (generation !== state.generation) return;
        failures = 0;
        const now = performance.now();
        if (last != null) state.rate = state.rate == null ? 1000 / (now - last) : state.rate * 0.7 + (1000 / (now - last)) * 0.3;
        last = now;
        show(result);
        readTag(result.cows, local ? local.picture : full);
        renderRate();
      } catch (error) {
        if (generation !== state.generation) return;
        if (local) {
          if (!await fallBack(generation, error)) return;
          last = null;
          continue;
        }
        if (error.status === 404) {
          // The session expired or the server restarted: start following the cows again.
          try {
            clearTracks();
            if (!await openSession(generation)) return;
          } catch (reopen) {
            return fail(reopen.message);
          }
          continue;
        }
        failures += 1;
        if (failures > RETRIES) return fail(error.message);
        setBadge(waiting(`Connexion instable · nouvel essai ${failures} sur ${RETRIES}`));
        await sleep(800 * failures);
        continue;
      }
      await sleep(Math.max(0, (local ? DEVICE_INTERVAL : MIN_INTERVAL) - (performance.now() - began)));
    }
  }

  async function start() {
    if (!state.modelId) return toast("Ajoutez d'abord un modèle.", "error");
    const generation = ++state.generation;
    state.running = true;
    state.error = null;
    state.rate = null;
    clearTracks();
    renderControls();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: state.facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      if (generation !== state.generation) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      state.stream = stream;
      video.srcObject = stream;
      await video.play().catch(() => {});
      const wakeLock = await navigator.wakeLock?.request("screen").catch(() => null);
      if (generation !== state.generation) return wakeLock?.release().catch(() => {});
      state.wakeLock = wakeLock;
      renderControls();
      if (await connect(generation)) loop(generation);
    } catch (error) {
      if (generation === state.generation) fail(cameraError(error));
    }
  }

  function stop() {
    state.generation += 1;
    state.running = false;
    state.stream?.getTracks().forEach((track) => track.stop());
    state.stream = null;
    video.srcObject = null;
    state.wakeLock?.release().catch(() => {});
    state.wakeLock = null;
    closeSession();
    stopReading();
    state.local = null;
    state.visible.clear();
    answer.hidden = true;
    renderBoxes([]);
    setBadge();
    renderControls();
    renderList();
  }

  function fail(message) {
    stop();
    state.error = message;
    renderControls();
  }

  // Keep the camera, but forget the cows followed so far (or switch to another model).
  async function reset() {
    if (stage.classList.contains("idle")) return;
    const generation = ++state.generation;
    closeSession();
    clearTracks();
    try {
      if (await connect(generation)) loop(generation);
    } catch (error) {
      if (generation === state.generation) fail(error.message);
    }
  }

  function onVisibility() {
    if (document.hidden && state.running) stop();
  }

  function render() {
    if (!navigator.mediaDevices?.getUserMedia) {
      const https = `https://${location.host}`;
      return put(content, h("div", { class: "card notice" },
        h("p", {}, h("strong", {}, "La caméra en direct demande une connexion HTTPS. "),
          "Le navigateur n'ouvre la caméra que sur une page sécurisée (ou sur l'ordinateur lui-même, à l'adresse 127.0.0.1)."),
        h("p", {}, "Sur l'ordinateur, arrêtez Vache ID puis relancez-le avec :"),
        h("pre", {}, h("code", {}, "uv run vache-id --host 0.0.0.0 --https")),
        h("p", {}, "Ouvrez ensuite ", h("code", {}, https), " sur ce téléphone et acceptez l'avertissement du certificat",
          TOUCH ? " (Safari : Afficher les détails → visiter ce site web)." : "."),
        h("p", { class: "caption" }, "En attendant, le mode Photo ou vidéo peut analyser un fichier filmé avec l'appareil photo.")));
    }
    if (!store.modelOptions.length) {
      return put(content, empty("Aucun modèle", localTools() ? "Ajoutez un modèle pré-entraîné pour reconnaître les vaches en direct."
        : "Aucun modèle disponible pour la reconnaissance en direct.",
      localTools() ? h("a", { class: "button primary", href: "#/models" }, "Ajouter un modèle") : null));
    }
    state.modelId = [modelParam, state.modelId, store.status?.default_model, store.modelOptions.at(-1)?.id]
      .find((id) => store.modelOptions.some((item) => item.id === id));
    renderToolbar();
    renderControls();
    renderList();
    put(content,
      h("section", { class: "card live-card" }, stage, answer, footer),
      seen,
      toolbar);
    // On a phone, Identifier opens straight on the camera.
    if (TOUCH && !state.running && !state.error) start();
  }

  document.addEventListener("visibilitychange", onVisibility);
  let disposed = false;
  const early = store.modelOptions.length > 0;
  const checked = refresh("modelOptions", "status").then(() => {
    if (disposed) return;
    if (early && model()) renderToolbar();
    else render();
  }).catch((error) => { if (!disposed) toast(error.message, "error"); })
    .finally(() => initial.remove());
  if (early) render();
  refresh("cows").then(() => { if (!disposed) renderList(); })
    .catch((error) => { if (!disposed) toast(error.message, "error"); });
  return () => {
    disposed = true;
    document.removeEventListener("visibilitychange", onVisibility);
    stop();
    release();
  };
}
