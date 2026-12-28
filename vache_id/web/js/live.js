import {
  DEFAULT_MARGIN, FALLBACK_THRESHOLD, TOUCH, api, busy, button, buzz, cowColor, date, decide, empty, h, ndjson, photoUrl,
  localTools, progress, put, refresh, reveal, score, segmented, store, tip, toast, waiting } from "./core.js";
import { COMPUTE_KEY, DEVICE_LABEL, HERE, openLocal, preferredCompute, release } from "./ondevice.js";
import { activeMilkExclusions, milkStatus } from "./cow-profile.js";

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
  };
  const video = h("video", { playsInline: true, muted: true, autoplay: true, onLoadeddata: () => renderControls() });
  video.setAttribute("playsinline", "");
  video.setAttribute("muted", "");
  const canvas = document.createElement("canvas");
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

  function label(cow) {
    const result = outcome(cow);
    if (result === "known") return cow.matches[0].name;
    return result === "unsure" ? `Incertaine · ${cow.matches[0].name} ?` : "Inconnue";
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
        tip(`Sur ${HERE} : la détection, les embeddings, le suivi et la reconnaissance tournent ici même (la détection sur le CPU, les embeddings sur WebGPU si disponible), sans rien envoyer pendant le direct. `,
          "Le serveur ne fournit que le modèle et les embeddings du troupeau ; le modèle (environ 40 à 90 Mo) est téléchargé une seule fois puis gardé en cache. ",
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
      node.classList.toggle("known", outcome(cow) === "known");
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
        const result = outcome(cow);
        const known = result === "known" ? store.cows.find((item) => item.id === best.cow_id) : null;
        return h("div", { class: `live-cow ${result}${visible ? "" : " away"}` },
          h("i", { style: { background: cowColor(cow.track) } }),
          // Offline, a thumbnail never shown before is not on the phone.
          best ? h("img", { src: photoUrl(best.photo_id), alt: "", onError: (event) => event.target.replaceWith(h("span", { class: "live-thumb" })) })
            : h("span", { class: "live-thumb" }),
          h("div", { class: "live-cow-body" },
            h("strong", {}, label(cow)),
            h("span", { class: "caption" },
              `Vache ${cow.track} · ${score(best?.score)} · ${cow.frames} ${cow.frames === 1 ? "image" : "images"}`,
              visible ? (cow.weakness ? ` · ${cow.weakness}` : "") : " · hors champ"),
            known ? milkStatus(known) : null));
      }));
  }

  // The cow in front of the camera: a named one first (the biggest), else the biggest cow in view. A named cow
  // buzzes once (longer when her milk must stay out of the tank).
  function renderAnswer(cows) {
    const area = ({ box }) => (box[2] - box[0]) * (box[3] - box[1]);
    const main = cows.filter((cow) => cow.detected || store.status?.detection === false)
      .sort((a, b) => Number(outcome(b) === "known") - Number(outcome(a) === "known") || area(b) - area(a))[0];
    answer.hidden = !main;
    if (!main) return;
    const result = outcome(main);
    const best = main.matches[0];
    if (result !== "known") {
      answer.className = "barn-answer";
      return put(answer,
        h("div", { class: "barn-name" }, h("strong", {}, result === "unsure" ? "À confirmer" : "Inconnue"),
          result === "unsure" ? h("span", {}, `${best.name} ?`) : null),
        h("p", { class: "caption" }, "Prenez une photo pour dire qui c'est : elle sera mieux reconnue ensuite."));
    }
    const cow = store.cows.find((item) => item.id === best.cow_id);
    const alert = Boolean(cow && activeMilkExclusions(cow).length);
    if (!state.buzzed.has(main.track)) {
      state.buzzed.add(main.track);
      buzz(alert);
    }
    answer.className = `barn-answer known${alert ? " alert" : ""}`;
    put(answer,
      h("div", { class: "barn-name" }, h("strong", {}, cow?.number ?? best.name), cow?.name ? h("span", {}, cow.name) : null),
      cow ? milkStatus(cow, { large: true }) : null,
      h("a", { class: "barn-link", href: `#/herd/${best.cow_id}` }, "Fiche ›"));
  }

  // What to do so the cows in view can be recognized: the weaknesses come from detection.weakness() (or ondevice.js).
  function advice(cows) {
    if (!cows.length) return state.missed >= MISSED_FRAMES ? "Aucune vache repérée : approchez-vous et cadrez une vache entière." : null;
    if (cows.some((cow) => !cow.weakness)) {
      const waiting = cows.filter((cow) => !cow.weakness && outcome(cow) !== "known" && cow.good_frames < STEADY_FRAMES);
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

  function clearTracks() {
    state.tracks.clear();
    state.visible.clear();
    state.buzzed.clear();
    state.missed = 0;
    hint.textContent = "";
    answer.hidden = true;
    renderBoxes([]);
    renderList();
  }

  function grab(target = canvas, maxSide = MAX_SIDE) {
    const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
    target.width = Math.round(video.videoWidth * scale);
    target.height = Math.round(video.videoHeight * scale);
    target.getContext("2d").drawImage(video, 0, 0, target.width, target.height);
    return new Promise((resolve, reject) => target.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error("Impossible de lire l'image de la caméra."))), "image/jpeg", QUALITY));
  }

  async function capture() {
    const { generation, modelId } = state;
    const blob = await grab(document.createElement("canvas"), Infinity);
    if (generation === state.generation) {
      await onCapture(new File([blob], "capture.jpg", { type: blob.type }), modelId, state.local ? "device" : state.compute);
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
    const blob = await grab();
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
  refresh("modelOptions", "status").then(() => { if (!disposed) render(); })
    .catch((error) => { if (!disposed) toast(error.message, "error"); })
    .finally(() => initial.remove());
  refresh("cows").then(() => { if (!disposed) renderList(); })
    .catch((error) => { if (!disposed) toast(error.message, "error"); });
  return () => {
    disposed = true;
    document.removeEventListener("visibilitychange", onVisibility);
    stop();
    release();
  };
}
