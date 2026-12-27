import {
  DEFAULT_MARGIN, FALLBACK_THRESHOLD, TOUCH, api, busy, button, cowColor, date, decide, empty, h, ndjson, photoUrl,
  progress, put, refresh, score, segmented, store, tip, toast, waiting } from "./core.js";
import { keepGallery, keptGallery, prepare, release } from "./ondevice.js";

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
const COMPUTE_KEY = "vache-id-live-compute";
const HERE = TOUCH ? "le téléphone" : "cet appareil";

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
    compute: localStorage.getItem(COMPUTE_KEY) ?? (navigator.gpu ? "device" : "server"), local: null,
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
  const stage = h("div", { class: "live-stage idle" }, video, boxes, badge, hint, cover);
  const toolbar = h("div", { class: "toolbar card live-toolbar" });
  const controls = h("div", { class: "row" });
  const rate = h("span", { class: "caption live-rate" });
  const footer = h("div", { class: "row between live-controls" }, controls, rate);
  const list = h("div", { class: "live-cows" });
  const initial = h("div", { class: "card loading-card", role: "status" }, waiting("Chargement des modèles…"));
  const content = h("div", {}, initial);

  root.append(content);

  const model = () => store.models.find((item) => item.id === state.modelId);
  const threshold = () => model()?.threshold ?? FALLBACK_THRESHOLD;
  const outcome = (cow) => decide(cow.matches, threshold(), DEFAULT_MARGIN);

  function label(cow) {
    const result = outcome(cow);
    if (result === "known") return cow.matches[0].name;
    return result === "unsure" ? `Incertaine · ${cow.matches[0].name} ?` : "Inconnue";
  }

  function renderToolbar() {
    const current = model();
    const select = h("select", {
      onChange: () => {
        state.modelId = select.value;
        renderToolbar();
        if (state.running) reset();
      },
    }, store.models.map((item) => h("option", { value: item.id, selected: item.id === state.modelId }, item.name)));
    put(toolbar,
      h("label", { class: "field grow live-model" },
        h("span", { class: "field-label" }, "Modèle",
          tip("Le réseau qui reconnaît les vaches. Le direct utilise son threshold enregistré (à régler dans le mode Photo ou vidéo, ou dans Modèles) et une marge de ",
            DEFAULT_MARGIN.toFixed(2), " : une vache n'est nommée que si son score atteint le threshold et devance la deuxième d'au moins la marge. Changer de modèle remet le suivi à zéro."),
          h("span", { class: "muted" }, ` · threshold ${threshold().toFixed(2)}${current?.threshold != null ? "" : " (par défaut)"}`)),
        select),
      h("div", { class: "field" },
        h("span", { class: "field-label" }, "Calcul",
          tip(`Sur ${HERE} : la détection, les embeddings, le suivi et la reconnaissance tournent ici même (la détection sur le CPU, les embeddings sur WebGPU si disponible), sans rien envoyer pendant le direct. `,
            "Le serveur ne fournit que le modèle et les embeddings du troupeau ; le modèle (environ 40 à 90 Mo) est téléchargé une seule fois puis gardé en cache. ",
            "Sur le serveur : chaque image est envoyée à l'ordinateur, qui l'analyse. Si le calcul local échoue, le direct bascule tout seul sur le serveur.")),
        segmented([{ value: "device", label: TOUCH ? "Téléphone" : "Cet appareil" }, { value: "server", label: "Serveur" }],
          state.compute, (value) => {
            state.compute = value;
            localStorage.setItem(COMPUTE_KEY, value);
            if (state.running) reset();
          })),
      TOUCH ? h("div", { class: "field" }, h("span", { class: "field-label" }, "Caméra"),
        segmented([{ value: "environment", label: "Arrière" }, { value: "user", label: "Avant" }], state.facing, (value) => {
          state.facing = value;
          if (state.running) { stop(); start(); }
        })) : null);
  }

  function renderControls() {
    stage.classList.toggle("idle", !state.stream);
    footer.hidden = !state.running;
    const snapshot = button("Prendre une photo", () => busy(snapshot, capture), "primary",
      { disabled: !state.stream || !video.videoWidth });
    put(controls,
      snapshot,
      button("Arrêter", stop, "secondary"),
      button("Réinitialiser le suivi", reset, "plain", { disabled: !state.stream }));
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
    if (!state.tracks.size) {
      return put(list, h("p", { class: "muted" }, state.running
        ? "Aucune vache repérée pour l'instant. Approchez-vous ou cadrez une vache entière."
        : "Démarrez la caméra : les vaches repérées s'affichent ici, avec leur identité."));
    }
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
        return h("div", { class: `live-cow ${result}${visible ? "" : " away"}` },
          h("i", { style: { background: cowColor(cow.track) } }),
          // Offline, a thumbnail never shown before is not on the phone.
          best ? h("img", { src: photoUrl(best.photo_id), alt: "", onError: (event) => event.target.replaceWith(h("span", { class: "live-thumb" })) })
            : h("span", { class: "live-thumb" }),
          h("div", { class: "live-cow-body" },
            h("strong", {}, label(cow)),
            h("span", { class: "caption" },
              `Vache ${cow.track} · ${score(best?.score)} · ${cow.frames} ${cow.frames === 1 ? "image" : "images"}`,
              visible ? (cow.weakness ? ` · ${cow.weakness}` : "") : " · hors champ")));
      }));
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
    renderList();
    hint.textContent = advice(result.cows) ?? "";
  }

  function clearTracks() {
    state.tracks.clear();
    state.visible.clear();
    state.missed = 0;
    hint.textContent = "";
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
    if (store.offline) throw new Error("La photo ne peut pas être analysée en détail hors ligne.");
    const { generation, modelId } = state;
    const blob = await grab(document.createElement("canvas"), Infinity);
    if (generation === state.generation) {
      await onCapture(new File([blob], "capture.jpg", { type: blob.type }), modelId);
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

  // Fetch the herd's embeddings from the server (the latest herd is also kept on the phone, see keepGallery).
  async function fetchGallery(generation) {
    const form = new FormData();
    form.append("model_id", state.modelId);
    let gallery = null;
    for await (const event of ndjson("/live/gallery", form)) {
      if (generation !== state.generation) return null;
      if (event.type === "locating" || event.type === "indexing") {
        const text = event.type === "locating" ? "Détection sur les photos du troupeau" : "Indexation du troupeau";
        setBadge(progress(event.done / Math.max(event.total, 1), `${text} · ${event.done} sur ${event.total}`));
      } else if (event.type === "preparing") {
        setBadge(waiting(`Préparation du modèle pour ${HERE}…`));
      } else if (event.type === "gallery") {
        gallery = event;
      }
    }
    if (!gallery) throw new Error("Le serveur n'a pas envoyé le troupeau.");
    await keepGallery(state.modelId, gallery);
    return gallery;
  }

  // Load the models on the phone (downloaded the first time only) with the herd from the server, or, when the server
  // is off or out of reach, with the herd kept on the phone the last time.
  async function openLocal(generation) {
    setBadge(waiting("Chargement du troupeau…"));
    let gallery = null;
    state.kept = null;
    if (!store.offline) {
      try {
        gallery = await fetchGallery(generation);
      } catch (error) {
        // A TypeError is no answer at all: the server is off or the network is gone.
        if (!(error instanceof TypeError)) throw error;
      }
      if (generation !== state.generation) return false;
    }
    if (!gallery) {
      gallery = await keptGallery(state.modelId);
      if (generation !== state.generation) return false;
      if (!gallery) throw new Error(`Aucun troupeau enregistré sur ${HERE} pour ce modèle : lancez une fois le mode En direct avec le serveur allumé.`);
      state.kept = gallery.kept_at;
    }
    const local = await prepare(gallery, (label, fraction) => {
      if (generation === state.generation) setBadge(fraction == null ? waiting(`${label}…`) : progress(fraction, label));
    });
    if (generation !== state.generation) return false;
    state.local = local;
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
        return await openLocal(generation);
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
    if (!store.models.length) {
      return put(content, empty("Aucun modèle", "Ajoutez un modèle pré-entraîné pour reconnaître les vaches en direct.",
        h("a", { class: "button primary", href: "#/models" }, "Ajouter un modèle")));
    }
    state.modelId = [modelParam, state.modelId, store.status?.default_model, store.models.at(-1)?.id]
      .find((id) => store.models.some((item) => item.id === id));
    renderToolbar();
    renderControls();
    renderList();
    put(content,
      toolbar,
      h("section", { class: "card live-card" }, stage, footer),
      h("section", { class: "card" },
        h("div", { class: "card-head" }, h("h2", {}, "Vaches en vue",
          tip("Chaque vache repérée est suivie d'une image à l'autre ; ses embeddings sont moyennés au fil des images, en ignorant les vues médiocres (coupée par le bord, trop petite ou mal détectée), donc sa reconnaissance se stabilise en la filmant quelques secondes. Le score est celui de la photo du troupeau la plus proche.           Les cadres arrivent avec un léger retard : le temps d'analyser l'image, sur ", HERE, " ou sur le serveur (voir Calcul)."))),
        list));
  }

  document.addEventListener("visibilitychange", onVisibility);
  let disposed = false;
  refresh("models", "status").then(() => { if (!disposed) render(); })
    .catch((error) => { if (!disposed) toast(error.message, "error"); })
    .finally(() => initial.remove());
  return () => {
    disposed = true;
    document.removeEventListener("visibilitychange", onVisibility);
    stop();
    release();
  };
}
