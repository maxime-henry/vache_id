import {
  DEFAULT_MARGIN, FALLBACK_THRESHOLD, TOUCH, api, button, decide, h, ndjson, put, refresh, score,
  store, toast, waiting,
} from "./core.js";
import { candidatesFromMatches, confirmSheet } from "./confirm.js";
import { activeMilkExclusions, profileDate } from "./cow-profile.js";
import { COMPUTE_KEY, DEVICE_LABEL, HERE, openLocal, preferredCompute, release } from "./ondevice.js";

const MAX_SIDE = 960;
const QUALITY = 0.82;
const MIN_INTERVAL = 120;
const DEVICE_INTERVAL = 40;
const RETRIES = 3;
const STEADY_FRAMES = 4;
const MISSED_FRAMES = 3;
const HOLD_MS = 2800;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function cameraError(error) {
  if (error.name === "NotAllowedError") {
    return TOUCH
      ? "Caméra refusée. Autorisez-la pour ce site (Safari : aA → Réglages du site → Caméra)."
      : "Caméra refusée. Autorisez-la dans le navigateur.";
  }
  if (error.name === "NotFoundError" || error.name === "OverconstrainedError") return "Aucune caméra disponible.";
  if (error.name === "NotReadableError") return "La caméra est déjà utilisée.";
  return error.message;
}

function vibrate(pattern = 40) {
  try { navigator.vibrate?.(pattern); } catch { /* unsupported */ }
}

export default function barnView(root) {
  const state = {
    modelId: null, facing: "environment", running: false, generation: 0, session: null, gallery: null,
    stream: null, wakeLock: null, tracks: new Map(), visible: new Set(), rate: null, elapsed: null,
    error: null, missed: 0, kept: null, compute: preferredCompute(), local: null,
    focus: null, held: null, asking: false, closeConfirm: null,
    // Cows the operator named in this session (track → cow id).
    confirmed: new Map(),
  };

  const video = h("video", { playsInline: true, muted: true, autoplay: true });
  video.setAttribute("playsinline", "");
  video.setAttribute("muted", "");
  const canvas = document.createElement("canvas");
  const boxes = h("div", { class: "barn-boxes" });
  const hint = h("div", { class: "barn-hint", role: "status" });
  const card = h("div", { class: "barn-card", hidden: true });
  const cover = h("div", { class: "barn-cover" });
  const stage = h("div", { class: "barn-stage idle" }, video, boxes, hint, cover);
  const chrome = h("div", { class: "barn-chrome" });
  const confirmHost = h("div", { class: "barn-confirm-host" });
  const page = h("div", { class: "barn-page" }, stage, chrome, card, confirmHost);

  root.append(page);
  document.body.classList.add("barn-mode");

  const model = () => store.modelOptions.find((item) => item.id === state.modelId);
  const threshold = () => model()?.threshold ?? FALLBACK_THRESHOLD;
  const outcome = (cow) => decide(cow.matches, threshold(), DEFAULT_MARGIN);

  function herdCow(id) {
    return store.cows.find((item) => item.id === id);
  }

  const cowNumber = (id, name = "?") => herdCow(id)?.number ?? name;
  // The ear tag names another cow than the coat does: neither can vouch for the milk.
  const contradicted = (cow) => Boolean(cow.tag_match && cow.tag_match.cow_id !== cow.matches[0]?.cow_id);

  function displayName(cow) {
    const result = outcome(cow);
    const confirmed = state.confirmed.get(cow.track);
    if (confirmed != null) return cowNumber(confirmed);
    if (result === "known" && !contradicted(cow)) return cowNumber(cow.matches[0].cow_id, cow.matches[0].name);
    if (cow.tag_match && !cow.mixed_tags?.length) return cow.tag_match.number;
    if (result === "unsure") return cow.matches[0]?.name?.match(/^(\d+)/)?.[1] ?? cow.matches[0]?.name;
    if (cow.tag?.number) return cow.tag.number;
    return null;
  }

  function renderChrome() {
    put(chrome,
      h("div", { class: "barn-top" },
        h("span", { class: "barn-live" }, state.running ? [h("i"), " En direct"] : "Étable"),
        state.rate != null
          ? h("span", { class: "barn-meta" }, `${state.rate.toFixed(1)} im/s`)
          : null,
        state.kept ? h("span", { class: "barn-meta" }, "Hors ligne") : null,
        state.running ? button("Arrêter", stop, "secondary barn-stop") : null));
  }

  function renderCover() {
    stage.classList.toggle("idle", !state.stream);
    if (state.running && !state.stream) {
      return put(cover, h("div", { role: "status" }, waiting("Ouverture de la caméra…")));
    }
    if (state.stream) return put(cover);
    put(cover,
      state.error ? h("p", { class: "barn-error" }, state.error) : null,
      h("div", { class: "barn-start-block" },
        h("p", { class: "barn-start-title" }, "Identifier à l’étable"),
        h("p", { class: "barn-start-lead" },
          "Cadrez la vache. Une grande carte indique le numéro et si le lait peut aller au tank."),
        button(state.error ? "Réessayer" : "Ouvrir la caméra", () => (state.modelId ? start() : load()), "primary barn-start"),
        h("p", { class: "caption" },
          `Calcul : ${state.compute === "device" ? DEVICE_LABEL : "serveur"}`,
          " · ",
          h("button", {
            type: "button", class: "linkish",
            onClick: () => {
              state.compute = state.compute === "device" ? "server" : "device";
              localStorage.setItem(COMPUTE_KEY, state.compute);
              renderCover();
            },
          }, "changer"))));
  }

  function milkCard(cowId, label) {
    const cow = herdCow(cowId);
    // Never "OK" by default: without her instructions, say so.
    if (!cow?.milk_exclusions) {
      return { kind: "warn", title: label, detail: "Consignes de traite indisponibles : vérifiez avant la traite." };
    }
    const exclusions = activeMilkExclusions(cow);
    if (!exclusions.length) {
      return {
        kind: "ok",
        title: `${label} · lait OK`,
        detail: store.offline || state.kept ? "Copie hors ligne : vérifiez avant la traite." : "Aucune exclusion en cours",
      };
    }
    const lines = exclusions.map(([key, end]) => `${key} à écarter jusqu’au ${profileDate(end)}`);
    return {
      kind: "exclude",
      title: `${label}`,
      detail: lines.join(" · "),
      lines,
    };
  }

  function showCard(payload, { vibrateHard = false } = {}) {
    const same = state.held && state.held.key === payload.key;
    state.held = { ...payload, at: Date.now() };
    card.hidden = false;
    card.className = `barn-card ${payload.kind}${same ? "" : " pop"}`;
    put(card,
      h("div", { class: "barn-card-main" },
        h("strong", {}, payload.title),
        payload.lines
          ? h("ul", { class: "barn-card-lines" }, payload.lines.map((line) => h("li", {}, line)))
          : h("p", {}, payload.detail)),
      payload.ask
        ? button("Confirmer", () => ask(payload.cow), "secondary barn-confirm-btn")
        : null);
    if (!same) {
      if (vibrateHard || payload.kind === "exclude") vibrate([30, 40, 60]);
      else vibrate(28);
    }
  }

  function clearCard() {
    state.held = null;
    card.hidden = true;
    put(card);
  }

  function ask(cow) {
    if (state.asking) return;
    state.asking = true;
    const list = candidatesFromMatches(cow);
    if (!list.length) {
      state.asking = false;
      return toast("Aucun candidat dans le troupeau.", "error");
    }
    state.closeConfirm = confirmSheet(confirmHost, {
      candidates: list,
      preview: cow.preview ?? null,
      source: "barn",
      onDone: (_result, candidate) => {
        state.asking = false;
        state.closeConfirm = null;
        state.confirmed.set(cow.track, candidate.cow_id);
        showCow(candidate.cow_id, cow, candidate.name);
      },
      onDismiss: () => { state.asking = false; state.closeConfirm = null; },
    });
  }

  // Boxes are fractions of the picture, whose edges are cropped when it fills the phone's screen.
  function layoutBoxes() {
    if (!video.videoWidth) return;
    const scale = Math.max(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight);
    const width = video.videoWidth * scale;
    const height = video.videoHeight * scale;
    Object.assign(boxes.style, { width: `${width}px`, height: `${height}px`,
      left: `${(video.clientWidth - width) / 2}px`, top: `${(video.clientHeight - height) / 2}px` });
  }

  function renderBoxes(cows) {
    put(boxes);
    layoutBoxes();
    for (const cow of cows) {
      if (!cow.detected || !cow.box) continue;
      const result = outcome(cow);
      const [x1, y1, x2, y2] = cow.box;
      const name = displayName(cow) ?? (result === "unknown" ? "?" : "…");
      boxes.append(h("div", {
        class: `barn-box ${result}`,
        style: {
          left: `${x1 * 100}%`, top: `${y1 * 100}%`,
          width: `${(x2 - x1) * 100}%`, height: `${(y2 - y1) * 100}%`,
        },
      }, h("span", {}, name)));
    }
  }

  function pickFocus(cows) {
    const ranked = cows
      .filter((cow) => cow.detected)
      .map((cow) => {
        const [x1, y1, x2, y2] = cow.box;
        const area = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
        return { cow, area, result: outcome(cow) };
      })
      .sort((a, b) => b.area - a.area);
    return ranked[0] ?? null;
  }

  function advice(cows) {
    if (!cows.length) return state.missed >= MISSED_FRAMES ? "Approchez-vous et cadrez une vache entière." : null;
    if (cows.some((cow) => !cow.weakness)) {
      const waiting = cows.filter((cow) => !cow.weakness && outcome(cow) !== "known" && cow.good_frames < STEADY_FRAMES);
      return waiting.length ? "Restez quelques secondes…" : null;
    }
    const flaws = new Set(cows.map((cow) => cow.weakness));
    if (flaws.has("trop petite")) return "Approchez-vous.";
    if (flaws.has("coupée par le bord")) return "Recentrez la vache.";
    return "Filmez de côté, entière, avec plus de lumière.";
  }

  function showCow(id, cow, name) {
    showCard({ key: `known-${id}`, ...milkCard(id, cowNumber(id, name)), ask: false, cow });
  }

  function present(focus) {
    if (state.asking) return;
    const expired = state.held && Date.now() - state.held.at > HOLD_MS;
    if (!focus) {
      if (expired) clearCard();
      return;
    }
    const { cow, result } = focus;
    // The answer for one cow must not stay up in front of the next.
    if (state.held && state.held.cow.track !== cow.track) clearCard();
    if (cow.mixed_tags?.length) {
      return showCard({
        key: `mixed-${cow.track}`,
        kind: "warn",
        title: "Suivi mélangé",
        detail: `Boucles ${cow.mixed_tags.join(" et ")} dans le même suivi — filmez une vache à la fois.`,
        ask: false,
        cow,
      }, { vibrateHard: true });
    }
    const confirmed = state.confirmed.get(cow.track);
    if (confirmed != null) return showCow(confirmed, cow);
    if (result === "known" && !contradicted(cow)) return showCow(cow.matches[0].cow_id, cow, cow.matches[0].name);
    const [first] = candidatesFromMatches(cow);
    if (first) {
      const label = cowNumber(first.cow_id, first.name);
      return showCard({
        key: `ask-${cow.track}-${label}`,
        kind: "ask",
        title: `C'est ${label} ?`,
        detail: contradicted(cow) ? "La boucle et la robe ne concordent pas."
          : cow.tag?.number ? `Boucle lue : ${cow.tag.number}` : `Ressemblance ${score(first.score)}`,
        ask: true,
        cow,
      });
    }
    if (expired) clearCard();
  }

  function show(result) {
    state.elapsed = result.elapsed;
    state.visible = new Set(result.cows.map((cow) => cow.track));
    state.missed = result.cows.length ? 0 : state.missed + 1;
    for (const cow of result.cows) state.tracks.set(cow.track, { cow, last: result.index });
    renderBoxes(result.cows);
    hint.textContent = advice(result.cows) ?? "";
    const focus = pickFocus(result.cows);
    state.focus = focus?.cow ?? null;
    present(focus);
    renderChrome();
  }

  function grab(target = canvas, maxSide = MAX_SIDE) {
    const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
    target.width = Math.round(video.videoWidth * scale);
    target.height = Math.round(video.videoHeight * scale);
    target.getContext("2d").drawImage(video, 0, 0, target.width, target.height);
    return new Promise((resolve, reject) => target.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error("Impossible de lire la caméra."))), "image/jpeg", QUALITY));
  }

  async function openSession(generation) {
    // A new session numbers its tracks from 1 again.
    state.confirmed.clear();
    const form = new FormData();
    form.append("model_id", state.modelId);
    for await (const event of ndjson("/live", form)) {
      if (generation !== state.generation) {
        if (event.type === "session") fetch(`/api/live/${event.id}`, { method: "DELETE", keepalive: true }).catch(() => {});
        return false;
      }
      if (event.type === "session") {
        state.session = event.id;
        state.gallery = event;
      }
    }
    return generation === state.generation;
  }

  async function openDevice(generation) {
    state.confirmed.clear();
    state.kept = null;
    const loaded = await openLocal(state.modelId, (label) => {
      if (generation === state.generation) put(cover, h("div", { role: "status" }, waiting(`${label}…`)));
    }, { active: () => generation === state.generation });
    if (!loaded || generation !== state.generation) return false;
    state.local = loaded.local;
    state.kept = loaded.kept;
    state.gallery = { photos: loaded.local.photos };
    return true;
  }

  async function connect(generation) {
    state.local = null;
    if (state.compute === "device" || store.offline) {
      try {
        return await openDevice(generation);
      } catch (error) {
        if (generation !== state.generation) return false;
        if (store.offline) throw error;
        toast(`Analyse sur ${HERE} impossible : bascule serveur.`, "error");
        state.compute = "server";
      }
    }
    return openSession(generation);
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
      try {
        const result = await analyze(generation);
        if (generation !== state.generation) return;
        failures = 0;
        const now = performance.now();
        if (last != null) state.rate = state.rate == null ? 1000 / (now - last) : state.rate * 0.7 + (1000 / (now - last)) * 0.3;
        last = now;
        show(result);
      } catch (error) {
        if (generation !== state.generation) return;
        if (state.local) {
          toast(`Analyse locale interrompue : serveur.`, "error");
          state.local = null;
          state.compute = "server";
          try {
            if (!await openSession(generation)) return;
          } catch (reopen) {
            return fail(reopen.message);
          }
          continue;
        }
        if (error.status === 404) {
          try {
            if (!await openSession(generation)) return;
          } catch (reopen) {
            return fail(reopen.message);
          }
          continue;
        }
        failures += 1;
        if (failures > RETRIES) return fail(error.message);
        await sleep(800 * failures);
        continue;
      }
      await sleep(Math.max(0, (state.local ? DEVICE_INTERVAL : MIN_INTERVAL) - (performance.now() - began)));
    }
  }

  async function start() {
    if (!state.modelId) return toast("Ajoutez d’abord un modèle sur le PC.", "error");
    const generation = ++state.generation;
    state.running = true;
    state.error = null;
    state.rate = null;
    clearCard();
    renderChrome();
    renderCover();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: state.facing },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
      });
      if (generation !== state.generation) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      state.stream = stream;
      video.srcObject = stream;
      await video.play().catch(() => {});
      state.wakeLock = await navigator.wakeLock?.request("screen").catch(() => null);
      renderCover();
      renderChrome();
      if (await connect(generation)) {
        put(cover);
        loop(generation);
      }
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
    if (state.session) fetch(`/api/live/${state.session}`, { method: "DELETE", keepalive: true }).catch(() => {});
    state.session = null;
    state.local = null;
    state.visible.clear();
    state.tracks.clear();
    put(boxes);
    hint.textContent = "";
    clearCard();
    state.closeConfirm?.();
    renderChrome();
    renderCover();
  }

  function fail(message) {
    stop();
    state.error = message;
    renderCover();
  }

  function onVisibility() {
    if (document.hidden && state.running) stop();
  }

  function render() {
    if (!navigator.mediaDevices?.getUserMedia) {
      return put(page, h("div", { class: "card notice" },
        h("p", {}, "La caméra demande HTTPS. Relancez avec ", h("code", {}, "uv run vache-id --host 0.0.0.0 --https"), ".")));
    }
    if (!store.modelOptions.length) {
      return put(page, h("div", { class: "barn-empty" },
        h("h2", {}, "Aucun modèle"),
        h("p", {}, "Préparez un modèle sur le PC (Modèles), puis rouvrez l’app à l’étable.")));
    }
    state.modelId = [state.modelId, store.status?.default_model, store.modelOptions.at(-1)?.id]
      .find((id) => store.modelOptions.some((item) => item.id === id));
    put(page, stage, chrome, card, confirmHost);
    renderChrome();
    renderCover();
  }

  document.addEventListener("visibilitychange", onVisibility);
  let disposed = false;
  async function load() {
    try {
      await refresh("modelOptions", "status", "cows");
      state.error = null;
      if (!disposed) render();
    } catch (error) {
      if (!disposed) fail(error.status === 404 ? "Le serveur n’est pas à jour : redémarrez Vache ID." : error.message);
    }
  }
  load();

  let autoStarted = false;
  const unsub = store.subscribe(() => {
    if (disposed || autoStarted || state.running || state.error || !TOUCH) return;
    if (!store.modelOptions.length || !state.modelId || !navigator.mediaDevices?.getUserMedia) return;
    autoStarted = true;
    start();
  });

  return () => {
    disposed = true;
    unsub();
    document.removeEventListener("visibilitychange", onVisibility);
    document.body.classList.remove("barn-mode");
    state.closeConfirm?.();
    stop();
    release();
  };
}
