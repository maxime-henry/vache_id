// Recognize the cows on the phone itself. Detection, embeddings, tracking and matching all run in the browser with
// onnxruntime-web: on the graphics chip (WebGPU) when the phone has one, else on its CPU (WebAssembly). The server
// only hands over the exported models, downloaded once and kept in the phone's cache, and the herd's embeddings.
// select() and weakness() mirror vache_id/detection.py, Tracker (and Track.view) mirrors vache_id/tracking.py,
// matches() mirrors server._matches and cropCow() census.view_flaw's size and crowding checks: keep them in step.
// Their thresholds come from the server with the gallery.
import { TOUCH, cowLabel, failure, ndjson, store } from "./core.js";

export const COMPUTE_KEY = "vache-id-live-compute";
export const preferredCompute = () => localStorage.getItem(COMPUTE_KEY) ?? (navigator.gpu ? "device" : "server");
export const DEVICE_LABEL = TOUCH ? "Téléphone" : "Cet appareil";
export const HERE = TOUCH ? "le téléphone" : "cet appareil";

const CACHE = "vache-id-ondevice";
// The detector sees what the server would: frames shrunk to this size.
const MAX_SIDE = 720;
const MODELS_PATH = "/api/ondevice/models/";
// Not a server address: where the latest herd of each model is kept in the cache (see keepGallery).
const GALLERY_PATH = "/ondevice/gallery/";

let runtime = null;
const sessions = new Map();

function loadRuntime(url) {
  runtime ??= import(url).then((ort) => {
    ort.env.logLevel = "error";
    return ort;
  }).catch((error) => {
    runtime = null;
    throw new Error(`Moteur d'inférence introuvable : ${error.message}`);
  });
  return runtime;
}

async function backend() {
  try {
    return (await navigator.gpu?.requestAdapter()) ? "webgpu" : "wasm";
  } catch {
    return "wasm";
  }
}

const cacheStore = () => globalThis.caches?.open(CACHE).catch(() => null) ?? Promise.resolve(null);

// The model file, from the phone's cache or else downloaded (and then kept), reporting the progress in [0, 1].
async function download(url, onProgress) {
  const cache = await cacheStore();
  const cached = await cache?.match(url);
  if (cached) return new Uint8Array(await cached.arrayBuffer());
  const response = await fetch(url);
  if (!response.ok) throw new Error(await failure(response));
  const total = Number(response.headers.get("Content-Length")) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onProgress(total ? loaded / total : null, loaded);
  }
  const blob = new Blob(chunks);
  // A full cache only means downloading again next time.
  await cache?.put(url, new Response(blob, { headers: { "Content-Type": "application/octet-stream" } })).catch(() => {});
  return new Uint8Array(await blob.arrayBuffer());
}

// Drop files of an older export format and models deleted from the server, with their kept herds.
async function prune(current) {
  const cache = await cacheStore();
  if (!cache) return;
  const latest = new Map(current.map((url) => new URL(url, location.href)).map((url) => [url.pathname, url.search]));
  const models = new Set(store.modelOptions.map((model) => `${MODELS_PATH}${model.id}`));
  const galleries = new Set(store.modelOptions.map((model) => `${GALLERY_PATH}${model.id}`));
  for (const request of await cache.keys()) {
    const url = new URL(request.url);
    const stale = latest.has(url.pathname)
      ? latest.get(url.pathname) !== url.search
      : (url.pathname.startsWith(MODELS_PATH) && !models.has(url.pathname))
        || (url.pathname.startsWith(GALLERY_PATH) && !galleries.has(url.pathname));
    if (stale) await cache.delete(request);
  }
}

// The herd as last received for a model, so that the phone recognizes cows while the server is off.
async function keepGallery(modelId, gallery) {
  const cache = await cacheStore();
  const kept = JSON.stringify({ ...gallery, kept_at: new Date().toISOString() });
  await cache?.put(`${GALLERY_PATH}${modelId}`, new Response(kept, { headers: { "Content-Type": "application/json" } }))
    .catch(() => {});
}

async function keptGallery(modelId) {
  const response = await (await cacheStore())?.match(`${GALLERY_PATH}${modelId}`);
  return response ? response.json() : null;
}

export async function openLocal(modelId, onStep, { preferKept = false, active = () => true } = {}) {
  onStep("Chargement du troupeau", null);
  let gallery = preferKept || store.offline ? await keptGallery(modelId) : null;
  if (!active()) return null;
  if (!gallery && !store.offline) {
    const form = new FormData();
    form.append("model_id", modelId);
    try {
      for await (const event of ndjson("/live/gallery", form)) {
        if (!active()) return null;
        if (event.type === "locating" || event.type === "indexing") {
          const label = event.type === "locating" ? "Détection sur les photos du troupeau" : "Indexation du troupeau";
          onStep(`${label} · ${event.done} sur ${event.total}`, event.done / Math.max(event.total, 1));
        } else if (event.type === "preparing") {
          onStep(`Préparation du modèle pour ${HERE}`, null);
        } else if (event.type === "gallery") {
          gallery = event;
        }
      }
      if (!gallery) throw new Error("Le serveur n'a pas envoyé le troupeau.");
      await keepGallery(modelId, gallery);
    } catch (error) {
      // A network failure can still be handled with the last saved herd.
      if (!error.network) throw error;
      gallery = await keptGallery(modelId);
      if (!gallery) throw error;
    }
  }
  if (!active()) return null;
  if (!gallery) throw new Error(`Aucun troupeau enregistré sur ${HERE} pour ce modèle : lancez une analyse sur l'appareil avec le serveur allumé.`);
  // The register can know newer tags or names than a gallery kept for its embeddings.
  const names = { ...gallery.names, ...Object.fromEntries(store.cows.map((cow) => [cow.id, cowLabel(cow)])) };
  const local = await prepare({ ...gallery, names }, onStep, active);
  return local && active() ? { local, kept: gallery.kept_at } : null;
}

async function open(ort, url, provider, onProgress) {
  if (!sessions.has(url)) {
    const create = (bytes, used) => ort.InferenceSession.create(bytes, {
      executionProviders: [used], graphOptimizationLevel: "all", logSeverityLevel: 3,
    }).then((session) => ({ session, provider: used }));
    const pending = download(url, onProgress)
      .then((bytes) => create(bytes, provider).catch((error) => (provider === "wasm" ? Promise.reject(error) : create(bytes, "wasm"))));
    sessions.set(url, pending);
    pending.catch(() => sessions.delete(url));
  }
  return sessions.get(url);
}

// Free the models' memory (the files stay in the phone's cache).
export function release(keep = []) {
  for (const [url, pending] of sessions) {
    if (keep.includes(url)) continue;
    sessions.delete(url);
    pending.then(({ session }) => session.release()).catch(() => {});
  }
}

const area = ([x1, y1, x2, y2]) => (x2 - x1) * (y2 - y1);

function overlap(a, b) {
  return Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
}

function iou(a, b) {
  const shared = overlap(a, b);
  const union = area(a) + area(b) - shared;
  return union > 0 ? shared / union : 0;
}

function isCut([x1, y1, x2, y2], width, height, rules) {
  const left = x1 <= rules.edge * width, right = x2 >= (1 - rules.edge) * width;
  const top = y1 <= rules.edge * height, bottom = y2 >= (1 - rules.edge) * height;
  if ((left || right) && (top || bottom) && (x2 - x1) * (y2 - y1) < rules.cut_area * width * height) return true;
  return ((left || right) && x2 - x1 < rules.sliver * (y2 - y1)) || ((top || bottom) && y2 - y1 < rules.sliver * (x2 - x1));
}

// A box only wrapping two cows standing side by side (detection.is_group).
function isGroup(item, others, rules) {
  const [x1, y1, x2, y2] = item.box;
  const inside = others.filter((other) => other !== item && area(other.box) < area(item.box)
    && overlap(item.box, other.box) >= rules.contained * area(other.box)
    && other.box[3] - other.box[1] >= rules.group_height * (y2 - y1));
  return inside.some((a, i) => inside.slice(i + 1).some((b) => {
    if (overlap(a.box, b.box) >= 0.3 * Math.min(area(a.box), area(b.box))) return false;
    const span = Math.min(x2, Math.max(a.box[2], b.box[2])) - Math.max(x1, Math.min(a.box[0], b.box[0]));
    return span >= rules.group_span * (x2 - x1);
  }));
}

// One box per animal: drop overlapping duplicates, groups of cows, parts (head inside body) and specks; then add a
// margin.
function select(found, width, height, rules) {
  const candidates = found
    .filter((item) => item.score >= rules.min_score && area(item.box) >= rules.min_area * width * height)
    .sort((a, b) => b.score - a.score);
  const nmsSurvivors = [];
  for (const item of candidates) {
    if (nmsSurvivors.every((other) => iou(other.box, item.box) <= rules.overlap_iou)) nmsSurvivors.push(item);
  }
  const survivors = nmsSurvivors.filter((item) => !isGroup(item, nmsSurvivors, rules));
  const kept = [];
  for (const item of [...survivors].sort((a, b) => area(b.box) - area(a.box))) {
    if (!kept.some((other) => overlap(item.box, other.box) >= rules.contained * area(item.box))) kept.push(item);
  }
  return kept.sort((a, b) => b.score - a.score).slice(0, rules.max_cows).sort((a, b) => a.box[0] - b.box[0])
    .map(({ box, score }) => {
      const [x1, y1, x2, y2] = box;
      const dx = (x2 - x1) * rules.margin, dy = (y2 - y1) * rules.margin;
      return {
        box: [Math.max(0, Math.trunc(x1 - dx)), Math.max(0, Math.trunc(y1 - dy)),
          Math.min(width, Math.trunc(x2 + dx + 1)), Math.min(height, Math.trunc(y2 + dy + 1))],
        score: Math.round(score * 1000) / 1000,
        cut: isCut(box, width, height, rules),
      };
    });
}

function weakness(detection, width, height, rules) {
  if (!detection) return null;
  if (detection.cut) return "coupée par le bord";
  if (area(detection.box) < rules.good_area * width * height) return "trop petite";
  if (detection.score < rules.good_score) return "mal détectée";
  return null;
}

function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) sum += a[i] * b[i];
  return sum;
}

function unit(vector) {
  const norm = Math.max(Math.sqrt(dot(vector, vector)), 1e-8);
  return vector.map((value) => value / norm);
}

class Track {
  constructor(id, box, lastSeen, dim) {
    Object.assign(this, { id, box, lastSeen, frames: 0, goodFrames: 0, last: null, steps: [], aspects: [] });
    this.all = new Float64Array(dim);
    this.good = new Float64Array(dim);
  }

  // The mean direction of the good views only (all views when none is good): the sum points the same way.
  add(vector, good, aspect) {
    this.frames += 1;
    for (let i = 0; i < vector.length; i += 1) this.all[i] += vector[i];
    if (good) {
      this.goodFrames += 1;
      for (let i = 0; i < vector.length; i += 1) this.good[i] += vector[i];
    }
    this.aspects.push([aspect, good]);
    this.embedding = unit(this.goodFrames ? this.good : this.all);
    this.last = vector;
  }

  // Which side of the cow her good views show (all views when none is good), as tracking.Track.view.
  view(flankAspect) {
    const good = this.aspects.filter(([, isGood]) => isGood);
    const aspects = (good.length ? good : this.aspects).map(([aspect]) => aspect).sort((a, b) => a - b);
    const middle = aspects.length >> 1;
    const median = aspects.length % 2 ? aspects[middle] : (aspects[middle - 1] + aspects[middle]) / 2;
    return median >= flankAspect ? "flank" : "head";
  }

  // Whether `vector`, seen at `frame`, breaks with this track's usual frame-to-frame similarity.
  jumps(vector, frame, { jump, steadySteps }) {
    if (frame - this.lastSeen !== 1 || this.steps.length < steadySteps) return false;
    const sorted = [...this.steps].sort((a, b) => a - b), middle = sorted.length >> 1;
    const median = sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
    return dot(this.last, vector) < median - jump;
  }
}

class Tracker {
  constructor({ similarity, max_gap, iou: trackIou, split_margin, jump, steady_steps }) {
    Object.assign(this, { similarity, maxGap: max_gap, trackIou, split: similarity - split_margin, tracks: [], frame: -1 });
    this.continuity = { jump, steadySteps: steady_steps };
  }

  update(boxes, vectors, good) {
    this.frame += 1;
    const live = this.tracks.filter((track) => this.frame - track.lastSeen <= this.maxGap);
    const pairs = [];
    boxes.forEach((box, index) => {
      for (const track of live) {
        const shared = iou(box, track.box), similarity = dot(track.embedding, vectors[index]);
        const near = shared >= this.trackIou && this.frame - track.lastSeen === 1;
        if ((similarity >= this.similarity || (near && similarity >= this.split))
            && !track.jumps(vectors[index], this.frame, this.continuity)) {
          pairs.push([shared + similarity, index, track]);
        }
      }
    });
    const assigned = new Map(), taken = new Set();
    for (const [, index, track] of pairs.sort((a, b) => b[0] - a[0])) {
      if (!assigned.has(index) && !taken.has(track)) {
        assigned.set(index, track);
        taken.add(track);
      }
    }
    return boxes.map((box, index) => {
      let track = assigned.get(index);
      if (!track) {
        track = new Track(this.tracks.length + 1, box, this.frame, vectors[index].length);
        this.tracks.push(track);
      } else if (this.frame - track.lastSeen === 1) {
        track.steps.push(dot(track.last, vectors[index]));
      }
      track.box = box;
      track.lastSeen = this.frame;
      track.add(vectors[index], good[index], (box[2] - box[0]) / Math.max(box[3] - box[1], 1));
      return track;
    });
  }
}

// PIL's bilinear filter for one axis (antialiased when shrinking): the resize the server's herd embeddings went through.
// Canvas scaling filters differently, enough to move embeddings by a few hundredths.
function resampling(inSize, outSize) {
  const scale = inSize / outSize, spread = Math.max(scale, 1);
  const taps = Math.ceil(spread) * 2 + 1;
  const first = new Int32Array(outSize), count = new Int32Array(outSize), weights = new Float32Array(outSize * taps);
  for (let i = 0; i < outSize; i += 1) {
    const center = (i + 0.5) * scale;
    const lo = Math.max(Math.trunc(center - spread + 0.5), 0), hi = Math.min(Math.trunc(center + spread + 0.5), inSize);
    let total = 0;
    for (let x = lo; x < hi; x += 1) {
      const weight = Math.max(0, 1 - Math.abs((x - center + 0.5) / spread));
      weights[i * taps + x - lo] = weight;
      total += weight;
    }
    for (let k = 0; k < hi - lo; k += 1) weights[i * taps + k] /= total || 1;
    first[i] = lo;
    count[i] = hi - lo;
  }
  return { first, count, weights, taps };
}

const byte = (value) => Math.min(255, Math.max(0, Math.round(value)));

// RGBA pixels (width × height) to `size` × `size`, written as three [0, 1] planes at `target[offset]`.
function resize(pixels, width, height, size, target, offset) {
  const across = resampling(width, size), down = resampling(height, size);
  const rows = new Uint8Array(height * size * 3);
  for (let y = 0; y < height; y += 1) {
    for (let i = 0; i < size; i += 1) {
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < across.count[i]; k += 1) {
        const weight = across.weights[i * across.taps + k], p = (y * width + across.first[i] + k) * 4;
        r += pixels[p] * weight;
        g += pixels[p + 1] * weight;
        b += pixels[p + 2] * weight;
      }
      const q = (y * size + i) * 3;
      rows[q] = byte(r);
      rows[q + 1] = byte(g);
      rows[q + 2] = byte(b);
    }
  }
  const plane = size * size;
  for (let j = 0; j < size; j += 1) {
    for (let i = 0; i < size; i += 1) {
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < down.count[j]; k += 1) {
        const weight = down.weights[j * down.taps + k], q = ((down.first[j] + k) * size + i) * 3;
        r += rows[q] * weight;
        g += rows[q + 1] * weight;
        b += rows[q + 2] * weight;
      }
      const at = offset + j * size + i;
      target[at] = byte(r) / 255;
      target[at + plane] = byte(g) / 255;
      target[at + 2 * plane] = byte(b) / 255;
    }
  }
}

const round = (value) => Math.round(value * 10000) / 10000;
// Crops sent to the server when the operator identifies a cow: cut from the full-size picture like herd photos,
// at most this wide, and turned away (as census.view_flaw does) when too small or crowded by another cow.
const CROP_SIDE = 1280;
const MIN_CROP_SIDE = 96;
const CROWDED = 0.5;

// The cow inside `box` (fractions of the picture), cut from the full-size picture as a JPEG, or null when she is
// too small or another cow's box covers too much of her. The picture is read before this returns.
export async function cropCow(source, box, boxes, sourceWidth, sourceHeight) {
  const pixels = (item) => item.map((value, axis) => value * (axis % 2 ? sourceHeight : sourceWidth));
  const [x1, y1, x2, y2] = pixels(box);
  const width = x2 - x1, height = y2 - y1;
  const crowded = boxes.some((other) => other !== box && overlap(pixels(other), [x1, y1, x2, y2]) >= CROWDED * width * height);
  if (Math.min(width, height) < MIN_CROP_SIDE || crowded) return null;
  const scale = Math.min(1, CROP_SIDE / Math.max(width, height));
  const canvas = document.createElement("canvas");
  Object.assign(canvas, { width: Math.round(width * scale), height: Math.round(height * scale) });
  canvas.getContext("2d").drawImage(source, x1, y1, width, height, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
}

class Recognizer {
  constructor({ ort, detector, embedder, gallery, hardware }) {
    Object.assign(this, { ort, detector, embedder, hardware });
    this.rules = gallery.detector;
    this.tracking = gallery.tracking;
    this.size = gallery.model.image_size;
    this.top = gallery.top_matches;
    // Galleries kept before cows were scored on several photos, or had their sides recorded, still work.
    this.topPhotos = gallery.top_photos ?? 1;
    this.flankAspect = gallery.tracking.flank_aspect ?? 1.25;
    this.names = gallery.names;
    this.photoIds = gallery.photo_ids;
    this.cowIds = gallery.cow_ids;
    this.seen = new Map();
    (gallery.views ?? []).forEach((view, row) => {
      const views = this.seen.get(this.cowIds[row]) ?? new Set();
      this.seen.set(this.cowIds[row], views.add(view));
    });
    const bytes = Uint8Array.from(atob(gallery.vectors), (char) => char.charCodeAt(0));
    const values = new Float32Array(bytes.buffer);
    this.vectors = this.photoIds.map((_, row) => values.subarray(row * gallery.dim, (row + 1) * gallery.dim));
    this.frameCanvas = document.createElement("canvas");
    // The latest frame at full size, frozen while it is analyzed: the camera moves on meanwhile.
    this.picture = document.createElement("canvas");
    this.reset();
  }

  get photos() {
    return this.photoIds.length;
  }

  reset() {
    this.tracker = new Tracker(this.tracking);
    this.index = 0;
  }

  // Each cow scored on the mean of her `topPhotos` closest herd photos, best first: as server._matches.
  matches(vector) {
    const scores = this.vectors.map((row) => dot(row, vector));
    const order = scores.map((_, row) => row).sort((a, b) => scores[b] - scores[a]);
    const cows = new Map();
    for (const row of order) {
      const cowId = this.cowIds[row];
      const cow = cows.get(cowId) ?? { photo_id: this.photoIds[row], values: [] };
      if (cow.values.length < this.topPhotos) cow.values.push(scores[row]);
      cows.set(cowId, cow);
    }
    return [...cows].map(([cowId, cow]) => ({
      cow_id: cowId, name: this.names[cowId] ?? "?", photo_id: cow.photo_id, views: [...(this.seen.get(cowId) ?? [])],
      score: round(cow.values.reduce((sum, value) => sum + value, 0) / cow.values.length),
    })).sort((a, b) => b.score - a.score).slice(0, this.top);
  }

  async detect(source, width, height) {
    const context = this.frameCanvas.getContext("2d", { willReadFrequently: true });
    Object.assign(this.frameCanvas, { width, height });
    context.drawImage(source, 0, 0, width, height);
    const { data } = context.getImageData(0, 0, width, height);
    const plane = width * height;
    const input = new Float32Array(3 * plane);
    for (let i = 0, p = 0; i < plane; i += 1, p += 4) {
      input[i] = data[p] / 255;
      input[i + plane] = data[p + 1] / 255;
      input[i + 2 * plane] = data[p + 2] / 255;
    }
    let output;
    try {
      output = await this.detector.run({ image: new this.ort.Tensor("float32", input, [3, height, width]) });
    } catch (error) {
      // On a frame where the detector finds no region at all (a wall, the sky), its box head cannot reshape the
      // empty set of regions, where the server finds no cow: see NO_REGION in vache_id/detection.py.
      if (String(error?.message).includes("Input shape:{0,")) return [];
      throw error;
    }
    const boxes = output.boxes.data, labels = output.labels.data, scores = output.scores.data;
    const animals = new Set(this.rules.animals);
    const found = [];
    for (let i = 0; i < scores.length; i += 1) {
      if (animals.has(Number(labels[i]))) found.push({ box: Array.from(boxes.subarray(i * 4, i * 4 + 4)), score: scores[i] });
    }
    return select(found, width, height, this.rules);
  }

  // Crops come from the full-size camera image, like herd photos: sharper than the shrunk detector frame.
  async embed(boxes, scale) {
    const size = this.size, { width, height } = this.picture;
    const context = this.picture.getContext("2d", { willReadFrequently: true });
    const plane = size * size;
    const input = new Float32Array(3 * plane * boxes.length);
    boxes.forEach(([x1, y1, x2, y2], index) => {
      const left = Math.min(width - 1, Math.round(x1 / scale)), top = Math.min(height - 1, Math.round(y1 / scale));
      const right = Math.max(left + 1, Math.min(width, Math.round(x2 / scale)));
      const bottom = Math.max(top + 1, Math.min(height, Math.round(y2 / scale)));
      const { data } = context.getImageData(left, top, right - left, bottom - top);
      resize(data, right - left, bottom - top, size, input, index * 3 * plane);
    });
    const output = await this.embedder.run({ images: new this.ort.Tensor("float32", input, [boxes.length, 3, size, size]) });
    const values = output.embeddings.data, dim = values.length / boxes.length;
    return boxes.map((_, index) => values.slice(index * dim, (index + 1) * dim));
  }

  // Same answer as POST /api/live/{id}/frame. Without a detector the whole frame is one cow, as on the server.
  async frame(source, sourceWidth = source.videoWidth, sourceHeight = source.videoHeight) {
    const started = performance.now();
    const scale = Math.min(1, MAX_SIDE / Math.max(sourceWidth, sourceHeight));
    const width = Math.max(1, Math.round(sourceWidth * scale)), height = Math.max(1, Math.round(sourceHeight * scale));
    Object.assign(this.picture, { width: sourceWidth, height: sourceHeight });
    this.picture.getContext("2d", { willReadFrequently: true }).drawImage(source, 0, 0, sourceWidth, sourceHeight);
    const detections = this.rules ? await this.detect(this.picture, width, height) : [null];
    this.index += 1;
    if (!detections.length) {
      this.tracker.update([], [], []);
      return { index: this.index, cows: [], elapsed: Math.round(performance.now() - started) };
    }
    const boxes = detections.map((item) => item?.box ?? [0, 0, width, height]);
    const vectors = await this.embed(boxes, scale);
    const weak = detections.map((item) => (item ? weakness(item, width, height, this.rules) : null));
    const tracks = this.tracker.update(boxes, vectors, weak.map((flaw) => flaw == null));
    const cows = tracks.map((track, index) => {
      const [x1, y1, x2, y2] = boxes[index];
      return {
        track: track.id, frames: track.frames, good_frames: track.goodFrames, view: track.view(this.flankAspect),
        box: [round(x1 / width), round(y1 / height), round(x2 / width), round(y2 / height)],
        detected: detections[index] != null,
        weakness: weak[index],
        matches: this.matches(track.embedding),
      };
    });
    return { index: this.index, cows, elapsed: Math.round(performance.now() - started) };
  }

  async photo(file) {
    const image = await createImageBitmap(file);
    try {
      const result = await this.frame(image, image.width, image.height);
      const canvas = this.frameCanvas;
      if (!this.rules) {
        const scale = Math.min(1, MAX_SIDE / Math.max(image.width, image.height));
        canvas.width = Math.max(1, Math.round(image.width * scale));
        canvas.height = Math.max(1, Math.round(image.height * scale));
        canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
      }
      const boxes = result.cows.map((cow) => cow.box);
      for (const cow of result.cows) {
        // Only good views may join the herd, as on the server.
        cow.crop = cow.weakness || (this.rules && !cow.detected) ? null
          : await cropCow(image, cow.box, boxes, image.width, image.height);
        cow.views = cow.crop ? 1 : 0;
      }
      return { ...result, preview: canvas.toDataURL("image/jpeg").split(",")[1] };
    } finally {
      image.close();
    }
  }
}

// Load the runtime and both models (downloading them the first time), reporting each step to `onStep(label, progress)`.
async function prepare(gallery, onStep, active) {
  onStep("Chargement du moteur d'inférence", null);
  const ort = await loadRuntime(gallery.runtime);
  const provider = await backend();
  if (!active()) return null;
  const megabytes = (bytes) => `${Math.round(bytes / 1e6)} Mo`;
  const step = (label) => (fraction, loaded) => onStep(`${label} · ${megabytes(loaded)}`, fraction);
  const urls = [gallery.detector?.url, gallery.model.url].filter(Boolean);
  release(urls);
  // The detector's proposal steps (NMS, RoiAlign) bounce between graphics chip and CPU: it runs faster on the CPU
  // alone. The ReID transformer is all matrix products: the graphics chip runs it several times faster.
  const detector = gallery.detector
    ? await open(ort, gallery.detector.url, "wasm", step("Téléchargement du détecteur (une seule fois)"))
    : null;
  if (!active()) return null;
  const embedder = await open(ort, gallery.model.url, provider, step("Téléchargement du modèle (une seule fois)"));
  if (!active()) return null;
  prune(urls).catch(() => {});
  return new Recognizer({
    ort, gallery, detector: detector?.session, embedder: embedder.session,
    hardware: embedder.provider === "webgpu" ? "CPU + WebGPU" : "CPU",
  });
}
