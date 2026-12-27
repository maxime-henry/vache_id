// Recognize the cows on the phone itself. Detection, embeddings, tracking and matching all run in the browser with
// onnxruntime-web: on the graphics chip (WebGPU) when the phone has one, else on its CPU (WebAssembly). The server
// only hands over the exported models, downloaded once and kept in the phone's cache, and the herd's embeddings.
// select() and weakness() mirror vache_id/detection.py, Tracker mirrors vache_id/tracking.py and matches() mirrors
// server._matches: keep them in step. Their thresholds come from the server with the gallery.
import { failure, store } from "./core.js";

const CACHE = "vache-id-ondevice";
// The detector sees what the server would: frames shrunk to this size.
const MAX_SIDE = 720;
const MODELS_PATH = "/api/ondevice/models/";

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

// Drop files of an older export format and models deleted from the server.
async function prune(current) {
  const cache = await cacheStore();
  if (!cache) return;
  const latest = new Map(current.map((url) => new URL(url, location.href)).map((url) => [url.pathname, url.search]));
  const models = new Set(store.models.map((model) => `${MODELS_PATH}${model.id}`));
  for (const request of await cache.keys()) {
    const url = new URL(request.url);
    const stale = latest.has(url.pathname)
      ? latest.get(url.pathname) !== url.search
      : url.pathname.startsWith(MODELS_PATH) && !models.has(url.pathname);
    if (stale) await cache.delete(request);
  }
}

async function open(ort, url, provider, onProgress) {
  if (!sessions.has(url)) {
    const create = (bytes, used) => ort.InferenceSession.create(bytes, { executionProviders: [used], graphOptimizationLevel: "all" })
      .then((session) => ({ session, provider: used }));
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
  return (left || right) && (top || bottom) && (x2 - x1) * (y2 - y1) < rules.cut_area * width * height;
}

// One box per animal: drop overlapping duplicates, parts (head inside body) and specks; then add a margin.
function select(found, width, height, rules) {
  const candidates = found
    .filter((item) => item.score >= rules.min_score && area(item.box) >= rules.min_area * width * height)
    .sort((a, b) => b.score - a.score);
  const survivors = [];
  for (const item of candidates) {
    if (survivors.every((other) => iou(other.box, item.box) <= rules.overlap_iou)) survivors.push(item);
  }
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
    Object.assign(this, { id, box, lastSeen, frames: 0, goodFrames: 0 });
    this.all = new Float64Array(dim);
    this.good = new Float64Array(dim);
  }

  // The mean direction of the good views only (all views when none is good): the sum points the same way.
  add(vector, good) {
    this.frames += 1;
    for (let i = 0; i < vector.length; i += 1) this.all[i] += vector[i];
    if (good) {
      this.goodFrames += 1;
      for (let i = 0; i < vector.length; i += 1) this.good[i] += vector[i];
    }
    this.embedding = unit(this.goodFrames ? this.good : this.all);
  }
}

class Tracker {
  constructor({ similarity, max_gap, iou: trackIou, split_margin }) {
    Object.assign(this, { similarity, maxGap: max_gap, trackIou, split: similarity - split_margin, tracks: [], frame: -1 });
  }

  update(boxes, vectors, good) {
    this.frame += 1;
    const live = this.tracks.filter((track) => this.frame - track.lastSeen <= this.maxGap);
    const pairs = [];
    boxes.forEach((box, index) => {
      for (const track of live) {
        const shared = iou(box, track.box), similarity = dot(track.embedding, vectors[index]);
        if (similarity >= this.similarity || (shared >= this.trackIou && similarity >= this.split)) {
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
      }
      track.box = box;
      track.lastSeen = this.frame;
      track.add(vectors[index], good[index]);
      return track;
    });
  }
}

const round = (value) => Math.round(value * 10000) / 10000;

class Recognizer {
  constructor({ ort, detector, embedder, gallery, provider }) {
    Object.assign(this, { ort, detector, embedder, provider });
    this.rules = gallery.detector;
    this.tracking = gallery.tracking;
    this.size = gallery.model.image_size;
    this.top = gallery.top_matches;
    this.names = gallery.names;
    this.photoIds = gallery.photo_ids;
    this.cowIds = gallery.cow_ids;
    const bytes = Uint8Array.from(atob(gallery.vectors), (char) => char.charCodeAt(0));
    const values = new Float32Array(bytes.buffer);
    this.vectors = this.photoIds.map((_, row) => values.subarray(row * gallery.dim, (row + 1) * gallery.dim));
    this.frameCanvas = document.createElement("canvas");
    this.cropCanvas = document.createElement("canvas");
    this.reset();
  }

  get photos() {
    return this.photoIds.length;
  }

  reset() {
    this.tracker = new Tracker(this.tracking);
    this.index = 0;
  }

  matches(vector) {
    const scores = this.vectors.map((row) => dot(row, vector));
    const order = scores.map((_, row) => row).sort((a, b) => scores[b] - scores[a]);
    const found = [], seen = new Set();
    for (const row of order) {
      if (found.length === this.top) break;
      const cowId = this.cowIds[row];
      if (seen.has(cowId)) continue;
      seen.add(cowId);
      found.push({ cow_id: cowId, name: this.names[cowId] ?? "?", score: round(scores[row]), photo_id: this.photoIds[row] });
    }
    return found;
  }

  async detect(video, width, height) {
    const context = this.frameCanvas.getContext("2d", { willReadFrequently: true });
    Object.assign(this.frameCanvas, { width, height });
    context.drawImage(video, 0, 0, width, height);
    const { data } = context.getImageData(0, 0, width, height);
    const plane = width * height;
    const input = new Float32Array(3 * plane);
    for (let i = 0, p = 0; i < plane; i += 1, p += 4) {
      input[i] = data[p] / 255;
      input[i + plane] = data[p + 1] / 255;
      input[i + 2 * plane] = data[p + 2] / 255;
    }
    const output = await this.detector.run({ image: new this.ort.Tensor("float32", input, [3, height, width]) });
    const boxes = output.boxes.data, labels = output.labels.data, scores = output.scores.data;
    const animals = new Set(this.rules.animals);
    const found = [];
    for (let i = 0; i < scores.length; i += 1) {
      if (animals.has(Number(labels[i]))) found.push({ box: Array.from(boxes.subarray(i * 4, i * 4 + 4)), score: scores[i] });
    }
    return select(found, width, height, this.rules);
  }

  // Crops come from the full-size camera image, like herd photos: sharper than the shrunk detector frame.
  async embed(video, boxes, scale) {
    const size = this.size;
    Object.assign(this.cropCanvas, { width: size, height: size * boxes.length });
    const context = this.cropCanvas.getContext("2d", { willReadFrequently: true });
    context.imageSmoothingQuality = "high";
    boxes.forEach(([x1, y1, x2, y2], index) => {
      context.drawImage(video, x1 / scale, y1 / scale, (x2 - x1) / scale, (y2 - y1) / scale, 0, index * size, size, size);
    });
    const { data } = context.getImageData(0, 0, size, size * boxes.length);
    const plane = size * size;
    const input = new Float32Array(3 * plane * boxes.length);
    for (let crop = 0; crop < boxes.length; crop += 1) {
      const base = crop * 3 * plane;
      for (let i = 0, p = crop * plane * 4; i < plane; i += 1, p += 4) {
        input[base + i] = data[p] / 255;
        input[base + i + plane] = data[p + 1] / 255;
        input[base + i + 2 * plane] = data[p + 2] / 255;
      }
    }
    const output = await this.embedder.run({ images: new this.ort.Tensor("float32", input, [boxes.length, 3, size, size]) });
    const values = output.embeddings.data, dim = values.length / boxes.length;
    return boxes.map((_, index) => values.slice(index * dim, (index + 1) * dim));
  }

  // Same answer as POST /api/live/{id}/frame. Without a detector the whole frame is one cow, as on the server.
  async frame(video) {
    const started = performance.now();
    const scale = Math.min(1, MAX_SIDE / Math.max(video.videoWidth, video.videoHeight));
    const width = Math.round(video.videoWidth * scale), height = Math.round(video.videoHeight * scale);
    const detections = this.rules ? await this.detect(video, width, height) : [null];
    this.index += 1;
    if (!detections.length) {
      this.tracker.update([], [], []);
      return { index: this.index, cows: [], elapsed: Math.round(performance.now() - started) };
    }
    const boxes = detections.map((item) => item?.box ?? [0, 0, width, height]);
    const vectors = await this.embed(video, boxes, scale);
    const weak = detections.map((item) => (item ? weakness(item, width, height, this.rules) : null));
    const tracks = this.tracker.update(boxes, vectors, weak.map((flaw) => flaw == null));
    const cows = tracks.map((track, index) => {
      const [x1, y1, x2, y2] = boxes[index];
      return {
        track: track.id, frames: track.frames, good_frames: track.goodFrames,
        box: [round(x1 / width), round(y1 / height), round(x2 / width), round(y2 / height)],
        detected: detections[index] != null,
        weakness: weak[index],
        matches: this.matches(track.embedding),
      };
    });
    return { index: this.index, cows, elapsed: Math.round(performance.now() - started) };
  }
}

// Load the runtime and both models (downloading them the first time), reporting each step to `onStep(label, progress)`.
export async function prepare(gallery, onStep) {
  onStep("Chargement du moteur d'inférence", null);
  const ort = await loadRuntime(gallery.runtime);
  const provider = await backend();
  const megabytes = (bytes) => `${Math.round(bytes / 1e6)} Mo`;
  const step = (label) => (fraction, loaded) => onStep(`${label} · ${megabytes(loaded)}`, fraction);
  const urls = [gallery.detector?.url, gallery.model.url].filter(Boolean);
  release(urls);
  const detector = gallery.detector
    ? await open(ort, gallery.detector.url, provider, step("Téléchargement du détecteur (une seule fois)"))
    : null;
  const embedder = await open(ort, gallery.model.url, provider, step("Téléchargement du modèle (une seule fois)"));
  prune(urls).catch(() => {});
  return new Recognizer({
    ort, gallery, detector: detector?.session, embedder: embedder.session,
    provider: [detector, embedder].some((item) => item?.provider === "webgpu") ? "webgpu" : "wasm",
  });
}
