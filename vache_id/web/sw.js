// The server switches itself off when idle (deploy/autostop.sh), and the barn may have no network at all. This
// keeps what the app needs to open at once and to run without the server: its page and code, the latest herd lists,
// the photo thumbnails and the on-device runtime (the models themselves are kept by js/ondevice.js).
// - The app opens on its kept copy unless the server hands over a newer one right away.
// - API answers come from the server; when it does not answer, from here, with X-Vache-Id-Offline so the app can say
//   so. (The app also reads these copies itself to show the herd while it asks the server: core.js hydrate.)
// Without a kept copy of the app, the offline page offers to start the server.
const CACHE = "vache-id-offline";
const OFFLINE = "/offline";
const APP = "/";
// The whole app, always kept and replaced together so that its files match (tests check that none is missing).
const SHELL = [
  APP, "/styles.css", "/manifest.json", "/logo.svg", "/apple-touch-icon.png",
  "/js/app.js", "/js/charts.js", "/js/core.js", "/js/cow-profile.js", "/js/herd.js", "/js/how.js", "/js/identify.js",
  "/js/lightbox.js", "/js/live.js", "/js/models.js", "/js/ondevice.js", "/js/outbox.js", "/js/question.js",
  "/js/test.js", "/js/train.js",
];
// How long opening the app waits for a newer version before showing the kept one.
const GRACE_MS = 400;
// A version that arrives later waits for the page to finish loading the kept one, so the two never mix.
const SETTLE_MS = 5000;
// A switched-off server does not refuse connections, they just hang: give up well before the browser does.
const TIMEOUT_MS = 6000;
// After a failure, go straight to the kept copies for a while instead of waiting on the network for each file.
const OFFLINE_MS = 30000;
// API answers kept for offline use: the latest of each.
const KEPT_API = new Set(["/api/status", "/api/model-options", "/api/cows"]);
const PHOTO_LIST = /^\/api\/cows\/\d+\/photos$/;
// Never change under the same address: once kept, never fetched again.
const RUNTIME = /^\/api\/ondevice\/runtime\/([^/]+)\//;
const PHOTO = /^\/api\/photos\/\d+\/image$/;
// Thumbnails kept besides the cows' covers (about 18 KB each); the oldest go first.
const MAX_THUMBNAILS = 800;
const TIDY_MS = 60000;

let offlineUntil = 0;
let tidied = 0;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
// Only plain successful answers are kept: not a redirect to the login page.
const plain = (response) => response.ok && !response.redirected && response.type === "basic";
const keepOffline = () => caches.open(CACHE).then((cache) => cache.add(OFFLINE));

self.addEventListener("install", (event) => {
  event.waitUntil(keepOffline().then(() => fetchShell().then(keepShell).catch(() => {})).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

async function network(request) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const response = await fetch(request, { signal: controller.signal });
    // Caddy answers 502 while the app is still starting: no better than no answer.
    if (response.status >= 500) throw new Error(`HTTP ${response.status}`);
    offlineUntil = 0;
    return response;
  } catch (error) {
    offlineUntil = Date.now() + OFFLINE_MS;
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

// Every file of the app as the server has it now, or an error: never part of a version.
async function fetchShell() {
  const get = async (path) => {
    const response = await network(new Request(path, { cache: "no-cache" }));
    if (!plain(response)) throw new Error(`${path}: ${response.status}`);
    return [path, response];
  };
  // The page alone first: a switched-off server then costs one hanging connection, not one per file.
  const first = await get(APP);
  return [first, ...await Promise.all(SHELL.slice(1).map(get))];
}

// Keeps these files, and tells whether they differ from the ones kept before.
async function keepShell(files) {
  const cache = await caches.open(CACHE);
  let changed = false;
  for (const [path, response] of files) {
    const before = await cache.match(path);
    if (before && !changed && before.headers.get("ETag") !== response.headers.get("ETag")) {
      changed = await before.text() !== await response.clone().text();
    }
    await cache.put(path, response);
  }
  return changed;
}

// Opening the app: the server's version when it comes at once, else the kept one. A newer version that comes later
// is kept for the next opening, and the page offers to reload.
async function openApp(event) {
  const cache = await caches.open(CACHE);
  if (!await cache.match(APP)) {
    const response = await page(event);
    event.waitUntil(fetchShell().then(keepShell).catch(() => {}));
    return response;
  }
  // Opening the app always asks the server again, so a server that is back is used at once.
  offlineUntil = 0;
  let arrived = false;
  let late = false;
  const update = (async () => {
    const files = await fetchShell();
    arrived = true;
    if (late) await sleep(SETTLE_MS);
    const changed = await keepShell(files);
    // Picks up a changed wake page address.
    event.waitUntil(keepOffline().catch(() => {}));
    if (late && changed) for (const client of await self.clients.matchAll()) client.postMessage("updated");
  })().catch(() => {});
  event.waitUntil(update);
  await Promise.race([update, sleep(GRACE_MS)]);
  if (arrived) await update;
  else late = true;
  return cache.match(APP);
}

async function page(event) {
  try {
    return await network(event.request);
  } catch {
    return (await caches.match(OFFLINE)) || Response.error();
  }
}

async function shellFile(request, path) {
  return (await (await caches.open(CACHE)).match(path)) || fetch(request);
}

function flagged(response) {
  const headers = new Headers(response.headers);
  headers.set("X-Vache-Id-Offline", "1");
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

// The network first, then the kept copy; right after a failure, the kept copy first.
async function fresh(event, request, path) {
  const cache = await caches.open(CACHE);
  const kept = () => cache.match(path).then((hit) => hit && flagged(hit));
  if (Date.now() < offlineUntil) {
    const hit = await kept();
    if (hit) return hit;
  }
  try {
    const response = await network(request);
    if (plain(response)) {
      event.waitUntil(cache.put(path, response.clone()).catch(() => {}));
      if (path === "/api/cows") event.waitUntil(response.clone().json().then(tidy).catch(() => {}));
    }
    return response;
  } catch (error) {
    const hit = await kept();
    if (hit) return hit;
    throw error;
  }
}

async function forever(event, request) {
  const cache = await caches.open(CACHE);
  const hit = await cache.match(request);
  if (hit) return hit;
  const response = await fetch(request);
  if (response.ok) event.waitUntil(cache.put(request, response.clone()).catch(() => {}));
  return response;
}

// Keeps the cache in step with the herd: drops what no longer serves (cows deleted since, files of older versions,
// the oldest thumbnails past MAX_THUMBNAILS) and adds the cows' covers still missing, to show the herd offline.
async function tidy(cows) {
  if (Date.now() - tidied < TIDY_MS) return;
  tidied = Date.now();
  const cache = await caches.open(CACHE);
  const lists = new Set(cows.map((cow) => `/api/cows/${cow.id}/photos`));
  const covers = new Set(cows.filter((cow) => cow.cover_id).map((cow) => `/api/photos/${cow.cover_id}/image?thumbnail=true`));
  const known = new Set([...SHELL, ...KEPT_API, OFFLINE]);
  const thumbnails = [];
  const runtimes = [];
  for (const request of await cache.keys()) {
    const { pathname, search } = new URL(request.url);
    const runtime = pathname.match(RUNTIME);
    if (runtime) runtimes.push([runtime[1], request]);
    else if (PHOTO.test(pathname)) {
      if (!covers.delete(pathname + search)) thumbnails.push(request);
    } else if (!known.has(pathname) && !lists.has(pathname)) await cache.delete(request);
  }
  const current = runtimes.at(-1)?.[0];
  for (const [version, request] of runtimes) if (version !== current) await cache.delete(request);
  for (const request of thumbnails.slice(0, Math.max(0, thumbnails.length - MAX_THUMBNAILS))) await cache.delete(request);
  for (const path of covers) {
    const response = await network(new Request(path));
    if (plain(response)) await cache.put(path, response);
  }
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  const { origin, pathname, searchParams } = new URL(request.url);
  // "no-store" asks the server itself, e.g. to check whether it is back.
  if (request.method !== "GET" || origin !== location.origin || request.cache === "no-store") return;
  if (request.mode === "navigate" && !pathname.startsWith("/api/")) {
    return event.respondWith(pathname === APP || pathname === "/index.html" ? openApp(event) : page(event));
  }
  if (RUNTIME.test(pathname) || (PHOTO.test(pathname) && searchParams.get("thumbnail") === "true")) {
    return event.respondWith(forever(event, request));
  }
  if (KEPT_API.has(pathname) || PHOTO_LIST.test(pathname)) return event.respondWith(fresh(event, request, pathname));
  if (SHELL.includes(pathname)) event.respondWith(shellFile(request, pathname));
});
