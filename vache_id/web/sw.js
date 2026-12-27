// The server switches itself off when idle (deploy/autostop.sh), and the barn may have no network at all. This
// keeps what the app needs to run without the server: its page and code, the latest herd lists, the photo
// thumbnails and the on-device runtime (the models themselves are kept by js/ondevice.js). While the server answers,
// everything comes from it; when it does not, from here, and API answers carry X-Vache-Id-Offline so the app can
// say so. Without a kept copy of the app, the offline page offers to start the server.
const CACHE = "vache-id-offline";
const OFFLINE = "/offline";
const APP = "/";
// A switched-off server does not refuse connections, they just hang: give up well before the browser does.
const TIMEOUT_MS = 6000;
// After a failure, go straight to the kept copies for a while instead of waiting on the network for each file.
const OFFLINE_MS = 30000;
// API answers kept for offline use: the latest of each.
const KEPT_API = new Set(["/api/status", "/api/model-options", "/api/cows"]);
// Never change under the same address: once kept, never fetched again.
const IMMUTABLE = [/^\/api\/ondevice\/runtime\//, /^\/api\/photos\/\d+\/image$/];

let offlineUntil = 0;

const keepOffline = () => caches.open(CACHE).then((cache) => cache.add(OFFLINE));

self.addEventListener("install", (event) => {
  event.waitUntil(keepOffline().then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(caches.open(CACHE).then((cache) => cache.delete("/api/models")).then(() => self.clients.claim()));
});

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

function flagged(response) {
  const headers = new Headers(response.headers);
  headers.set("X-Vache-Id-Offline", "1");
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

// The network first, then the kept copy. Only plain successful answers are kept: not a redirect to the login page.
// Right after a failure the kept copy comes first, except for a page: opening the app always asks the server, so a
// server that is back is used at once (the offline page checks with no-store requests, which skip this file).
async function fresh(event, request, key = request, flag = false) {
  const cache = await caches.open(CACHE);
  const kept = () => cache.match(key).then((hit) => (hit && flag ? flagged(hit) : hit));
  if (Date.now() < offlineUntil && request.mode !== "navigate") {
    const hit = await kept();
    if (hit) return hit;
  }
  try {
    const response = await network(request);
    if (response.ok && !response.redirected && response.type === "basic") {
      event.waitUntil(cache.put(key, response.clone()).catch(() => {}));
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

async function page(event) {
  const path = new URL(event.request.url).pathname;
  try {
    const response = await fresh(event, event.request, path === "/" || path === "/index.html" ? APP : event.request);
    // Picks up a changed wake page address.
    event.waitUntil(keepOffline().catch(() => {}));
    return response;
  } catch {
    return (await caches.match(OFFLINE)) || Response.error();
  }
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  const url = new URL(request.url);
  // "no-store" asks the server itself, e.g. to check whether it is back.
  if (request.method !== "GET" || url.origin !== location.origin || request.cache === "no-store") return;
  if (request.mode === "navigate" && !url.pathname.startsWith("/api/")) return event.respondWith(page(event));
  if (IMMUTABLE.some((pattern) => pattern.test(url.pathname))) {
    if (url.pathname.startsWith("/api/photos/") && url.searchParams.get("thumbnail") !== "true") return;
    return event.respondWith(forever(event, request));
  }
  if (KEPT_API.has(url.pathname)) return event.respondWith(fresh(event, request, url.pathname, true));
  if (url.pathname.startsWith("/api/") || url.pathname === "/login" || url.pathname === OFFLINE) return;
  event.respondWith(fresh(event, request));
});
