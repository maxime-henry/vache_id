// The server switches itself off when idle (deploy/autostop.sh). When a page does not load, this shows the
// offline page, which can start the server again, instead of the browser's error. Everything else goes
// straight to the network: nothing is cached but that page.
const CACHE = "vache-id-offline";
const OFFLINE = "/offline";
// A switched-off server does not refuse connections, they just hang: give up well before the browser does.
const TIMEOUT_MS = 10000;

const keepOffline = () => caches.open(CACHE).then((cache) => cache.add(OFFLINE));

self.addEventListener("install", (event) => {
  event.waitUntil(keepOffline().then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.mode !== "navigate" || request.method !== "GET") return;
  event.respondWith((async () => {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
    try {
      const response = await fetch(request, { signal: controller.signal });
      // Picks up a changed wake page address.
      try { event.waitUntil(keepOffline().catch(() => {})); } catch {}
      return response;
    } catch {
      return (await caches.match(OFFLINE)) || Response.error();
    } finally {
      clearTimeout(timer);
    }
  })());
});
