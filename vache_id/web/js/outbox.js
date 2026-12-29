// Answers given on the phone that recognized a cow by itself: her views go to the server (POST /api/confirmations),
// or wait here (IndexedDB) while the server is off or out of reach, until flush() sends them (see app.js).
import { failure, localDay, refresh, store, toast } from "./core.js";

const DATABASE = "vache-id";
const OUTBOX = "outbox";
// A switched-off server does not refuse the upload, it just never answers.
const TIMEOUT_MS = 30000;

let opening = null;
const database = () => (opening ??= new Promise((resolve, reject) => {
  const request = indexedDB.open(DATABASE, 1);
  request.onupgradeneeded = () => request.result.createObjectStore(OUTBOX, { keyPath: "id", autoIncrement: true });
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => { opening = null; reject(request.error); };
}));

async function run(mode, action) {
  const db = await database();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(OUTBOX, mode);
    const request = action(transaction.objectStore(OUTBOX));
    transaction.oncomplete = () => resolve(request?.result);
    transaction.onerror = () => reject(transaction.error);
  });
}

// How many answers wait on this device (store.outbox).
export async function count() {
  store.outbox = await run("readonly", (box) => box.count()).catch(() => 0);
  store.emit();
}

// `taken` is the day she was filmed (core.js dayOf); answers kept before it was recorded were given that day at the latest.
async function post({ cow_id, number, source, crops, taken, created }) {
  const form = new FormData();
  if (cow_id != null) form.append("cow_id", cow_id);
  if (number) form.append("number", number);
  form.append("source", source);
  form.append("taken", taken ?? `~${localDay(created)}`);
  crops.forEach((crop, index) => form.append("files", crop, `vue-${index + 1}.jpg`));
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  let response;
  try {
    response = await fetch("/api/confirmations", { method: "POST", body: form, signal: controller.signal });
  } catch {
    throw Object.assign(new Error("Serveur injoignable."), { network: true });
  } finally {
    clearTimeout(timer);
  }
  if (!response.ok) {
    const { status } = response;
    // Signed out, server waking up (Caddy's 502) or busy: the answer is still good, so it waits and is sent later.
    if (RETRY.has(status) || status >= 500) {
      throw Object.assign(new Error(`Serveur indisponible (${status}).`), { network: true, status });
    }
    throw Object.assign(new Error(await failure(response)), { status });
  }
  return response.json();
}

const RETRY = new Set([401, 403, 408, 429]);
// Kept first, then off to the login page: failure() would leave before the answer is stored.
const signIn = (error) => { if (error.status === 401) location.assign("/login"); };

// {result} once the server stored the views, or {kept: id} when they wait on the phone.
export async function confirm(entry) {
  let refused = null;
  if (!store.offline) {
    try {
      return { result: await post(entry) };
    } catch (error) {
      if (!error.network) throw error;
      refused = error;
    }
  }
  const kept = await run("readwrite", (box) => box.add({ ...entry, created: Date.now() }));
  await count();
  if (refused) signIn(refused);
  return { kept };
}

export async function forget(id) {
  await run("readwrite", (box) => box.delete(id));
  await count();
}

let flushing = false;
// Send what waits, oldest first; stop at the first network failure, or when the server is waking up, busy or wants a
// login. Answers the server refuses (a cow deleted meanwhile, views no longer good) are dropped and reported.
export async function flush() {
  if (flushing || !globalThis.indexedDB) return;
  flushing = true;
  let sent = 0;
  try {
    const entries = await run("readonly", (box) => box.getAll());
    for (const entry of entries ?? []) {
      try {
        await post(entry);
        sent += 1;
      } catch (error) {
        if (error.network) {
          signIn(error);
          break;
        }
        toast(`Réponse du ${new Date(entry.created).toLocaleString("fr-FR")} non enregistrée : ${error.message}`, "error");
      }
      await run("readwrite", (box) => box.delete(entry.id));
    }
  } catch {
    // No IndexedDB (private browsing): nothing ever waits.
  } finally {
    flushing = false;
    await count();
  }
  if (sent) {
    toast(`${sent} ${sent === 1 ? "réponse enregistrée sur le téléphone a été envoyée" : "réponses enregistrées sur le téléphone ont été envoyées"} au serveur.`);
    refresh("cows", "status").catch(() => {});
  }
}
