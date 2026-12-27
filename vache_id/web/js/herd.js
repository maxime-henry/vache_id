import {
  MEDIA_PATTERN, TOUCH, api, busy, button, dropTarget, empty, filePicker, h, hero, photoUrl, progress, refresh,
  store, tip, toast, put } from "./core.js";

const UPLOAD_CHUNK = 8;

async function upload(cowId, files, onProgress) {
  const totals = { added: 0, duplicates: 0, failed: [] };
  for (let start = 0; start < files.length; start += UPLOAD_CHUNK) {
    const form = new FormData();
    for (const file of files.slice(start, start + UPLOAD_CHUNK)) form.append("files", file);
    const result = await api(`/cows/${cowId}/media`, { method: "POST", form });
    totals.added += result.added;
    totals.duplicates += result.duplicates;
    totals.failed.push(...result.files.filter((item) => item.error));
    onProgress(Math.min(start + UPLOAD_CHUNK, files.length));
  }
  return totals;
}

function summarize({ added, duplicates, failed }) {
  const parts = [`${added} ${added === 1 ? "photo ajoutée" : "photos ajoutées"}`];
  if (duplicates) parts.push(`${duplicates} déjà dans le troupeau`);
  if (failed.length) parts.push(`${failed.length} ${failed.length === 1 ? "illisible" : "illisibles"}`);
  toast(`${parts.join(" · ")}.`, failed.length && !added ? "error" : "info");
}

export default function herdView(root, cowParam) {
  return cowParam ? cowView(root, Number(cowParam)) : listView(root);
}

function listView(root) {
  const status = h("div");
  const grid = h("div", { class: "cow-grid" });
  const folder = filePicker({ multiple: true, directory: true, onFiles: importFolder });
  const name = h("input", { placeholder: "Nom ou numéro de boucle", maxLength: 80 });
  const create = h("form", {
    class: "inline-form", hidden: true,
    onSubmit: async (event) => {
      event.preventDefault();
      try {
        const cow = await api("/cows", { method: "POST", body: { name: name.value } });
        location.hash = `#/herd/${cow.id}`;
      } catch (error) {
        toast(error.message, "error");
      }
    },
  }, name, h("button", { class: "button primary small", type: "submit" }, "Créer"));
  const newCow = button("Nouvelle vache", () => { create.hidden = !create.hidden; if (!create.hidden) name.focus(); }, TOUCH ? "primary" : "secondary");
  // Mobile browsers (iOS Safari included) cannot pick a folder.
  const importButton = TOUCH ? null : button("Importer un dossier", () => folder.click(), "primary",
    { title: "Un sous-dossier par vache : le nom du sous-dossier devient le nom de la vache." });
  const header = hero("Troupeau", "", newCow, importButton, folder);
  root.append(header, create, status, grid);
  dropTarget(root, () => toast("Ouvrez une vache pour y déposer des photos, ou utilisez Importer un dossier.", "error"));

  async function importFolder(files) {
    const groups = new Map();
    for (const file of files) {
      const parts = file.webkitRelativePath.split("/");
      if (!MEDIA_PATTERN.test(file.name) || parts.length < 2) continue;
      const cow = parts.at(-2);
      if (!groups.has(cow)) groups.set(cow, []);
      groups.get(cow).push(file);
    }
    if (!groups.size) return toast("Aucune photo ni vidéo trouvée dans ce dossier.", "error");
    const total = [...groups.values()].reduce((sum, list) => sum + list.length, 0);
    let done = 0;
    const totals = { added: 0, duplicates: 0, failed: [] };
    importButton.disabled = true;
    try {
      const existing = new Map(store.cows.map((cow) => [cow.name.toLowerCase(), cow]));
      for (const [cowName, list] of groups) {
        put(status, h("div", { class: "card" }, progress(done / total, `Import de ${cowName} · ${done} sur ${total} fichiers`)));
        const cow = existing.get(cowName.toLowerCase()) ?? await api("/cows", { method: "POST", body: { name: cowName } });
        const result = await upload(cow.id, list, (count) => {
          put(status, h("div", { class: "card" }, progress((done + count) / total, `Import de ${cowName} · ${done + count} sur ${total} fichiers`)));
        });
        done += list.length;
        totals.added += result.added;
        totals.duplicates += result.duplicates;
        totals.failed.push(...result.failed);
        await refresh("cows");
      }
      summarize(totals);
    } catch (error) {
      toast(error.message, "error");
    } finally {
      importButton.disabled = false;
      put(status);
      await refresh("cows", "status").catch(() => {});
    }
  }

  function render() {
    const photos = store.cows.reduce((sum, cow) => sum + cow.photos, 0);
    header.querySelector(".lead")?.remove();
    header.firstChild.append(h("p", { class: "lead" }, store.cows.length
      ? `${store.cows.length} ${store.cows.length === 1 ? "vache" : "vaches"} · ${photos} photos. Les photos de chaque vache servent de référence pour reconnaître les nouvelles captures, et de matière pour l'entraînement.`
      : "Les photos de chaque vache servent de référence pour reconnaître les nouvelles captures, et de matière pour l'entraînement.",
      tip("Le troupeau est la « galerie » : chaque capture testée est comparée à toutes ces photos. Ajouter une photo améliore la reconnaissance immédiatement, sans ré-entraîner le modèle. Variez les angles, les jours et la lumière ; les doublons exacts sont ignorés.")));
    if (!store.cows.length) {
      put(grid, TOUCH
        ? empty("Aucune vache",
          "Créez une vache, puis ajoutez ses photos depuis l'appareil photo ou la photothèque. Pour importer tout un troupeau d'un coup (un sous-dossier par vache), utilisez un ordinateur.",
          button("Nouvelle vache", () => newCow.click()))
        : empty("Aucune vache",
          "Importez un dossier contenant un sous-dossier par vache, par exemple troupeau/vache_12/profil.jpg. Les noms des sous-dossiers deviennent les noms des vaches.",
          button("Importer un dossier", () => folder.click()), button("Nouvelle vache", () => newCow.click(), "secondary")));
      return;
    }
    put(grid, ...store.cows.map((cow) => h("a", { class: "cow-card", href: `#/herd/${cow.id}` },
      cow.cover_id ? h("img", { src: photoUrl(cow.cover_id), alt: "", loading: "lazy" }) : h("div", { class: "cover-empty" }, "Aucune photo"),
      h("div", { class: "cow-card-body" }, h("strong", {}, cow.name),
        h("span", { class: "muted" }, `${cow.photos} photo${cow.photos > 1 ? "s" : ""}`)))));
  }

  let shown;
  const unsubscribe = store.subscribe(() => {
    if (store.cows === shown) return;
    shown = store.cows;
    render();
  });
  refresh("cows").catch((error) => toast(error.message, "error"));
  return unsubscribe;
}

function cowView(root, cowId) {
  let cow = null;
  let photos = [];
  const title = h("h1");
  const lead = h("p", { class: "lead" });
  const grid = h("div", { class: "photo-grid" });
  const status = h("div");
  const picker = filePicker({ multiple: true, onFiles: add });
  const rename = button("Renommer", startRename, "secondary");
  const remove = button("Supprimer la vache", () => busy(remove, async () => {
    if (!confirm(`Supprimer ${cow.name} et ses ${cow.photos} photos ? Cette action est irréversible.`)) return;
    await api(`/cows/${cowId}`, { method: "DELETE" });
    toast(`${cow.name} a été supprimée.`);
    location.hash = "#/herd";
  }), "destructive");
  root.append(
    h("a", { class: "back", href: "#/herd" }, "‹ Troupeau"),
    h("header", { class: "hero" }, h("div", {}, title, lead),
      h("div", { class: "hero-actions" }, button("Ajouter des photos ou une vidéo", () => picker.click()), rename, remove, picker)),
    status, grid,
  );
  dropTarget(root, add);

  function startRename() {
    const input = h("input", { value: cow.name, maxLength: 80, class: "title-input" });
    const save = async () => {
      if (input.value.trim() && input.value !== cow.name) {
        try {
          cow = await api(`/cows/${cowId}`, { method: "PATCH", body: { name: input.value } });
        } catch (error) {
          toast(error.message, "error");
        }
      }
      render();
    };
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") input.blur();
      if (event.key === "Escape") { input.value = cow.name; input.blur(); }
    });
    input.addEventListener("blur", save, { once: true });
    put(title, input);
    input.select();
  }

  async function add(files) {
    put(status, h("div", { class: "card" }, progress(0, `Ajout de ${files.length} ${files.length === 1 ? "fichier" : "fichiers"}`)));
    try {
      summarize(await upload(cowId, files, (count) => {
        put(status, h("div", { class: "card" }, progress(count / files.length, `Ajout de ${count} sur ${files.length} fichiers`)));
      }));
    } catch (error) {
      toast(error.message, "error");
    } finally {
      put(status);
      await load();
    }
  }

  async function deletePhoto(photo, tile) {
    tile.classList.add("leaving");
    try {
      await api(`/photos/${photo.id}`, { method: "DELETE" });
      photos = photos.filter((item) => item.id !== photo.id);
      cow.photos -= 1;
      setTimeout(render, 160);
    } catch (error) {
      tile.classList.remove("leaving");
      toast(error.message, "error");
    }
  }

  function render() {
    put(title, cow.name);
    lead.textContent = `${cow.photos} photo${cow.photos > 1 ? "s" : ""} · ${TOUCH
      ? "Ajoutez des photos ou de courtes vidéos depuis l'appareil photo ou la photothèque."
      : "Déposez des photos ou de courtes vidéos n'importe où sur cette page."} Les vidéos ajoutent environ une image par seconde (30 au maximum).`;
    if (!photos.length) {
      put(grid, empty("Aucune photo", "Ajoutez plusieurs photos prises sous différents angles, à des jours et sous des éclairages différents.",
        button("Ajouter des photos ou une vidéo", () => picker.click())));
      return;
    }
    put(grid, ...photos.map((photo) => {
      const tile = h("figure", { class: "photo" },
        h("a", { href: photoUrl(photo.id, false), target: "_blank", rel: "noopener" },
          h("img", { src: photoUrl(photo.id), alt: photo.source, loading: "lazy" })),
        h("figcaption", {}, photo.source));
      tile.append(h("button", { type: "button", class: "photo-remove", title: "Retirer la photo", "aria-label": "Retirer la photo",
        onClick: () => deletePhoto(photo, tile) }, "×"));
      return tile;
    }));
  }

  async function load() {
    try {
      [cow, photos] = await Promise.all([api(`/cows/${cowId}`), api(`/cows/${cowId}/photos`)]);
      render();
    } catch (error) {
      toast(error.message, "error");
      location.hash = "#/herd";
    }
  }

  load();
}
