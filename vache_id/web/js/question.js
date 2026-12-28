// Asking which herd cow a cow is, instead of guessing: the closest cows with a photo of each (those her ear tag
// points to first), her tag number typed in, a new cow, or skipping. Used by Identifier and by the census queue.
import { api, busy, button, cowLabel, cowNumberInput, h, photoUrl, put, revealWhen, score, store } from "./core.js";
import { openPhoto } from "./lightbox.js";

const MOST = 4;

// The ear tag as read: "Boucle lue : 7955", or the reading when it only points to a tag ("lue « 2900 »").
export function tagChip(tags) {
  const first = tags?.suggestions?.[0];
  if (tags?.conflict) return h("span", { class: "tag-chip warn" }, `Boucles lues : ${tags.conflict.join(" et ")}`);
  if (first) return h("span", { class: "tag-chip" }, first.exact ? `Boucle lue : ${first.number}` : `Boucle lue « ${first.read} »`);
  if (tags?.number) return h("span", { class: "tag-chip" }, `Boucle lue : ${tags.number}`);
  return null;
}

function candidates(matches, tags) {
  const listed = new Map();
  for (const item of tags?.suggestions ?? []) {
    listed.set(item.cow_id, { cow_id: item.cow_id, tag: item.exact ? "Boucle lue" : `Lue « ${item.read} »` });
  }
  for (const match of matches) {
    const entry = listed.get(match.cow_id) ?? { cow_id: match.cow_id };
    listed.set(match.cow_id, { ...entry, name: match.name, score: match.score, photo_id: match.photo_id });
  }
  return [...listed.values()].slice(0, MOST).map((item) => {
    const cow = store.cows.find((entry) => entry.id === item.cow_id);
    return { ...item, label: cow ? cowLabel(cow) : item.name ?? "Vache", photo: item.photo_id ?? cow?.cover_id };
  });
}

// `answer(choice)` stores the answer, {cow_id}, {number} or {} for a new cow without number, and resolves when done.
// `chip` shows what her ear tag read in the header (off when the page shows it already).
export function cowQuestion({ matches = [], tags = null, answer, skip, title = "Quelle vache est-ce ?",
  skipLabel = "Passer", chip = true }) {
  const root = h("section", { class: "question" });
  const choose = (control, choice) => {
    root.inert = true;
    return busy(control, () => answer(choice)).finally(() => { if (root.isConnected) root.inert = false; });
  };
  const number = cowNumberInput({ "aria-label": "Numéro de boucle", enterKeyHint: "done", value: tags?.number ?? "" });
  const save = h("button", { type: "submit", class: "button primary small" }, "Valider");
  const known = () => store.cows.find((cow) => cow.number === number.value);
  revealWhen(save, () => Boolean(number.value), number);
  const tiles = candidates(matches, tags).map((item) => {
    const tile = h("button", { type: "button", class: `candidate${item.tag ? " tagged" : ""}`,
      onClick: () => choose(tile, { cow_id: item.cow_id }) },
    item.photo ? h("img", { src: photoUrl(item.photo), alt: "", loading: "lazy", decoding: "async",
      onError: (event) => event.target.replaceWith(h("span", { class: "candidate-thumb" })) })
      : h("span", { class: "candidate-thumb" }),
    h("span", { class: "candidate-name" }, item.label),
    h("span", { class: "candidate-detail" }, item.tag ?? (item.score != null ? `Ressemblance ${score(item.score)}` : "")));
    if (!item.photo) return tile;
    // Her photos full size, to compare with the cow in question before answering.
    const enlarge = async () => {
      const photos = await api(`/cows/${item.cow_id}/photos`).catch(() => []);
      const ids = [item.photo, ...photos.filter((photo) => !photo.set_aside && !photo.redundant)
        .map((photo) => photo.id).filter((id) => id !== item.photo)];
      openPhoto(ids.map((id) => ({ id, caption: item.label })), 0);
    };
    return h("div", { class: "candidate-tile" }, tile,
      h("button", { type: "button", class: "zoom-button", "aria-label": `Agrandir la photo de ${item.label}`,
        title: "Agrandir", onClick: enlarge }, "⤢"));
  });
  const fresh = button("Nouvelle vache sans numéro", () => choose(fresh, {}), "secondary small");
  put(root,
    h("div", { class: "question-head" }, h("h3", {}, title), chip ? tagChip(tags) : null),
    tiles.length ? h("div", { class: "candidates" }, tiles) : null,
    h("form", { class: "question-number", onSubmit: (event) => {
      event.preventDefault();
      if (!save.hidden && !save.disabled) choose(save, known() ? { cow_id: known().id } : { number: number.value });
    } }, number, save),
    h("div", { class: "row question-actions" }, fresh, skip ? button(skipLabel, skip, "plain small") : null));
  return root;
}

// What became of an answer, with a way back.
export function answered(text, undo) {
  const root = h("p", { class: "answered", role: "status" }, h("span", {}, text));
  if (undo) {
    const back = button("Annuler", () => busy(back, undo), "plain small");
    root.append(back);
  }
  return root;
}
