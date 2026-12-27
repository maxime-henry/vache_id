import { api, busy, button, field, h, put, refresh, reveal, revealWhen, store, toast } from "./core.js";

const TEATS = [
  ["AVG", "Avant gauche"], ["AVD", "Avant droit"],
  ["ARG", "Arrière gauche"], ["ARD", "Arrière droit"],
];
const dateFormat = new Intl.DateTimeFormat("fr-FR", { dateStyle: "medium", timeZone: "UTC" });
export const profileDate = (iso) => dateFormat.format(new Date(`${iso}T00:00:00Z`));

// Use the barn device's calendar, not a rolling 24-hour timer or the server's time zone.
function calendarDate(offset = 0) {
  const now = new Date();
  return new Date(Date.UTC(now.getFullYear(), now.getMonth(), now.getDate() + offset)).toISOString().slice(0, 10);
}

const isActive = (end, today) => end != null && end >= today;

export function activeMilkExclusions(cow) {
  const today = calendarDate();
  return Object.entries(cow.milk_exclusions ?? {}).filter(([, end]) => isActive(end, today));
}

function udder(exclusions, onPick) {
  const today = calendarDate();
  return h("div", { class: "udder", role: "group", "aria-label": "Pis vu de dessus, tête en haut" },
    h("div", { class: "udder-front", "aria-hidden": "true" }, "↑ Tête"),
    h("div", { class: "udder-grid" }, TEATS.map(([key, label]) => {
      const end = exclusions[key];
      const active = isActive(end, today);
      return h(onPick ? "button" : "div", {
        type: onPick ? "button" : null,
        class: `udder-quarter${active ? " excluded" : ""}`,
        "aria-pressed": onPick ? "false" : null,
        onClick: onPick ? (event) => onPick(key, event.currentTarget) : null,
      },
      h("strong", {}, key), h("span", {}, label),
      end ? h("span", { class: "udder-status" }, `${active ? "Écarter jusqu’au" : "Terminé le"} ${profileDate(end)}`) : null);
    })));
}

export function cowProfileSummary(cowId, { compact = false } = {}) {
  const cow = store.cows.find((item) => item.id === cowId);
  if (!cow?.milk_exclusions) return h("p", { class: "caption" }, "Consignes de traite indisponibles.");
  const hasExclusions = Object.keys(cow.milk_exclusions).length > 0;
  return h("div", { class: `cow-summary${compact ? " compact" : ""}` },
    h("div", { class: "row between" },
      h("a", { href: `#/herd/${cow.id}` }, "Fiche troupeau"),
      cow.birth_date ? h("span", {}, `Née le ${profileDate(cow.birth_date)}`) : null),
    h("strong", {}, "Lait à écarter du tank"),
    store.offline ? h("p", { class: "caption" }, "Copie hors ligne : vérifiez les consignes avant la traite.") : null,
    hasExclusions ? udder(cow.milk_exclusions) : h("p", { class: "caption" }, "Aucune exclusion enregistrée."));
}

export function cowProfileEditor(cow, onSave) {
  const name = h("input", { value: cow.name ?? "", maxLength: 80, placeholder: "Facultatif" });
  const birth = h("input", { type: "date", value: cow.birth_date ?? "", max: calendarDate() });
  const duration = h("input", { type: "number", value: "7", min: 1, max: 999, required: true, inputMode: "numeric" });
  const endNote = h("p", { class: "caption", "aria-live": "polite" });
  const selected = new Set();
  const saveBirth = h("button", { type: "submit", class: "button secondary" }, "Enregistrer la fiche");
  const apply = h("button", { type: "submit", class: "button primary" }, "Enregistrer l’exclusion");
  const clear = button("Retirer l’exclusion", () => {
    if (!confirm("Retirer la consigne d’exclusion des trayons sélectionnés ?")) return;
    save(clear, { milk_exclusions: Object.fromEntries([...selected].map((key) => [key, null])) });
  }, "secondary");
  const teatActions = h("div", { class: "profile-fields" }, field("Durée (jours)", duration), endNote, h("div", { class: "row" }, apply, clear));
  const edited = () => (name.value.trim() || null) !== (cow.name ?? null) || (birth.value || null) !== (cow.birth_date ?? null);
  revealWhen(saveBirth, edited, name, birth);

  async function save(control, body) {
    birthFields.disabled = teatFields.disabled = true;
    try {
      const updated = await busy(control, () => api(`/cows/${cow.id}/profile`, { method: "PATCH", body }), "Enregistrement…");
      if (!updated) return;
      onSave(updated);
      toast("Fiche enregistrée.");
      await refresh("cows").catch((error) => toast(error.message, "error"));
    } finally {
      birthFields.disabled = teatFields.disabled = false;
    }
  }

  // The duration and the buttons only show up once a teat is picked; removal only for a teat with a recorded exclusion.
  function updateActions() {
    const valid = duration.validity.valid;
    reveal(teatActions, selected.size > 0);
    reveal(clear, [...selected].some((key) => cow.milk_exclusions[key]));
    put(endNote, valid ? `Aujourd’hui compte comme jour 1. Dernier jour inclus : ${profileDate(calendarDate(duration.valueAsNumber - 1))}.`
      : "Saisissez un nombre entier de jours entre 1 et 999.");
  }

  duration.addEventListener("input", updateActions);
  const birthFields = h("fieldset", { class: "profile-fields" }, field("Nom (facultatif)", name), field("Date de naissance", birth), saveBirth);
  const teatFields = h("fieldset", { class: "profile-fields" },
    h("legend", {}, "Lait à écarter du tank"),
    h("p", { class: "caption" }, "Sélectionnez un ou plusieurs trayons sur le schéma."),
    udder(cow.milk_exclusions, (key, tile) => {
      if (selected.has(key)) selected.delete(key);
      else selected.add(key);
      tile.setAttribute("aria-pressed", String(selected.has(key)));
      updateActions();
    }),
    teatActions);
  updateActions();
  return h("section", { class: "card cow-profile" },
    h("h2", { tabIndex: -1 }, "Fiche de la vache"),
    h("form", { onSubmit: (event) => {
      event.preventDefault();
      if (saveBirth.hidden || saveBirth.disabled) return;
      save(saveBirth, { name: name.value.trim() || null, birth_date: birth.value || null });
    } }, birthFields),
    h("form", { onSubmit: (event) => {
      event.preventDefault();
      if (!selected.size || apply.disabled) return;
      const end = calendarDate(duration.valueAsNumber - 1);
      if ([...selected].some((key) => cow.milk_exclusions[key] > end)
          && !confirm("Cette durée raccourcit une exclusion enregistrée. Confirmer ?")) return;
      save(apply, { milk_exclusions: Object.fromEntries([...selected].map((key) => [key, end])) });
    } }, teatFields));
}
