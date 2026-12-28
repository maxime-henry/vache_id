import { api, busy, button, h, photoUrl, put, refresh, score, toast } from "./core.js";

// Barn calendar day (device local), same rule as cow-profile milk exclusions.
export function calendarDay(offset = 0) {
  const now = new Date();
  return new Date(Date.UTC(now.getFullYear(), now.getMonth(), now.getDate() + offset)).toISOString().slice(0, 10);
}

function numberOf(candidate) {
  const match = String(candidate.name ?? "").match(/^(\d+)/);
  return candidate.number ?? match?.[1] ?? candidate.name ?? "?";
}

/**
 * One-tap confirmation sheet: "C'est 7960 ?" with photos of the top candidates.
 * `opts`: { candidates, preview?, capture?, track?, source?, onDone?, onNew?, onDismiss? }
 * Returns a function that closes the sheet.
 */
export function confirmSheet(host, opts) {
  const {
    candidates = [],
    preview = null,
    capture = null,
    track = null,
    source = "barn",
    onDone = null,
    onNew = null,
    onDismiss = null,
  } = opts;
  const top = candidates[0];
  const number = top ? numberOf(top) : null;
  // Always the first candidate: "Oui" confirms her, whatever number was read on the tag.
  const heading = number ? `C'est ${number} ?` : "Qui est cette vache ?";

  const sheet = h("div", { class: "confirm-sheet", role: "dialog", "aria-modal": "true", "aria-label": heading });
  const backdrop = h("div", { class: "confirm-backdrop", onClick: () => close(false) });

  async function pick(candidate, control) {
    await busy(control, async () => {
      const body = {
        cow_id: candidate.cow_id,
        day: calendarDay(),
        score: candidate.score ?? null,
        source,
      };
      if (capture != null && track != null) {
        body.capture_id = capture;
        body.enroll_track = track;
      }
      const result = await api("/confirm", { method: "POST", body });
      toast(`${numberOf(candidate)} confirmée.`);
      await refresh("cows").catch(() => {});
      close(true);
      onDone?.(result, candidate);
    });
  }

  async function createNew(control) {
    if (!capture || track == null) return;
    await busy(control, async () => {
      const result = await api(`/captures/${capture}/save`, { method: "POST", body: { track, cow_id: null } });
      toast(result.cow ? `${result.cow.label} ajoutée.` : "Déjà dans le troupeau.");
      await refresh("cows").catch(() => {});
      close(true);
      onNew?.(result);
    });
  }

  function close(answered) {
    sheet.remove();
    backdrop.remove();
    document.body.classList.remove("confirm-open");
    if (!answered) onDismiss?.();
  }

  put(sheet,
    h("div", { class: "confirm-handle", "aria-hidden": "true" }),
    h("div", { class: "confirm-head" },
      preview ? h("img", { class: "confirm-preview", src: preview.startsWith("data:") ? preview : `data:image/jpeg;base64,${preview}`, alt: "" }) : null,
      h("div", {},
        h("h2", {}, heading),
        h("p", { class: "caption" }, "Un tap enregistre une confirmation pour aujourd’hui."))),
    h("div", { class: "confirm-candidates" }, candidates.slice(0, 3).map((candidate, index) => {
      const control = h("button", {
        type: "button",
        class: `confirm-candidate${index === 0 ? " primary" : ""}${candidate.tag ? " tagged" : ""}`,
        onClick: () => pick(candidate, control),
      },
        candidate.photo_id
          ? h("img", { src: photoUrl(candidate.photo_id), alt: "", loading: "lazy", decoding: "async",
            onError: (event) => event.target.replaceWith(h("span", { class: "confirm-thumb" })) })
          : h("span", { class: "confirm-thumb" }),
        h("span", { class: "confirm-candidate-body" },
          h("strong", {}, numberOf(candidate)),
          h("span", { class: "caption" },
            candidate.tag ? "Boucle lue · " : "",
            candidate.score != null ? score(candidate.score) : "dans le troupeau")),
        h("span", { class: "confirm-tap" }, index === 0 ? "Oui" : "Choisir"));
      return control;
    })),
    h("div", { class: "confirm-actions" },
      onNew && capture && track != null
        ? (() => {
          const control = button("Nouvelle vache", () => createNew(control), "secondary");
          return control;
        })()
        : null,
      button("Pas maintenant", () => close(false), "plain")));

  document.body.classList.add("confirm-open");
  host.append(backdrop, sheet);
  return () => close(false);
}

/** Build candidates from a live/recognize cow when the server did not send `candidates`. */
export function candidatesFromMatches(cow) {
  if (cow.candidates?.length) return cow.candidates;
  const matches = cow.matches ?? [];
  const tag = cow.tag_match;
  const list = matches.map((match) => ({ ...match, tag: false }));
  if (!tag) return list.slice(0, 3);
  // The cow the ear tag names comes first, as in server._candidates.
  const named = list.find((item) => item.cow_id === tag.cow_id)
    ?? { cow_id: tag.cow_id, name: tag.name, score: null, photo_id: null };
  return [{ ...named, tag: true }, ...list.filter((item) => item.cow_id !== tag.cow_id)].slice(0, 3);
}
