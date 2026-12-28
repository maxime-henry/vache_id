import { h, hero, put } from "./core.js";
import liveView from "./live.js";
import photoView from "./test.js";

export default function identifyView(root, modelParam, initialMode = "photo") {
  const photo = h("div");
  const live = h("div");
  const photoButton = h("button", { type: "button", onClick: () => show("photo") }, "Photo ou vidéo");
  const liveButton = h("button", { type: "button", onClick: () => show("live") }, "En direct");
  root.append(
    hero("Analyser", "Examen détaillé d’une photo ou d’une vidéo, ou suivi en direct. À l’étable, préférez l’onglet Étable pour une réponse en une carte.",
      h("div", { class: "segmented", role: "group", "aria-label": "Mode d’identification" }, photoButton, liveButton)),
    photo, live,
  );

  let mode;
  let analysis;
  let stopLive;

  function show(next) {
    if (mode === next) return;
    mode = next;
    photo.hidden = next !== "photo";
    live.hidden = next !== "live";
    for (const [name, control] of [["photo", photoButton], ["live", liveButton]]) {
      control.classList.toggle("active", name === next);
      control.setAttribute("aria-pressed", String(name === next));
    }
    if (next === "live") {
      analysis?.pause();
      stopLive = liveView(live, modelParam, (file, modelId, compute) => {
        show("photo");
        photoButton.focus();
        return analysis.capture(file, modelId, compute);
      });
    } else {
      stopLive?.();
      stopLive = undefined;
      put(live);
      analysis ??= photoView(photo, modelParam);
    }
  }

  show(initialMode);
  return () => {
    stopLive?.();
    analysis?.pause();
  };
}
