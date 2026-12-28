import { TOUCH, h, hero, put } from "./core.js";
import liveView from "./live.js";
import photoView from "./test.js";

// On a phone, Identifier opens on the camera; it needs a secure page (HTTPS, or the computer itself).
const CAMERA = TOUCH && Boolean(navigator.mediaDevices?.getUserMedia);

export default function identifyView(root, modelParam, initialMode = CAMERA ? "live" : "photo") {
  const photo = h("div");
  const live = h("div");
  const photoButton = h("button", { type: "button", onClick: () => show("photo") }, "Photo ou vidéo");
  const liveButton = h("button", { type: "button", onClick: () => show("live") }, "En direct");
  root.append(
    TOUCH
      // On a phone the camera comes first: a one-line header.
      ? h("header", { class: "hero compact" }, h("h1", {}, "Identifier"),
        h("div", { class: "segmented mode-switch", role: "group", "aria-label": "Mode d’identification" }, liveButton, photoButton))
      : hero("Identifier", "Prenez une photo pour examiner les résultats, ou filmez le troupeau pour reconnaître les vaches en direct.",
        h("div", { class: "segmented mode-switch", role: "group", "aria-label": "Mode d’identification" }, liveButton, photoButton)),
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
