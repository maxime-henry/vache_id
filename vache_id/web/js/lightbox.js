import { h, photoUrl, put } from "./core.js";

// Full-size photo viewer inside the app. Opening a new tab strands the installed app (no tab bar, no way back): here
// the close button, Escape, a tap outside the photo and the phone's back button all return to the cow's page.
let viewer;

function build() {
  const image = h("img", { class: "lightbox-image", alt: "" });
  const caption = h("p", { class: "lightbox-caption" });
  const count = h("span", { class: "lightbox-count" });
  const previous = h("button", { type: "button", class: "lightbox-nav previous", "aria-label": "Photo précédente" }, "‹");
  const next = h("button", { type: "button", class: "lightbox-nav next", "aria-label": "Photo suivante" }, "›");
  const close = h("button", { type: "button", class: "lightbox-close", "aria-label": "Fermer" }, "×");
  const dialog = h("dialog", { class: "lightbox", "aria-label": "Photo" },
    h("div", { class: "lightbox-bar" }, count, close),
    h("figure", { class: "lightbox-figure" }, image, caption),
    previous, next);
  const state = { photos: [], index: 0, pushed: false };

  function show(index) {
    state.index = (index + state.photos.length) % state.photos.length;
    const photo = state.photos[state.index];
    image.src = photoUrl(photo.id, false);
    image.alt = photo.source ?? "";
    put(caption, photo.caption ?? photo.source ?? "");
    put(count, state.photos.length > 1 ? `${state.index + 1} / ${state.photos.length}` : "");
    previous.hidden = next.hidden = state.photos.length < 2;
  }

  // Closing goes through history when the viewer added an entry, so back and close stay in step.
  const dismiss = () => (state.pushed ? history.back() : dialog.close());
  window.addEventListener("popstate", () => {
    if (!state.pushed) return;
    state.pushed = false;
    dialog.close();
  });
  dialog.addEventListener("cancel", (event) => { event.preventDefault(); dismiss(); });
  dialog.addEventListener("close", () => {
    image.removeAttribute("src");
    // Closed by the browser itself: drop the history entry the viewer added.
    if (state.pushed) {
      state.pushed = false;
      history.back();
    }
  });
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog || event.target.classList.contains("lightbox-figure")) dismiss();
  });
  dialog.addEventListener("keydown", (event) => {
    if (event.key === "Escape") { event.preventDefault(); dismiss(); }
    else if (event.key === "ArrowLeft") show(state.index - 1);
    else if (event.key === "ArrowRight") show(state.index + 1);
  });
  let touchX = null;
  dialog.addEventListener("touchstart", (event) => { touchX = event.touches[0].clientX; }, { passive: true });
  dialog.addEventListener("touchend", (event) => {
    if (touchX == null || state.photos.length < 2) return;
    const dx = event.changedTouches[0].clientX - touchX;
    touchX = null;
    if (Math.abs(dx) > 50) show(state.index + (dx < 0 ? 1 : -1));
  });
  close.addEventListener("click", dismiss);
  previous.addEventListener("click", () => show(state.index - 1));
  next.addEventListener("click", () => show(state.index + 1));
  document.body.append(dialog);

  return {
    open(photos, index) {
      state.photos = photos;
      show(index);
      if (!dialog.open) {
        dialog.showModal();
        history.pushState({ lightbox: true }, "");
        state.pushed = true;
      }
      close.focus();
    },
  };
}

// photos: [{ id, source, caption }]
export function openPhoto(photos, index = 0) {
  viewer ??= build();
  viewer.open(photos, index);
}
