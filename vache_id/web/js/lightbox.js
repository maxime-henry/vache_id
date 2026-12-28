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

  // Zoom: pinch, double tap or double click, the mouse wheel; drag to look around a zoomed photo.
  const MAX_ZOOM = 5;
  const zoom = { scale: 1, x: 0, y: 0 };
  const pointers = new Map();
  let gesture = null;
  let lastTap = 0;

  function apply() {
    const width = image.offsetWidth, height = image.offsetHeight;
    const spanX = Math.max(0, (zoom.scale * width - dialog.clientWidth) / 2 + width * 0.1);
    const spanY = Math.max(0, (zoom.scale * height - dialog.clientHeight) / 2 + height * 0.1);
    zoom.x = Math.min(spanX, Math.max(-spanX, zoom.x));
    zoom.y = Math.min(spanY, Math.max(-spanY, zoom.y));
    if (zoom.scale <= 1) Object.assign(zoom, { scale: 1, x: 0, y: 0 });
    image.style.transform = zoom.scale > 1 ? `translate(${zoom.x}px, ${zoom.y}px) scale(${zoom.scale})` : "";
    dialog.classList.toggle("zoomed", zoom.scale > 1);
  }

  // Zoom to `scale` keeping the screen point (px, py) under the finger or cursor.
  function zoomAt(scale, px, py) {
    scale = Math.min(MAX_ZOOM, Math.max(1, scale));
    const rect = image.getBoundingClientRect();
    const cx = rect.left + rect.width / 2 - zoom.x, cy = rect.top + rect.height / 2 - zoom.y;
    zoom.x = px - cx - (scale / zoom.scale) * (px - cx - zoom.x);
    zoom.y = py - cy - (scale / zoom.scale) * (py - cy - zoom.y);
    zoom.scale = scale;
    apply();
  }

  const spread = () => {
    const [a, b] = [...pointers.values()];
    return { distance: Math.hypot(a.x - b.x, a.y - b.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  };

  image.addEventListener("pointerdown", (event) => {
    image.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pointers.size === 2) gesture = { pinch: spread(), scale: zoom.scale };
    else gesture = { start: { x: event.clientX, y: event.clientY }, from: { x: zoom.x, y: zoom.y }, moved: false };
  });
  image.addEventListener("pointermove", (event) => {
    if (!pointers.has(event.pointerId) || !gesture) return;
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (gesture.pinch && pointers.size === 2) {
      const now = spread();
      zoomAt(gesture.scale * now.distance / gesture.pinch.distance, now.x, now.y);
    } else if (gesture.start) {
      const dx = event.clientX - gesture.start.x, dy = event.clientY - gesture.start.y;
      if (Math.hypot(dx, dy) > 6) gesture.moved = true;
      if (zoom.scale > 1) {
        zoom.x = gesture.from.x + dx;
        zoom.y = gesture.from.y + dy;
        apply();
      }
    }
  });
  const release = (event) => {
    if (!pointers.delete(event.pointerId)) return;
    if (gesture?.start && event.type === "pointerup") {
      const dx = event.clientX - gesture.start.x;
      if (!gesture.moved && event.pointerType !== "mouse") {
        // Double tap: zoom in where tapped, or back out.
        if (Date.now() - lastTap < 300) {
          zoomAt(zoom.scale > 1 ? 1 : 2.5, event.clientX, event.clientY);
          lastTap = 0;
        } else lastTap = Date.now();
      } else if (zoom.scale === 1 && Math.abs(dx) > 50 && state.photos.length > 1) {
        show(state.index + (dx < 0 ? 1 : -1));
      }
    }
    gesture = pointers.size ? { start: [...pointers.values()][0], from: { x: zoom.x, y: zoom.y }, moved: true } : null;
  };
  image.addEventListener("pointerup", release);
  image.addEventListener("pointercancel", release);
  image.addEventListener("dblclick", (event) => zoomAt(zoom.scale > 1 ? 1 : 2.5, event.clientX, event.clientY));
  dialog.addEventListener("wheel", (event) => {
    event.preventDefault();
    zoomAt(zoom.scale * Math.exp(-event.deltaY / 300), event.clientX, event.clientY);
  }, { passive: false });

  function show(index) {
    state.index = (index + state.photos.length) % state.photos.length;
    const photo = state.photos[state.index];
    Object.assign(zoom, { scale: 1, x: 0, y: 0 });
    image.style.transform = "";
    dialog.classList.remove("zoomed");
    image.src = photo.url ?? photoUrl(photo.id, false);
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
    else if (event.key === "+" || event.key === "=") zoomAt(zoom.scale * 1.5, innerWidth / 2, innerHeight / 2);
    else if (event.key === "-") zoomAt(zoom.scale / 1.5, innerWidth / 2, innerHeight / 2);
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

// photos: [{ id, source, caption }], or { url, ... } for an image that is not a herd photo.
export function openPhoto(photos, index = 0) {
  viewer ??= build();
  viewer.open(photos, index);
}
