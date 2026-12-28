import threading
from collections import OrderedDict
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from vache_id.census import view_of
from vache_id.detection import RUN_OPTIONS, Detection, Detector, main_box, onnx_session
from vache_id.library import Library
from vache_id.networks import IMAGE_SIZE, ReIDNet, eval_transform, load_checkpoint

BATCH_SIZE = 16


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(frozen=True)
class Gallery:
    photo_ids: np.ndarray
    cow_ids: np.ndarray
    fingerprints: np.ndarray
    vectors: np.ndarray
    # Which side of the cow each photo shows ("head" or "flank", see census.view_of).
    views: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=object))

    def __len__(self) -> int:
        return len(self.photo_ids)

    @cached_property
    def seen_from(self) -> dict[int, list[str]]:
        """The sides each cow has herd photos of."""
        seen: dict[int, set[str]] = {}
        for cow, view in zip(self.cow_ids.tolist(), self.views.tolist()):
            seen.setdefault(cow, set()).add(view)
        return {cow: sorted(views) for cow, views in seen.items()}


@torch.inference_mode()
def embed(net: ReIDNet, images: list[Image.Image], device: torch.device) -> np.ndarray:
    preprocess = eval_transform()
    outputs = []
    for start in range(0, len(images), BATCH_SIZE):
        batch = torch.stack([preprocess(image) for image in images[start:start + BATCH_SIZE]])
        outputs.append(net(batch.to(device)).float().cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty((0, 0), dtype=np.float32)


def embed_exported(session: ort.InferenceSession, images: list[Image.Image]) -> np.ndarray:
    """Same embeddings as embed(), from the model's ONNX export (vache_id.ondevice), which normalizes by itself."""
    outputs = []
    for start in range(0, len(images), BATCH_SIZE):
        batch = np.stack([np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR),
                                     dtype=np.float32).transpose(2, 0, 1) / 255
                          for image in images[start:start + BATCH_SIZE]])
        outputs.append(session.run(None, {"images": batch}, RUN_OPTIONS)[0])
    return np.concatenate(outputs) if outputs else np.empty((0, 0), dtype=np.float32)


class Engine:
    """Runs the models. `exported(model_id)` is where a model's ONNX export is once prepared: on CPU, ONNX Runtime
    then embeds with it, faster than PyTorch, which still serves models not exported yet."""

    def __init__(self, library: Library, device: torch.device, detector: Detector | None = None,
                 cache_size: int = 2, exported: Callable[[str], Path] | None = None, threads: int | None = None):
        self.library = library
        self.device = device
        self.detector = detector
        self.cache_size = cache_size
        self.exported = exported if device.type == "cpu" else None
        self.threads = threads
        self._lock = threading.Lock()
        self._locate_lock = threading.Lock()
        self._nets: OrderedDict[str, ReIDNet] = OrderedDict()
        self._sessions: OrderedDict[str, ort.InferenceSession] = OrderedDict()

    def net(self, model_id: str) -> ReIDNet:
        with self._lock:
            if model_id in self._nets:
                self._nets.move_to_end(model_id)
                return self._nets[model_id]
            self.library.model(model_id)
            net, _ = load_checkpoint(self.library.checkpoint_path(model_id))
            self._nets[model_id] = net.to(self.device)
            while len(self._nets) > self.cache_size:
                self._nets.popitem(last=False)
            return self._nets[model_id]

    def session(self, model_id: str) -> ort.InferenceSession | None:
        if self.exported is None:
            return None
        with self._lock:
            if model_id in self._sessions:
                self._sessions.move_to_end(model_id)
                return self._sessions[model_id]
            path = self.exported(model_id)
            if not path.exists():
                return None
            self._sessions[model_id] = onnx_session(path, self.threads)
            # The PyTorch copy is no longer needed: free its memory.
            self._nets.pop(model_id, None)
            while len(self._sessions) > self.cache_size:
                self._sessions.popitem(last=False)
            return self._sessions[model_id]

    def forget(self, model_id: str) -> None:
        with self._lock:
            self._nets.pop(model_id, None)
            self._sessions.pop(model_id, None)

    def embed(self, model_id: str, images: list[Image.Image]) -> np.ndarray:
        session = self.session(model_id)
        if session is not None:
            return embed_exported(session, images)
        return embed(self.net(model_id), images, self.device)

    def detect(self, image: Image.Image) -> list[Detection]:
        return self.detector.detect(image) if self.detector else []

    def locate(self) -> Generator[tuple[int, int], None, None]:
        """Find the cow in herd photos that were never searched, yielding (done, total) along the way."""
        if self.detector is None:
            return
        with self._locate_lock:
            pending = [photo for photo in self.library.photos() if photo["box"] is None]
            for done, photo in enumerate(pending, start=1):
                try:
                    with Image.open(self.library.photo_path(photo["id"])) as source:
                        image = source.convert("RGB")
                except FileNotFoundError:
                    continue
                self.library.set_box(photo["id"], main_box(self.detect(image)))
                yield done, len(pending)

    def index(self, model_id: str, everything: bool = False) -> Generator[tuple[str, int, int], None, Gallery]:
        """Locate cows and embed herd photos that are not cached yet, yielding (phase, done, total) along the way.
        The gallery leaves out set-aside and redundant photos (see Library.set_aside), unless `everything`."""
        for done, total in self.locate():
            yield "locating", done, total
        photos = self.library.photos()
        cached = self.library.embeddings(model_id)
        missing = [photo for photo in photos if photo["id"] not in cached]
        for start in range(0, len(missing), BATCH_SIZE):
            chunk = []
            for photo in missing[start:start + BATCH_SIZE]:
                try:
                    chunk.append((photo["id"], self.library.photo_image(photo)))
                except FileNotFoundError:
                    continue
            if chunk:
                vectors = self.embed(model_id, [image for _, image in chunk])
                items = [(photo_id, vector) for (photo_id, _), vector in zip(chunk, vectors)]
                self.library.store_embeddings(model_id, items)
                cached.update(items)
            yield "indexing", min(start + BATCH_SIZE, len(missing)), len(missing)
        photos = [photo for photo in photos if photo["id"] in cached and (everything or not (photo["set_aside"] or photo["redundant"]))]
        dim = next(iter(cached.values())).shape[0] if cached else 0
        return Gallery(
            photo_ids=np.array([photo["id"] for photo in photos], dtype=np.int64),
            cow_ids=np.array([photo["cow_id"] for photo in photos], dtype=np.int64),
            fingerprints=np.array([photo["fingerprint"] for photo in photos], dtype=object),
            vectors=np.stack([cached[photo["id"]] for photo in photos]) if photos else np.empty((0, dim), np.float32),
            views=np.array([photo_view(photo) for photo in photos], dtype=object),
        )


def photo_view(photo: dict) -> str:
    """Which side of her cow a herd photo shows, from the box of the cow (or the whole photo)."""
    box = photo["box"]
    return view_of(box[2] - box[0], box[3] - box[1]) if box else view_of(photo["width"], photo["height"])
