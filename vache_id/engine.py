import threading
from collections import OrderedDict
from collections.abc import Generator
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from vache_id.detection import Detection, Detector, main_box
from vache_id.library import Library
from vache_id.networks import ReIDNet, eval_transform, load_checkpoint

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

    def __len__(self) -> int:
        return len(self.photo_ids)


@torch.inference_mode()
def embed(net: ReIDNet, images: list[Image.Image], device: torch.device) -> np.ndarray:
    preprocess = eval_transform()
    outputs = []
    for start in range(0, len(images), BATCH_SIZE):
        batch = torch.stack([preprocess(image) for image in images[start:start + BATCH_SIZE]])
        outputs.append(net(batch.to(device)).float().cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty((0, 0), dtype=np.float32)


class Engine:
    def __init__(self, library: Library, device: torch.device, detector: Detector | None = None,
                 cache_size: int = 2):
        self.library = library
        self.device = device
        self.detector = detector
        self.cache_size = cache_size
        self._lock = threading.Lock()
        self._locate_lock = threading.Lock()
        self._nets: OrderedDict[str, ReIDNet] = OrderedDict()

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

    def forget(self, model_id: str) -> None:
        with self._lock:
            self._nets.pop(model_id, None)

    def embed(self, model_id: str, images: list[Image.Image]) -> np.ndarray:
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

    def index(self, model_id: str) -> Generator[tuple[str, int, int], None, Gallery]:
        """Locate cows and embed herd photos that are not cached yet, yielding (phase, done, total) along the way."""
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
        photos = [photo for photo in photos if photo["id"] in cached]
        dim = next(iter(cached.values())).shape[0] if cached else 0
        return Gallery(
            photo_ids=np.array([photo["id"] for photo in photos], dtype=np.int64),
            cow_ids=np.array([photo["cow_id"] for photo in photos], dtype=np.int64),
            fingerprints=np.array([photo["fingerprint"] for photo in photos], dtype=object),
            vectors=np.stack([cached[photo["id"]] for photo in photos]) if photos else np.empty((0, dim), np.float32),
        )
