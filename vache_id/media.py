from collections.abc import Iterator
from hashlib import sha256
from io import BytesIO
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from PIL import Image, ImageOps

PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_TYPES = (".mp4", ".mov", ".m4v", ".avi")
MAX_SIDE = 1280


def normalize(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    return image


def fingerprint(image: Image.Image) -> str:
    return sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()


def read_media(contents: bytes, suffix: str, max_frames: int, spread: bool = False) -> Iterator[tuple[float, Image.Image]]:
    """Yield (seconds, image) pairs: the photo itself, or about one frame per second of a clip.

    With `spread`, a clip longer than `max_frames` seconds is sampled more sparsely so its end is read too.
    """
    suffix = suffix.lower()
    if suffix in PHOTO_TYPES:
        with Image.open(BytesIO(contents)) as source:
            yield 0.0, normalize(source)
        return
    if suffix not in VIDEO_TYPES:
        raise ValueError(f"Type de fichier non pris en charge : '{suffix or 'inconnu'}'.")
    with TemporaryDirectory(prefix="vache-id-") as directory:
        path = Path(directory) / f"clip{suffix}"
        path.write_bytes(contents)
        capture = cv2.VideoCapture(str(path))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not isfinite(fps) or not 0 < fps <= 240:
                raise ValueError("Impossible d'ouvrir cette vidéo. Essayez un fichier MP4.")
            stride = max(1, round(fps))
            if spread and (count := capture.get(cv2.CAP_PROP_FRAME_COUNT)) > 0:
                stride = max(stride, ceil(count / max_frames))
            index = sampled = 0
            while sampled < max_frames and capture.grab():
                if index % stride == 0:
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise ValueError("Une image de la vidéo n'a pas pu être décodée.")
                    yield index / fps, normalize(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    sampled += 1
                index += 1
        finally:
            capture.release()
