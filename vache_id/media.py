from collections.abc import Iterator
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageOps

PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_TYPES = (".mp4", ".mov", ".m4v", ".avi")
MAX_SIDE = 1280
# Frames compared in each slice of a clip, keeping the sharpest (decoding every 4K frame would be too slow).
CANDIDATES = 4


def sharpness(frame: np.ndarray) -> float:
    """Variance of the Laplacian on a small grey copy: higher when sharper (less motion blur)."""
    height, width = frame.shape[:2]
    scale = 480 / max(height, width)
    small = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())


def upright(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image).convert("RGB")


def shrink(image: Image.Image) -> Image.Image:
    """A copy no larger than MAX_SIDE: what is detected, fingerprinted and stored as a whole herd photo."""
    image = image.copy()
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    return image


def normalize(image: Image.Image) -> Image.Image:
    return shrink(upright(image))


def fingerprint(image: Image.Image) -> str:
    return sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()


def read_media(contents: bytes | Path, suffix: str, max_frames: int, spread: bool = False,
               per_second: float = 1.0) -> Iterator[tuple[float, Image.Image]]:
    """Yield (seconds, image) pairs: the photo itself, or the sharpest frame of each 1/`per_second` slice of a clip.

    `seconds` is where the slice starts, so frames are evenly spaced. With `spread`, a clip too long for
    `max_frames` slices gets longer slices so its end is read too.
    """
    with closing(read_originals(contents, suffix, max_frames, spread, per_second)) as frames:
        for seconds, original in frames:
            yield seconds, shrink(original)


def read_originals(contents: bytes | Path, suffix: str, max_frames: int, spread: bool = False,
                   per_second: float = 1.0) -> Iterator[tuple[float, Image.Image]]:
    """Like read_media, but at full resolution (upright RGB): cows are cut from these so 4K clips give sharp crops.

    `contents` is the file itself, or a Path to it (large clips are kept on disk rather than in memory).
    """
    suffix = suffix.lower()
    if suffix in PHOTO_TYPES:
        with Image.open(contents if isinstance(contents, Path) else BytesIO(contents)) as source:
            yield 0.0, upright(source)
        return
    if suffix not in VIDEO_TYPES:
        raise ValueError(f"Type de fichier non pris en charge : '{suffix or 'inconnu'}'.")
    with TemporaryDirectory(prefix="vache-id-") as directory:
        path = contents if isinstance(contents, Path) else Path(directory) / f"clip{suffix}"
        if not isinstance(contents, Path):
            path.write_bytes(contents)
        capture = cv2.VideoCapture(str(path))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not isfinite(fps) or not 0 < fps <= 240:
                raise ValueError("Impossible d'ouvrir cette vidéo. Essayez un fichier MP4.")
            stride = max(1, round(fps / per_second))
            if spread and (count := capture.get(cv2.CAP_PROP_FRAME_COUNT)) > 0:
                stride = max(stride, ceil(count / max_frames))
            step = ceil(stride / CANDIDATES)
            index = sampled = 0
            best, best_score = None, -1.0
            while sampled < max_frames and capture.grab():
                offset = index % stride
                if offset % step == 0:
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise ValueError("Une image de la vidéo n'a pas pu être décodée.")
                    if (score := sharpness(frame)) > best_score:
                        best, best_score = frame, score
                index += 1
                if index % stride == 0:
                    yield (index - stride) / fps, Image.fromarray(cv2.cvtColor(best, cv2.COLOR_BGR2RGB))
                    sampled += 1
                    best, best_score = None, -1.0
            if best is not None and sampled < max_frames:
                yield (index - index % stride) / fps, Image.fromarray(cv2.cvtColor(best, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()
