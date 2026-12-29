import re
import struct
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from io import SEEK_END, BytesIO
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageOps

PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_TYPES = (".mp4", ".mov", ".m4v", ".avi")
MAX_SIDE = 1280
# Frames compared in each slice of a clip, keeping the sharpest (decoding every 4K frame would be too slow).
CANDIDATES = 4
EXIF_IFD, DATE_TAKEN, DATE_DIGITIZED = 0x8769, 0x9003, 0x9004
# Clips date from 1904 in their "mvhd" header; iPhones also write the local time under this key.
CLIP_EPOCH = datetime(1904, 1, 1, tzinfo=UTC)
APPLE_DATE = b"com.apple.quicktime.creationdate"
MAX_HEADER = 64 * 1024 * 1024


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


def plausible_day(value: str | None, today: date) -> date | None:
    """`value` (an ISO or EXIF date) as a day, or None when it cannot be one: unreadable, or a clock set wrong.
    A phone may be a day ahead of the server."""
    try:
        day = date.fromisoformat((value or "").strip()[:10].replace(":", "-"))
    except ValueError:
        return None
    return day if date(2000, 1, 1) <= day <= today + timedelta(days=1) else None


def _photo_day(file: BinaryIO, today: date) -> tuple[date, bool] | None:
    with Image.open(file) as image:
        exif = image.getexif().get_ifd(EXIF_IFD)
    for tag in (DATE_TAKEN, DATE_DIGITIZED):
        if day := plausible_day(str(exif.get(tag, "")), today):
            return day, True
    return None


def _clip_header(file: BinaryIO) -> bytes:
    """The "moov" box of an MP4 or MOV file, found by hopping over the others (the pictures: gigabytes at times)."""
    size, position = file.seek(0, SEEK_END), 0
    while position + 8 <= size:
        file.seek(position)
        length, kind = struct.unpack(">I4s", file.read(8))
        if length == 1:
            length = struct.unpack(">Q", file.read(8))[0]
        elif length == 0:
            length = size - position
        if length < 8:
            break
        if kind == b"moov":
            file.seek(position)
            return file.read(min(length, MAX_HEADER))
        position += length
    return b""


def _clip_day(file: BinaryIO, today: date) -> tuple[date, bool] | None:
    header = _clip_header(file)
    if APPLE_DATE in header:
        found = re.search(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", header)
        if found and (day := plausible_day(found.group().decode("ascii"), today)):
            return day, True
    at = header.find(b"mvhd")
    if at < 0 or len(header) < at + 16:
        return None
    seconds = struct.unpack(">Q" if header[at + 4] == 1 else ">I", header[at + 8:at + (16 if header[at + 4] == 1 else 12)])[0]
    try:
        day = plausible_day((CLIP_EPOCH + timedelta(seconds=seconds)).astimezone().date().isoformat(), today)
    except OverflowError:
        return None
    # A phone that re-encodes a clip to send it may date it from that moment: today only says "today at the latest".
    return (day, day < today) if day else None


def capture_day(contents: bytes | Path, suffix: str, *, filmed_on: date | None = None, hint: str = "") -> dict:
    """The day a photo or clip was taken, as stored with the herd's photos: {"captured_on", "captured_known"}.

    In order: the operator's word (`filmed_on`), the file's own metadata, the browser's `hint`, then the upload day.
    The hint (web/js/core.js, dayOf) is a day the browser vouches for (its camera, or metadata lost in a conversion),
    or "~" and the file's date. That date and the upload day are estimates: she was filmed that day at the latest."""
    today = datetime.now(UTC).date()
    found = (filmed_on, True) if filmed_on else None
    if found is None:
        try:
            with BytesIO(contents) if isinstance(contents, bytes) else contents.open("rb") as file:
                found = (_photo_day if suffix.lower() in PHOTO_TYPES else _clip_day)(file, today)
        except (OSError, ValueError, TypeError, KeyError, SyntaxError, struct.error, Image.DecompressionBombError):
            found = None
    if found is None and (day := plausible_day(hint.removeprefix("~"), today)):
        found = day, not hint.startswith("~")
    if found is None:
        found = today, False
    return {"captured_on": found[0].isoformat(), "captured_known": found[1]}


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
