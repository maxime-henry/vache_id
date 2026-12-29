"""Read the cows' ear tags on the server: the work number printed large on French tags, or the full national number.

PP-OCRv4 (PaddleOCR) finds the lines of text in a cow's crop, then reads each line. Its models come from a pinned
release of RapidOCR on PyPI (Apache-2.0, checked against its SHA-256) and run with ONNX Runtime like the cow detector;
the steps around them follow RapidOCR's. A reading is no proof: a blurred 7 reads as a 2. A cow is named from her tag
only when the same herd number is read on several views of her (see decide); otherwise readings are suggestions.
"""
import hashlib
import io
import logging
import math
import re
import shutil
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from vache_id.detection import RUN_OPTIONS, onnx_session

logger = logging.getLogger(__name__)
VERSION = "1.4.4"
WHEEL_URL = ("https://files.pythonhosted.org/packages/ba/12/1e5497183bdbe782dbb91bad1d0d2297dba4d2831b2652657f7517bfc6df/"
             f"rapidocr_onnxruntime-{VERSION}-py3-none-any.whl")
WHEEL_SHA256 = "971d7d5f223a7a808662229df1ef69893809d8457d834e6373d3854bc1782cbf"
MODELS = {"det.onnx": "rapidocr_onnxruntime/models/ch_PP-OCRv4_det_infer.onnx",
          "rec.onnx": "rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx"}
# After a failed download (no internet), tags are left unread this long before trying again.
RETRY_SECONDS = 600
# Finding lines: the image's short side is brought up to MIN_SIDE (small tags grow: on barn census crops, 1100 reads
# whole numbers where RapidOCR's 736 reads parts), its long side down to MAX_SIDE.
MIN_SIDE = 1100
MAX_SIDE = 2000
TEXT_PROBABILITY = 0.3
LINE_SCORE = 0.5
UNCLIP = 1.6
MIN_LINE = 3
MAX_LINES = 50
# Reading: lines resized to this height, at least this wide, a few at a time.
LINE_HEIGHT = 48
LINE_WIDTH = 320
BATCH = 6
# A number counts from this many digits read with this confidence.
MIN_DIGITS = 3
MIN_CONFIDENCE = 0.5
# A herd cow is named from her tag when her number is read on this many of her views, and no other herd number.
AUTO_VIEWS = 2
# Views of one cow read at most (each takes about half a second on a CPU): her sharpest (see census.Views). When this
# many in a row show no number at all, her less sharp views will not either.
MAX_VIEWS = 8
BLANK_VIEWS = 4
SUGGESTIONS = 3


@dataclass(frozen=True)
class Reading:
    number: str
    score: float


def download(folder: Path) -> None:
    try:
        with urllib.request.urlopen(WHEEL_URL, timeout=120) as response:
            archive = response.read()
    except OSError as error:
        raise RuntimeError(f"Impossible de télécharger le lecteur de boucles : {error}") from error
    if hashlib.sha256(archive).hexdigest() != WHEEL_SHA256:
        raise RuntimeError("Le téléchargement du lecteur de boucles est corrompu.")
    temporary = folder.with_suffix(".partial")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as package:
        for name, member in MODELS.items():
            (temporary / name).write_bytes(package.read(member))
    shutil.rmtree(folder, ignore_errors=True)
    temporary.replace(folder)


def _corners(rectangle: tuple) -> np.ndarray:
    """A rotated rectangle's corners: top left, top right, bottom right, bottom left."""
    points = sorted(cv2.boxPoints(rectangle).tolist(), key=lambda point: point[0])
    left = sorted(points[:2], key=lambda point: point[1])
    right = sorted(points[2:], key=lambda point: point[1])
    return np.array([left[0], right[0], right[1], left[1]], dtype=np.float32)


def _line_score(probability: np.ndarray, corners: np.ndarray) -> float:
    height, width = probability.shape
    x1, y1 = (int(np.clip(np.floor(corners[:, axis].min()), 0, size - 1)) for axis, size in ((0, width), (1, height)))
    x2, y2 = (int(np.clip(np.ceil(corners[:, axis].max()), 0, size - 1)) for axis, size in ((0, width), (1, height)))
    mask = np.zeros((y2 - y1 + 1, x2 - x1 + 1), dtype=np.uint8)
    cv2.fillPoly(mask, [(corners - [x1, y1]).astype(np.int32)], 1)
    return cv2.mean(probability[y1:y2 + 1, x1:x2 + 1], mask)[0]


def find_lines(session, bgr: np.ndarray) -> list[np.ndarray]:
    """The corners of each line of text in a BGR image (DB text detection)."""
    height, width = bgr.shape[:2]
    scale = max(1.0, MIN_SIDE / min(height, width))
    scale = min(scale, MAX_SIDE / max(height, width))
    sized = (max(32, round(width * scale / 32) * 32), max(32, round(height * scale / 32) * 32))
    tensor = (cv2.resize(bgr, sized).astype(np.float32) / 255 - 0.5) / 0.5
    probability = session.run(None, {"x": tensor.transpose(2, 0, 1)[None]}, RUN_OPTIONS)[0][0, 0]
    mask = cv2.dilate((probability > TEXT_PROBABILITY).astype(np.uint8), np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(mask * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for contour in contours[:1000]:
        (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
        if min(w, h) < MIN_LINE or _line_score(probability, _corners(((cx, cy), (w, h), angle))) < LINE_SCORE:
            continue
        # The text is found a little inside its line: widen the box all round, as RapidOCR's unclip does.
        grow = w * h * UNCLIP / (2 * (w + h))
        if min(w, h) + 2 * grow < MIN_LINE + 2:
            continue
        corners = _corners(((cx, cy), (w + 2 * grow, h + 2 * grow), angle))
        corners[:, 0] = np.clip(np.round(corners[:, 0] / sized[0] * width), 0, width)
        corners[:, 1] = np.clip(np.round(corners[:, 1] / sized[1] * height), 0, height)
        lines.append(corners)
    return lines[:MAX_LINES]


def cut_line(bgr: np.ndarray, corners: np.ndarray) -> np.ndarray | None:
    """A line of text set straight (upright when it stands on end)."""
    width = int(max(np.linalg.norm(corners[0] - corners[1]), np.linalg.norm(corners[2] - corners[3])))
    height = int(max(np.linalg.norm(corners[0] - corners[3]), np.linalg.norm(corners[1] - corners[2])))
    if min(width, height) < 2:
        return None
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    line = cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(corners, target), (width, height),
                               borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    return np.ascontiguousarray(np.rot90(line)) if height >= 1.5 * width else line


def read_lines(session, lines: list[np.ndarray], characters: list[str]) -> list[tuple[str, list[float]]]:
    """Each line's text and the confidence of each of its characters (CTC greedy decoding)."""
    results: list[tuple[str, list[float]]] = [("", [])] * len(lines)
    order = np.argsort([line.shape[1] / line.shape[0] for line in lines])
    for start in range(0, len(lines), BATCH):
        chosen = order[start:start + BATCH]
        width = int(LINE_HEIGHT * max(LINE_WIDTH / LINE_HEIGHT, *(lines[i].shape[1] / lines[i].shape[0] for i in chosen)))
        tensor = np.zeros((len(chosen), 3, LINE_HEIGHT, width), dtype=np.float32)
        for row, index in enumerate(chosen):
            line = lines[index]
            sized = min(width, math.ceil(LINE_HEIGHT * line.shape[1] / line.shape[0]))
            pixels = cv2.resize(line, (sized, LINE_HEIGHT)).astype(np.float32).transpose(2, 0, 1) / 255
            tensor[row, :, :, :sized] = (pixels - 0.5) / 0.5
        for index, probabilities in zip(chosen, session.run(None, {"x": tensor}, RUN_OPTIONS)[0]):
            labels, confidence = probabilities.argmax(axis=1), probabilities.max(axis=1)
            kept = np.ones(len(labels), dtype=bool)
            kept[1:] = labels[1:] != labels[:-1]
            kept &= labels != 0
            results[index] = ("".join(characters[label] for label in labels[kept]), confidence[kept].tolist())
    return results


def numbers_in(text: str, confidences: list[float]) -> list[Reading]:
    """The numbers in a line of text, its spaced groups joined ("82 0086 1217" is one number)."""
    found = []
    for match in re.finditer(r"\d(?:[\d ]*\d)?", text):
        number = match.group().replace(" ", "")
        scores = [score for char, score in zip(match.group(), confidences[match.start():match.end()]) if char != " "]
        if len(number) >= MIN_DIGITS and scores and (score := float(np.mean(scores))) >= MIN_CONFIDENCE:
            found.append(Reading(number, round(score, 4)))
    return found


class TagReader:
    """Reads ear tags with the PP-OCR models, downloaded into `folder` on first use. Without them (no internet the
    first time), it reads nothing and tries again later."""

    def __init__(self, folder: Path, threads: int | None = None):
        self.folder = folder
        self.threads = threads
        self._lock = threading.Lock()
        self._sessions = None
        self._characters: list[str] = []
        self._failed = -math.inf

    def _load(self) -> bool:
        with self._lock:
            if self._sessions is not None:
                return True
            if time.monotonic() - self._failed < RETRY_SECONDS:
                return False
            try:
                if not all((self.folder / name).exists() for name in MODELS):
                    download(self.folder)
                finder, reader = (onnx_session(self.folder / name, self.threads) for name in MODELS)
                characters = reader.get_modelmeta().custom_metadata_map["character"].splitlines()
            except Exception as error:
                logger.warning("Ear tags cannot be read: %s", error)
                self._failed = time.monotonic()
                return False
            # Label 0 is CTC's blank; the last one a space.
            self._characters = ["", *characters, " "]
            self._sessions = finder, reader
            return True

    def available(self) -> bool:
        """Whether tags can be read now (the models are downloaded on first use)."""
        return self._load()

    def read(self, image: Image.Image) -> list[Reading]:
        """The numbers read in a cow's crop, most confident first."""
        if not self._load():
            return []
        finder, reader = self._sessions
        bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        lines = [line for corners in find_lines(finder, bgr) if (line := cut_line(bgr, corners)) is not None]
        best: dict[str, Reading] = {}
        for text, confidences in read_lines(reader, lines, self._characters) if lines else []:
            for reading in numbers_in(text, confidences):
                if reading.score > best.get(reading.number, Reading("", -1)).score:
                    best[reading.number] = reading
        return sorted(best.values(), key=lambda reading: -reading.score)


def herd_cow(number: str, herd: dict[str, int]) -> int | None:
    """The herd cow a reading names exactly: her tag number, or a national number (10 digits or more) ending with it."""
    if number in herd:
        return herd[number]
    if len(number) >= 10:
        cows = {cow for tag, cow in herd.items() if len(tag) >= 4 and number.endswith(tag)}
        if len(cows) == 1:
            return cows.pop()
    return None


def _near(reading: str, number: str) -> bool:
    """A partial reading of `number` (a part of it, three digits or more), or one digit misread."""
    if len(reading) < len(number):
        return reading in number
    return len(reading) == len(number) and sum(a != b for a, b in zip(reading, number)) == 1


def decide(views: list[list[Reading]], herd: dict[str, int], good: list[bool] | None = None) -> dict:
    """What the tag readings of one cow's views (one list per view) say, given the herd's {tag number: cow id}.

    "cow_id": the cow named by her tag, when one herd number is read on AUTO_VIEWS good views or more and no other
    herd number on a good view. "conflict": the herd numbers read on her good views when there are several (two cows
    followed as one, or a neighbour's tag in view). A weak view (`good` False: cut or crowded, where a neighbour's tag
    may show) only suggests. "suggestions": the herd cows the readings point to, best first, for the operator to
    confirm ({"cow_id", "number", "read", "exact"}). "number": the most read number no herd cow has, a new cow's tag.
    """
    good = [True] * len(views) if good is None else good
    numbers = {cow: tag for tag, cow in herd.items()}
    votes: dict[int, set[int]] = {}
    seen: dict[int, float] = {}
    near: dict[int, tuple[float, str]] = {}
    strangers: dict[str, list[float]] = {}
    for view, (readings, trusted) in enumerate(zip(views, good)):
        for reading in readings:
            cow = herd_cow(reading.number, herd)
            if cow is not None:
                if trusted:
                    votes.setdefault(cow, set()).add(view)
                seen[cow] = max(seen.get(cow, 0.0), reading.score + (1 if trusted else 0))
                continue
            close = [(tag, other) for tag, other in herd.items() if _near(reading.number, tag)]
            for _, other in close:
                if reading.score > near.get(other, (-1.0, ""))[0]:
                    near[other] = (reading.score, reading.number)
            # A misread herd tag (7900 read 2900) is no new cow's tag.
            if len(reading.number) >= 4 and not close:
                strangers.setdefault(reading.number, []).append(reading.score)
    exact = sorted(seen, key=lambda cow: (-len(votes.get(cow, ())), -seen[cow]))
    suggestions = [{"cow_id": cow, "number": numbers[cow], "read": numbers[cow], "exact": True} for cow in exact]
    suggestions += [{"cow_id": cow, "number": numbers[cow], "read": read, "exact": False}
                    for cow, (_, read) in sorted(near.items(), key=lambda item: -item[1][0]) if cow not in seen]
    voted = [cow for cow in exact if cow in votes]
    named = voted[0] if len(voted) == 1 and len(votes[voted[0]]) >= AUTO_VIEWS else None
    stranger = max(strangers, key=lambda number: (len(strangers[number]), max(strangers[number])), default=None)
    return {
        "cow_id": named,
        "conflict": [numbers[cow] for cow in voted] if len(voted) > 1 else None,
        "suggestions": suggestions[:SUGGESTIONS],
        "number": stranger,
        "reads": [{"view": view, "number": reading.number, "score": reading.score, "good": trusted}
                  for view, (readings, trusted) in enumerate(zip(views, good)) for reading in readings],
    }


def grouped(reads: list[dict]) -> tuple[list[list[Reading]], list[bool]]:
    """The "reads" decide() returned, or those of several calls, back as its (views, good) arguments."""
    views: dict[str, list[Reading]] = {}
    good: dict[str, bool] = {}
    for read in reads:
        key = str(read["view"])
        views.setdefault(key, []).append(Reading(read["number"], read["score"]))
        good[key] = read.get("good", True)
    return list(views.values()), list(good.values())


def read_cow(reader: "TagReader | None", images: list[tuple[Image.Image, bool]], herd: dict[str, int]) -> dict:
    """decide() on the readings of a cow's views ((image, good) pairs, sharpest first), no more once her tag has
    decided or BLANK_VIEWS in a row show nothing."""
    views: list[list[Reading]] = []
    good: list[bool] = []
    blank = 0
    for image, trusted in images[:MAX_VIEWS] if reader is not None else []:
        views.append(reader.read(image))
        good.append(trusted)
        blank = 0 if views[-1] else blank + 1
        verdict = decide(views, herd, good)
        if verdict["cow_id"] is not None or verdict["conflict"] or blank >= BLANK_VIEWS:
            break
    return decide(views, herd, good)
