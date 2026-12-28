"""Turn the cows followed in a capture into herd photos: new views for the known, and the views of the others kept
until the operator says who they are."""
from dataclasses import dataclass, field
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

# Good views a never-seen cow needs before it joins the herd (a single photo has only one).
NEW_COW_VIEWS = 2
# Views kept per followed cow: its most confidently detected ones.
MAX_VIEWS = 6
# Same rule as web/js/core.js (FALLBACK_THRESHOLD, DEFAULT_MARGIN, decide): keep them in sync.
FALLBACK_THRESHOLD = 0.6
MARGIN = 0.05
# A view joins the herd only if its coat can be learned from it. Measured on barn census crops: the smallest 5% were
# under 96 px; black frames have a 90th grey percentile under 60 (a black cow still has bright patches); blurred
# ones a Laplacian variance under 30 at the model's 224 px.
MIN_VIEW_SIDE = 96
MIN_BRIGHTNESS = 60
MIN_SHARPNESS = 30
VIEW_SIZE = 224
# Share of a view covered by another cow's box: behind a feed barrier, the neighbour would be learned too.
CROWDED = 0.5


def view_flaw(crop: Image.Image, box: tuple[int, ...], boxes: list[tuple[int, ...]]) -> str | None:
    """Why a cow's view (`crop`, cut at `box` among all the frame's `boxes`) should not join the herd, or None."""
    if min(crop.size) < MIN_VIEW_SIDE:
        return "trop peu de pixels"
    area = (box[2] - box[0]) * (box[3] - box[1])
    for other in boxes:
        if other != box and area > 0:
            width = max(0, min(box[2], other[2]) - max(box[0], other[0]))
            height = max(0, min(box[3], other[3]) - max(box[1], other[1]))
            if width * height >= CROWDED * area:
                return "plusieurs vaches"
    grey = cv2.resize(np.asarray(crop.convert("L")), (VIEW_SIZE, VIEW_SIZE), interpolation=cv2.INTER_AREA)
    if np.percentile(grey, 90) < MIN_BRIGHTNESS:
        return "trop sombre"
    if cv2.Laplacian(grey, cv2.CV_32F).var() < MIN_SHARPNESS:
        return "floue"
    return None


def decide(matches: list[dict], threshold: float, margin: float | None = None) -> str:
    """"known" when the best cow clears both the threshold and the margin (MARGIN by default) over the runner-up."""
    margin = MARGIN if margin is None else margin
    if not matches or matches[0]["score"] < threshold:
        return "unknown"
    return "unsure" if len(matches) > 1 and matches[0]["score"] - matches[1]["score"] < margin else "known"


@dataclass(order=True)
class View:
    score: float
    image: bytes = field(compare=False)
    source: str = field(compare=False)

    def open(self) -> Image.Image:
        with Image.open(BytesIO(self.image)) as image:
            return image.convert("RGB")


def _view(crop: Image.Image, score: float, source: str) -> View:
    with BytesIO() as buffer:
        crop.save(buffer, format="JPEG", quality=95)
        return View(score, buffer.getvalue(), source)


class Views:
    """The best good views of each followed cow (JPEG in memory) until they are saved to the herd.

    The best weak view is kept too, only to show what was seen of a cow with no good view.
    """

    def __init__(self) -> None:
        self.good: dict[int, list[View]] = {}
        self.weak: dict[int, View] = {}

    def add(self, track: int, crop: Image.Image, score: float, source: str, good: bool) -> None:
        if not good:
            if track not in self.weak or score > self.weak[track].score:
                self.weak[track] = _view(crop, score, source)
            return
        kept = self.good.setdefault(track, [])
        if len(kept) < MAX_VIEWS or score > kept[-1].score:
            kept.append(_view(crop, score, source))
            kept.sort(reverse=True)
            del kept[MAX_VIEWS:]

    def discard(self, track: int) -> None:
        self.good.pop(track, None)
        self.weak.pop(track, None)

    def count(self, track: int) -> int:
        return len(self.good.get(track, []))

    def cover(self, track: int) -> Image.Image | None:
        view = (self.good.get(track) or [self.weak.get(track)])[0]
        return view.open() if view else None

    def images(self, track: int) -> list[tuple[Image.Image, str]]:
        return [(view.open(), view.source) for view in self.good.get(track, [])]
