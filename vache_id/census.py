"""Turn the cows followed in a capture into herd photos: a new cow for each stranger, new views for the known."""
from dataclasses import dataclass, field
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

# Good views a never-seen cow needs before it joins the herd (a single photo has only one).
NEW_COW_VIEWS = 2
# Views kept per followed cow: its most confidently detected ones.
MAX_VIEWS = 6
# Views kept per followed cow for reading her ear tag: her sharpest ones, since a blurred tag reads wrong.
TAG_VIEWS = 8
TAG_SHARPNESS_SIDE = 480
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
# A cow's box this much wider than tall shows her flank; narrower ones show her head (face on at a feed barrier,
# three quarters or close up). Measured on barn census crops: heads under 1.0, whole flanks from 1.5.
FLANK_ASPECT = 1.25
VIEWS = ("head", "flank")


def view_of(width: float, height: float) -> str:
    """"flank" or "head": which side of the cow a box (or a crop cut to her) shows."""
    return "flank" if width >= FLANK_ASPECT * max(height, 1e-6) else "head"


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


def decide(matches: list[dict], threshold: float, margin: float | None = None, view: str | None = None) -> str:
    """"known" when the best cow clears both the threshold and the margin (MARGIN by default) over the runner-up,
    and, when `view` is given, has herd photos of that side of her ("views" of the match): a head is only named from
    heads, a flank from flanks. Otherwise "unsure", or "unknown" under the threshold."""
    margin = MARGIN if margin is None else margin
    if not matches or matches[0]["score"] < threshold:
        return "unknown"
    if len(matches) > 1 and matches[0]["score"] - matches[1]["score"] < margin:
        return "unsure"
    seen = matches[0].get("views")
    return "unsure" if view and seen and view not in seen else "known"


def identify(outcome: str, best: int | None, tag: int | None) -> tuple[str | None, int | None]:
    """What her coat (`outcome` of decide() and its `best` cow) and her ear tag (`tag`, the cow eartags.decide names)
    say together: ("tag" or "known", the cow), ("disagree", None) when each surely names another cow (a tag read on a
    neighbour, or the wrong coat: only the operator can tell), or (None, None). Same rule as web/js/core.js."""
    coat = best if outcome == "known" else None
    if tag is not None:
        return ("disagree", None) if coat is not None and coat != tag else ("tag", tag)
    return ("known", coat) if coat is not None else (None, None)


@dataclass(order=True)
class View:
    score: float
    image: bytes = field(compare=False)
    source: str = field(compare=False)
    # Read for the ear tag only: a cut, crowded or doubtful view.
    weak: bool = field(default=False, compare=False)
    # When it was taken (media.capture_day).
    taken: dict | None = field(default=None, compare=False)

    def open(self) -> Image.Image:
        with Image.open(BytesIO(self.image)) as image:
            return image.convert("RGB")


def _view(crop: Image.Image, score: float, source: str, weak: bool = False, taken: dict | None = None) -> View:
    with BytesIO() as buffer:
        crop.save(buffer, format="JPEG", quality=95)
        return View(score, buffer.getvalue(), source, weak, taken)


def _sharpness(crop: Image.Image) -> float:
    grey = np.asarray(crop.convert("L"))
    scale = TAG_SHARPNESS_SIDE / max(grey.shape)
    if scale < 1:
        grey = cv2.resize(grey, (max(1, round(grey.shape[1] * scale)), max(1, round(grey.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(grey, cv2.CV_32F).var())


class Views:
    """The best good views of each followed cow (JPEG in memory) until they are saved to the herd, and her sharpest
    views, good or weak, read for her ear tag (a cut or crowded view may still show it).

    The best weak view is kept too, only to show what was seen of a cow with no good view.
    """

    def __init__(self) -> None:
        self.good: dict[int, list[View]] = {}
        self.weak: dict[int, View] = {}
        self.sharp: dict[int, list[View]] = {}

    def add(self, track: int, crop: Image.Image, score: float, source: str, good: bool,
            taken: dict | None = None) -> None:
        sharpness = _sharpness(crop)
        sharp = self.sharp.setdefault(track, [])
        if len(sharp) < TAG_VIEWS or sharpness > sharp[-1].score:
            sharp.append(_view(crop, sharpness, source, not good))
            sharp.sort(reverse=True)
            del sharp[TAG_VIEWS:]
        if not good:
            if track not in self.weak or score > self.weak[track].score:
                self.weak[track] = _view(crop, score, source)
            return
        kept = self.good.setdefault(track, [])
        if len(kept) < MAX_VIEWS or score > kept[-1].score:
            kept.append(_view(crop, score, source, taken=taken))
            kept.sort(reverse=True)
            del kept[MAX_VIEWS:]

    def count(self, track: int) -> int:
        return len(self.good.get(track, []))

    def tag_images(self, track: int) -> list[tuple[Image.Image, bool]]:
        """Her sharpest views, sharpest first, each with whether it is a good one."""
        return [(view.open(), not view.weak) for view in self.sharp.get(track, [])]

    def encoded(self, track: int) -> list[tuple[bytes, str, dict | None]]:
        """The good views as kept (JPEG), so that a copy saved for later decodes to the same pixels."""
        return [(view.image, view.source, view.taken) for view in self.good.get(track, [])]

    def cover(self, track: int) -> Image.Image | None:
        view = (self.good.get(track) or [self.weak.get(track)])[0]
        return view.open() if view else None

    def images(self, track: int) -> list[tuple[Image.Image, str, dict | None]]:
        return [(view.open(), view.source, view.taken) for view in self.good.get(track, [])]
