import threading
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image
from torchvision.models import detection
from torchvision.ops import nms

# COCO knows "cow" but labels top-down or close-up cows as bird, cat, sheep...: any animal class counts.
ANIMALS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
MIN_SCORE = 0.4
OVERLAP_IOU = 0.5
CONTAINED = 0.7
MIN_AREA = 0.02
MARGIN = 0.08
MAX_COWS = 10
# A detection good enough to count in a cow's identity: confident, large, and not mostly out of frame.
GOOD_SCORE = 0.6
GOOD_AREA = 0.05
EDGE = 0.01
CUT_AREA = 0.4


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    score: float
    cut: bool = False

    @property
    def area(self) -> int:
        return (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])


def is_cut(box: tuple[float, ...], width: int, height: int) -> bool:
    """A cow pushed into a corner: its box touches two adjacent image edges and covers little of the frame."""
    x1, y1, x2, y2 = box
    left, right = x1 <= EDGE * width, x2 >= (1 - EDGE) * width
    top, bottom = y1 <= EDGE * height, y2 >= (1 - EDGE) * height
    corner = (left or right) and (top or bottom)
    return corner and (x2 - x1) * (y2 - y1) < CUT_AREA * width * height


def weakness(detection: "Detection | None", width: int, height: int) -> str | None:
    """Why a detection should not shape a cow's identity, or None when it is a good view."""
    if detection is None:
        return None
    if detection.cut:
        return "coupée par le bord"
    if detection.area < GOOD_AREA * width * height:
        return "trop petite"
    if detection.score < GOOD_SCORE:
        return "mal détectée"
    return None


def main_box(detections: list[Detection]) -> list[int]:
    """The box of the largest cow, or [] when there is none: the framing stored for a herd photo."""
    return list(max(detections, key=lambda item: item.area).box) if detections else []


def iou(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def select(boxes: np.ndarray, scores: np.ndarray, width: int, height: int) -> list[Detection]:
    """Keep one box per animal: drop overlapping duplicates, parts (head inside body) and specks."""
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = (scores >= MIN_SCORE) & (areas >= MIN_AREA * width * height)
    boxes, scores, areas = boxes[keep], scores[keep], areas[keep]
    if not len(boxes):
        return []
    survivors = nms(torch.from_numpy(boxes), torch.from_numpy(scores), OVERLAP_IOU).numpy()
    kept: list[int] = []
    for index in sorted(survivors, key=lambda i: -areas[i]):
        x1, y1, x2, y2 = boxes[index]
        inside = any(
            max(0.0, min(x2, boxes[k, 2]) - max(x1, boxes[k, 0])) * max(0.0, min(y2, boxes[k, 3]) - max(y1, boxes[k, 1]))
            >= CONTAINED * areas[index] for k in kept)
        if not inside:
            kept.append(index)
    kept = sorted(kept, key=lambda i: -scores[i])[:MAX_COWS]
    detections = []
    for index in sorted(kept, key=lambda i: boxes[i, 0]):
        x1, y1, x2, y2 = boxes[index]
        dx, dy = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
        box = (max(0, int(x1 - dx)), max(0, int(y1 - dy)), min(width, int(x2 + dx + 1)), min(height, int(y2 + dy + 1)))
        detections.append(Detection(box, round(float(scores[index]), 3), is_cut((x1, y1, x2, y2), width, height)))
    return detections


@dataclass
class Detector:
    """COCO Faster R-CNN (MobileNetV3), downloaded on first use: about half a second per frame on CPU."""

    device: torch.device
    _net: torch.nn.Module | None = field(default=None, init=False, repr=False)
    _animals: torch.Tensor | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def _load(self) -> torch.nn.Module:
        with self._lock:
            if self._net is None:
                weights = detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
                try:
                    net = detection.fasterrcnn_mobilenet_v3_large_fpn(weights=weights, box_score_thresh=MIN_SCORE)
                except OSError as error:
                    raise RuntimeError(f"Impossible de télécharger le détecteur de vaches : {error}") from error
                categories = weights.meta["categories"]
                self._animals = torch.tensor([i for i, name in enumerate(categories) if name in ANIMALS])
                self._net = net.eval().to(self.device)
            return self._net

    @torch.inference_mode()
    def detect(self, image: Image.Image) -> list[Detection]:
        net = self._load()
        tensor = torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).float().div(255)
        output = net([tensor.to(self.device)])[0]
        animals = torch.isin(output["labels"].cpu(), self._animals)
        return select(output["boxes"].cpu()[animals].numpy().astype(np.float32),
                      output["scores"].cpu()[animals].numpy().astype(np.float32), image.width, image.height)
