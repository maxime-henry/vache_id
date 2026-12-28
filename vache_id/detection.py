import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.capi.onnxruntime_pybind11_state import Fail
from PIL import Image
from torchvision.models import detection
from torchvision.ops import nms

logger = logging.getLogger(__name__)
# COCO knows "cow" but labels top-down or close-up cows as bird, cat, sheep...: any animal class counts.
ANIMALS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
MIN_SCORE = 0.4
OVERLAP_IOU = 0.5
CONTAINED = 0.7
# Cows side by side at a headlock also draw a box around the pair, which then hides each cow as "contained". A box
# is such a group when it holds two distinct boxes, each at least GROUP_HEIGHT as tall as it, that together span
# GROUP_SPAN of its width: a head inside a body is shorter and does not span it. The group goes, the cows stay.
GROUP_HEIGHT = 0.6
GROUP_SPAN = 0.8
MIN_AREA = 0.02
MARGIN = 0.08
MAX_COWS = 10
# A detection good enough to count in a cow's identity: confident, large, and not mostly out of frame.
GOOD_SCORE = 0.6
GOOD_AREA = 0.05
EDGE = 0.01
CUT_AREA = 0.4
# Panning along a headlock, the neighbours at the frame's side show as tall strips (a third as wide as tall at most)
# that became "unknown cows"; a whole head between the bars is about half as wide as tall.
SLIVER = 0.35
# On the phone, the same detector scores 100 region proposals instead of 1000: a fifth less work, same cows.
PHONE_PROPOSALS = 100
# The server scores 300: on the herd and the barn videos it then finds 97% and 100% of the cows found with 1000,
# against 91% and 90% with 100, for little extra time.
SERVER_PROPOSALS = 300
# ONNX Runtime keeps the memory of each run in an arena to reuse it, a few hundred megabytes held for good: too much
# for a 2 GB server. Shrinking it after each run costs no measurable time.
RUN_OPTIONS = ort.RunOptions()
RUN_OPTIONS.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
# The exported detector cannot reshape an empty set of regions: on a frame where it finds no region at all (a wall,
# the sky), its box head fails ("Input shape:{0,364}") where PyTorch finds no cow. web/js/ondevice.js does the same.
NO_REGION = "Input shape:{0,"


def onnx_session(path: Path, threads: int | None = None) -> ort.InferenceSession:
    """An exported model (vache_id.ondevice) on the CPU, on all its cores unless `threads`; run it with RUN_OPTIONS."""
    options = ort.SessionOptions()
    # Images and batches change size from one run to the next: planning memory for one size is wasted.
    options.enable_mem_pattern = False
    # A failed run raises its error anyway; the expected NO_REGION failure should not fill the logs.
    options.log_severity_level = 4
    if threads:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    score: float
    cut: bool = False

    @property
    def area(self) -> int:
        return (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])


def is_cut(box: tuple[float, ...], width: int, height: int) -> bool:
    """A cow pushed into a corner (her box touches two adjacent image edges and covers little of the frame), or a
    sliver of her along one edge (see SLIVER)."""
    x1, y1, x2, y2 = box
    left, right = x1 <= EDGE * width, x2 >= (1 - EDGE) * width
    top, bottom = y1 <= EDGE * height, y2 >= (1 - EDGE) * height
    corner = (left or right) and (top or bottom)
    if corner and (x2 - x1) * (y2 - y1) < CUT_AREA * width * height:
        return True
    return ((left or right) and x2 - x1 < SLIVER * (y2 - y1)) or ((top or bottom) and y2 - y1 < SLIVER * (x2 - x1))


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


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def is_group(index: int, others: list[int], boxes: np.ndarray, areas: np.ndarray) -> bool:
    """Whether box `index` only wraps two cows standing side by side among the `others` (see GROUP_HEIGHT)."""
    x1, y1, x2, y2 = boxes[index]
    inside = [k for k in others if k != index and areas[k] < areas[index]
              and _overlap(boxes[index], boxes[k]) >= CONTAINED * areas[k]
              and boxes[k, 3] - boxes[k, 1] >= GROUP_HEIGHT * (y2 - y1)]
    for a in inside:
        for b in inside:
            if a < b and _overlap(boxes[a], boxes[b]) < 0.3 * min(areas[a], areas[b]):
                span = min(x2, max(boxes[a, 2], boxes[b, 2])) - max(x1, min(boxes[a, 0], boxes[b, 0]))
                if span >= GROUP_SPAN * (x2 - x1):
                    return True
    return False


def select(boxes: np.ndarray, scores: np.ndarray, width: int, height: int) -> list[Detection]:
    """Keep one box per animal: drop overlapping duplicates, groups of cows, parts (head inside body) and specks."""
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = (scores >= MIN_SCORE) & (areas >= MIN_AREA * width * height)
    boxes, scores, areas = boxes[keep], scores[keep], areas[keep]
    if not len(boxes):
        return []
    survivors = list(nms(torch.from_numpy(boxes), torch.from_numpy(scores), OVERLAP_IOU).numpy())
    survivors = [i for i in survivors if not is_group(i, survivors, boxes, areas)]
    kept: list[int] = []
    for index in sorted(survivors, key=lambda i: -areas[i]):
        inside = any(_overlap(boxes[index], boxes[k]) >= CONTAINED * areas[index] for k in kept)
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


def animal_labels() -> list[int]:
    categories = detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT.meta["categories"]
    return [i for i, name in enumerate(categories) if name in ANIMALS]


def network(proposals: int | None = None) -> tuple[torch.nn.Module, list[int]]:
    """The COCO detector in eval mode and its animal labels; `proposals` caps the regions its box head scores."""
    weights = detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    options = {"rpn_pre_nms_top_n_test": 5 * proposals, "rpn_post_nms_top_n_test": proposals} if proposals else {}
    try:
        net = detection.fasterrcnn_mobilenet_v3_large_fpn(weights=weights, box_score_thresh=MIN_SCORE, **options)
    except OSError as error:
        raise RuntimeError(f"Impossible de télécharger le détecteur de vaches : {error}") from error
    return net.eval(), animal_labels()


@dataclass
class Detector:
    """COCO Faster R-CNN (MobileNetV3), downloaded on first use.

    `exported` prepares its ONNX export (vache_id.ondevice): ONNX Runtime then runs it, about three times faster
    than PyTorch on CPU (some 200 ms a frame on two cores). Without it, or if the export fails, PyTorch runs it.
    """

    device: torch.device
    exported: Callable[[], Path] | None = None
    threads: int | None = None
    _net: torch.nn.Module | None = field(default=None, init=False, repr=False)
    _session: ort.InferenceSession | None = field(default=None, init=False, repr=False)
    _animals: list[int] = field(default_factory=list, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def load(self) -> None:
        with self._lock:
            if self._net is not None or self._session is not None:
                return
            if self.exported is not None and self.device.type == "cpu":
                try:
                    self._session = onnx_session(self.exported(), self.threads)
                except Exception as error:
                    logger.warning("ONNX Runtime cannot run the detector, PyTorch will: %s", error)
            if self._session is None:
                net, _ = network(SERVER_PROPOSALS)
                self._net = net.to(self.device)
            self._animals = animal_labels()

    @torch.inference_mode()
    def detect(self, image: Image.Image) -> list[Detection]:
        self.load()
        pixels = np.asarray(image, dtype=np.uint8)
        if self._session is not None:
            tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1), dtype=np.float32) / 255
            try:
                boxes, labels, scores = self._session.run(None, {"image": tensor}, RUN_OPTIONS)
            except Fail as error:
                if NO_REGION not in str(error):
                    raise
                return []
        else:
            tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float().div(255)
            output = self._net([tensor.to(self.device)])[0]
            boxes, labels, scores = (output[key].cpu().numpy() for key in ("boxes", "labels", "scores"))
        animals = np.isin(labels, self._animals)
        return select(boxes[animals].astype(np.float32), scores[animals].astype(np.float32), image.width, image.height)
