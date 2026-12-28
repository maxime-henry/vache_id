from dataclasses import dataclass, field

import numpy as np

from vache_id.census import view_of
from vache_id.detection import iou

TRACK_IOU = 0.3
MAX_GAP = 2
# Similarity that continues a cow without her box overlapping: fixed, whatever the model's decision threshold, so
# that recalibrating a threshold never changes how cows are followed. Within a barn clip, views of one cow score 0.81
# (median) and neighbours 0.68, 0.82 for the closest 5%: when in doubt a new cow starts.
TRACK_SIMILARITY = 0.85
# An overlapping box still starts a new cow when it looks this much less alike than a confident match.
SPLIT_MARGIN = 0.25
# Seen again in the very next frame, a cow looks about as much like her previous view as she usually does from one
# frame to the next. A view this much less alike than the track's usual step is another cow that took her place,
# as when the camera pans along the feed barrier and the box (often the whole frame) stays put.
JUMP = 0.05
# Steps a track needs before its usual step is known.
STEADY_STEPS = 2


@dataclass(eq=False)
class Track:
    id: int
    box: tuple[int, ...]
    last_seen: int
    vectors: list[np.ndarray] = field(default_factory=list)
    good: list[bool] = field(default_factory=list)
    # Similarity of each view to the one just before it, when seen in consecutive frames.
    steps: list[float] = field(default_factory=list)
    # Width over height of each view's box.
    aspects: list[float] = field(default_factory=list)

    @property
    def good_frames(self) -> int:
        return sum(self.good)

    @property
    def view(self) -> str:
        """Which side of the cow her good views show ("head" or "flank"; all views if none is good)."""
        aspects = [aspect for aspect, good in zip(self.aspects, self.good) if good] or self.aspects
        return view_of(float(np.median(aspects)), 1.0) if aspects else "head"

    def jumps(self, vector: np.ndarray, frame: int) -> bool:
        """Whether `vector`, seen at `frame`, breaks with this track's usual frame-to-frame similarity."""
        if frame - self.last_seen != 1 or len(self.steps) < STEADY_STEPS:
            return False
        return float(self.vectors[-1] @ vector) < float(np.median(self.steps)) - JUMP

    @property
    def embedding(self) -> np.ndarray:
        """Mean of the good views only, so cut, tiny or doubtful crops cannot pull the identity; all views if none is good."""
        vectors = [vector for vector, good in zip(self.vectors, self.good) if good] or self.vectors
        mean = np.mean(vectors, axis=0)
        return mean / max(float(np.linalg.norm(mean)), 1e-8)


class Tracker:
    """Follow cows across sampled frames, so each cow's embeddings are averaged on their own.

    A detection continues a track when it looks like the same cow, or overlaps the track's box from the frame
    just before without looking clearly different, and does not break with the track's frame-to-frame
    similarity (see JUMP); best pairs first. When in doubt a new track starts: splitting one cow in two is
    harmless, merging two cows corrupts both identities. Tracks unseen for more than `max_gap` frames end.
    """

    def __init__(self, similarity: float = TRACK_SIMILARITY, max_gap: int = MAX_GAP):
        self.similarity = similarity
        self.split = similarity - SPLIT_MARGIN
        self.max_gap = max_gap
        self.tracks: list[Track] = []
        self.frame = -1

    def update(self, boxes: list[tuple[int, ...]], vectors: np.ndarray, good: list[bool] | None = None) -> list[Track]:
        self.frame += 1
        good = [True] * len(boxes) if good is None else good
        live = [track for track in self.tracks if self.frame - track.last_seen <= self.max_gap]
        pairs = []
        for index, (box, vector) in enumerate(zip(boxes, vectors)):
            for track in live:
                overlap, similarity = iou(box, track.box), float(track.embedding @ vector)
                # After a gap the camera may have moved on: the box no longer vouches for the cow.
                near = overlap >= TRACK_IOU and self.frame - track.last_seen == 1
                if ((similarity >= self.similarity or (near and similarity >= self.split))
                        and not track.jumps(vector, self.frame)):
                    pairs.append((overlap + similarity, index, track))
        assigned: dict[int, Track] = {}
        for _, index, track in sorted(pairs, key=lambda pair: -pair[0]):
            if index not in assigned and track not in assigned.values():
                assigned[index] = track
        result = []
        for index, (box, vector) in enumerate(zip(boxes, vectors)):
            track = assigned.get(index)
            if track is None:
                track = Track(id=len(self.tracks) + 1, box=box, last_seen=self.frame)
                self.tracks.append(track)
            elif self.frame - track.last_seen == 1:
                track.steps.append(float(track.vectors[-1] @ vector))
            track.box, track.last_seen = box, self.frame
            track.vectors.append(vector)
            track.good.append(good[index])
            track.aspects.append((box[2] - box[0]) / max(box[3] - box[1], 1))
            result.append(track)
        return result
