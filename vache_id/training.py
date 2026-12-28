import logging
import math
import random
import threading
import time
from collections import defaultdict
from typing import Literal
from uuid import uuid4

import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel, Field
from torch import nn

from vache_id.engine import Engine, embed
from vache_id.evaluation import (MATCH_PHOTOS, best_per_cow, group_of, retrieval_report, summary,
                                 with_unknown_cows)
from vache_id.library import Library
from vache_id.networks import TRAIN_SIZE, load_checkpoint, save_checkpoint, train_transform

logger = logging.getLogger(__name__)
ACTIVE = ("queued", "running")


class TrainingSettings(BaseModel):
    base_model_id: str
    name: str = Field(min_length=1, max_length=80)
    scope: Literal["head", "last", "full"] = "last"
    epochs: int = Field(6, ge=1, le=100)
    learning_rate: float = Field(1e-4, gt=0, le=0.01)
    cows_per_batch: int = Field(6, ge=2, le=32)
    photos_per_cow: int = Field(4, ge=2, le=16)
    margin: float = Field(0.3, gt=0, le=2)
    holdout: float = Field(0.25, ge=0, le=0.5)
    unknown_cows: float = Field(0.2, ge=0, le=0.5)
    seed: int = Field(0, ge=0)
    # Early stopping: end training after this many epochs without progress on the held-out photos (0: never).
    patience: int = Field(3, ge=0, le=100)


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, settings: TrainingSettings):
        self.id = uuid4().hex[:12]
        self.settings = settings
        self.cancelled = threading.Event()
        self._lock = threading.Lock()
        self._state = {
            "id": self.id, "settings": settings.model_dump(), "status": "queued", "phase": "En attente de démarrage",
            "step": 0, "steps": 0, "losses": [], "epochs": [], "baseline": None, "split": None, "stopped_early": False,
            "error": None, "model_id": None, "created_at": time.time(), "started_at": None,
            "finished_at": None, "version": 0,
        }

    @property
    def status(self) -> str:
        with self._lock:
            return self._state["status"]

    def update(self, **changes) -> None:
        with self._lock:
            self._state.update(changes)
            self._state["version"] += 1

    def record_step(self, loss: float) -> None:
        with self._lock:
            self._state["losses"].append(round(loss, 5))
            self._state["step"] += 1
            self._state["version"] += 1

    def record_epoch(self, entry: dict) -> None:
        with self._lock:
            self._state["epochs"].append(entry)
            self._state["version"] += 1

    def snapshot(self) -> dict:
        with self._lock:
            state = dict(self._state)
            state["losses"] = list(state["losses"])
            state["epochs"] = list(state["epochs"])
            return state


def split_photos(photos: list[dict], holdout: float, unknown_cows: float, seed: int,
                 learned: frozenset[int] = frozenset()) -> tuple[list[dict], list[dict], list[dict]]:
    """Split into training photos, held-out photos of trained cows, and photos of cows kept out entirely.

    Cows kept out entirely stand in for cows that are not in the herd, so the threshold can be
    calibrated on identities the model has never seen. Frames of one clip (see group_of) stay on the
    same side: held out next to their own clip, they would only measure how well the model remembers it.
    A cow with two clips or more has at least one held out, the one nearest `holdout` of her photos, as long as
    two photos are left to train on. Photos in `learned` (those the starting model was trained on) are never held
    out. Without any held-out photo, no cow is kept out either: nothing would measure them.
    """
    rng = random.Random(seed)
    by_cow = defaultdict(list)
    for photo in photos:
        by_cow[photo["cow_id"]].append(photo)
    cows = sorted(by_cow)
    trainable = [cow for cow in cows if len(by_cow[cow]) >= 2]
    unseen = [cow for cow in cows if not any(photo["id"] in learned for photo in by_cow[cow])]
    count = max(0, min(len(trainable) - 2, math.floor(len(cows) * unknown_cows), len(unseen)))
    unknown = set(rng.sample(unseen, count))
    train, validation = [], []
    for cow_id in cows:
        if cow_id in unknown:
            continue
        groups = defaultdict(list)
        for photo in sorted(by_cow[cow_id], key=lambda photo: photo["id"]):
            groups[group_of(photo)].append(photo)
        clips = list(groups.values())
        rng.shuffle(clips)
        total = len(by_cow[cow_id])
        target = min(total - 2, round(total * holdout))
        held: list[dict] = []
        while target > 0 and len(held) < target:
            fits = [clip for clip in clips if total - len(held) - len(clip) >= 2 and len(clips) > 1
                    and not any(photo["id"] in learned for photo in clip)]
            if not fits:
                break
            clip = min(fits, key=lambda clip: abs(len(held) + len(clip) - target))
            if held and abs(len(held) + len(clip) - target) >= abs(len(held) - target):
                break
            held += clip
            clips.remove(clip)
        validation += held
        train += [photo for clip in clips for photo in clip]
    if not validation:
        train += [photo for cow in sorted(unknown) for photo in by_cow[cow]]
        unknown = set()
    return train, validation, [photo for cow in sorted(unknown) for photo in by_cow[cow]]


def batch_hard_loss(embeddings: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    distances = (2 - 2 * embeddings @ embeddings.T).clamp_min(1e-12).sqrt()
    same = labels[:, None] == labels[None, :]
    itself = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    hardest_positive = distances.masked_fill(~same | itself, 0).amax(dim=1)
    hardest_negative = distances.masked_fill(same, float("inf")).amin(dim=1)
    return torch.relu(hardest_positive - hardest_negative + margin).mean()


def _load(library: Library, photo: dict) -> Image.Image:
    return library.photo_image(photo).resize((TRAIN_SIZE, TRAIN_SIZE), Image.Resampling.BILINEAR)


def prepare_split(library: Library, settings: TrainingSettings) -> tuple[list[dict], list[dict], list[dict], frozenset[int]]:
    """split_photos() of the herd, keeping the photos the starting model was trained on (returned last) to train on."""
    learned = frozenset(library.model(settings.base_model_id)["metrics"].get("training_photo_ids") or [])
    return (*split_photos(library.photos(), settings.holdout, settings.unknown_cows, settings.seed, learned), learned)


def describe_split(train: list[dict], validation: list[dict], unknown: list[dict]) -> dict:
    counts = defaultdict(int)
    for photo in train:
        counts[photo["cow_id"]] += 1
    return {"cows": sum(1 for count in counts.values() if count >= 2), "train": len(train),
            "validation": len(validation), "unknown_cows": len({photo["cow_id"] for photo in unknown}),
            "unknown": len(unknown)}


def steps_per_epoch(train: int, settings: TrainingSettings) -> int:
    return max(1, math.ceil(train / (settings.cows_per_batch * settings.photos_per_cow)))


def run(job: Job, engine: Engine) -> None:
    settings = job.settings
    library, device = engine.library, engine.device
    try:
        job.update(status="running", phase="Détection des vaches sur les photos", started_at=time.time())
        for _ in engine.locate():
            if job.cancelled.is_set():
                raise Cancelled()
        job.update(phase="Chargement des photos")
        train, validation, unknown, learned = prepare_split(library, settings)
        by_cow = defaultdict(list)
        for photo in train:
            by_cow[photo["cow_id"]].append(photo)
        eligible = sorted(cow for cow, items in by_cow.items() if len(items) >= 2)
        if len(eligible) < 2:
            raise ValueError("L'entraînement demande au moins deux vaches avec deux photos chacune.")
        images = {photo["id"]: _load(library, photo) for photo in train + validation + unknown}
        job.update(split=describe_split(train, validation, unknown))

        job.update(phase="Chargement du modèle de départ")
        base = library.model(settings.base_model_id)
        net, meta = load_checkpoint(library.checkpoint_path(base["id"]))
        net.to(device)
        train_cows = np.array([photo["cow_id"] for photo in train])

        def validate() -> dict | None:
            if not validation:
                return None
            net.eval()
            gallery = embed(net, [images[photo["id"]] for photo in train], device)
            queries = embed(net, [images[photo["id"]] for photo in validation], device)
            report = retrieval_report(queries, np.array([photo["cow_id"] for photo in validation]),
                                      gallery, train_cows, top=MATCH_PHOTOS)
            if unknown:
                outsiders = embed(net, [images[photo["id"]] for photo in unknown], device)
                scores = best_per_cow(outsiders @ gallery.T, train_cows, MATCH_PHOTOS)[1]
                report = with_unknown_cows(report, scores.max(axis=1))
            return summary(report)

        job.update(phase="Mesure du point de départ")
        job.update(baseline=validate())

        net.requires_grad_(False)
        parameters = []
        for module in net.trainable_modules(settings.scope):
            module.requires_grad_(True)
            parameters += list(module.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=settings.learning_rate, weight_decay=1e-4)
        per_epoch = steps_per_epoch(len(train), settings)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=per_epoch * settings.epochs)
        job.update(steps=per_epoch * settings.epochs)

        rng = random.Random(settings.seed)
        torch.manual_seed(settings.seed)
        augment = train_transform()
        best_state, best_epoch, best_score = None, None, None
        for epoch in range(1, settings.epochs + 1):
            job.update(phase=f"Entraînement · epoch {epoch} sur {settings.epochs}")
            net.train()
            for module in net.modules():
                # Small batches would corrupt batch-norm statistics, so they stay frozen.
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
            losses = []
            for _ in range(per_epoch):
                if job.cancelled.is_set():
                    raise Cancelled
                batch, labels = [], []
                for cow in rng.sample(eligible, min(settings.cows_per_batch, len(eligible))):
                    items = by_cow[cow]
                    if len(items) >= settings.photos_per_cow:
                        picks = rng.sample(items, settings.photos_per_cow)
                    else:
                        picks = [rng.choice(items) for _ in range(settings.photos_per_cow)]
                    batch += [augment(images[photo["id"]]) for photo in picks]
                    labels += [cow] * len(picks)
                loss = batch_hard_loss(
                    net(torch.stack(batch).to(device)), torch.tensor(labels, device=device), settings.margin
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("L'entraînement a divergé. Essayez un learning rate plus bas.")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(loss.item())
                job.record_step(loss.item())

            job.update(phase=f"Validation · epoch {epoch}")
            metrics = validate()
            job.record_epoch({"epoch": epoch, "loss": round(float(np.mean(losses)), 5), **(metrics or {})})
            score = (metrics.get("open_set_accuracy", metrics["mAP"]), metrics["mAP"]) if metrics else (epoch,)
            if best_score is None or score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
            elif metrics and settings.patience and epoch - best_epoch >= settings.patience and epoch < settings.epochs:
                job.update(stopped_early=True, steps=job.snapshot()["step"])
                break

        job.update(phase="Enregistrement du modèle")
        net.load_state_dict(best_state)
        history = job.snapshot()
        best = next(entry for entry in history["epochs"] if entry["epoch"] == best_epoch)
        model = library.add_model(
            name=settings.name, backbone=meta["backbone"], embed_dim=meta["embed_dim"], parent_id=base["id"],
            settings=settings.model_dump(),
            metrics={"baseline": history["baseline"], "best_epoch": best_epoch,
                     "epochs": history["epochs"], "split": history["split"],
                     # Evaluations of this model leave these photos out of the queries: it has learned them, and so
                     # had its starting model.
                     "training_photo_ids": sorted(learned | {photo["id"] for photo in train})},
            threshold=best.get("threshold"),
            write=lambda path: save_checkpoint(net, path, **meta),
        )
        job.update(status="completed", phase="Modèle enregistré", model_id=model["id"], finished_at=time.time())
    except Cancelled:
        job.update(status="cancelled", phase="Annulé", finished_at=time.time())
    except Exception as error:
        logger.exception("Training run %s failed", job.id)
        job.update(status="failed", phase="Échec", error=str(error), finished_at=time.time())
