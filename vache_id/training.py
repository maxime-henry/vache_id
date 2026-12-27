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
from vache_id.evaluation import best_per_cow, retrieval_report, summary, with_unknown_cows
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
            "step": 0, "steps": 0, "losses": [], "epochs": [], "baseline": None, "split": None,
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


def split_photos(photos: list[dict], holdout: float, unknown_cows: float,
                 seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    """Split into training photos, held-out photos of trained cows, and photos of cows kept out entirely.

    Cows kept out entirely stand in for cows that are not in the herd, so the threshold can be
    calibrated on identities the model has never seen.
    """
    rng = random.Random(seed)
    by_cow = defaultdict(list)
    for photo in photos:
        by_cow[photo["cow_id"]].append(photo)
    cows = sorted(by_cow)
    trainable = [cow for cow in cows if len(by_cow[cow]) >= 2]
    unknown = set(rng.sample(cows, max(0, min(len(trainable) - 2, math.floor(len(cows) * unknown_cows)))))
    train, validation = [], []
    for cow_id in cows:
        if cow_id in unknown:
            continue
        items = sorted(by_cow[cow_id], key=lambda photo: photo["id"])
        rng.shuffle(items)
        held = max(0, min(len(items) - 2, round(len(items) * holdout)))
        validation += items[:held]
        train += items[held:]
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


def run(job: Job, engine: Engine) -> None:
    settings = job.settings
    library, device = engine.library, engine.device
    try:
        job.update(status="running", phase="Détection des vaches sur les photos", started_at=time.time())
        for _ in engine.locate():
            if job.cancelled.is_set():
                raise Cancelled()
        job.update(phase="Chargement des photos")
        train, validation, unknown = split_photos(
            library.photos(), settings.holdout, settings.unknown_cows, settings.seed
        )
        by_cow = defaultdict(list)
        for photo in train:
            by_cow[photo["cow_id"]].append(photo)
        eligible = sorted(cow for cow, items in by_cow.items() if len(items) >= 2)
        if len(eligible) < 2:
            raise ValueError("L'entraînement demande au moins deux vaches avec deux photos chacune.")
        images = {photo["id"]: _load(library, photo) for photo in train + validation + unknown}
        job.update(split={"cows": len(eligible), "train": len(train), "validation": len(validation),
                          "unknown_cows": len({photo["cow_id"] for photo in unknown}), "unknown": len(unknown)})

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
                                      gallery, train_cows)
            if unknown:
                outsiders = embed(net, [images[photo["id"]] for photo in unknown], device)
                report = with_unknown_cows(report, best_per_cow(outsiders @ gallery.T, train_cows)[1].max(axis=1))
            return summary(report)

        job.update(phase="Mesure du point de départ")
        job.update(baseline=validate())

        net.requires_grad_(False)
        parameters = []
        for module in net.trainable_modules(settings.scope):
            module.requires_grad_(True)
            parameters += list(module.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=settings.learning_rate, weight_decay=1e-4)
        per_epoch = max(1, math.ceil(len(train) / (settings.cows_per_batch * settings.photos_per_cow)))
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

        job.update(phase="Enregistrement du modèle")
        net.load_state_dict(best_state)
        history = job.snapshot()
        best = next(entry for entry in history["epochs"] if entry["epoch"] == best_epoch)
        model = library.add_model(
            name=settings.name, backbone=meta["backbone"], embed_dim=meta["embed_dim"], parent_id=base["id"],
            settings=settings.model_dump(),
            metrics={"baseline": history["baseline"], "best_epoch": best_epoch,
                     "epochs": history["epochs"], "split": history["split"]},
            threshold=best.get("threshold"),
            write=lambda path: save_checkpoint(net, path, **meta),
        )
        job.update(status="completed", phase="Modèle enregistré", model_id=model["id"], finished_at=time.time())
    except Cancelled:
        job.update(status="cancelled", phase="Annulé", finished_at=time.time())
    except Exception as error:
        logger.exception("Training run %s failed", job.id)
        job.update(status="failed", phase="Échec", error=str(error), finished_at=time.time())
