import argparse
import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets
import shutil
import socket
import tempfile
import threading
import time
from base64 import b64encode
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from html import escape
from io import BytesIO
from ipaddress import ip_address
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import uvicorn
from fastapi import APIRouter, Depends, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask
from starlette.requests import HTTPConnection
from starlette.types import ASGIApp, Receive, Scope, Send

from vache_id import detection as cow_detection
from vache_id.census import FALLBACK_THRESHOLD, NEW_COW_VIEWS, Views, decide, view_flaw
from vache_id.detection import SERVER_PROPOSALS, Detection, Detector, animal_labels, main_box, weakness
from vache_id.engine import Engine, Gallery, default_device
from vache_id.evaluation import MATCH_PHOTOS, group_of, herd_health, herd_report, summary
from vache_id.library import Library, LibraryError
from vache_id.media import (MAX_SIDE, PHOTO_TYPES, VIDEO_TYPES, fingerprint, normalize, read_media, read_originals,
                            shrink)
from vache_id.networks import BACKBONES, DROPOUT, EMBED_DIM, IMAGE_SIZE, ReIDNet, save_checkpoint
from vache_id.ondevice import FORMAT, RUNTIME_FILES, RUNTIME_VERSION, OnDevice
from vache_id.tags import best_tag
from vache_id.tls import self_signed
from vache_id.tracking import JUMP, MAX_GAP, SPLIT_MARGIN, STEADY_STEPS, TRACK_IOU, Track, Tracker
from vache_id.training import ACTIVE, Job, TrainingSettings, describe_split, prepare_split, run, steps_per_epoch

logger = logging.getLogger(__name__)
WEB = Path(__file__).with_name("web")
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
# Clips are spooled to disk, not held in memory: original iPhone clips (4K, re-encoded by Safari) run to several
# hundred Mo.
MAX_SPOOLED_BYTES = 2 * 1024 * 1024 * 1024
ENROLL_FRAMES = 30
RECOGNITION_FRAMES = 20
TOP_MATCHES = 5
# Cows offered to the operator when a census cannot name one.
ASK_CANDIDATES = 3
FRAME_PREVIEW = 640
# How alike two views must be to follow the same cow. Fixed: a model's decision threshold says whether a cow is in
# the herd, not whether she is the one seen a moment ago.
DEFAULT_TRACK_SIMILARITY = 0.8
MEDIA_ERRORS = (ValueError, OSError, cv2.error, Image.DecompressionBombError)
# Live camera: frames arrive back to back (about 1 to 5 per second), so a cow may be missed for a few frames.
LIVE_MAX_GAP = 5
LIVE_SESSIONS = 4
LIVE_IDLE_SECONDS = 300
LIVE_FRAME_BYTES = 8 * 1024 * 1024
# Tested captures whose cows can still be added to the herd: the latest few, for half an hour.
CAPTURES = 4
CAPTURE_IDLE_SECONDS = 1800
# A census sends one file per request and asks about its cows afterwards: its captures are kept apart, and more.
CENSUS_CAPTURES = 40
# Herd census: images read from each clip (up to a few per second, spread over the whole clip), and size of the
# previews sent back. A cow stays followed while missed for MAX_GAP seconds' worth of frames.
CENSUS_FRAMES = 60
CENSUS_PER_SECOND = 3
CENSUS_PREVIEW = 240
SESSION_COOKIE = "vache_id_session"
SESSION_SECONDS = 365 * 24 * 3600
# Reachable without signing in: the login page, what the home-screen install needs, and the offline page
# (with its service worker) that offers to start a switched-off server.
PUBLIC_PATHS = {"/login", "/styles.css", "/logo.svg", "/apple-touch-icon.png", "/icon-512.png", "/manifest.json",
                "/offline", "/sw.js"}
# Cross-origin isolation lets the on-device models run on several CPU threads (WebAssembly shared memory). The
# app loads nothing from other sites, so it loses nothing.
ISOLATED = {"Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp"}
# Exports and runtime files never change under the same address: phones keep them.
FOREVER = "private, max-age=31536000, immutable"


class CowIn(BaseModel):
    """Census/import can leave the tag unset until the cow is numbered."""
    number: str | None = Field(None, min_length=1, max_length=80)
    name: str | None = Field(None, min_length=1, max_length=80)


class CowPatch(BaseModel):
    number: str = Field(min_length=1, max_length=80)
    # A confirmed duplicate tag makes the two records one instead of refusing.
    merge: bool = False


class CowProfilePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(None, max_length=80)
    birth_date: date | None = None
    milk_exclusions: dict[Literal["AVG", "AVD", "ARG", "ARD"], date | None] = Field(default_factory=dict)


class MergeIn(BaseModel):
    into: int


class ViewsIn(BaseModel):
    """Save the good views of one cow followed in a capture: to `cow_id`, or to a new unnamed cow when None."""
    track: int
    cow_id: int | None = None


class PhotoPatch(BaseModel):
    cow_id: int


class ConfirmIn(BaseModel):
    """The operator says who a cow is; with a capture and one of its tracks, her good views join the herd."""
    cow_id: int
    day: date | None = None
    score: float | None = Field(None, ge=-1, le=1)
    enroll_track: int | None = None
    capture_id: str | None = None
    source: Literal["barn", "recognize", "census", "live"] = "barn"


class RecalibrateIn(BaseModel):
    """The model to calibrate again: the default one when None."""
    model_id: str | None = None


class ModelIn(BaseModel):
    backbone: Literal["dinov2", "dinov3", "resnet", "vit"]
    name: str | None = Field(None, min_length=1, max_length=80)


class ModelPatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=80)
    threshold: float | None = Field(None, ge=-1, le=1)
    default: Literal[True] | None = None


class WebFiles(StaticFiles):
    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        response.headers.update(ISOLATED)
        return response


class LoginGate:
    """Lets through only requests carrying the session cookie; the API answers 401, pages go to /login."""

    def __init__(self, app: ASGIApp, session: str) -> None:
        self.app = app
        self.session = session

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket") or scope["path"] in PUBLIC_PATHS or hmac.compare_digest(
                HTTPConnection(scope).cookies.get(SESSION_COOKIE, "").encode(), self.session.encode()):
            await self.app(scope, receive, send)
        elif scope["path"].startswith("/api/"):
            await JSONResponse({"detail": "Connexion requise."}, status_code=401)(scope, receive, send)
        else:
            await RedirectResponse("/login", status_code=303)(scope, receive, send)


@dataclass(eq=False)
class LiveSession:
    """One camera stream: the herd gallery it is matched against and the cows followed so far."""
    id: str
    model_id: str
    gallery: Gallery
    names: dict[int, str]
    numbers: dict[str, int]
    tracker: Tracker
    lock: threading.Lock = field(default_factory=threading.Lock)
    used: float = field(default_factory=time.monotonic)
    frames: int = 0


@dataclass(eq=False)
class Capture:
    """The good views of the cows followed in one tested capture, kept a while so they can join the herd."""
    id: str
    views: Views
    census: bool = False
    used: float = field(default_factory=time.monotonic)


@dataclass
class Sighting:
    detection: Detection | None
    box: tuple[int, ...]
    crop: Image.Image
    vector: np.ndarray
    weakness: str | None
    track: Track
    # Why this view should not join the herd (census.view_flaw), on top of `weakness`.
    flaw: str | None = None
    # The ear tag read on this view (tags.best_tag).
    tag: dict | None = None

def _line(event: dict) -> str:
    return json.dumps(event, separators=(",", ":")) + "\n"


def _index(engine: Engine, model_id: str) -> Iterator[str]:
    steps = engine.index(model_id)
    while True:
        try:
            phase, done, total = next(steps)
        except StopIteration as finished:
            return finished.value
        yield _line({"type": phase, "done": done, "total": total})


def _projection(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if len(vectors) < 3:
        return None
    center = vectors.mean(axis=0)
    _, spread, axes = np.linalg.svd(vectors - center, full_matrices=False)
    if len(spread) < 2 or spread[1] <= 1e-6:
        return None
    return center, axes[:2].T


def _matches(vector: np.ndarray, gallery: Gallery, excluded: np.ndarray, names: dict[int, str]) -> list[dict]:
    if not len(gallery):
        return []
    similarities = gallery.vectors @ vector
    similarities[excluded] = -np.inf
    # Each cow's most similar photos, best first: one lucky photo alone should not name her.
    photos: dict[int, list[int]] = {}
    for index in np.argsort(-similarities):
        if not np.isfinite(similarities[index]):
            break
        rows = photos.setdefault(int(gallery.cow_ids[index]), [])
        if len(rows) < MATCH_PHOTOS:
            rows.append(int(index))
    ranked = sorted(((float(similarities[rows].mean()), cow_id, rows[0]) for cow_id, rows in photos.items()),
                    key=lambda item: -item[0])
    return [{"cow_id": cow_id, "name": names.get(cow_id, "?"), "score": round(score, 4),
             "photo_id": int(gallery.photo_ids[best]), "row": best} for score, cow_id, best in ranked[:TOP_MATCHES]]


def _public(matches: list[dict]) -> list[dict]:
    """Matches as sent to the app, without their row in the gallery."""
    return [{key: value for key, value in match.items() if key != "row"} for match in matches]


def _herd(library: Library) -> tuple[dict[int, str], dict[str, int]]:
    """The herd's labels by cow, and its cows by tag number."""
    cows = library.cows()
    return ({cow["id"]: cow["label"] for cow in cows},
            {cow["number"]: cow["id"] for cow in cows if cow["number"] is not None})


def _tag_fields(sighting_tag: dict | None, track: Track, names: dict[int, str], numbers: dict[str, int]) -> dict:
    """What the ear tag says of a followed cow. It only helps the operator: it never changes the matches."""
    tag, mixed = track.tag or sighting_tag, track.mixed_tags
    cow_id = numbers.get(track.tag["number"]) if track.tag and not mixed else None
    return {"tag": tag, "mixed_tags": mixed,
            "tag_match": None if cow_id is None else
            {"cow_id": cow_id, "name": names.get(cow_id, "?"), "number": tag["number"], "score": tag["score"]}}


def _candidates(matches: list[dict], tag_match: dict | None) -> list[dict]:
    """The cows to offer the operator: the best matches, led by the one the ear tag names."""
    public = _public(matches)
    candidates = [{**match, "tag": False} for match in public[:ASK_CANDIDATES]]
    if tag_match:
        named = next((match for match in public if match["cow_id"] == tag_match["cow_id"]),
                     {"cow_id": tag_match["cow_id"], "name": tag_match["name"], "score": None, "photo_id": None})
        others = [item for item in candidates if item["cow_id"] != named["cow_id"]]
        candidates = [{**named, "tag": True}, *others][:ASK_CANDIDATES]
    return candidates


def _floats(values: np.ndarray) -> list:
    return np.round(np.asarray(values, dtype=np.float64), 4).tolist()


def _preview(image: Image.Image, size: int | None = IMAGE_SIZE, fit: int = FRAME_PREVIEW) -> str:
    """A JPEG data payload: squashed to the model's input size, or scaled to fit `fit` pixels when size is None."""
    if size is None:
        image = image.copy()
        image.thumbnail((fit, fit))
    else:
        image = image.resize((size, size), Image.Resampling.BILINEAR)
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=85)
        return b64encode(buffer.getvalue()).decode("ascii")


def cut(original: Image.Image, image: Image.Image, box: tuple[int, ...]) -> Image.Image:
    """The cow boxed in `image` (a shrunk copy), cut from `original` at full resolution, at most MAX_SIDE wide."""
    scale = original.width / image.width
    x1, y1, x2, y2 = box
    crop = original.crop((int(x1 * scale), int(y1 * scale),
                          min(original.width, round(x2 * scale)), min(original.height, round(y2 * scale))))
    crop.thumbnail((MAX_SIDE, MAX_SIDE))
    return crop


async def _read(upload: UploadFile, limit: int = MAX_UPLOAD_BYTES) -> bytes:
    contents = bytearray()
    while chunk := await upload.read(1024 * 1024):
        contents.extend(chunk)
        if len(contents) > limit:
            raise HTTPException(413, f"'{upload.filename}' dépasse {limit // (1024 * 1024)} Mo.")
    return bytes(contents)


async def _spool(upload: UploadFile, path: Path, limit: int) -> None:
    size = 0
    with path.open("wb") as target:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"'{upload.filename}' dépasse {limit // (1024 * 1024)} Mo.")
            await run_in_threadpool(target.write, chunk)


async def _spool_all(files: list[UploadFile]) -> tuple[Path, list[tuple[str, Path]]]:
    """Copy the uploads into a new temporary folder, which the caller removes: (folder, [(filename, path)])."""
    folder = Path(tempfile.mkdtemp(prefix="vache-id-upload-"))
    try:
        uploads = []
        for number, upload in enumerate(files):
            name = upload.filename or "capture"
            path = folder / f"{number}{Path(name).suffix.lower()}"
            await _spool(upload, path, MAX_SPOOLED_BYTES)
            uploads.append((name, path))
        return folder, uploads
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def _streamed(lines: Iterator[str], folder: Path) -> StreamingResponse:
    """NDJSON progress that removes the spooled uploads once done, even if the client left before it started."""
    def stream() -> Iterator[str]:
        try:
            yield from lines
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"},
                             background=BackgroundTask(shutil.rmtree, folder, ignore_errors=True))


def _loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host or "").is_loopback
    except ValueError:
        return False


def create_app(data_dir: Path, *, pretrained: bool = True, detector: Detector | None = None,
               password: str | None = None, wake_url: str | None = None, deployed: bool = False) -> FastAPI:
    """`detector` finds the cows in each image; without pretrained weights none is used and images stay whole.

    With a `password`, every page and API call needs signing in first at /login.
    `wake_url` is the wake page (deploy/wake) that the offline page calls to start a switched-off server.
    Model management and training are loopback-only, and never available in a deployment.
    With pretrained weights, the models are exported for ONNX Runtime ahead of use (see `prepare`).
    """
    library = Library(data_dir)
    device = default_device()
    ondevice = OnDevice(library.root / "ondevice")
    engine = Engine(library, device, detector or (
        Detector(device, lambda: ondevice.detector(SERVER_PROPOSALS)) if pretrained else None),
        exported=ondevice.model_path)
    jobs: dict[str, Job] = {}
    jobs_lock = threading.Lock()
    app = FastAPI(title="Vache ID")

    def local_tools_available(request: Request) -> bool:
        return (not deployed and request.client is not None and _loopback(request.client.host)
                and _loopback(request.url.hostname))

    async def require_local_tools(request: Request) -> None:
        if not local_tools_available(request):
            raise HTTPException(403, "Cette fonction est réservée à l'application locale sur le PC.")

    local_tools = APIRouter(dependencies=[Depends(require_local_tools)], include_in_schema=not deployed)

    def prepare(model_id: str | None) -> None:
        """In the background, load the detector and export a model for ONNX Runtime ahead of their first use: the
        first export takes a minute or so, then the server embeds faster and phones get the model at once."""
        def work() -> None:
            try:
                if isinstance(engine.detector, Detector):
                    engine.detector.load()
                if model_id:
                    ondevice.model(model_id, library.checkpoint_path(model_id))
                    engine.embed(model_id, [Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))])
            except (LibraryError, RuntimeError, OSError, ValueError) as error:
                logger.warning("Could not prepare model %s ahead of use: %s", model_id, error)

        if pretrained:
            threading.Thread(target=work, name=f"prepare-{model_id}", daemon=True).start()

    prepare(library.preference("default_model"))

    if password:
        session = hmac.new(password.encode(), b"vache-id session", hashlib.sha256).hexdigest()
        app.add_middleware(LoginGate, session=session)

        @app.get("/login")
        def login_page() -> FileResponse:
            return FileResponse(WEB / "login.html", headers={"Cache-Control": "no-cache"})

        @app.post("/login")
        async def login(request: Request, given: str = Form("", alias="password")) -> RedirectResponse:
            if not hmac.compare_digest(given.encode(), password.encode()):
                await asyncio.sleep(1)
                return RedirectResponse("/login?echec=1", status_code=303)
            response = RedirectResponse("/", status_code=303)
            secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
            response.set_cookie(SESSION_COOKIE, session, max_age=SESSION_SECONDS, httponly=True, samesite="lax",
                                secure=secure)
            return response

    @app.exception_handler(LibraryError)
    async def library_error(_: Request, error: LibraryError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    @app.get("/offline")
    def offline_page() -> HTMLResponse:
        page = (WEB / "offline.html").read_text(encoding="utf-8")
        return HTMLResponse(page.replace("{{wake}}", escape(wake_url or "")), headers={"Cache-Control": "no-cache"})

    def active_job() -> Job | None:
        return next((job for job in jobs.values() if job.status in ACTIVE), None)

    def model_view(model: dict) -> dict:
        return {**model, "default": library.preference("default_model") == model["id"],
                "backbone_label": BACKBONES[model["backbone"]]["label"]}

    def observe(image: Image.Image, model_id: str, tracker: Tracker, whole: bool = True,
                original: Image.Image | None = None) -> list[Sighting]:
        """Box every cow, embed each crop and follow it in `tracker`.

        With no cow found, the whole image stands for one cow, unless `whole` is False: then nothing is returned.
        Boxes are found on `image`; crops are cut from `original` (the same picture at full resolution) when given.
        """
        detections = engine.detect(image)
        if not detections and not whole:
            tracker.update([], np.empty((0, 0), dtype=np.float32))
            return []
        boxes = [item.box for item in detections] or [(0, 0, image.width, image.height)]
        crops = [image.crop(box) for box in boxes] if original is None else [cut(original, image, box) for box in boxes]
        vectors = engine.embed(model_id, crops)
        weak = [weakness(item, image.width, image.height) for item in detections] or [None]
        tracks = tracker.update(boxes, vectors, [flaw is None for flaw in weak])
        flaws = [view_flaw(crop, box, boxes) for crop, box in zip(crops, boxes)]
        sightings = [Sighting(*values)
                     for values in zip([*detections] or [None], boxes, crops, vectors, weak, tracks, flaws)]
        for sighting in sightings:
            # A neighbour's tag would pass for hers on a crowded view: only good views are read.
            if good(sighting):
                sighting.tag = best_tag(sighting.crop)
                sighting.track.read_tag(sighting.tag)
        return sightings

    def good(sighting: Sighting) -> bool:
        """Good enough for the herd: a cow really detected (unless no detector is used at all), not cut, tiny or
        doubtful, and showing one cow clearly enough."""
        return (sighting.weakness is None and sighting.flaw is None
                and (sighting.detection is not None or engine.detector is None))

    def keep(views: Views, sighting: Sighting, source: str) -> None:
        """Keep a view of a followed cow."""
        detection = sighting.detection
        views.add(sighting.track.id, sighting.crop, detection.score if detection else 1.0, source, good(sighting))

    @app.get("/api/status")
    def status(request: Request) -> dict:
        cows = library.cows()
        local = local_tools_available(request)
        job = active_job() if local else None
        return {
            "device": device.type,
            "detection": engine.detector is not None,
            "data_dir": str(library.root.resolve()),
            "cows": len(cows),
            "photos": sum(cow["photos"] for cow in cows),
            "models": len(library.models()),
            "default_model": library.preference("default_model"),
            "local_tools": local,
            "training": job.snapshot() if job else None,
        }

    @app.get("/api/cows")
    def list_cows() -> list[dict]:
        return library.cows()

    @app.post("/api/cows", status_code=201)
    def create_cow(body: CowIn) -> dict:
        return library.create_cow(body.number, body.name)

    @app.get("/api/cows/{cow_id}")
    def get_cow(cow_id: int) -> dict:
        return library.cow(cow_id)

    @app.patch("/api/cows/{cow_id}")
    def number_cow(cow_id: int, body: CowPatch) -> dict:
        return library.number_cow(cow_id, body.number, body.merge)

    @app.patch("/api/cows/{cow_id}/profile")
    def update_cow_profile(cow_id: int, body: CowProfilePatch) -> dict:
        return library.update_cow_profile(
            cow_id, name=body.name, birth_date=body.birth_date.isoformat() if body.birth_date else None,
            fields=body.model_fields_set,
            milk_exclusions={teat: end.isoformat() if end else None for teat, end in body.milk_exclusions.items()},
        )

    @app.post("/api/cows/{cow_id}/merge")
    def merge_cow(cow_id: int, body: MergeIn) -> dict:
        return library.merge_cows(cow_id, body.into)

    @app.delete("/api/cows/{cow_id}", status_code=204)
    def delete_cow(cow_id: int) -> Response:
        library.delete_cow(cow_id)
        return Response(status_code=204)

    @app.get("/api/cows/{cow_id}/photos")
    def cow_photos(cow_id: int) -> list[dict]:
        return library.photos(cow_id)

    def ingest(cow_id: int, filename: str, contents: bytes | Path) -> Iterator[int]:
        """Store the photo, or about one frame per second of the clip, yielding how many images were read so far.
        Returns what happened to the file."""
        added, duplicates = [], 0
        try:
            with closing(read_media(contents, Path(filename).suffix, ENROLL_FRAMES)) as frames:
                for count, (seconds, image) in enumerate(frames, start=1):
                    source = filename if Path(filename).suffix.lower() in PHOTO_TYPES else f"{filename} · {seconds:.0f}s"
                    box = main_box(engine.detect(image)) if engine.detector else None
                    photo = library.add_photo(cow_id, image, source, box)
                    if photo is None:
                        duplicates += 1
                    else:
                        added.append(photo)
                    yield count
        except (*MEDIA_ERRORS, RuntimeError) as error:
            return {"file": filename, "added": added, "duplicates": duplicates, "error": str(error)}
        error = None if added or duplicates else "Aucune image lisible."
        return {"file": filename, "added": added, "duplicates": duplicates, "error": error}

    def ingested(results: list[dict]) -> dict:
        return {
            "added": sum(len(result["added"]) for result in results),
            "duplicates": sum(result["duplicates"] for result in results),
            "files": results,
        }

    @app.post("/api/cows/{cow_id}/media", response_model=None)
    async def add_media(cow_id: int, files: list[UploadFile], stream: bool = False) -> dict | StreamingResponse:
        """Add photos and clips to a cow. With `stream`, NDJSON lines tell how many images of each file were read
        (a clip takes a while), then the same result as without."""
        library.cow(cow_id)

        def drain(steps: Iterator[int]) -> dict:
            while True:
                try:
                    next(steps)
                except StopIteration as finished:
                    return finished.value

        if not stream:
            results = []
            for upload in files:
                contents = await _read(upload)
                results.append(await run_in_threadpool(drain, ingest(cow_id, upload.filename or "upload", contents)))
            return ingested(results)
        # Streamed, the files are all read first: the app sends clips one at a time.
        folder, uploads = await _spool_all(files)

        def progress() -> Iterator[str]:
            results = []
            for number, (name, contents) in enumerate(uploads, start=1):
                steps = ingest(cow_id, name, contents)
                while True:
                    try:
                        frames = next(steps)
                    except StopIteration as finished:
                        results.append(finished.value)
                        break
                    yield _line({"type": "reading", "file": name, "number": number, "files": len(uploads),
                                 "frames": frames})
            yield _line({"type": "done", **ingested(results)})

        return _streamed(progress(), folder)

    @app.patch("/api/photos/{photo_id}", status_code=204)
    def move_photo(photo_id: int, body: PhotoPatch) -> Response:
        library.move_photo(photo_id, body.cow_id)
        return Response(status_code=204)

    @app.delete("/api/photos/{photo_id}", status_code=204)
    def delete_photo(photo_id: int) -> Response:
        library.delete_photo(photo_id)
        return Response(status_code=204)

    @app.get("/api/photos/{photo_id}/image")
    def photo_image(photo_id: int, thumbnail: bool = False) -> FileResponse:
        path = library.photo_path(photo_id, thumbnail)
        if not path.exists():
            raise HTTPException(404, "Cette photo n'existe plus.")
        return FileResponse(path, media_type="image/jpeg",
                            headers={"Cache-Control": "public, max-age=31536000, immutable"})

    @app.get("/api/model-options")
    def model_options() -> list[dict]:
        default = library.preference("default_model")
        return [{"id": model["id"], "name": model["name"], "threshold": model["threshold"],
                 "default": model["id"] == default} for model in library.models()]

    @local_tools.get("/api/backbones")
    def backbones() -> dict:
        return BACKBONES

    @local_tools.get("/api/models")
    def list_models() -> list[dict]:
        return [model_view(model) for model in library.models()]

    @local_tools.post("/api/models", status_code=201)
    def create_model(body: ModelIn) -> dict:
        try:
            net = ReIDNet(body.backbone, EMBED_DIM, DROPOUT, pretrained=pretrained)
        except (OSError, RuntimeError) as error:
            raise HTTPException(502, f"Impossible de télécharger les poids pré-entraînés : {error}") from error
        model = library.add_model(
            name=body.name or BACKBONES[body.backbone]["label"], backbone=body.backbone, embed_dim=EMBED_DIM,
            parent_id=None, settings={"pretrained": pretrained}, metrics={}, threshold=None,
            write=lambda path: save_checkpoint(net, path, backbone=body.backbone, embed_dim=EMBED_DIM,
                                               dropout=DROPOUT),
        )
        if library.preference("default_model") is None:
            library.set_preference("default_model", model["id"])
        prepare(model["id"])
        return model_view(model)

    @local_tools.patch("/api/models/{model_id}")
    def update_model(model_id: str, body: ModelPatch) -> dict:
        model = library.update_model(model_id, name=body.name, threshold=body.threshold)
        if body.default:
            library.set_preference("default_model", model_id)
        return model_view(model)

    @local_tools.delete("/api/models/{model_id}", status_code=204)
    def delete_model(model_id: str) -> Response:
        job = active_job()
        if job and job.settings.base_model_id == model_id:
            raise HTTPException(409, "Ce modèle est utilisé par l'entraînement en cours.")
        library.delete_model(model_id)
        engine.forget(model_id)
        ondevice.forget(model_id)
        if library.preference("default_model") is None and (remaining := library.models()):
            library.set_preference("default_model", remaining[-1]["id"])
        return Response(status_code=204)

    def measure(model_id: str) -> Iterator[str]:
        """Evaluate a model on the herd, yielding indexing progress; returns the report, saved with the model."""
        gallery = yield from _index(engine, model_id)
        model = library.model(model_id)
        groups = {photo["id"]: group_of(photo) for photo in library.photos()}
        learned = set(model["metrics"].get("training_photo_ids") or [])
        report = herd_report(gallery.cow_ids, gallery.vectors,
                             np.array([groups.get(int(photo), f"#{photo}") for photo in gallery.photo_ids]),
                             np.array([int(photo) not in learned for photo in gallery.photo_ids]), top=MATCH_PHOTOS)
        library.update_model(model_id, metrics={**model["metrics"], "evaluation": summary(report)})
        return report

    @local_tools.post("/api/models/{model_id}/evaluate")
    def evaluate(model_id: str) -> StreamingResponse:
        library.model(model_id)

        def stream() -> Iterator[str]:
            try:
                report = yield from measure(model_id)
                yield _line({"type": "report", **report})
            except (LibraryError, ValueError, OSError, RuntimeError) as error:
                yield _line({"type": "error", "message": str(error)})

        return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})

    @app.post("/api/herd/health")
    def check_herd(model_id: str = Form(...)) -> StreamingResponse:
        """What may hold back the recognition of each cow, and the cow she is most easily taken for."""
        model = library.model(model_id)

        def stream() -> Iterator[str]:
            try:
                gallery = yield from _index(engine, model_id)
                photos = {photo["id"]: photo for photo in library.photos()}
                cows = herd_health(gallery.cow_ids, gallery.vectors,
                                   np.array([group_of(photos[int(photo)]) for photo in gallery.photo_ids]),
                                   gallery.photo_ids)
                for cow in cows:
                    # Photos where no cow was found stand whole for the cow: background included.
                    cow["not_found"] = sum(1 for photo in photos.values()
                                           if photo["cow_id"] == cow["cow_id"] and photo["box"] == [])
                yield _line({"type": "health", "model": model["name"], "cows": cows})
            except (LibraryError, ValueError, OSError, RuntimeError) as error:
                yield _line({"type": "error", "message": str(error)})

        return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})

    captures: dict[str, Capture] = {}
    captures_lock = threading.Lock()

    def new_capture(census: bool = False) -> Capture:
        return Capture(secrets.token_urlsafe(12), Views(), census)

    def register_capture(capture: Capture) -> Capture:
        """Keep a capture, dropping those idle too long and, past the limit of its kind, the least recently used."""
        limit = CENSUS_CAPTURES if capture.census else CAPTURES
        with captures_lock:
            capture.used = now = time.monotonic()
            for stale in [key for key, item in captures.items() if now - item.used > CAPTURE_IDLE_SECONDS]:
                del captures[stale]
            while len(same := [key for key, item in captures.items() if item.census == capture.census]) >= limit:
                del captures[min(same, key=lambda key: captures[key].used)]
            captures[capture.id] = capture
        return capture

    def find_capture(capture_id: str) -> Capture | None:
        with captures_lock:
            capture = captures.get(capture_id)
            if capture:
                capture.used = time.monotonic()
            return capture

    @app.post("/api/captures/{capture_id}/save")
    def save_views(capture_id: str, body: ViewsIn) -> dict:
        capture = find_capture(capture_id)
        if capture is None:
            raise HTTPException(404, "Cette analyse a expiré. Relancez-la pour ajouter la vache au troupeau.")
        views = capture.views.images(body.track)
        if not views:
            raise HTTPException(400, "Aucune bonne vue de cette vache à ajouter (coupée, trop petite, mal détectée, "
                                     "sombre, floue ou mêlée à une autre vache).")
        if body.cow_id is not None:
            library.cow(body.cow_id)
        result = library.enroll(body.cow_id, views)
        if result["cow"] is None:
            raise HTTPException(409, "Ces vues sont déjà dans le troupeau.")
        return result

    @app.post("/api/confirm")
    def confirm(body: ConfirmIn) -> dict:
        """Record the operator's word on who a cow is, and add her views from a capture when there are some."""
        wanted = body.capture_id is not None and body.enroll_track is not None
        capture = find_capture(body.capture_id) if wanted else None
        views = capture.views.images(body.enroll_track) if capture else []
        day = body.day or datetime.now(UTC).date()
        confirmation = library.confirm_match(body.cow_id, day.isoformat(), body.score)
        saved = library.enroll(body.cow_id, views) if views else {"added": 0, "duplicates": 0}
        library.add_visit(body.cow_id, "confirmed", body.source, score=body.score)
        return {"confirmation": confirmation, "cow": library.cow(body.cow_id), "added": saved["added"],
                "duplicates": saved["duplicates"], "capture_expired": wanted and capture is None, **library.learning()}

    @app.get("/api/learning")
    def learning() -> dict:
        cows = library.coverage()
        return {
            **library.learning(),
            "film_tasks": library.film_tasks(5),
            "coverage": {
                "cows": len(cows),
                "photos": sum(cow["photos"] for cow in cows),
                "single_photo": sum(cow["photos"] == 1 for cow in cows),
                "missing_face": sum(not cow["face"] for cow in cows),
                "missing_flank": sum(not cow["flank"] for cow in cows),
                "single_day": sum(cow["days"] < 2 for cow in cows),
            },
        }

    @local_tools.post("/api/learning/recalibrate")
    def recalibrate(body: RecalibrateIn | None = None) -> StreamingResponse:
        """Evaluate a model on the herd and adopt the threshold this suggests."""
        model_id = (body and body.model_id) or library.preference("default_model")
        if model_id is None:
            raise HTTPException(409, "Aucun modèle à étalonner.")
        previous = library.model(model_id)["threshold"]

        def stream() -> Iterator[str]:
            try:
                report = yield from measure(model_id)
                # With no other cow to compare with, any score would pass.
                if max(report["impostor"]) <= -1:
                    raise ValueError("L'étalonnage demande des photos d'au moins deux vaches.")
                library.update_model(model_id, threshold=report["threshold"])
                library.recalibrated()
                yield _line({"type": "recalibrated", "model_id": model_id, "threshold": report["threshold"],
                             "previous_threshold": previous, **library.learning()})
            except (LibraryError, ValueError, OSError, RuntimeError) as error:
                yield _line({"type": "error", "message": str(error)})

        return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})

    @app.post("/api/recognize")
    async def recognize(file: UploadFile, model_id: str = Form(...)) -> StreamingResponse:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in PHOTO_TYPES + VIDEO_TYPES:
            raise HTTPException(415, "Utilisez une photo JPG, PNG, WEBP ou BMP, ou une vidéo MP4, MOV, M4V ou AVI.")
        model = library.model(model_id)
        folder, [(_, contents)] = await _spool_all([file])
        filename = file.filename or "capture"

        def stream() -> Iterator[str]:
            try:
                capture = register_capture(new_capture())
                yield _line({"type": "model", "id": model["id"], "name": model["name"],
                             "threshold": model["threshold"], "capture": capture.id})
                gallery = yield from _index(engine, model_id)
                names, numbers = _herd(library)
                projection = _projection(gallery.vectors)
                points = []
                if projection:
                    center, axes = projection
                    points = [{"photo_id": int(photo), "cow_id": int(cow), "xy": _floats(xy)}
                              for photo, cow, xy in zip(gallery.photo_ids, gallery.cow_ids,
                                                        (gallery.vectors - center) @ axes)]
                yield _line({"type": "gallery", "photos": len(gallery), "cows": len(set(gallery.cow_ids.tolist())),
                             "points": points})

                tracker = Tracker(DEFAULT_TRACK_SIMILARITY)
                excluded = np.zeros(len(gallery), dtype=bool)
                count = 0
                with closing(read_originals(contents, suffix, RECOGNITION_FRAMES)) as frames:
                    for seconds, original in frames:
                        count += 1
                        image = shrink(original)
                        sightings = observe(image, model_id, tracker, original=original)
                        duplicate = gallery.fingerprints == fingerprint(image)
                        excluded |= duplicate
                        source = filename if suffix in PHOTO_TYPES else f"{filename} · {seconds:.0f}s"
                        cows = []
                        for sighting in sightings:
                            keep(capture.views, sighting, source)
                            detection, track, vector = sighting.detection, sighting.track, sighting.vector
                            clip = track.embedding
                            clip_matches = _matches(clip, gallery, excluded, names)
                            best = clip_matches[0]["row"] if clip_matches else None
                            cows.append({
                                "track": track.id, "frames": len(track.vectors), "good_frames": track.good_frames,
                                "views": capture.views.count(track.id),
                                "box": _floats(np.array(sighting.box) / ([image.width, image.height] * 2)),
                                "detected": detection is not None,
                                "detection_score": detection.score if detection else None,
                                "weakness": sighting.weakness,
                                "flaw": sighting.flaw,
                                "preview": _preview(sighting.crop),
                                "embedding": _floats(vector),
                                "clip_embedding": _floats(clip),
                                "match_embedding": _floats(gallery.vectors[best]) if best is not None else None,
                                "frame_matches": _matches(vector, gallery, duplicate, names),
                                "matches": clip_matches,
                                "xy": _floats((vector - projection[0]) @ projection[1]) if projection else None,
                                "clip_xy": _floats((clip - projection[0]) @ projection[1]) if projection else None,
                                **_tag_fields(sighting.tag, track, names, numbers),
                            })
                        yield _line({
                            "type": "frame", "index": count, "time": round(seconds, 2),
                            "preview": _preview(image, None), "cows": cows,
                            "duplicates": [int(photo) for photo in gallery.photo_ids[duplicate]],
                        })
                if not count:
                    raise ValueError("Aucune image n'a pu être lue dans ce fichier.")
                # A cow never seen before joins the herd only with this many good views.
                yield _line({"type": "done", "frames": count, "tracks": len(tracker.tracks),
                             "new_cow_views": min(NEW_COW_VIEWS, count)})
            except (LibraryError, *MEDIA_ERRORS, RuntimeError) as error:
                logger.warning("Recognition failed: %s", error)
                yield _line({"type": "error", "message": str(error)})

        return _streamed(stream(), folder)

    def settle(track: Track, views: Views, gallery: Gallery, names: dict[int, str], numbers: dict[str, int],
               threshold: float, model_id: str) -> dict:
        """Settle one cow followed during a census: its good views go to the herd cow it clearly is; otherwise the
        operator is asked who she is. Returns what happened."""
        matches = _matches(track.embedding, gallery, np.zeros(len(gallery), dtype=bool), names)
        outcome = decide(matches, threshold)
        images = views.images(track.id)
        cover = views.cover(track.id)
        best = matches[0] if matches else None
        tag = _tag_fields(None, track, names, numbers)
        result = {"track": track.id, "frames": len(track.vectors), "views": len(images),
                  "score": best["score"] if best else None, "match": best["name"] if best else None,
                  "preview": _preview(cover, None, CENSUS_PREVIEW) if cover else None,
                  "action": "skipped", "cow_id": None, "name": None, "added": 0, "reason": None,
                  "matches": _public(matches[:ASK_CANDIDATES]), "candidates": [], **tag}
        if not images:
            result["reason"] = ("aucune bonne vue (coupée par le bord, trop petite, mal détectée, sombre, floue ou "
                                "mêlée à une autre vache)")
            return result
        if outcome == "known":
            saved = library.enroll(best["cow_id"], images)
            cow = saved["cow"]
            result.update(action="known", cow_id=cow["id"], name=cow["label"], added=saved["added"])
        else:
            result.update(action="ask", candidates=_candidates(matches, tag["tag_match"]),
                          reason=f"à confirmer : hésite entre {matches[0]['name']} et {matches[1]['name']}"
                          if outcome == "unsure" else "à confirmer : aucune vache du troupeau assez ressemblante")
        library.add_visit(result["cow_id"], outcome, "census", model_id=model_id, score=result["score"],
                          tag_number=track.tag and track.tag["number"])
        return result

    @app.post("/api/census")
    async def census(files: list[UploadFile], model_id: str = Form(...)) -> StreamingResponse:
        """Film or photograph the herd: the cows recognized get their new views, the operator is asked about the
        others (their views are kept a while in the file's capture, see /api/confirm and /api/captures)."""
        for upload in files:
            name = upload.filename or "capture"
            if Path(name).suffix.lower() not in PHOTO_TYPES + VIDEO_TYPES:
                raise HTTPException(415, f"'{name}' n'est ni une photo (JPG, PNG, WEBP, BMP) ni une vidéo (MP4, MOV, M4V, AVI).")
        model = library.model(model_id)
        folder, uploads = await _spool_all(files)

        def stream() -> Iterator[str]:
            try:
                yield _line({"type": "model", "id": model["id"], "name": model["name"],
                             "threshold": model["threshold"]})
                gallery = yield from _index(engine, model_id)
                names, numbers = _herd(library)
                threshold = model["threshold"] or FALLBACK_THRESHOLD
                for number, (filename, contents) in enumerate(uploads, start=1):
                    suffix = Path(filename).suffix.lower()
                    tracker = Tracker(DEFAULT_TRACK_SIMILARITY)
                    capture = new_capture(census=True)
                    views = capture.views
                    count = 0
                    try:
                        with closing(read_originals(contents, suffix, CENSUS_FRAMES, spread=True,
                                                    per_second=CENSUS_PER_SECOND)) as frames:
                            for seconds, original in frames:
                                count += 1
                                image = shrink(original)
                                if count == 2:
                                    # Frames are evenly spaced: keep the tracker's patience at MAX_GAP seconds.
                                    tracker.max_gap = max(MAX_GAP, round(MAX_GAP / max(seconds, 1e-3)))
                                source = filename if suffix in PHOTO_TYPES else f"{filename} · {seconds:.0f}s"
                                for sighting in observe(image, model_id, tracker, whole=engine.detector is None,
                                                        original=original):
                                    keep(views, sighting, source)
                                yield _line({"type": "reading", "file": filename, "number": number,
                                             "files": len(uploads), "frames": count, "cows": len(tracker.tracks)})
                    except MEDIA_ERRORS as error:
                        yield _line({"type": "unreadable", "file": filename, "message": str(error)})
                    # The cows followed before a clip turned unreadable are saved all the same.
                    registered = False
                    for track in tracker.tracks:
                        result = settle(track, views, gallery, names, numbers, threshold, model_id)
                        if result["action"] == "ask":
                            if not registered:
                                register_capture(capture)
                                registered = True
                            result["capture"] = capture.id
                        else:
                            views.discard(track.id)
                        yield _line({"type": "cow", "file": filename, **result})
                yield _line({"type": "done"})
            except (LibraryError, *MEDIA_ERRORS, RuntimeError) as error:
                logger.warning("Census failed: %s", error)
                yield _line({"type": "error", "message": str(error)})

        return _streamed(stream(), folder)

    live: dict[str, LiveSession] = {}
    live_lock = threading.Lock()

    def open_live(session: LiveSession) -> None:
        """Register a session, dropping idle ones and, past LIVE_SESSIONS, the least recently used."""
        with live_lock:
            now = time.monotonic()
            for stale in [key for key, item in live.items() if now - item.used > LIVE_IDLE_SECONDS]:
                del live[stale]
            while len(live) >= LIVE_SESSIONS:
                del live[min(live, key=lambda key: live[key].used)]
            live[session.id] = session

    def find_live(session_id: str) -> LiveSession:
        with live_lock:
            session = live.get(session_id)
            if session is None:
                raise HTTPException(404, "Cette session en direct a expiré. Relancez la caméra.")
            session.used = time.monotonic()
            return session

    @app.post("/api/live")
    def start_live(model_id: str = Form(...)) -> StreamingResponse:
        model = library.model(model_id)

        def stream() -> Iterator[str]:
            try:
                yield _line({"type": "model", "id": model["id"], "name": model["name"],
                             "threshold": model["threshold"]})
                gallery = yield from _index(engine, model_id)
                names, numbers = _herd(library)
                session = LiveSession(
                    id=secrets.token_urlsafe(12), model_id=model_id, gallery=gallery, names=names, numbers=numbers,
                    tracker=Tracker(DEFAULT_TRACK_SIMILARITY, LIVE_MAX_GAP))
                open_live(session)
                yield _line({"type": "session", "id": session.id, "photos": len(gallery),
                             "cows": len(set(gallery.cow_ids.tolist()))})
            except (LibraryError, ValueError, OSError, RuntimeError) as error:
                yield _line({"type": "error", "message": str(error)})

        return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})

    def live_frame(session: LiveSession, contents: bytes) -> dict:
        started = time.perf_counter()
        try:
            with Image.open(BytesIO(contents)) as source:
                image = normalize(source)
        except MEDIA_ERRORS as error:
            raise HTTPException(400, "Image de la caméra illisible.") from error
        # One frame at a time per session: the tracker relies on frames arriving in order. Without a detector the
        # whole frame is one cow; with one, a frame where no cow is found is simply empty.
        with session.lock:
            sightings = observe(image, session.model_id, session.tracker, whole=engine.detector is None)
            session.frames += 1
            nothing = np.zeros(len(session.gallery), dtype=bool)
            cows = [{
                "track": item.track.id, "frames": len(item.track.vectors), "good_frames": item.track.good_frames,
                "box": _floats(np.array(item.box) / ([image.width, image.height] * 2)),
                "detected": item.detection is not None,
                "weakness": item.weakness,
                "matches": _public(_matches(item.track.embedding, session.gallery, nothing, session.names)),
                **_tag_fields(item.tag, item.track, session.names, session.numbers),
            } for item in sightings]
            return {"index": session.frames, "cows": cows,
                    "elapsed": round((time.perf_counter() - started) * 1000)}

    @app.post("/api/live/{session_id}/frame")
    async def add_live_frame(session_id: str, file: UploadFile) -> dict:
        session = find_live(session_id)
        contents = await _read(file, LIVE_FRAME_BYTES)
        return await run_in_threadpool(live_frame, session, contents)

    @app.delete("/api/live/{session_id}", status_code=204)
    def stop_live(session_id: str) -> Response:
        with live_lock:
            live.pop(session_id, None)
        return Response(status_code=204)

    @app.post("/api/live/gallery")
    def live_gallery(model_id: str = Form(...)) -> StreamingResponse:
        """Everything the phone needs to box, follow and recognize the cows by itself (web/js/ondevice.js)."""
        model = library.model(model_id)

        def stream() -> Iterator[str]:
            try:
                yield _line({"type": "model", "id": model["id"], "name": model["name"],
                             "threshold": model["threshold"]})
                gallery = yield from _index(engine, model_id)
                yield _line({"type": "preparing"})
                ondevice.model(model_id, library.checkpoint_path(model_id))
                finder = None
                # Without the real detector (tests) the phone, like the server, takes the whole frame as one cow.
                if isinstance(engine.detector, Detector):
                    ondevice.detector()
                    finder = {"url": f"/api/ondevice/detector?v={FORMAT}", "animals": animal_labels(),
                              **{name.lower(): getattr(cow_detection, name) for name in (
                                  "MIN_SCORE", "OVERLAP_IOU", "CONTAINED", "MIN_AREA", "MARGIN", "MAX_COWS",
                                  "GOOD_SCORE", "GOOD_AREA", "EDGE", "CUT_AREA")}}
                yield _line({
                    "type": "gallery",
                    "runtime": f"/api/ondevice/runtime/{RUNTIME_VERSION}/{RUNTIME_FILES[0]}",
                    "model": {"url": f"/api/ondevice/models/{model_id}?v={FORMAT}", "image_size": IMAGE_SIZE},
                    "detector": finder,
                    "tracking": {"similarity": DEFAULT_TRACK_SIMILARITY, "max_gap": LIVE_MAX_GAP,
                                 "iou": TRACK_IOU, "split_margin": SPLIT_MARGIN, "jump": JUMP,
                                 "steady_steps": STEADY_STEPS},
                    "top_matches": TOP_MATCHES,
                    "match_photos": MATCH_PHOTOS,
                    "names": {cow["id"]: cow["label"] for cow in library.cows()},
                    "photo_ids": gallery.photo_ids.tolist(),
                    "cow_ids": gallery.cow_ids.tolist(),
                    # Little-endian float32, one row of `dim` values per herd photo.
                    "dim": int(gallery.vectors.shape[1]),
                    "vectors": b64encode(gallery.vectors.astype("<f4").tobytes()).decode("ascii"),
                })
            except (LibraryError, ValueError, OSError, RuntimeError) as error:
                yield _line({"type": "error", "message": str(error)})

        return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})

    def prepared(prepare) -> Path:
        try:
            return prepare()
        except RuntimeError as error:
            raise HTTPException(503, str(error)) from error

    @app.get("/api/ondevice/models/{model_id}")
    def ondevice_model(model_id: str) -> FileResponse:
        library.model(model_id)
        path = prepared(lambda: ondevice.model(model_id, library.checkpoint_path(model_id)))
        return FileResponse(path, media_type="application/octet-stream", headers={"Cache-Control": FOREVER})

    @app.get("/api/ondevice/detector")
    def ondevice_detector() -> FileResponse:
        if not isinstance(engine.detector, Detector):
            raise HTTPException(404, "Ce serveur n'a pas de détecteur de vaches.")
        return FileResponse(prepared(ondevice.detector), media_type="application/octet-stream",
                            headers={"Cache-Control": FOREVER})

    @app.get("/api/ondevice/runtime/{version}/{name}")
    def ondevice_runtime(version: str, name: str) -> FileResponse:
        if version != RUNTIME_VERSION or name not in RUNTIME_FILES:
            raise HTTPException(404, "Fichier inconnu.")
        return FileResponse(prepared(lambda: ondevice.runtime(name)),
                            media_type="application/wasm" if name.endswith(".wasm") else "text/javascript",
                            headers={"Cache-Control": FOREVER, **ISOLATED})

    @local_tools.get("/api/training")
    def list_jobs() -> list[dict]:
        return sorted((job.snapshot() for job in jobs.values()), key=lambda job: -job["created_at"])

    @local_tools.post("/api/training/plan")
    def plan_training(settings: TrainingSettings) -> dict:
        """How a run with these settings would split the herd, and its number of steps (shown before starting)."""
        train, validation, unknown, _ = prepare_split(library, settings)
        return {**describe_split(train, validation, unknown),
                "steps": steps_per_epoch(len(train), settings) * settings.epochs}

    @local_tools.post("/api/training", status_code=202)
    def start_training(settings: TrainingSettings) -> dict:
        library.model(settings.base_model_id)
        with jobs_lock:
            if active_job():
                raise HTTPException(409, "Un entraînement est déjà en cours.")
            job = Job(settings)
            jobs[job.id] = job

        confirmed = library.learning()["confirmations_since"]

        def train() -> None:
            run(job, engine)
            if job.status == "completed":
                library.trained(confirmed)
                prepare(job.snapshot()["model_id"])

        threading.Thread(target=train, name=f"training-{job.id}", daemon=True).start()
        return job.snapshot()

    def find_job(job_id: str) -> Job:
        if job_id not in jobs:
            raise HTTPException(404, "Cet entraînement n'existe plus.")
        return jobs[job_id]

    @local_tools.get("/api/training/{job_id}")
    def get_job(job_id: str) -> dict:
        return find_job(job_id).snapshot()

    @local_tools.post("/api/training/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        job = find_job(job_id)
        job.cancelled.set()
        return job.snapshot()

    @local_tools.get("/api/training/{job_id}/events")
    async def job_events(job_id: str, request: Request) -> StreamingResponse:
        job = find_job(job_id)

        async def stream():
            version = -1
            while not await request.is_disconnected():
                snapshot = job.snapshot()
                if snapshot["version"] != version:
                    version = snapshot["version"]
                    yield f"data: {json.dumps(snapshot)}\n\n"
                if snapshot["status"] not in ACTIVE:
                    break
                await asyncio.sleep(0.2)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    app.include_router(local_tools)
    app.mount("/", WebFiles(directory=WEB, html=True), name="web")
    return app


def _lan_address() -> str | None:
    # Connecting a UDP socket sends nothing; it only picks the interface that routes outward.
    with closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as probe:
        try:
            probe.connect(("192.0.2.1", 80))
            return probe.getsockname()[0]
        except OSError:
            return None


def main() -> None:
    parser = argparse.ArgumentParser(prog="vache-id", description="Run the Vache ID workspace.")
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("VACHE_ID_DATA", "data/library")),
                        help="Folder for the herd, models and caches (default: data/library).")
    parser.add_argument("--host", default=os.environ.get("VACHE_ID_HOST", "127.0.0.1"),
                        help="Address to listen on. Use 0.0.0.0 to open the app from a phone on the same "
                             "network; anyone on that network can then use it (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--https", action="store_true", default=os.environ.get("VACHE_ID_HTTPS") == "1",
                        help="Serve over HTTPS with a self-signed certificate stored in the data folder. Phones "
                             "need it for the live camera page (browsers only open the camera on HTTPS).")
    args = parser.parse_args()
    everywhere = args.host in ("0.0.0.0", "::")
    local = "127.0.0.1" if everywhere or args.host == "localhost" else args.host
    address = _lan_address() if everywhere else None
    scheme = "https" if args.https else "http"
    tls = {}
    if args.https:
        hosts = ["localhost", "127.0.0.1", socket.gethostname(), *([address] if address else []),
                 *([] if everywhere else [args.host])]
        certificate, key = self_signed(args.data / "tls", hosts)
        tls = {"ssl_certfile": str(certificate), "ssl_keyfile": str(key)}
    print(f"Vache ID is running at {scheme}://{local}:{args.port}")
    if address:
        print(f"On a phone on the same network, open {scheme}://{address}:{args.port}")
    if args.https:
        print("The certificate is self-signed: accept the browser warning once (Safari: Show Details > "
              "visit this website).")
    password = os.environ.get("VACHE_ID_PASSWORD") or None
    if password:
        print("Sign-in required (password from VACHE_ID_PASSWORD).")
    deployed = os.environ.get("VACHE_ID_DEPLOYED") == "1"
    app = create_app(args.data, password=password, wake_url=os.environ.get("VACHE_ID_WAKE_URL") or None,
                     deployed=deployed)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", proxy_headers=deployed, **tls)
