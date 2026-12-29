"""Open-set benchmark: how often a model names the right cow, and how often it names a cow that is not in the herd.

Queries come from a folder with one subfolder per cow. A subfolder named with a herd cow's ear tag holds photos or clips of
that cow; any other subfolder is a cow outside the herd, which should come out "unknown". Each clip is one query,
decided like the Test page decides a followed cow: on the mean embedding of its good views.

    uv run python -m vache_id.benchmark --queries data/samples/queries
"""
import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from vache_id.census import FALLBACK_THRESHOLD, MARGIN, decide, view_of
from vache_id.detection import SERVER_PROPOSALS, Detector, weakness
from vache_id.engine import Engine, Gallery, default_device
from vache_id.evaluation import TARGET_FALSE_ACCEPTS, rank_cows, wilson
from vache_id.library import Library
from vache_id.media import PHOTO_TYPES, VIDEO_TYPES, fingerprint, read_media
from vache_id.ondevice import OnDevice

CLIP_FRAMES = 20


@dataclass
class Query:
    file: str
    cow: str
    # The herd cow shown, or None for a cow outside the herd.
    cow_id: int | None
    crops: list[Image.Image]
    good: list[bool]
    fingerprints: list[str]
    # The side of her shown, as a followed cow's (tracking.Track.view): she is only named from a side the herd has.
    view: str


def gallery_of(engine: Engine, model_id: str) -> Gallery:
    steps = engine.index(model_id)
    while True:
        try:
            next(steps)
        except StopIteration as finished:
            return finished.value


def load_queries(folder: Path, engine: Engine, names: dict[str, int]) -> tuple[list[Query], float]:
    """Crop the cow in every query image (the largest one when several are seen); returns the mean detection time."""
    queries, timings = [], []
    for path in sorted(item for item in folder.rglob("*") if item.suffix.lower() in PHOTO_TYPES + VIDEO_TYPES):
        crops, good, prints = [], [], []
        for _, image in read_media(path.read_bytes(), path.suffix, CLIP_FRAMES):
            started = time.perf_counter()
            detections = engine.detect(image)
            timings.append(time.perf_counter() - started)
            main = max(detections, key=lambda item: item.area, default=None)
            crops.append(image.crop(main.box) if main else image)
            good.append(weakness(main, image.width, image.height) is None)
            prints.append(fingerprint(image))
        cow = path.parent.name
        aspects = [crop.width / max(crop.height, 1) for crop in crops]
        shown = [aspect for aspect, clear in zip(aspects, good) if clear] or aspects
        queries.append(Query(str(path.relative_to(folder)), cow, names.get(cow.lower()), crops, good, prints,
                             view_of(float(np.median(shown)), 1.0) if shown else "head"))
    return queries, 1000 * float(np.mean(timings)) if timings else 0.0


def ranking(vector: np.ndarray, gallery: Gallery, excluded: np.ndarray) -> list[dict]:
    """Every herd cow with her score, best first (as recognition ranks them)."""
    similarities = gallery.vectors @ vector
    similarities[excluded] = -np.inf
    return [{"cow_id": cow_id, "score": score, "views": gallery.seen_from.get(cow_id, [])}
            for cow_id, score, _ in rank_cows(similarities, gallery.cow_ids)]


def outcomes(rows: list[dict], threshold: float, margin: float) -> dict:
    known = [row for row in rows if row["cow_id"] is not None]
    unknown = [row for row in rows if row["cow_id"] is None]
    decided = [(row, decide(row["matches"], threshold, margin, row["view"])) for row in rows]
    right = sum(1 for row, outcome in decided if row["cow_id"] is not None and outcome == "known"
                and row["matches"][0]["cow_id"] == row["cow_id"])
    wrong = sum(1 for row, outcome in decided if row["cow_id"] is not None and outcome == "known"
                and row["matches"][0]["cow_id"] != row["cow_id"])
    strangers = sum(1 for row, outcome in decided if row["cow_id"] is None and outcome == "known")
    rejected = sum(1 for row, outcome in decided if row["cow_id"] is None and outcome != "known")
    return {
        "threshold": round(threshold, 4),
        "known": len(known), "named_right": right, "named_wrong": wrong,
        "unknown": len(unknown), "strangers_named": strangers,
        "open_set_accuracy": round((right + rejected) / len(rows), 4) if rows else None,
    }


def evaluate(model: dict, gallery: Gallery, queries: list[Query], vectors: list[np.ndarray],
             threshold: float | None, margin: float) -> dict:
    rows, overlap = [], 0
    for query, vector in zip(queries, vectors):
        # A query image that is also a herd photo is only compared with the other photos, as on the Test page.
        excluded = np.isin(gallery.fingerprints, query.fingerprints)
        overlap += bool(excluded.any())
        rows.append({"file": query.file, "cow": query.cow, "cow_id": query.cow_id, "view": query.view,
                     "matches": ranking(vector, gallery, excluded)})
    known = [row for row in rows if row["cow_id"] is not None]
    rank1 = sum(1 for row in known if row["matches"] and row["matches"][0]["cow_id"] == row["cow_id"])
    used = threshold if threshold is not None else model["threshold"] or FALLBACK_THRESHOLD
    current = outcomes(rows, used, margin)
    candidates = sorted({round(row["matches"][0]["score"] + 1e-4, 4) for row in rows if row["matches"]})
    sweep = [outcomes(rows, value, margin) for value in candidates]
    # The lowest threshold that names at most TARGET_FALSE_ACCEPTS of the strangers, and the best one overall.
    safe = next((item for item in sweep if item["unknown"] and
                 item["strangers_named"] <= TARGET_FALSE_ACCEPTS * item["unknown"]), None)
    best = max(sweep, key=lambda item: item["open_set_accuracy"] or 0, default=None)
    return {
        "model": {key: model[key] for key in ("id", "name", "backbone", "threshold")},
        "margin": margin,
        "overlap": overlap,
        "rank1": round(rank1 / len(known), 4) if known else None,
        "rank1_ci": wilson(rank1, len(known)),
        **current,
        "named_right_ci": wilson(current["named_right"], current["known"]),
        "strangers_named_ci": wilson(current["strangers_named"], current["unknown"]),
        "threshold_for_target": safe and safe["threshold"],
        "best_threshold": best,
        "queries": [{"file": row["file"], "cow": row["cow"], "view": row["view"],
                     "best": row["matches"][0] if row["matches"] else None,
                     "lead": round(row["matches"][0]["score"] - row["matches"][1]["score"], 4)
                     if len(row["matches"]) > 1 else None} for row in rows],
    }


def run(library: Library, engine: Engine, folder: Path, model_ids: list[str] | None = None,
        threshold: float | None = None, margin: float = MARGIN) -> dict:
    names = {cow["number"]: cow["id"] for cow in library.cows() if cow["number"] is not None}
    queries, detect_ms = load_queries(folder, engine, names)
    if not queries:
        raise ValueError(f"Aucune photo ni vidéo dans {folder}.")
    reports = []
    for model in library.models():
        if model_ids and model["id"] not in model_ids:
            continue
        gallery = gallery_of(engine, model["id"])
        crops = [crop for query in queries for crop in query.crops]
        started = time.perf_counter()
        embedded = engine.embed(model["id"], crops)
        embed_ms = 1000 * (time.perf_counter() - started) / len(crops)
        vectors, start = [], 0
        for query in queries:
            views = embedded[start:start + len(query.crops)]
            start += len(query.crops)
            chosen = views[np.array(query.good)] if any(query.good) else views
            mean = chosen.mean(axis=0)
            vectors.append(mean / max(float(np.linalg.norm(mean)), 1e-8))
        report = evaluate(model, gallery, queries, vectors, threshold, margin)
        report["embed_ms_per_crop"] = round(embed_ms, 1)
        reports.append(report)
    return {"queries": len(queries), "detect_ms_per_image": round(detect_ms, 1), "models": reports}


def _rate(hits: int, total: int, interval: tuple[float, float] | None) -> str:
    if not total:
        return "-"
    return f"{hits}/{total} ({hits / total:.0%}, 95% CI {interval[0]:.0%}-{interval[1]:.0%})"


def main() -> None:
    parser = argparse.ArgumentParser(prog="vache-id-benchmark", description=__doc__.split("\n\n")[0])
    parser.add_argument("--queries", type=Path, required=True,
                        help="One subfolder per cow, named by ear tag; other subfolders are strangers.")
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("VACHE_ID_DATA", "data/library")))
    parser.add_argument("--model", action="append", help="Model id to test (default: every model).")
    parser.add_argument("--threshold", type=float, help="Use this threshold instead of each model's saved one.")
    parser.add_argument("--margin", type=float, default=MARGIN)
    parser.add_argument("--threads", type=int,
                        help="CPU threads for PyTorch and ONNX Runtime, e.g. 2 to mimic the t4g.small server.")
    parser.add_argument("--save-threshold", action="store_true",
                        help="Save, as each model's threshold, the lowest one naming at most 5%% of the strangers "
                             "(needs subfolders of cows outside the herd).")
    parser.add_argument("--json", type=Path, help="Also write the full report, with every query, to this file.")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    library = Library(args.data)
    device = default_device()
    # The same engine as the server: ONNX Runtime for the detector and for every model already exported.
    exports = OnDevice(library.root / "ondevice")
    engine = Engine(library, device, Detector(device, lambda: exports.detector(SERVER_PROPOSALS), args.threads),
                    exported=exports.model_path, threads=args.threads)
    report = run(library, engine, args.queries, args.model, args.threshold, args.margin)
    print(f"{report['queries']} queries · detection {report['detect_ms_per_image']} ms per image")
    for item in report["models"]:
        print(f"\n{item['model']['name']} ({item['model']['id']}) · threshold {item['threshold']} · margin "
              f"{item['margin']} · embedding {item['embed_ms_per_crop']} ms per crop")
        print(f"  Rank-1 (known cows)      {item['rank1']}  95% CI {item['rank1_ci']}")
        print(f"  named right (known)      {_rate(item['named_right'], item['known'], item['named_right_ci'])}")
        print(f"  named wrong (known)      {item['named_wrong']}/{item['known']}")
        print(f"  strangers named          {_rate(item['strangers_named'], item['unknown'], item['strangers_named_ci'])}")
        print(f"  open-set accuracy        {item['open_set_accuracy']}")
        print(f"  threshold for <= {TARGET_FALSE_ACCEPTS:.0%} strangers named: {item['threshold_for_target']}"
              f" · best threshold here: {item['best_threshold'] and item['best_threshold']['threshold']}")
        if item["overlap"]:
            print(f"  warning: {item['overlap']} queries are also herd photos; those photos were left out of their "
                  f"own search, but the queries should come from another day")
        if args.save_threshold:
            if item["threshold_for_target"] is None:
                print("  threshold not saved: the queries hold no cow outside the herd")
            else:
                library.update_model(item["model"]["id"], threshold=item["threshold_for_target"])
                print(f"  saved threshold {item['threshold_for_target']}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
