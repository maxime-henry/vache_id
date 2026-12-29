import base64
import json
import sqlite3
import struct
import tempfile
import time
import unittest
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import onnxruntime
import torch
from fastapi.testclient import TestClient
from PIL import Image

from vache_id import benchmark, census, eartags, evaluation, server
from vache_id.detection import Detection, is_cut, select, weakness
from vache_id.engine import Engine
from vache_id.evaluation import group_of, herd_report, retrieval_report, suggest_threshold
from vache_id.library import SCHEMA, Library
from vache_id.media import capture_day, read_media
from vache_id.server import create_app
from vache_id.tracking import Tracker
from vache_id.training import split_photos


def photo(seed: int, size: int = 96) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    with BytesIO() as buffer:
        Image.fromarray(pixels).save(buffer, format="PNG")
        return buffer.getvalue()


def png(pixels: np.ndarray) -> bytes:
    with BytesIO() as buffer:
        Image.fromarray(pixels.astype(np.uint8)).save(buffer, format="PNG")
        return buffer.getvalue()


def clip(path: Path, seconds: int) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 4, (64, 64))
    for index in range(seconds * 4):
        writer.write(np.full((64, 64, 3), index * 3, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


def shot(seed: int, day: str | None = None, size: tuple[int, int] = (96, 96)) -> bytes:
    """A JPEG, with the day it was taken in its EXIF when given."""
    pixels = np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    exif = Image.Exif()
    if day:
        exif.get_ifd(0x8769)[0x9003] = f"{day.replace('-', ':')} 10:00:00"
    with BytesIO() as buffer:
        Image.fromarray(pixels).save(buffer, format="JPEG", exif=exif)
        return buffer.getvalue()


def events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines()]


class TileDetector:
    """Sees one cow in each 96-pixel-wide tile, so a side-by-side image holds several cows."""

    def detect(self, image: Image.Image) -> list[Detection]:
        return [Detection((left, 0, left + 96, image.height), 0.9) for left in range(0, image.width, 96)]


class SightedTileDetector(TileDetector):
    """Like TileDetector, but sees no cow in a black frame."""

    def detect(self, image: Image.Image) -> list[Detection]:
        return super().detect(image) if np.asarray(image).max() > 20 else []


def local_client(app) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))


class ApiTests(unittest.TestCase):
    numbers = {"Daisy": "8034", "Bella": "8035", "Rosa": "8036"}

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.client = local_client(create_app(self.root / "library", pretrained=False))

    def cow(self, name: str, seeds: list[int]) -> dict:
        cow = self.client.post("/api/cows", json={"number": self.numbers[name], "name": name}).json()
        files = [("files", (f"{name}-{seed}.png", photo(seed), "image/png")) for seed in seeds]
        self.assertEqual(self.client.post(f"/api/cows/{cow['id']}/media", files=files).json()["added"], len(seeds))
        return cow

    def model(self) -> dict:
        # The untrained test network starts from the same weights whatever ran before it.
        torch.manual_seed(0)
        response = self.client.post("/api/models", json={"backbone": "resnet"})
        self.assertEqual(response.status_code, 201)
        return response.json()

    def test_deployed_app_blocks_local_tools_even_when_signed_in_on_loopback(self):
        model = self.model()
        client = local_client(create_app(self.root / "library", pretrained=False, password="test", deployed=True))
        self.assertEqual(client.post("/login", data={"password": "test"}, follow_redirects=False).status_code, 303)
        self.assertFalse(client.get("/api/status").json()["local_tools"])
        self.assertEqual(client.get("/api/model-options").json(),
                         [{"id": model["id"], "name": model["name"], "threshold": None, "default": True}])
        self.assertEqual(client.get("/api/cows").status_code, 200)

        path = f"/api/models/{model['id']}"
        for method, url in [
            ("GET", "/api/backbones"), ("GET", "/api/models"), ("POST", "/api/models"),
            ("PATCH", path), ("DELETE", path), ("POST", f"{path}/evaluate"),
            ("GET", "/api/training"), ("POST", "/api/training"), ("POST", "/api/training/plan"),
            ("GET", "/api/training/job"), ("POST", "/api/training/job/cancel"),
            ("GET", "/api/training/job/events"),
        ]:
            with self.subTest(method=method, url=url):
                self.assertEqual(client.request(method, url).status_code, 403)

    def test_local_tools_require_a_loopback_peer_and_address(self):
        self.assertTrue(self.client.get("/api/status").json()["local_tools"])
        self.assertEqual(self.client.get("/api/training").json(), [])
        lan = TestClient(self.client.app, base_url="http://localhost", client=("192.168.1.2", 50000),
                         headers={"X-Forwarded-For": "127.0.0.1"})
        for client, url in [(lan, ""), (self.client, "http://vache.example")]:
            with self.subTest(url=url):
                self.assertFalse(client.get(f"{url}/api/status").json()["local_tools"])
                self.assertEqual(client.get(f"{url}/api/models").status_code, 403)
                self.assertEqual(client.get(f"{url}/api/model-options").status_code, 200)

    def test_ingestion_deduplicates_and_reports_unreadable_files(self):
        cow = self.cow("Daisy", [1])
        self.assertEqual(self.client.post("/api/cows", json={"number": "8034", "name": "Other"}).status_code, 409)
        response = self.client.post(f"/api/cows/{cow['id']}/media", files=[
            ("files", ("again.png", photo(1), "image/png")),
            ("files", ("walk.avi", clip(self.root / "walk.avi", 3), "video/x-msvideo")),
            ("files", ("broken.jpg", b"not an image", "image/jpeg")),
        ]).json()
        self.assertEqual((response["added"], response["duplicates"]), (3, 1))
        self.assertEqual([item["file"] for item in response["files"] if item["error"]], ["broken.jpg"])

        # Streamed, a clip reports each image read, then the same result.
        stream = events(self.client.post(f"/api/cows/{cow['id']}/media?stream=true", files=[
            ("files", ("trot.avi", clip(self.root / "trot.avi", 2), "video/x-msvideo"))]))
        self.assertEqual([(event["type"], event.get("frames")) for event in stream],
                         [("reading", 1), ("reading", 2), ("done", None)])
        self.assertEqual((stream[-1]["added"], stream[-1]["duplicates"]), (0, 2))

        photos = self.client.get(f"/api/cows/{cow['id']}/photos").json()
        self.assertEqual([item["source"] for item in photos],
                         ["Daisy-1.png", "walk.avi · 0s", "walk.avi · 1s", "walk.avi · 2s"])
        image = self.client.get(f"/api/photos/{photos[0]['id']}/image?thumbnail=true")
        self.assertEqual(image.headers["content-type"], "image/jpeg")
        self.assertEqual(self.client.delete(f"/api/photos/{photos[0]['id']}").status_code, 204)
        self.assertEqual(self.client.get(f"/api/photos/{photos[0]['id']}/image").status_code, 404)
        self.assertEqual(self.client.get("/api/status").json()["photos"], 3)

    def test_recognition_streams_scores_and_ignores_the_identical_herd_photo(self):
        daisy = self.cow("Daisy", [1, 2])
        self.cow("Bella", [3, 4])
        model = self.model()
        self.assertTrue(model["default"])

        stream = events(self.client.post("/api/recognize", data={"model_id": model["id"]},
                                         files={"file": ("query.png", photo(1), "image/png")}))
        self.assertEqual([event["type"] for event in stream], ["model", "indexing", "gallery", "frame", "done"])
        frame = stream[3]
        photo_ids = {item["id"] for item in self.client.get(f"/api/cows/{daisy['id']}/photos").json()}
        self.assertEqual(len(frame["duplicates"]), 1)
        self.assertIn(frame["duplicates"][0], photo_ids)
        [cow] = frame["cows"]
        self.assertEqual((cow["box"], cow["detected"]), ([0, 0, 1, 1], False))
        self.assertNotIn(frame["duplicates"][0], [match["photo_id"] for match in cow["matches"]])
        self.assertEqual({match["name"] for match in cow["matches"]}, {"8034 · Daisy", "8035 · Bella"})
        self.assertEqual(len(cow["embedding"]), 512)
        self.assertEqual(len(stream[2]["points"]), 4)

        again = events(self.client.post("/api/recognize", data={"model_id": model["id"]},
                                        files={"file": ("query.png", photo(1), "image/png")}))
        self.assertNotIn("indexing", [event["type"] for event in again])

        report = events(self.client.post(f"/api/models/{model['id']}/evaluate"))[-1]
        self.assertEqual((report["type"], report["queries"], report["cows"]), ("report", 4, 2))
        updated = self.client.patch(f"/api/models/{model['id']}", json={"threshold": report["threshold"]}).json()
        self.assertEqual(updated["threshold"], report["threshold"])
        self.assertEqual(updated["metrics"]["evaluation"]["queries"], 4)

        health = events(self.client.post("/api/herd/health", data={"model_id": model["id"]}))[-1]
        self.assertEqual((health["type"], [(item["photos"], item["not_found"]) for item in health["cows"]]),
                         ("health", [(2, 0), (2, 0)]))

    def test_recognition_rejects_unsupported_files(self):
        model = self.model()
        response = self.client.post("/api/recognize", data={"model_id": model["id"]},
                                    files={"file": ("notes.txt", b"hello", "text/plain")})
        self.assertEqual(response.status_code, 415)

    def test_unnamed_cows_get_their_number_later_and_merge_with_the_cow_that_has_it(self):
        daisy = self.cow("Daisy", [1])
        stranger = self.client.post("/api/cows", json={}).json()
        self.assertEqual((stranger["number"], stranger["name"], stranger["label"]),
                         (None, None, f"Sans numéro #{stranger['id']}"))
        self.assertEqual([(cow["number"], cow["unnamed"]) for cow in self.client.get("/api/cows").json()],
                         [("8034", False), (None, True)])
        files = [("files", ("s.png", photo(2), "image/png"))]
        self.client.post(f"/api/cows/{stranger['id']}/media", files=files)

        self.assertEqual(self.client.patch(f"/api/cows/{stranger['id']}", json={"number": "8034"}).status_code, 409)
        merged = self.client.patch(f"/api/cows/{stranger['id']}", json={"number": "8034", "merge": True}).json()
        self.assertEqual((merged["id"], merged["name"], merged["photos"]), (daisy["id"], "Daisy", 2))
        self.assertEqual(self.client.get(f"/api/cows/{stranger['id']}").status_code, 404)

        # Merging a named cow into an unnamed one keeps the name.
        other = self.client.post("/api/cows", json={}).json()
        merged = self.client.post(f"/api/cows/{daisy['id']}/merge", json={"into": other["id"]}).json()
        self.assertEqual((merged["id"], merged["number"], merged["name"], merged["unnamed"], merged["photos"]),
                         (other["id"], "8034", "Daisy", False, 2))
        self.assertEqual(self.client.post(f"/api/cows/{other['id']}/merge", json={"into": other["id"]}).status_code, 400)

    def test_ear_tags_keep_leading_zeroes_and_names_do_not_identify_cows(self):
        first = self.client.post("/api/cows", json={"number": "008034", "name": "Margot"})
        second = self.client.post("/api/cows", json={"number": "8034", "name": "Margot"})
        self.assertEqual((first.status_code, second.status_code), (201, 201))
        self.assertEqual(first.json()["label"], "008034 · Margot")
        self.assertEqual(self.client.post("/api/cows", json={"number": "80A34"}).status_code, 400)
        self.assertEqual(self.client.post("/api/cows", json={"number": 8034}).status_code, 422)
        path = f"/api/cows/{first.json()['id']}"
        changed = self.client.patch(f"{path}/profile", json={"name": None}).json()
        self.assertEqual((changed["number"], changed["name"], changed["label"]), ("008034", None, "008034"))
        self.assertEqual(self.client.patch(path, json={"number": "9000"}).json()["number"], "9000")

    def test_cow_profile_persists_and_only_changes_the_submitted_fields(self):
        cow = self.client.post("/api/cows", json={"number": "8034"}).json()
        path = f"/api/cows/{cow['id']}"
        profile = f"{path}/profile"
        response = self.client.patch(profile, json={
            "birth_date": "2022-02-03", "milk_exclusions": {"ARD": "2026-01-07", "AVG": "2026-01-09"},
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["milk_exclusions"], {"ARD": "2026-01-07", "AVG": "2026-01-09"})
        for invalid in ({"milk_exclusions": {"WRONG": "2026-01-07"}}, {"birth_date": "2022-02-30"}):
            self.assertEqual(self.client.patch(profile, json=invalid).status_code, 422)
        self.assertEqual(self.client.patch("/api/cows/999/profile", json={"birth_date": None}).status_code, 404)
        response = self.client.patch(profile, json={"milk_exclusions": {"AVG": None}})
        self.assertEqual(response.json()["birth_date"], "2022-02-03")
        response = self.client.patch(profile, json={"birth_date": None})
        self.assertEqual(response.json()["milk_exclusions"], {"ARD": "2026-01-07"})
        restarted = local_client(create_app(self.root / "library", pretrained=False))
        self.assertEqual(restarted.get(path).json(), response.json())
        self.assertEqual(restarted.get("/api/cows").json(), [response.json()])

    def test_merging_cows_preserves_the_later_end_per_teat_and_the_known_birth_date(self):
        source = self.client.post("/api/cows", json={}).json()["id"]
        target = self.client.post("/api/cows", json={"number": "8034"}).json()["id"]
        self.client.patch(f"/api/cows/{source}/profile", json={
            "birth_date": "2022-02-03", "milk_exclusions": {"ARG": "2026-01-09", "ARD": "2026-01-07"},
        })
        self.client.patch(f"/api/cows/{target}/profile", json={
            "milk_exclusions": {"ARD": "2026-01-10", "AVD": "2026-01-06"},
        })
        response = self.client.post(f"/api/cows/{source}/merge", json={"into": target})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["birth_date"], "2022-02-03")
        self.assertEqual(response.json()["milk_exclusions"],
                         {"ARG": "2026-01-09", "ARD": "2026-01-10", "AVD": "2026-01-06"})

    def test_herds_saved_before_unnamed_cows_keep_their_cows_and_photos(self):
        root = self.root / "old"
        root.mkdir()
        with closing(sqlite3.connect(root / "library.sqlite3")) as db, db:
            db.execute("CREATE TABLE cows (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE,"
                       " created_at TEXT NOT NULL)")
            db.executescript(SCHEMA)
            db.execute("INSERT INTO cows (name, created_at) VALUES ('Daisy', 'then')")
            db.execute("INSERT INTO photos (cow_id, fingerprint, width, height, source, created_at)"
                       " VALUES (1, 'f', 1, 1, 'a.jpg', 'then')")
        library = Library(root)
        self.assertEqual([(cow["name"], cow["photos"]) for cow in library.cows()], [("Daisy", 1)])
        self.assertTrue(library.cow(1)["unnamed"])
        self.assertIsNone(library.cow(1)["birth_date"])
        self.assertEqual(library.cow(1)["milk_exclusions"], {})
        library.create_cow(None)
        library.delete_cow(1)
        self.assertEqual(library.photos(), [])

    def test_migrating_existing_profiles_keeps_numbers_names_photos_and_exclusions(self):
        root = self.root / "legacy"
        root.mkdir()
        with closing(sqlite3.connect(root / "library.sqlite3")) as db, db:
            db.execute("CREATE TABLE cows (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE COLLATE NOCASE,"
                       " created_at TEXT NOT NULL, birth_date TEXT, milk_exclusions TEXT NOT NULL DEFAULT '{}')")
            db.executescript(SCHEMA)
            db.executemany("INSERT INTO cows (id, name, created_at, birth_date, milk_exclusions) VALUES (?, ?, 'then', ?, ?)", [
                (3, "008034", "2020-04-01", '{"ARD":"2027-01-02"}'), (4, "Margot", None, "{}"),
                (5, None, None, "{}"), (20, "Deleted", None, "{}"),
            ])
            db.execute("DELETE FROM cows WHERE id = 20")
            db.execute("INSERT INTO photos (cow_id, fingerprint, width, height, source, created_at)"
                       " VALUES (3, 'f', 1, 1, 'a.jpg', 'then')")
        library = Library(root)
        self.assertEqual([(cow["id"], cow["number"], cow["name"]) for cow in library.cows()],
                         [(3, "008034", None), (5, None, None), (4, None, "Margot")])
        self.assertEqual(library.cow(3)["birth_date"], "2020-04-01")
        self.assertEqual(library.cow(3)["milk_exclusions"], {"ARD": "2027-01-02"})
        self.assertEqual(library.photos(3)[0]["cow"], "008034")
        self.assertEqual(library.create_cow("9000")["id"], 21)
        with library.connect() as db:
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_census_adds_known_cows_and_queues_each_stranger_once_for_the_operator(self):
        daisy = self.cow("Daisy", [1])
        model = self.model()
        # The untrained test network finds every image alike (0.99 and more): only near-exact views may match.
        self.client.patch(f"/api/models/{model['id']}", json={"threshold": 0.999})
        self.enterContext(patch.object(census, "MARGIN", 0.001))
        self.client = local_client(create_app(self.root / "library", pretrained=False, detector=TileDetector()))
        y, x = np.mgrid[0:96, 0:96]
        # A textured stranger: a smooth gradient would be turned away as a blurry view.
        spots = ((x // 6 + y // 6) % 2 * 200).astype(np.int64)
        tiles = {"daisy": np.array(Image.open(BytesIO(photo(1)))),
                 "stranger": np.stack([x * 2 + spots // 2, y * 2, 255 - x * 2 - spots // 2], axis=-1).clip(0, 255)
                 .astype(np.uint8)}

        def png(*names: str) -> bytes:
            with BytesIO() as buffer:
                Image.fromarray(np.hstack([tiles[name] for name in names])).save(buffer, format="PNG")
                return buffer.getvalue()

        def run() -> list[dict]:
            stream = events(self.client.post("/api/census", data={"model_id": model["id"]}, files=[
                ("files", ("pair.png", png("daisy", "stranger"), "image/png")),
                ("files", ("alone.png", png("stranger"), "image/png"))]))
            self.assertEqual(stream[-1]["type"], "done")
            return [event for event in stream if event["type"] == "cow"]

        first = run()
        queued = first[1]["pending_id"]
        self.assertEqual([(cow["file"], cow["action"], cow["cow_id"], cow["added"], cow.get("again")) for cow in first],
                         [("pair.png", "known", daisy["id"], 1, None), ("pair.png", "queued", None, 0, False),
                          ("alone.png", "queued", None, 0, True)])
        # No cow is made behind the operator's back: the stranger waits, seen in both files, with Daisy to compare.
        self.assertEqual(len(self.client.get("/api/cows").json()), 1)
        self.assertEqual(self.client.get("/api/status").json()["pending"], 1)
        [item] = self.client.get("/api/pending").json()
        self.assertEqual((item["id"], [view["source"] for view in item["views"]]), (queued, ["pair.png", "alone.png"]))
        self.assertEqual(item["matches"][0]["name"], "8034 · Daisy")
        thumbnail = self.client.get(f"/api/pending/views/{item['views'][0]['id']}/image?thumbnail=true")
        self.assertEqual(thumbnail.headers["content-type"], "image/jpeg")

        answered = self.client.post(f"/api/pending/{queued}/answer", json={"number": "8040"}).json()
        self.assertEqual((answered["cow"]["label"], answered["created"], answered["added"], answered["duplicates"]),
                         ("8040", True, 1, 1))
        self.assertEqual(self.client.get("/api/pending").json(), [])
        [crop] = self.client.get(f"/api/cows/{answered['cow']['id']}/photos").json()
        self.assertEqual((crop["source"], crop["box"], crop["origin"]), ("pair.png", [0, 0, 96, 96], "confirmed"))

        self.assertEqual([(cow["action"], cow["added"]) for cow in run()], [("known", 0)] * 3)
        self.assertEqual(self.client.get("/api/status").json()["pending"], 0)
        response = self.client.post("/api/census", data={"model_id": model["id"]},
                                    files=[("files", ("notes.txt", b"hi", "text/plain"))])
        self.assertEqual(response.status_code, 415)

    def test_queued_cows_join_the_cow_named_keeping_only_the_chosen_views_or_are_dismissed(self):
        daisy = self.cow("Daisy", [1])
        library = Library(self.root / "library")
        views = [(Image.open(BytesIO(photo(seed))).convert("RGB"), f"barn.mov · {seed}s") for seed in (21, 22, 23)]
        first = library.add_pending("barn.mov", views, reason="inconnue du troupeau", model_id=None, vector=None,
                                    reads=[{"view": 0, "number": "8034", "score": 0.8}])
        second = library.add_pending("barn.mov", views[:1], reason="inconnue du troupeau", reads=[], model_id=None,
                                     vector=None)
        listed = self.client.get("/api/pending").json()[0]
        self.assertEqual(listed["tags"]["suggestions"],
                         [{"cow_id": daisy["id"], "number": "8034", "read": "8034", "exact": True}])

        keep = [view["id"] for view in first["views"][1:]]
        answered = self.client.post(f"/api/pending/{first['id']}/answer", json={"cow_id": daisy["id"], "keep": keep})
        self.assertEqual((answered.json()["added"], answered.json()["created"]), (2, False))
        self.assertEqual([photo["source"] for photo in self.client.get(f"/api/cows/{daisy['id']}/photos").json()],
                         ["Daisy-1.png", "barn.mov · 22s", "barn.mov · 23s"])
        self.assertEqual(self.client.post(f"/api/pending/{first['id']}/answer", json={}).status_code, 404)
        self.assertEqual(self.client.post(f"/api/pending/{second['id']}/answer", json={"keep": []}).status_code, 400)
        self.assertEqual(self.client.delete(f"/api/pending/{second['id']}").status_code, 204)
        self.assertEqual((self.client.get("/api/pending").json(), list(library.pending_dir.iterdir())), ([], []))

    def test_dismissing_all_drops_only_the_queued_cows_listed(self):
        library = Library(self.root / "library")
        view = [(Image.open(BytesIO(photo(31))).convert("RGB"), "barn.mov · 1s")]
        seen = [library.add_pending("barn.mov", view, reason="inconnue du troupeau", reads=[], model_id=None,
                                    vector=None)["id"] for _ in range(2)]
        later = library.add_pending("barn.mov", view, reason="inconnue du troupeau", reads=[], model_id=None, vector=None)
        dismissed = self.client.post("/api/pending/dismiss", json={"ids": [*seen, seen[0], 999]}).json()
        self.assertEqual(dismissed, {"dismissed": 2})
        self.assertEqual([item["id"] for item in self.client.get("/api/pending").json()], [later["id"]])

    def test_census_names_a_cow_from_her_ear_tag_read_twice_and_asks_when_two_tags_disagree(self):
        self.cow("Daisy", [1])
        bella = self.cow("Bella", [3])
        model = self.model()
        self.client.patch(f"/api/models/{model['id']}", json={"threshold": 0.999})

        class Tags:
            """Reads the numbers given, one view after the other."""
            def __init__(self, *numbers: str):
                self.numbers = list(numbers)

            def read(self, image: Image.Image) -> list[eartags.Reading]:
                return [eartags.Reading(self.numbers.pop(0), 0.9)] if self.numbers else []

        y, x = np.mgrid[0:96, 0:96]
        tile = np.stack([x * 2 + (x // 6 + y // 6) % 2 * 100, y * 2, 255 - x * 2], axis=-1).clip(0, 255).astype(np.uint8)
        writer = cv2.VideoWriter(str(self.root / "cow.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 4, (96, 96))
        for _ in range(12):
            writer.write(cv2.cvtColor(tile, cv2.COLOR_RGB2BGR))
        writer.release()
        files = [("files", ("cow.avi", (self.root / "cow.avi").read_bytes(), "video/x-msvideo"))]

        def run(*numbers: str) -> dict:
            self.client = local_client(create_app(self.root / "library", pretrained=False, detector=TileDetector(),
                                                  tag_reader=Tags(*numbers)))
            stream = events(self.client.post("/api/census", data={"model_id": model["id"]}, files=files))
            [cow] = [event for event in stream if event["type"] == "cow"]
            return cow

        once = run("8035")
        self.assertEqual((once["action"], once["tags"]["suggestions"][0]["number"]), ("queued", "8035"))
        [queued] = self.client.get("/api/pending").json()
        self.assertEqual(queued["tags"]["suggestions"][0]["number"], "8035")
        twice = run("8035", "8035")
        self.assertEqual((twice["action"], twice["cow_id"], twice["added"]), ("tag", bella["id"], 1))
        self.assertEqual(self.client.get(f"/api/cows/{bella['id']}/photos").json()[-1]["origin"], "tag")
        mixed = run("8034", "8035")
        self.assertEqual((mixed["action"], mixed["reason"]), ("queued", "plusieurs boucles lues : 8034 et 8035"))

    def test_census_cuts_cows_from_the_full_resolution_frame(self):
        class LeftHalfDetector:
            def detect(self, image: Image.Image) -> list[Detection]:
                self.seen = image.size
                return [Detection((0, 0, image.width // 2, image.height), 0.9)]

        self.cow("Daisy", [1])
        model = self.model()
        detector = LeftHalfDetector()
        self.client = local_client(create_app(self.root / "library", pretrained=False, detector=detector))
        big = png(np.random.default_rng(5).integers(0, 255, (1000, 2000, 3)))
        stream = events(self.client.post("/api/census", data={"model_id": model["id"]},
                                         files=[("files", ("big.png", big, "image/png"))]))
        [cow] = [event for event in stream if event["type"] == "cow"]
        # Found on the 1280-pixel copy, but cut from the 2000-pixel original.
        self.assertEqual(detector.seen, (1280, 640))
        [crop] = [item for item in self.client.get(f"/api/cows/{cow['cow_id']}/photos").json()
                  if item["source"] == "big.png"]
        self.assertEqual((crop["width"], crop["height"]), (1000, 1000))

    def test_census_spools_uploads_to_disk_and_removes_them(self):
        self.cow("Daisy", [1])
        model = self.model()
        spool = self.root / "spool"
        spool.mkdir()
        self.enterContext(patch.object(tempfile, "tempdir", str(spool)))
        stream = events(self.client.post("/api/census", data={"model_id": model["id"]},
                                         files=[("files", ("cow.png", photo(3), "image/png"))]))
        self.assertEqual(stream[-1]["type"], "done")
        self.assertEqual(list(spool.iterdir()), [])
        with patch("vache_id.server.MAX_SPOOLED_BYTES", 100):
            response = self.client.post("/api/census", data={"model_id": model["id"]},
                                        files=[("files", ("cow.png", photo(3), "image/png"))])
        self.assertEqual(response.status_code, 413)
        self.assertEqual(list(spool.iterdir()), [])

    def test_a_tested_cow_can_join_the_herd_as_a_new_unnamed_cow(self):
        daisy = self.cow("Daisy", [1])
        model = self.model()
        stream = events(self.client.post("/api/recognize", data={"model_id": model["id"]},
                                         files={"file": ("query.png", photo(7), "image/png")}))
        capture, done = stream[0]["capture"], stream[-1]
        self.assertEqual((stream[3]["cows"][0]["views"], done["new_cow_views"]), (1, 1))
        url = f"/api/captures/{capture}/save"

        saved = self.client.post(url, json={"track": 1}).json()
        self.assertEqual((saved["cow"]["unnamed"], saved["cow"]["photos"], saved["added"]), (True, 1, 1))
        self.assertEqual(self.client.post(url, json={"track": 1}).status_code, 409)
        self.assertEqual(self.client.post(url, json={"track": 1, "cow_id": daisy["id"]}).json()["added"], 0)
        self.assertEqual(self.client.post(url, json={"track": 2}).status_code, 400)
        self.assertEqual(self.client.post("/api/captures/gone/save", json={"track": 1}).status_code, 404)

    def test_a_tested_cow_joins_the_cow_the_operator_names_with_her_misread_tag_suggested(self):
        bella = self.cow("Bella", [3])
        model = self.model()

        class Tags:
            def read(self, image: Image.Image) -> list[eartags.Reading]:
                return [eartags.Reading("2035", 0.7)]

        self.client = local_client(create_app(self.root / "library", pretrained=False, tag_reader=Tags()))
        stream = events(self.client.post("/api/recognize", data={"model_id": model["id"]},
                                         files={"file": ("query.png", photo(7), "image/png")}))
        [tags] = [event for event in stream if event["type"] == "tags"]
        self.assertEqual((tags["track"], tags["cow_id"], tags["suggestions"], tags["number"]),
                         (1, None, [{"cow_id": bella["id"], "number": "8035", "read": "2035", "exact": False}], None))
        url = f"/api/captures/{stream[0]['capture']}/save"
        saved = self.client.post(url, json={"track": 1, "number": "8050"}).json()
        self.assertEqual((saved["cow"]["label"], saved["created"], saved["added"]), ("8050", True, 1))
        again = self.client.post(url, json={"track": 1, "number": "8050"}).json()
        self.assertEqual((again["cow"]["id"], again["created"], again["added"]), (saved["cow"]["id"], False, 0))

    def test_a_cow_identified_on_the_phone_joins_the_herd_with_the_good_views_it_sends(self):
        daisy = self.cow("Daisy", [1])
        crop = lambda seed, size=200: ("files", (f"crop{seed}.png", photo(seed, size), "image/png"))
        sent = self.client.post("/api/confirmations", data={"cow_id": daisy["id"], "source": "capture.jpg"},
                                files=[crop(30), crop(31, 50)]).json()
        self.assertEqual((sent["added"], sent["rejected"], sent["created"]), (1, 1, False))
        added = self.client.get(f"/api/cows/{daisy['id']}/photos").json()[-1]
        self.assertEqual((added["source"], added["origin"], added["box"]), ("capture.jpg", "confirmed", [0, 0, 200, 200]))
        made = self.client.post("/api/confirmations", data={"number": "8060"}, files=[crop(32)]).json()
        self.assertEqual((made["cow"]["label"], made["created"]), ("8060", True))
        refused = self.client.post("/api/confirmations", data={"number": "8061"}, files=[crop(33, 50)])
        self.assertEqual((refused.status_code, "trop peu de pixels" in refused.json()["detail"]), (400, True))
        self.assertIsNone(Library(self.root / "library").cow_by_number("8061"))

    def test_the_herd_is_recalibrated_odd_photos_set_aside_repeated_frames_left_out_and_retraining_suggested(self):
        model = self.model()
        library = Library(self.root / "library")
        rng = np.random.default_rng(0)
        directions = rng.normal(size=(4, 32))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        vectors, photos = {}, []
        for index in range(4):
            cow = self.client.post("/api/cows", json={"number": f"900{index}"}).json()
            for shot in range(6):
                image = Image.open(BytesIO(photo(100 * index + shot))).convert("RGB")
                # Four frames of a census clip, and two photos taken another time.
                source = f"barn{index}.mov · {shot}s" if shot < 4 else f"{index}-{shot}.jpg"
                taken = {"captured_on": "2026-12-01" if shot < 4 else "2026-12-02", "captured_known": True}
                photo_id = library.add_photo(cow["id"], image, source, [0, 0, 96, 96], taken=taken)["id"]
                vector = directions[index] + 0.1 * rng.normal(size=32)
                vectors[photo_id] = vector / np.linalg.norm(vector)
                photos.append(photo_id)
        # The census track of the first cow took the fourth one in one frame: it fits her other frames far worse.
        odd = photos[0]
        vectors[odd] = directions[3]
        # Two frames of her clip show the same view, and so do her two photos of another time (not of one clip).
        repeat = photos[2]
        vectors[repeat], vectors[photos[5]] = vectors[photos[1]], vectors[photos[4]]
        library.store_embeddings(model["id"], vectors.items())
        recalibrate = self.client.app.state.recalibrate

        calibration = recalibrate()
        self.assertEqual((calibration["source"], calibration["queries"], calibration["cows"], calibration["set_aside"],
                          calibration["redundant"]), ("auto", 22, 4, 1, 1))
        self.assertEqual(library.model(model["id"])["threshold"], calibration["suggested"])
        first = self.client.get("/api/cows").json()[0]
        self.assertEqual((first["set_aside"], first["days"], first["views"]), (1, 2, {"head": 4, "flank": 0}))
        self.assertEqual(first["missions"], ["no_flank", "low_res", "set_aside"])
        self.assertEqual([photo["id"] for photo in library.photos(first["id"]) if photo["redundant"]], [repeat])

        for kept in (odd, repeat):
            self.assertEqual(self.client.post(f"/api/photos/{kept}/keep").status_code, 204)
        recalibrate()
        # The kept frame is now the one used, and its twin the one left out.
        self.assertEqual([(photo["id"], photo["set_aside"]) for photo in library.photos(first["id"])
                          if photo["set_aside"] or photo["redundant"]], [(photos[1], False)])
        self.client.patch(f"/api/models/{model['id']}", json={"threshold": 0.5})
        self.assertEqual((recalibrate()["source"], library.model(model["id"])["threshold"]), ("manual", 0.5))
        self.client.patch(f"/api/models/{model['id']}", json={"auto_threshold": True})
        suggested = recalibrate()["suggested"]
        self.assertEqual(library.model(model["id"])["threshold"], suggested)

        self.assertEqual(self.client.get("/api/status").json()["retraining"]["new_photos"], 0)
        self.client.post("/api/confirmations", data={"cow_id": first["id"]},
                         files=[("files", ("crop.png", photo(500, 200), "image/png"))])
        with patch.object(server, "RETRAIN_PHOTOS", 1):
            retraining = self.client.get("/api/status").json()["retraining"]
        self.assertEqual((retraining["new_photos"], retraining["ready"]), (1, True))

    def test_photos_of_one_day_never_calibrate_the_threshold(self):
        model = self.model()
        self.client.patch(f"/api/models/{model['id']}", json={"threshold": 0.7, "auto_threshold": True})
        library = Library(self.root / "library")
        rng = np.random.default_rng(0)
        vectors = {}
        for index in range(4):
            cow = library.create_cow(f"900{index}")
            for number in range(6):
                image = Image.open(BytesIO(photo(100 * index + number))).convert("RGB")
                taken = {"captured_on": "2026-12-01", "captured_known": number > 0}
                added = library.add_photo(cow["id"], image, f"{number}.jpg", [0, 0, 96, 96], taken=taken)
                vector = rng.normal(size=32)
                vectors[added["id"]] = vector / np.linalg.norm(vector)
        library.store_embeddings(model["id"], vectors.items())
        calibration = self.client.app.state.recalibrate()
        self.assertEqual((calibration["queries"], calibration["cows"], calibration["suggested"]), (0, 0, None))
        self.assertEqual(library.model(model["id"])["threshold"], 0.7)
        report = events(self.client.post(f"/api/models/{model['id']}/evaluate"))[-1]
        self.assertEqual((report["basis"], report["by_day"]["other_day"]), ("all", None))
        self.assertEqual((report["by_day"]["same_day"]["queries"], report["by_day"]["same_day"]["query_cows"]), (24, 4))

        # Another known day for each cow: both accuracies are told apart, and the threshold follows the other days.
        with library.connect() as db:
            db.execute("UPDATE photos SET captured_on = '2026-12-05', captured_known = 1 WHERE source IN ('4.jpg', '5.jpg')")
        report = events(self.client.post(f"/api/models/{model['id']}/evaluate"))[-1]
        self.assertEqual((report["basis"], report["by_day"]["other_day"]["queries"]), ("other_day", 24))
        self.assertEqual(self.client.app.state.recalibrate()["queries"], 24)

    def test_herds_saved_before_capture_days_date_their_photos_from_the_upload_as_an_estimate(self):
        root = self.root / "older"
        root.mkdir()
        dated = ",\n    captured_on TEXT,\n    captured_known INTEGER NOT NULL DEFAULT 0,\n    side TEXT"
        self.assertEqual(SCHEMA.count(dated), 2)
        with closing(sqlite3.connect(root / "library.sqlite3")) as db, db:
            db.executescript(SCHEMA.replace(dated, ""))
            db.execute("INSERT INTO cows (number, created_at) VALUES ('8034', '2026-11-02T10:00:00+00:00')")
            db.execute("INSERT INTO photos (cow_id, fingerprint, width, height, source, created_at)"
                       " VALUES (1, 'f', 300, 100, 'a.jpg', '2026-11-03T10:00:00+00:00')")
            db.execute("INSERT INTO pending (source, created_at, tags) VALUES ('b.mov', '2026-11-04T10:00:00+00:00', '{\"reads\": []}')")
            db.execute("INSERT INTO pending_views (pending_id, source, width, height) VALUES (1, 'b.mov', 10, 10)")
        for _ in range(2):  # Opening it again changes nothing.
            library = Library(root)
            [old] = library.photos()
            self.assertEqual((old["captured_on"], old["captured_known"], old["side"]), ("2026-11-03", False, None))
            [view] = library.pending_item(1)["views"]
            self.assertEqual((view["captured_on"], view["captured_known"]), ("2026-11-04", False))
        self.assertEqual((library.cow(1)["days"], library.cow(1)["sides"]), (1, {"left": 0, "right": 0, "unknown": 1}))

    def test_the_capture_day_follows_uploads_census_queue_and_offline_answers(self):
        cow = self.client.post("/api/cows", json={"number": "8034"}).json()
        url = f"/api/cows/{cow['id']}/media"
        days = lambda cow_id: [(item["captured_on"], item["captured_known"])
                               for item in self.client.get(f"/api/cows/{cow_id}/photos").json()]
        files = [("files", (f"{seed}.jpg", contents, "image/jpeg"))
                 for seed, contents in ((1, shot(1, "2026-11-01")), (2, shot(2)), (3, shot(3)))]
        self.client.post(url, files=files, data={"taken": ["~2026-12-01", "2026-11-05", "~2026-11-06"]})
        self.assertEqual(days(cow["id"]), [("2026-11-01", True), ("2026-11-05", True), ("2026-11-06", False)])
        self.client.post(f"{url}?stream=true", files=[("files", ("4.jpg", shot(4, "2026-11-01"), "image/jpeg"))],
                         data={"filmed_on": "2026-10-20"})
        self.assertEqual(days(cow["id"])[-1], ("2026-10-20", True))
        future = (datetime.now(UTC).date() + timedelta(days=9)).isoformat()
        self.assertEqual(self.client.post(url, files=files, data={"filmed_on": future}).status_code, 422)

        model = self.model()
        self.client.patch(f"/api/models/{model['id']}", json={"threshold": 1})
        self.client = local_client(create_app(self.root / "library", pretrained=False, detector=TileDetector()))
        stream = events(self.client.post("/api/census", data={"model_id": model["id"], "taken": ["~2026-11-09"]},
                                         files=[("files", ("s.jpg", shot(9, "2026-11-08"), "image/jpeg"))]))
        [queued] = [event["pending_id"] for event in stream if event["type"] == "cow"]
        [item] = self.client.get("/api/pending").json()
        self.assertEqual((item["views"][0]["captured_on"], item["views"][0]["captured_known"]), ("2026-11-08", True))
        view = item["views"][0]["id"]
        self.assertEqual(self.client.patch(f"/api/pending/views/{view}", json={"side": "left"}).status_code, 204)
        answered = self.client.post(f"/api/pending/{queued}/answer", json={"number": "8040"}).json()
        [kept] = self.client.get(f"/api/cows/{answered['cow']['id']}/photos").json()
        self.assertEqual((kept["captured_on"], kept["captured_known"], kept["side"]), ("2026-11-08", True, "left"))

        sent = self.client.post("/api/confirmations", data={"number": "8050", "taken": "2026-11-12"},
                                files=[("files", ("vue.jpg", shot(12), "image/jpeg"))]).json()
        self.assertEqual(days(sent["cow"]["id"]), [("2026-11-12", True)])

    def test_flanks_are_told_apart_and_the_missing_one_is_asked_for(self):
        cow = self.client.post("/api/cows", json={"number": "8034"}).json()
        self.client.post(f"/api/cows/{cow['id']}/media", files=[
            ("files", (f"{seed}.jpg", shot(seed, "2026-11-01", (400, 200)), "image/jpeg")) for seed in (1, 2)])
        path = f"/api/cows/{cow['id']}"
        first, second = [item["id"] for item in self.client.get(f"{path}/photos").json()]

        def flanks() -> tuple:
            missions = self.client.get(path).json()["missions"]
            return tuple(key for key in missions if key in ("side_unknown", "no_left", "no_right"))

        self.assertEqual(flanks(), ("side_unknown",))
        self.assertEqual(self.client.patch(f"/api/photos/{first}", json={"side": "left"}).status_code, 204)
        self.assertEqual(flanks(), ("side_unknown",))
        self.client.patch(f"/api/photos/{second}", json={"side": "left"})
        self.assertEqual(flanks(), ("no_right",))
        self.client.patch(f"/api/photos/{second}", json={"side": "right"})
        self.assertEqual((flanks(), self.client.get(path).json()["sides"]), ((), {"left": 1, "right": 1, "unknown": 0}))
        self.client.patch(f"/api/photos/{second}", json={"side": None})
        self.assertEqual(flanks(), ("side_unknown",))
        self.assertEqual(self.client.patch(f"/api/photos/{first}", json={"side": "top"}).status_code, 422)
        self.assertEqual(self.client.patch("/api/photos/999", json={"side": "left"}).status_code, 404)

    def test_live_ear_tag_readings_add_up_and_an_absent_reader_says_so(self):
        crop = {"file": ("vache.jpg", shot(1), "image/jpeg")}
        self.assertEqual(self.client.post("/api/tags/read", files=crop).status_code, 503)
        daisy = self.cow("Daisy", [1])
        self.cow("Bella", [3])

        class Tags:
            number = "8034"

            def read(self, image: Image.Image) -> list[eartags.Reading]:
                return [eartags.Reading(self.number, 0.9)]

        tags = Tags()
        self.client = local_client(create_app(self.root / "library", pretrained=False, tag_reader=tags))

        def read(view: int, reads: list, **data) -> dict:
            return self.client.post("/api/tags/read", files=crop,
                                    data={"view": view, "reads": json.dumps(reads), **data}).json()

        once = read(0, [])
        self.assertEqual((once["cow_id"], once["suggestions"][0]["name"]), (None, "8034 · Daisy"))
        self.assertIsNone(read(0, once["reads"])["cow_id"])  # The same view again is no second reading.
        self.assertIsNone(read(1, once["reads"], good=False)["cow_id"])
        twice = read(1, once["reads"])
        self.assertEqual((twice["cow_id"], twice["name"]), (daisy["id"], "8034 · Daisy"))
        tags.number = "8035"
        self.assertEqual(read(2, twice["reads"])["conflict"], ["8034", "8035"])
        self.assertEqual(self.client.post("/api/tags/read", files=crop, data={"reads": "[1]"}).status_code, 422)

        class Missing(Tags):
            def available(self) -> bool:
                return False

        self.client = local_client(create_app(self.root / "library", pretrained=False, tag_reader=Missing()))
        self.assertEqual(self.client.post("/api/tags/read", files=crop).status_code, 503)

    def test_census_asks_when_the_ear_tag_and_the_coat_name_two_cows(self):
        self.cow("Daisy", [1])
        self.cow("Bella", [3])
        model = self.model()
        self.client.patch(f"/api/models/{model['id']}", json={"threshold": 0.5})
        self.enterContext(patch.object(census, "MARGIN", 0))

        class Tags:
            def read(self, image: Image.Image) -> list[eartags.Reading]:
                return [eartags.Reading("8035", 0.9)]

        self.client = local_client(create_app(self.root / "library", pretrained=False, detector=TileDetector(),
                                              tag_reader=Tags()))
        frame = cv2.cvtColor(np.array(Image.open(BytesIO(photo(1)))), cv2.COLOR_RGB2BGR)
        writer = cv2.VideoWriter(str(self.root / "cow.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 4, (96, 96))
        for _ in range(12):
            writer.write(frame)
        writer.release()
        stream = events(self.client.post("/api/census", data={"model_id": model["id"]}, files=[
            ("files", ("cow.avi", (self.root / "cow.avi").read_bytes(), "video/x-msvideo"))]))
        [cow] = [event for event in stream if event["type"] == "cow"]
        self.assertEqual((cow["action"], cow["added"], cow["reason"]),
                         ("queued", 0, "la boucle dit 8035 · Bella, la robe dit 8034 · Daisy"))

    def test_each_detected_cow_is_framed_tracked_and_recognized_on_its_own(self):
        self.cow("Daisy", [1])
        self.cow("Bella", [3])
        model = self.model()
        self.client = local_client(create_app(self.root / "library", pretrained=False, detector=TileDetector()))
        pair = np.hstack([np.array(Image.open(BytesIO(photo(seed)))) for seed in (1, 3)])

        with BytesIO() as buffer:
            Image.fromarray(pair).save(buffer, format="PNG")
            stream = events(self.client.post("/api/recognize", data={"model_id": model["id"]},
                                             files={"file": ("pair.png", buffer.getvalue(), "image/png")}))
        self.assertEqual([event["type"] for event in stream][:2], ["model", "locating"])
        self.assertEqual([item["box"] for item in self.client.get("/api/cows/1/photos").json()], [[0, 0, 96, 96]])
        cows = next(event for event in stream if event["type"] == "frame")["cows"]
        self.assertEqual([(cow["track"], cow["box"], cow["detected"]) for cow in cows],
                         [(1, [0, 0, 0.5, 1], True), (2, [0.5, 0, 1, 1], True)])
        self.assertEqual([cow["matches"][0]["name"] for cow in cows], ["8034 · Daisy", "8035 · Bella"])
        self.assertTrue(all(cow["matches"][0]["score"] > 0.999 for cow in cows))

        writer = cv2.VideoWriter(str(self.root / "pair.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 4, (192, 96))
        for _ in range(12):
            writer.write(cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
        writer.release()
        stream = events(self.client.post("/api/recognize", data={"model_id": model["id"]},
                                         files={"file": ("pair.avi", (self.root / "pair.avi").read_bytes(), "video/x-msvideo")}))
        frames = [event for event in stream if event["type"] == "frame"]
        self.assertEqual([[(cow["track"], cow["frames"]) for cow in frame["cows"]] for frame in frames],
                         [[(1, 1), (2, 1)], [(1, 2), (2, 2)], [(1, 3), (2, 3)]])
        self.assertEqual(stream[-1], {"type": "done", "frames": 3, "tracks": 2, "new_cow_views": 2})

    def test_live_camera_follows_each_cow_frame_after_frame_until_the_session_closes(self):
        self.cow("Daisy", [1])
        self.cow("Bella", [3])
        model = self.model()
        self.client = local_client(create_app(self.root / "library", pretrained=False, detector=SightedTileDetector()))
        pair, blank = BytesIO(), BytesIO()
        Image.fromarray(np.hstack([np.array(Image.open(BytesIO(photo(seed)))) for seed in (1, 3)])).save(pair, format="JPEG")
        Image.new("RGB", (192, 96)).save(blank, format="JPEG")

        stream = events(self.client.post("/api/live", data={"model_id": model["id"]}))
        self.assertEqual([stream[0]["type"], stream[-1]["type"]], ["model", "session"])
        self.assertEqual((stream[-1]["photos"], stream[-1]["cows"]), (2, 2))
        url = f"/api/live/{stream[-1]['id']}/frame"
        send = lambda image: self.client.post(url, files={"file": ("frame.jpg", image.getvalue(), "image/jpeg")})

        seen = [send(image).json() for image in (pair, blank, pair)]
        self.assertEqual([result["index"] for result in seen], [1, 2, 3])
        self.assertEqual(seen[1]["cows"], [])
        self.assertEqual([[(cow["track"], cow["frames"], cow["matches"][0]["name"]) for cow in result["cows"]]
                          for result in (seen[0], seen[2])],
                         [[(1, 1, "8034 · Daisy"), (2, 1, "8035 · Bella")],
                          [(1, 2, "8034 · Daisy"), (2, 2, "8035 · Bella")]])
        self.assertEqual(seen[2]["cows"][1]["box"], [0.5, 0, 1, 1])
        self.assertEqual(send(BytesIO(b"not an image")).status_code, 400)

        self.assertEqual(self.client.delete(url.removesuffix("/frame")).status_code, 204)
        self.assertEqual(send(pair).status_code, 404)

    def test_phone_gets_the_herd_and_a_model_that_embeds_like_the_server(self):
        self.cow("Daisy", [1])
        self.cow("Bella", [3])
        model = self.model()
        query = {"file": ("query.png", photo(5), "image/png")}
        before = events(self.client.post("/api/recognize", data={"model_id": model["id"]}, files=query))

        stream = events(self.client.post("/api/live/gallery", data={"model_id": model["id"]}))
        # The herd was indexed by the recognition above.
        self.assertEqual([event["type"] for event in stream], ["model", "preparing", "gallery"])
        gallery = stream[-1]
        # Without the real detector the phone, like the server, takes the whole frame as one cow.
        self.assertIsNone(gallery["detector"])
        self.assertEqual(sorted(gallery["names"].values()), ["8034 · Daisy", "8035 · Bella"])
        vectors = np.frombuffer(base64.b64decode(gallery["vectors"]), dtype="<f4").reshape(-1, gallery["dim"])
        self.assertEqual(vectors.shape, (2, 512))

        response = self.client.get(gallery["model"]["url"])
        self.assertEqual(response.status_code, 200)
        self.assertIn("immutable", response.headers["cache-control"])
        session = onnxruntime.InferenceSession(response.content)
        pixels = [np.asarray(Image.open(BytesIO(photo(seed))).resize((224, 224), Image.Resampling.BILINEAR),
                             dtype=np.float32).transpose(2, 0, 1) / 255 for seed in (1, 3)]
        embeddings = session.run(None, {"images": np.stack(pixels)})[0]
        rows = [gallery["cow_ids"].index(cow_id) for cow_id in sorted(gallery["cow_ids"])]
        np.testing.assert_allclose((embeddings * vectors[rows]).sum(axis=1), [1, 1], atol=2e-3)

        # Once exported, the server itself embeds with ONNX Runtime instead of PyTorch, to the same result.
        with patch("vache_id.engine.embed", side_effect=AssertionError("PyTorch was used")):
            after = events(self.client.post("/api/recognize", data={"model_id": model["id"]}, files=query))
        [before, after] = [next(event for event in stream if event["type"] == "frame")["cows"][0]["embedding"]
                           for stream in (before, after)]
        np.testing.assert_allclose(after, before, atol=2e-3)

        self.assertEqual(self.client.delete(f"/api/models/{model['id']}").status_code, 204)
        self.assertEqual(list((self.root / "library" / "ondevice").glob(f"{model['id']}.*")), [])

    def test_benchmark_names_known_cows_and_rejects_strangers_from_a_query_folder(self):
        y, x = np.mgrid[0:96, 0:96]
        gradient = np.stack([x * 2, y * 2, 255 - x * 2], axis=-1)
        daisy = self.client.post("/api/cows", json={"number": "8034", "name": "Daisy"}).json()
        self.client.post(f"/api/cows/{daisy['id']}/media", files=[("files", ("d.png", png(gradient), "image/png"))])
        self.cow("Bella", [3])
        model = self.model()
        folder = self.root / "queries"
        (folder / "8034").mkdir(parents=True)
        (folder / "stranger").mkdir()
        tweaked = gradient.copy()
        tweaked[0, 0] = [255, 0, 0]
        (folder / "8034" / "other-day.png").write_bytes(png(tweaked))
        # The herd photo itself is left out of its own query, as on the Test page.
        (folder / "8034" / "same.png").write_bytes(png(gradient))
        (folder / "stranger" / "s.png").write_bytes(png(np.full((96, 96, 3), (120, 80, 40))))

        library = Library(self.root / "library")
        report = benchmark.run(library, Engine(library, torch.device("cpu")), folder, threshold=0.9999, margin=0.001)
        [result] = report["models"]
        self.assertEqual((report["queries"], result["model"]["id"]), (3, model["id"]))
        self.assertEqual((result["known"], result["named_right"], result["named_wrong"]), (2, 1, 0))
        self.assertEqual((result["unknown"], result["strangers_named"]), (1, 0))
        self.assertEqual((result["rank1"], result["overlap"]), (0.5, 1))

    def test_dinov3_can_be_added_from_catalog_and_used_for_recognition(self):
        self.cow("Daisy", [1])
        first_model = self.model()
        catalog = self.client.get("/api/backbones").json()
        self.assertIn("dinov3", catalog)

        response = self.client.post("/api/models", json={"backbone": "dinov3"})
        self.assertEqual(response.status_code, 201, response.text)
        model = response.json()
        self.assertEqual(model["backbone_label"], catalog["dinov3"]["label"])
        self.assertFalse(model["default"])
        models = self.client.get("/api/models").json()
        self.assertEqual([item["id"] for item in models if item["default"]], [first_model["id"]])

        stream = events(self.client.post("/api/recognize", data={"model_id": model["id"]},
                                         files={"file": ("query.png", photo(2), "image/png")}))
        self.assertEqual([event["type"] for event in stream], ["model", "indexing", "gallery", "frame", "done"])
        cow = stream[3]["cows"][0]
        self.assertEqual(len(cow["embedding"]), 512)
        self.assertAlmostEqual(np.linalg.norm(cow["embedding"]), 1.0, places=3)
        self.assertEqual([match["name"] for match in cow["matches"]], ["8034 · Daisy"])

    def test_training_creates_a_child_model_with_held_out_metrics(self):
        self.cow("Daisy", [1, 2, 3])
        self.cow("Bella", [4, 5, 6])
        self.cow("Rosa", [7, 8, 9])
        base = self.model()
        settings = {"base_model_id": base["id"], "name": "Herd tuned", "scope": "head", "epochs": 1,
                    "cows_per_batch": 2, "photos_per_cow": 2, "holdout": 0.34, "unknown_cows": 0.34}
        plan = self.client.post("/api/training/plan", json=settings).json()
        job = self.client.post("/api/training", json=settings).json()
        deadline = time.monotonic() + 120
        while job["status"] in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.2)
            job = self.client.get(f"/api/training/{job['id']}").json()
        self.assertEqual(job["status"], "completed", job["error"])
        self.assertEqual(job["split"], {"cows": 2, "train": 4, "validation": 2, "unknown_cows": 1, "unknown": 3})
        # The form's preview of the run is the run's own split.
        self.assertEqual(plan, {**job["split"], "steps": job["steps"]})
        self.assertEqual(len(job["losses"]), 1)
        self.assertEqual(job["baseline"]["unknown_queries"], 3)
        self.assertIn("open_set_accuracy", job["epochs"][0])

        tuned = next(model for model in self.client.get("/api/models").json() if model["id"] == job["model_id"])
        self.assertEqual((tuned["name"], tuned["parent_id"]), ("Herd tuned", base["id"]))
        self.assertEqual(tuned["metrics"]["best_epoch"], 1)
        self.assertEqual(tuned["threshold"], tuned["metrics"]["epochs"][0]["threshold"])
        self.assertEqual(len(tuned["metrics"]["training_photo_ids"]), 4)
        # Its evaluation leaves out, as queries, the 4 photos it was trained on.
        report = events(self.client.post(f"/api/models/{tuned['id']}/evaluate"))[-1]
        self.assertEqual((report["queries"], report["training_photos"]), (5, 4))
        stream = events(self.client.post("/api/recognize", data={"model_id": tuned["id"]},
                                         files={"file": ("query.png", photo(9), "image/png")}))
        self.assertEqual(stream[-1]["type"], "done")

        self.assertEqual(self.client.delete(f"/api/models/{base['id']}").status_code, 204)
        self.assertIsNone(self.client.get("/api/models").json()[0]["parent_id"])

    def test_training_stops_early_once_held_out_photos_stop_improving(self):
        for name, seeds in (("Daisy", [1, 2, 3]), ("Bella", [4, 5, 6]), ("Rosa", [7, 8, 9])):
            self.cow(name, seeds)
        base = self.model()
        flat = {"queries": 2, "cows": 2, "rank1": 0.5, "mAP": 0.5, "threshold": 0.9}
        with patch("vache_id.training.summary", return_value=flat):
            job = self.client.post("/api/training", json={
                "base_model_id": base["id"], "name": "Patient", "scope": "head", "epochs": 5, "patience": 1,
                "cows_per_batch": 2, "photos_per_cow": 2, "holdout": 0.34, "unknown_cows": 0,
            }).json()
            deadline = time.monotonic() + 120
            while job["status"] in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(0.2)
                job = self.client.get(f"/api/training/{job['id']}").json()
        self.assertEqual(job["status"], "completed", job["error"])
        self.assertTrue(job["stopped_early"])
        self.assertEqual(([entry["epoch"] for entry in job["epochs"]], job["step"]), ([1, 2], job["steps"]))


class EvaluationTests(unittest.TestCase):
    def test_report_scores_cows_on_their_two_best_photos_and_scores_unknown_cows(self):
        vectors = np.array([[1, 0], [0.9, 0.436], [0, 1], [0.2, 0.98]], dtype=np.float32)
        cows = np.array([1, 1, 2, 2])
        report = retrieval_report(vectors, cows, vectors, cows, leave_one_out=True)
        self.assertEqual(report["rank1"], 1.0)
        self.assertEqual(report["genuine"], [0.9, 0.9, 0.98, 0.98])
        self.assertEqual(report["impostor"], [0.1, 0.5216, 0.218, 0.4036])
        self.assertGreater(report["threshold"], max(report["impostor"]))
        # One close photo (0.9, the other at 0.5) does not outweigh two that agree (0.8 and 0.79).
        ranked = evaluation.rank_cows(np.array([0.9, 0.5, 0.8, 0.79]), np.array([1, 1, 2, 2]))
        self.assertEqual([(cow, round(score, 3), row) for cow, score, row in ranked], [(2, 0.795, 2), (1, 0.7, 0)])

    def test_frames_of_one_clip_never_vouch_for_each_other(self):
        # Daisy: two frames of one clip and a photo from another day; Bella: one photo.
        vectors = np.array([[1, 0], [0.999, 0.045], [0.6, 0.8], [0, 1]], dtype=np.float32)
        cows = np.array([1, 1, 1, 2])
        photos = [{"id": 1, "source": "a.mov · 0s", "created_at": "2026-12-27T10:00:00+00:00"},
                  {"id": 2, "source": "a.mov · 1s", "created_at": "2026-12-27T10:00:00+00:00"},
                  {"id": 3, "source": "b.jpg", "created_at": "2026-12-20T10:00:00+00:00"},
                  {"id": 4, "source": "c.jpg", "created_at": "2026-12-20T10:00:00+00:00"}]
        groups = np.array([group_of(photo) for photo in photos])
        report = herd_report(cows, vectors, groups)
        # Frame 1 is scored against the photo of another day only, not against its twin frame (0.999).
        self.assertEqual((report["queries"], report["genuine"][0], report["clip_photos"]), (3, 0.6, 2))

        learned = herd_report(cows, vectors, groups, queries=np.array([True, False, False, True]))
        self.assertEqual((learned["queries"], learned["training_photos"]), (1, 2))
        with self.assertRaises(ValueError):
            herd_report(cows, vectors, groups, queries=np.zeros(4, dtype=bool))

    def test_only_photos_surely_of_other_days_count_as_cross_day_evidence(self):
        days = np.array(["2026-12-01", "2026-12-01", "2026-12-02", "2026-12-02", "2026-12-03"])
        known = np.array([True, False, True, False, False])
        apart = evaluation.different_days(days, known)
        pairs = {(a, b) for a in range(5) for b in range(a + 1, 5) if apart[a, b]}
        # Two known days, or an estimate (the latest it can be) before a known day. Not two estimates.
        self.assertEqual(pairs, {(0, 2), (1, 2)})
        self.assertTrue((apart == apart.T).all())
        self.assertEqual(evaluation.distinct_days(list(zip(days.tolist(), known.tolist()))), 2)
        self.assertEqual(evaluation.distinct_days([("2026-12-01", False), ("2026-12-02", True)]), 2)
        self.assertEqual(evaluation.distinct_days([("2026-12-01", False), ("2026-12-02", False)]), 1)
        self.assertEqual(evaluation.distinct_days([]), 0)

    def test_same_day_photos_of_other_cows_still_count_against_a_match(self):
        # Daisy on two days (0.6 alike), a same-day twin of her first photo, and Bella close to it that same day.
        vectors = np.array([[1, 0], [0.999, 0.045], [0.6, 0.8], [0.9, -0.436]], dtype=np.float32)
        reports = evaluation.day_reports(
            np.array([1, 1, 1, 2]), vectors, np.array(["#1", "#2", "#3", "#4"]), np.array([True, False, False, False]),
            np.array(["2026-12-01", "2026-12-01", "2026-12-02", "2026-12-01"]), np.ones(4, dtype=bool))
        other, same = reports["other_day"], reports["same_day"]
        self.assertEqual((other["genuine"], other["impostor"], other["rank1"]), ([0.6], [0.9], 0.0))
        self.assertEqual((same["genuine"], same["impostor"], same["rank1"]), ([0.999], [0.9], 1.0))

    def test_cows_seen_only_in_the_query_clip_leave_no_impossible_score(self):
        # Three cows filmed together in one clip, and one more photo of the first cow.
        vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.8, 0.6, 0]], dtype=np.float32)
        report = herd_report(np.array([1, 2, 3, 1]), vectors, np.array(["a.mov@d", "a.mov@d", "a.mov@d", "#4"]))
        self.assertEqual(report["impostor"], [-1.0, 0.6])
        json.dumps(report, allow_nan=False)

    def test_herd_health_flags_photos_closer_to_another_cow_and_single_clip_cows(self):
        # Daisy: a clip of two frames, plus a photo that looks more like Bella; Bella: a photo; Rosa: one clip.
        vectors = np.array([[1, 0, 0], [0.99, 0, 0.14], [0.6, 0.8, 0], [0, 1, 0], [0, 0, 1], [0, 0.1, 0.995]],
                           dtype=np.float32)
        cows = np.array([1, 1, 1, 2, 3, 3])
        groups = np.array(["a.mov@d", "a.mov@d", "#3", "#4", "r.mov@d", "r.mov@d"])
        health = {item["cow_id"]: item for item in evaluation.herd_health(cows, vectors, groups)}
        self.assertEqual((health[1]["misses"], health[1]["confused_with"], health[1]["clips"]), (1, 2, 2))
        self.assertEqual((health[3]["clips"], health[3]["misses"]), (1, 0))
        self.assertEqual((health[2]["closest"], health[2]["misses"]), (1, 0))

    def test_herd_health_points_out_a_photo_that_fits_its_cow_far_worse_than_the_others(self):
        # Five frames of Daisy's clip, one of them Bella caught by the census track.
        unit = lambda angle: [np.cos(angle), np.sin(angle)]
        vectors = np.array([unit(a) for a in (0.0, 0.05, 0.1, 0.15, 1.4)] + [unit(1.5)], dtype=np.float32)
        cows = np.array([1, 1, 1, 1, 1, 2])
        groups = np.array(["a.mov@d"] * 5 + ["#6"])
        health = {item["cow_id"]: item for item in
                  evaluation.herd_health(cows, vectors, groups, np.array([10, 11, 12, 13, 14, 15]))}
        self.assertEqual([(item["photo_id"], item["closest"]) for item in health[1]["suspects"]], [(14, 2)])
        self.assertEqual(health[2]["suspects"], [])

    def test_frames_of_one_clip_stay_on_the_same_side_of_the_training_split(self):
        photos = [{"id": index, "cow_id": cow, "source": f"{cow}.mov · {index}s" if index % 2 else f"{index}.jpg",
                   "created_at": "2026-12-27T10:00:00+00:00"} for cow in (1, 2, 3) for index in range(cow * 10, cow * 10 + 8)]
        for seed in range(6):
            train, validation, _ = split_photos(photos, 0.5, 0, seed)
            for cow in (1, 2, 3):
                clip = {photo["id"] for photo in photos if photo["source"].startswith(f"{cow}.mov")}
                self.assertTrue(clip <= {photo["id"] for photo in train} or clip <= {photo["id"] for photo in validation})
            self.assertTrue(validation)

    def test_cows_filmed_twice_get_a_clip_held_out_and_learned_photos_stay_in_training(self):
        # A census-like herd: four cows, each seen in two clips of six views.
        photos = [{"id": cow * 100 + clip * 10 + view, "cow_id": cow, "source": f"{clip}.mov · {view}s",
                   "created_at": "2026-12-27T10:00:00+00:00"} for cow in (1, 2, 3, 4) for clip in (1, 2) for view in range(6)]
        train, validation, _ = split_photos(photos, 0.25, 0, 0)
        self.assertEqual((sorted({photo["cow_id"] for photo in validation}), len(validation), len(train)), ([1, 2, 3, 4], 24, 24))

        # Photos the starting model learned are never held out, nor used as unknown cows.
        learned = frozenset(photo["id"] for photo in photos if photo["cow_id"] == 1)
        train, validation, unknown = split_photos(photos, 0.25, 0.25, 0, learned)
        self.assertTrue(learned <= {photo["id"] for photo in train})
        self.assertEqual(len({photo["cow_id"] for photo in unknown}), 1)

        # With a single clip per cow nothing can be held out: then no cow is kept out either.
        single = [photo for photo in photos if photo["source"].startswith("1.mov")]
        train, validation, unknown = split_photos(single, 0.25, 0.5, 0)
        self.assertEqual(({photo["id"] for photo in train}, validation, unknown), ({photo["id"] for photo in single}, [], []))

    def test_suggested_threshold_lets_no_unknown_cow_through_until_scores_are_numerous(self):
        # Under 45 scores, letting even one through could hide a false accept rate above 5%.
        self.assertGreater(suggest_threshold(np.linspace(0, 0.8, 40)), 0.8)
        many = np.linspace(0, 0.99, 100)
        self.assertAlmostEqual(suggest_threshold(many), many[-2] + 1e-4)


class MediaTests(unittest.TestCase):
    def test_the_capture_day_comes_from_the_operator_then_the_file_then_the_browser_then_the_upload(self):
        def day(*args, **kwargs) -> tuple:
            return tuple(capture_day(*args, **kwargs).values())

        today = datetime.now(UTC).date()
        dated, bare = shot(1, "2026-11-01"), shot(1)
        self.assertEqual(day(dated, ".jpg", filmed_on=date(2026, 10, 1), hint="2026-11-03"), ("2026-10-01", True))
        self.assertEqual(day(dated, ".JPG", hint="2026-11-03"), ("2026-11-01", True))
        self.assertEqual(day(bare, ".jpg", hint="2026-11-03"), ("2026-11-03", True))
        self.assertEqual(day(bare, ".jpg", hint="~2026-11-03"), ("2026-11-03", False))
        for hint in ("", "~", "soon", "2099-01-01", "1970-01-01"):
            self.assertEqual(day(bare, ".jpg", hint=hint), (today.isoformat(), False))
        self.assertEqual(day(b"broken", ".jpg"), (today.isoformat(), False))

        # A clip: its header sits after the pictures. An iPhone's local date wins over the UTC one.
        box = lambda kind, body: struct.pack(">I4s", len(body) + 8, kind) + body
        filmed = int((datetime(2026, 11, 2, 12, tzinfo=UTC) - datetime(1904, 1, 1, tzinfo=UTC)).total_seconds())
        header = box(b"mvhd", struct.pack(">III", 0, filmed, filmed))
        apple = b"com.apple.quicktime.creationdate" + b"2026-11-03T00:10:00+0100"
        self.assertEqual(day(box(b"mdat", bytes(50)) + box(b"moov", header), ".mov"), ("2026-11-02", True))
        self.assertEqual(day(box(b"moov", header + apple), ".mov"), ("2026-11-03", True))
        self.assertEqual(day(box(b"moov", box(b"mvhd", bytes(12))), ".mp4", hint="~2026-11-05"), ("2026-11-05", False))

    def test_clips_keep_the_sharpest_frame_of_each_evenly_spaced_slice(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blur.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (64, 64))
            sharp = np.kron((np.indices((8, 8)).sum(axis=0) % 2) * 255, np.ones((8, 8)))
            for index in range(16):
                frame = sharp if index % 4 == 2 else np.full((64, 64), 128)
                writer.write(cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_GRAY2BGR))
            writer.release()
            frames = list(read_media(path.read_bytes(), ".avi", 60, spread=True, per_second=2))
        self.assertEqual([seconds for seconds, _ in frames], [0.0, 0.5, 1.0, 1.5])
        self.assertTrue(all(np.asarray(image).std() > 100 for _, image in frames))


class TrackingTests(unittest.TestCase):
    def test_overlapping_box_that_looks_clearly_different_starts_a_new_cow(self):
        tracker = Tracker(similarity=0.85)
        first = tracker.update([(0, 0, 100, 100)], np.array([[1.0, 0.0]]))[0]
        same = tracker.update([(5, 0, 105, 100)], np.array([[0.8, 0.6]]))[0]
        swapped = tracker.update([(5, 0, 105, 100)], np.array([[0.0, 1.0]]))[0]
        self.assertIs(same, first)
        self.assertIsNot(swapped, first)

    def test_poor_views_are_tracked_but_left_out_of_the_identity(self):
        tracker = Tracker(similarity=0.85)
        track = tracker.update([(0, 0, 100, 100)], np.array([[1.0, 0.0]]), [True])[0]
        tracker.update([(0, 0, 100, 100)], np.array([[0.6, 0.8]]), [False])
        self.assertEqual((len(track.vectors), track.good_frames), (2, 1))
        np.testing.assert_allclose(track.embedding, [1.0, 0.0])

    def test_a_view_breaking_with_the_usual_frame_to_frame_similarity_is_another_cow(self):
        # The camera pans along the barrier: the box covers the whole frame and the next cow looks fairly alike.
        unit = lambda angle: [np.cos(angle), np.sin(angle)]
        box = (0, 0, 100, 100)
        tracker = Tracker(similarity=0.85)
        first = tracker.update([box], np.array([unit(0.0)]))[0]
        for angle in (0.05, 0.1, 0.4):  # steps of 0.999, then her own turn at 0.955: within 0.05 of the usual
            self.assertIs(tracker.update([box], np.array([unit(angle)]))[0], first)
        self.assertIsNot(tracker.update([box], np.array([unit(0.85)]))[0], first)  # 0.90 to her last view

    def test_after_a_gap_an_overlapping_box_must_look_like_the_cow(self):
        tracker = Tracker(similarity=0.85, max_gap=3)
        first = tracker.update([(0, 0, 100, 100)], np.array([[1.0, 0.0]]))[0]
        tracker.update([], np.zeros((0, 2)))
        self.assertIsNot(tracker.update([(0, 0, 100, 100)], np.array([[0.8, 0.6]]))[0], first)

    def test_dark_tiny_or_crowded_views_stay_out_of_the_herd(self):
        sharp = Image.fromarray(np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype=np.uint8))
        box = (0, 0, 200, 200)
        self.assertIsNone(census.view_flaw(sharp, box, [box, (300, 0, 500, 200)]))
        self.assertEqual(census.view_flaw(sharp.resize((80, 200)), box, [box]), "trop peu de pixels")
        self.assertEqual(census.view_flaw(sharp, box, [box, (20, 0, 220, 200)]), "plusieurs vaches")
        self.assertEqual(census.view_flaw(Image.fromarray(np.asarray(sharp) // 6), box, [box]), "trop sombre")
        self.assertEqual(census.view_flaw(Image.new("RGB", (200, 200), "white"), box, [box]), "floue")

    def test_only_cows_pushed_into_a_corner_count_as_cut(self):
        self.assertTrue(is_cut((0, 600, 200, 1000), 600, 1000))
        self.assertFalse(is_cut((0, 0, 600, 1000), 600, 1000))
        self.assertFalse(is_cut((100, 0, 500, 700), 600, 1000))
        self.assertEqual(weakness(Detection((0, 600, 200, 1000), 0.9, cut=True), 600, 1000), "coupée par le bord")
        self.assertIsNone(weakness(Detection((100, 0, 500, 700), 0.9), 600, 1000))
        # A neighbour's strip along a side edge, not a whole head between the bars.
        self.assertTrue(is_cut((0, 200, 150, 900), 600, 1000))
        self.assertFalse(is_cut((0, 200, 300, 900), 600, 1000))

    def test_a_box_around_two_cows_side_by_side_gives_way_to_them(self):
        group, left, right = (0, 100, 600, 900), (10, 150, 290, 880), (310, 120, 590, 890)
        boxes = np.array([group, left, right], dtype=np.float32)
        found = select(boxes, np.array([0.95, 0.9, 0.8], dtype=np.float32), 1000, 1000)
        self.assertEqual(len(found), 2)
        self.assertTrue(all(item.box[2] - item.box[0] < 400 for item in found))
        # A head inside her body is no second cow: the body stays, alone.
        head = (200, 500, 400, 880)
        boxes = np.array([group, head], dtype=np.float32)
        found = select(boxes, np.array([0.95, 0.9], dtype=np.float32), 1000, 1000)
        self.assertEqual(len(found), 1)
        self.assertGreater(found[0].box[2] - found[0].box[0], 600)

    def test_a_cow_is_only_named_from_a_side_of_her_the_herd_has_seen(self):
        tracker = Tracker()
        self.assertEqual(tracker.update([(0, 0, 300, 150)], np.array([[1.0, 0.0]]))[0].view, "flank")
        matches = [{"score": 0.95, "views": ["flank"]}, {"score": 0.5, "views": ["head"]}]
        self.assertEqual(census.decide(matches, 0.9, view="head"), "unsure")
        self.assertEqual(census.decide(matches, 0.9, view="flank"), "known")
        self.assertEqual(census.decide(matches, 0.9), "known")


class EarTagTests(unittest.TestCase):
    herd = {"7900": 1, "7955": 2, "8034": 3}

    @staticmethod
    def read(*numbers: str) -> list:
        return [eartags.Reading(number, 0.8) for number in numbers]

    def test_a_cow_is_named_from_her_tag_only_when_read_on_two_views_and_no_other_herd_tag(self):
        self.assertEqual(eartags.decide([self.read("7955"), self.read("7955")], self.herd)["cow_id"], 2)
        once = eartags.decide([self.read("7955"), self.read()], self.herd)
        self.assertEqual((once["cow_id"], once["suggestions"][0]["number"]), (None, "7955"))
        clash = eartags.decide([self.read("7955"), self.read("7955"), self.read("8034")], self.herd)
        self.assertEqual((clash["cow_id"], clash["conflict"]), (None, ["7955", "8034"]))
        # A national number ends with the work number printed large.
        self.assertEqual(eartags.decide([self.read("8200867900"), self.read("7900")], self.herd)["cow_id"], 1)
        # A cut or crowded view may show a neighbour's tag: it suggests, never names nor conflicts.
        weak = eartags.decide([self.read("7955"), self.read("7955"), self.read("8034")], self.herd, [True, False, False])
        self.assertEqual((weak["cow_id"], weak["conflict"], [item["number"] for item in weak["suggestions"]]),
                         (None, None, ["7955", "8034"]))
        self.assertEqual(eartags.decide([self.read("7955"), self.read("7955"), self.read("8034")], self.herd,
                                        [True, True, False])["cow_id"], 2)

    def test_misread_or_partial_tags_are_only_suggestions(self):
        misread = eartags.decide([self.read("2900"), self.read("2900")], self.herd)
        self.assertEqual((misread["cow_id"], misread["number"],
                          [(item["number"], item["read"], item["exact"]) for item in misread["suggestions"]]),
                         (None, None, [("7900", "2900", False)]))
        self.assertEqual(eartags.decide([self.read("8102"), self.read("8102")], self.herd)["number"], "8102")
        self.assertEqual([item["number"] for item in eartags.decide([self.read("955")], self.herd)["suggestions"]],
                         ["7955"])
        self.assertEqual([reading.number for reading in eartags.numbers_in("FR 82 0086 7900 A12", [0.9] * 20)],
                         ["8200867900"])


class LoginTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        app = create_app(Path(directory.name) / "library", pretrained=False, password="foin-2026")
        self.client = TestClient(app, base_url="https://testserver")

    def test_everything_but_the_login_page_and_icons_needs_the_password(self):
        self.assertEqual(self.client.get("/api/cows").status_code, 401)
        page = self.client.get("/", follow_redirects=False)
        self.assertEqual((page.status_code, page.headers["location"]), (303, "/login"))
        self.assertEqual(self.client.get("/login").status_code, 200)
        self.assertEqual(self.client.get("/manifest.json").status_code, 200)

        wrong = self.client.post("/login", data={"password": "paille"}, follow_redirects=False)
        self.assertEqual(wrong.headers["location"], "/login?echec=1")
        self.assertEqual(self.client.get("/api/cows").status_code, 401)

        right = self.client.post("/login", data={"password": "foin-2026"}, follow_redirects=False)
        self.assertEqual(right.headers["location"], "/")
        self.assertIn("HttpOnly", right.headers["set-cookie"])
        self.assertIn("Secure", right.headers["set-cookie"])
        self.assertEqual(self.client.get("/api/cows").json(), [])
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_the_offline_page_is_public_and_points_to_the_wake_page(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        app = create_app(Path(directory.name) / "library", pretrained=False, password="foin-2026",
                         wake_url="https://wake.example/?a=1&b=2")
        client = TestClient(app, base_url="https://testserver")
        self.assertEqual(client.get("/sw.js").status_code, 200)
        page = client.get("/offline")
        self.assertEqual(page.status_code, 200)
        self.assertIn('data-wake="https://wake.example/?a=1&amp;b=2"', page.text)
        self.assertIn('data-wake=""', self.client.get("/offline").text)

    def test_the_service_worker_keeps_the_whole_app(self):
        web = Path(server.__file__).parent / "web"
        shell = (web / "sw.js").read_text(encoding="utf-8").split("const SHELL = [")[1].split("];")[0]
        kept = {line for line in shell.replace(",", "\n").replace('"', "").split() if line.startswith("/")}
        needed = {f"/js/{path.name}" for path in (web / "js").glob("*.js")} | {"/styles.css"}
        self.assertEqual(needed - kept, set())
        for path in kept:
            self.assertTrue((web / (path[1:] or "index.html")).is_file(), path)


if __name__ == "__main__":
    unittest.main()
