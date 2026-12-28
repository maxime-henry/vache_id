import base64
import json
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import onnxruntime
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from vache_id import benchmark, census, evaluation, tags
from vache_id.detection import Detection, is_cut, weakness
from vache_id.engine import Engine, Gallery
from vache_id.evaluation import group_of, herd_report, retrieval_report, suggest_threshold
from vache_id.library import SCHEMA, Library
from vache_id.media import read_media
from vache_id.server import _matches, create_app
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


def events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines()]


def ear_tag(number: str, tilt: float = 0) -> np.ndarray:
    """A yellow tag with a small country line above the large work number, on a brown coat (light enough for the
    view to pass census.view_flaw)."""
    image = Image.new("RGB", (600, 500), (110, 95, 85))
    plate = Image.new("RGBA", (180, 160))
    draw = ImageDraw.Draw(plate)
    draw.rounded_rectangle((0, 0, 179, 159), 14, fill=(240, 200, 20))
    draw.text((90, 35), "FR 44 1234", font=ImageFont.load_default(size=24), fill=(15, 15, 15), anchor="mm")
    draw.text((90, 105), number, font=ImageFont.load_default(size=70), fill=(15, 15, 15), anchor="mm")
    plate = plate.rotate(tilt, expand=True, resample=Image.Resampling.BICUBIC)
    image.paste(plate, (200, 150), plate)
    return np.array(image)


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
            ("GET", "/api/training/job/events"), ("POST", "/api/learning/recalibrate"),
        ]:
            with self.subTest(method=method, url=url):
                self.assertEqual(client.request(method, url).status_code, 403)
        # Confirming who a cow is stays possible from the phone.
        self.assertEqual(client.get("/api/learning").status_code, 200)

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

    def test_census_adds_views_to_known_cows_and_asks_about_the_others(self):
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
        self.assertEqual([(cow["file"], cow["action"], cow["cow_id"], cow["added"]) for cow in first],
                         [("pair.png", "known", daisy["id"], 1), ("pair.png", "ask", None, 0),
                          ("alone.png", "ask", None, 0)])
        asked = first[1]
        self.assertEqual([item["cow_id"] for item in asked["candidates"]], [daisy["id"]])
        self.assertEqual([item["cow_id"] for item in asked["matches"]], [daisy["id"]])
        self.assertNotIn("row", asked["matches"][0])
        self.assertIn("à confirmer", asked["reason"])
        self.assertNotIn("capture", first[0])
        # Nobody joins the herd until the operator says so.
        self.assertEqual(len(self.client.get("/api/cows").json()), 1)

        saved = self.client.post(f"/api/captures/{asked['capture']}/save", json={"track": asked["track"]}).json()
        new_id = saved["cow"]["id"]
        cows = self.client.get("/api/cows").json()
        self.assertEqual([(cow["label"], cow["unnamed"], cow["photos"]) for cow in cows],
                         [("8034 · Daisy", False, 2), (f"Sans numéro #{new_id}", True, 1)])
        [crop] = self.client.get(f"/api/cows/{new_id}/photos").json()
        self.assertEqual((crop["source"], crop["box"], crop["width"]), ("pair.png", [0, 0, 96, 96], 96))

        self.assertEqual([(cow["action"], cow["added"]) for cow in run()], [("known", 0)] * 3)
        self.assertEqual(len(self.client.get("/api/cows").json()), 2)
        response = self.client.post("/api/census", data={"model_id": model["id"]},
                                    files=[("files", ("notes.txt", b"hi", "text/plain"))])
        self.assertEqual(response.status_code, 415)

    def test_confirming_a_census_cow_adds_her_views_and_asks_for_a_new_calibration(self):
        daisy = self.cow("Daisy", [1])
        model = self.model()
        self.client.patch(f"/api/models/{model['id']}", json={"threshold": 1.0})
        # The untrained test network finds every image alike: have the census unsure of everyone.
        self.enterContext(patch("vache_id.server.decide", return_value="unknown"))
        stream = events(self.client.post("/api/census", data={"model_id": model["id"]},
                                         files=[("files", ("cow.png", photo(2), "image/png"))]))
        [asked] = [event for event in stream if event["type"] == "cow"]
        self.assertEqual((asked["action"], asked["mixed_tags"], asked["tag_match"]), ("ask", [], None))
        self.assertFalse(self.client.get("/api/learning").json()["pending_recalibrate"])

        body = {"cow_id": daisy["id"], "day": "2026-12-28", "score": 0.7, "source": "census",
                "capture_id": asked["capture"], "enroll_track": asked["track"]}
        confirmed = self.client.post("/api/confirm", json=body).json()
        self.assertEqual((confirmed["added"], confirmed["cow"]["photos"], confirmed["capture_expired"]), (1, 2, False))
        self.assertEqual(confirmed["confirmation"]["day"], "2026-12-28")
        # Confirmed twice the same day: one confirmation.
        again = self.client.post("/api/confirm", json={**body, "capture_id": "gone", "score": None}).json()
        self.assertEqual((again["added"], again["capture_expired"], again["confirmation"]["score"]), (0, True, 0.7))
        self.assertEqual(self.client.post("/api/confirm", json={"cow_id": 999}).status_code, 404)

        status = self.client.get("/api/learning").json()
        self.assertEqual((status["pending_recalibrate"], status["confirmations_since"], status["auto_retrain_at"],
                          status["retrain_ready"]), (True, 1, 30, False))
        self.assertEqual((status["coverage"]["cows"], status["coverage"]["photos"]), (1, 2))
        with Library(self.root / "library").connect() as db:
            visits = [tuple(row) for row in db.execute("SELECT cow_id, outcome, source FROM visits ORDER BY id")]
        self.assertEqual(visits, [(None, "unknown", "census"), (1, "confirmed", "census"), (1, "confirmed", "census")])

        # One cow alone cannot calibrate anything: the threshold and the request stay.
        [*_, failed] = events(self.client.post("/api/learning/recalibrate"))
        self.assertEqual(failed["type"], "error")
        self.assertTrue(self.client.get("/api/learning").json()["pending_recalibrate"])

        self.cow("Bella", [3, 4])
        Library(self.root / "library").set_preference("auto_retrain_threshold", "1")
        [*_, done] = events(self.client.post("/api/learning/recalibrate"))
        self.assertEqual((done["type"], done["model_id"], done["previous_threshold"]),
                         ("recalibrated", model["id"], 1.0))
        self.assertEqual((done["pending_recalibrate"], done["retrain_ready"]), (False, True))
        [updated] = self.client.get("/api/models").json()
        self.assertEqual((updated["threshold"], updated["metrics"]["evaluation"]["queries"]), (done["threshold"], 4))

    def test_tracking_similarity_does_not_follow_the_decision_threshold(self):
        self.cow("Daisy", [1])
        model = self.model()
        self.client.patch(f"/api/models/{model['id']}", json={"threshold": 0.999})
        gallery = events(self.client.post("/api/live/gallery", data={"model_id": model["id"]}))[-1]
        self.assertEqual((gallery["tracking"]["similarity"], gallery["match_photos"]), (0.8, 3))

    def test_a_read_ear_tag_points_to_its_cow_without_changing_the_decision(self):
        self.cow("Daisy", [1])
        tagged = self.client.post("/api/cows", json={"number": "7975"}).json()
        model = self.model()
        self.enterContext(patch("vache_id.server.decide", return_value="unknown"))
        stream = events(self.client.post("/api/census", data={"model_id": model["id"]},
                                         files=[("files", ("tag.png", png(ear_tag("7975")), "image/png"))]))
        [asked] = [event for event in stream if event["type"] == "cow"]
        self.assertEqual((asked["action"], asked["cow_id"], asked["tag"]["number"]), ("ask", None, "7975"))
        self.assertEqual(asked["tag_match"]["cow_id"], tagged["id"])
        self.assertEqual([(item["cow_id"], item["tag"]) for item in asked["candidates"]][0], (tagged["id"], True))
        self.assertNotIn(tagged["id"], [item["cow_id"] for item in asked["matches"]])

        stream = events(self.client.post("/api/recognize", data={"model_id": model["id"]},
                                         files={"file": ("tag.png", png(ear_tag("7975")), "image/png")}))
        [cow] = next(event for event in stream if event["type"] == "frame")["cows"]
        self.assertEqual((cow["tag_match"]["name"], cow["mixed_tags"]), ("7975", []))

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
    def test_report_ranks_cows_by_their_best_photo_and_scores_unknown_cows(self):
        vectors = np.array([[1, 0], [0.9, 0.436], [0, 1], [0.2, 0.98]], dtype=np.float32)
        cows = np.array([1, 1, 2, 2])
        report = retrieval_report(vectors, cows, vectors, cows, leave_one_out=True)
        self.assertEqual(report["rank1"], 1.0)
        self.assertEqual(report["genuine"], [0.9, 0.9, 0.98, 0.98])
        self.assertEqual(report["impostor"], [0.2, 0.6073, 0.436, 0.6073])
        self.assertGreater(report["threshold"], max(report["impostor"]))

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


class TagTests(unittest.TestCase):
    def test_the_work_number_is_read_from_upright_and_tilted_tags(self):
        for number, tilt in (("7975", 0), ("0489", 9), ("8034", -12), ("6913", 0)):
            with self.subTest(number=number, tilt=tilt):
                tag = tags.best_tag(Image.fromarray(ear_tag(number, tilt)))
                self.assertEqual(tag["number"], number)
                self.assertTrue(tags.TRUSTED_SCORE <= tag["score"] <= tags.TEMPLATE_CAP)
                x1, y1, x2, y2 = tag["box"]
                self.assertTrue(190 <= x1 < x2 <= 420 and 130 <= y1 < y2 <= 350, tag["box"])

    def test_nothing_is_read_where_there_is_no_tag(self):
        noise = np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)
        plain = np.full((300, 300, 3), (70, 55, 45), dtype=np.uint8)
        yellow = plain.copy()
        yellow[100:180, 100:200] = (240, 200, 20)
        for pixels in (noise, plain, yellow):
            self.assertEqual(tags.read_tags(Image.fromarray(pixels)), [])
            self.assertIsNone(tags.best_tag(Image.fromarray(pixels)))

    def test_a_partial_tesseract_reading_is_not_trusted_over_the_blobs(self):
        class Tesseract:
            Output = type("Output", (), {"DICT": "dict"})
            TesseractError = type("TesseractError", (RuntimeError,), {})
            words = {"text": ["", "797"], "conf": [-1, 96]}

            @classmethod
            def image_to_data(cls, image, **options):
                return cls.words

        with patch.object(tags, "pytesseract", Tesseract):
            self.assertEqual(tags.best_tag(Image.fromarray(ear_tag("7975")))["number"], "7975")
            Tesseract.words = {"text": ["7975"], "conf": [93]}
            self.assertEqual(tags.best_tag(Image.fromarray(ear_tag("7975")))["score"], 0.93)

    def test_a_cow_wider_than_tall_is_seen_from_the_side(self):
        self.assertEqual(tags.infer_view([0, 0, 400, 200], (640, 480)), "flank")
        self.assertEqual(tags.infer_view([0, 0, 200, 300], (640, 480)), "face")
        self.assertEqual(tags.infer_view([], (640, 480)), "unknown")
        self.assertEqual(tags.infer_view([0, 0, 20, 20], (640, 480)), "unknown")

    def test_different_numbers_on_one_track_are_flagged_but_not_half_hidden_ones(self):
        track = Tracker(0.8).update([(0, 0, 10, 10)], np.array([[1.0, 0.0]]))[0]
        for number, score in (("797", 0.7), ("7975", 0.6), ("8034", 0.3), (None, 0.2)):
            track.read_tag({"number": number, "score": score})
        self.assertEqual((track.tag["number"], track.mixed_tags), ("7975", []))
        track.read_tag({"number": "8034", "score": 0.6})
        self.assertEqual(track.mixed_tags, ["797", "7975", "8034"][1:])


class LearningTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.library = Library(self.root)

    def test_a_cow_scores_the_mean_of_her_best_photos(self):
        # One lucky photo of cow 1 (0.9) does not beat cow 2, alike on all three.
        similarities = [0.9, 0.5, 0.4, 0.1, 0.7, 0.7, 0.7]
        gallery = Gallery(photo_ids=np.arange(10, 17), cow_ids=np.array([1, 1, 1, 1, 2, 2, 2]),
                          fingerprints=np.array([""] * 7),
                          vectors=np.array([[value, 0] for value in similarities], dtype=np.float32))
        matches = _matches(np.array([1, 0], dtype=np.float32), gallery, np.zeros(7, dtype=bool), {})
        self.assertEqual([(match["cow_id"], match["score"]) for match in matches], [(2, 0.7), (1, 0.6)])
        self.assertEqual(matches[1]["photo_id"], 10)
        # Calibration scores cows the same way.
        _, scores = evaluation.best_per_cow(np.array([similarities], dtype=np.float32), gallery.cow_ids, 3)
        np.testing.assert_allclose(scores, [[0.6, 0.7]], rtol=1e-6)

    def test_confirmations_count_once_a_day_and_follow_merged_cows(self):
        first, second = self.library.create_cow("7975")["id"], self.library.create_cow(None)["id"]
        for cow_id, day in ((first, "2026-12-27"), (second, "2026-12-27"), (second, "2020-01-01")):
            self.library.confirm_match(cow_id, day)
        self.assertEqual(self.library.confirm_match(first, "2026-12-27", 0.8)["score"], 0.8)
        self.assertEqual((self.library.confirmation_count(), self.library.learning()["confirmations_since"]), (3, 3))
        self.library.merge_cows(second, first)
        self.assertEqual(self.library.confirmation_count(), 2)
        self.library.trained(2)
        self.assertEqual(self.library.learning()["confirmations_since"], 1)

    def test_older_herds_gain_views_and_film_tasks_say_what_is_missing(self):
        with closing(sqlite3.connect(self.root / "library.sqlite3")) as db, db:
            db.execute("ALTER TABLE photos DROP COLUMN view")
            db.execute("INSERT INTO cows (number, created_at) VALUES ('7975', '2026-12-01T10:00:00+00:00')")
            db.execute("INSERT INTO photos (cow_id, fingerprint, width, height, source, created_at, box)"
                       " VALUES (1, 'f', 400, 200, 'a.jpg', '2026-12-01T10:00:00+00:00', '[0, 0, 400, 200]')")
        library = Library(self.root)
        self.assertEqual(library.photos()[0]["view"], "flank")
        self.assertEqual(library.film_tasks()[0]["text"], "7975 : une seule photo, filmez la tête de face")
        [cow] = library.coverage()
        self.assertEqual((cow["photos"], cow["days"], cow["face"], cow["flank"], cow["last_seen"]),
                         (1, 1, 0, 1, "2026-12-01T10:00:00+00:00"))
        library.set_photo_view(1, "face")
        self.assertEqual(library.film_tasks()[0]["text"], "7975 : une seule photo, filmez le flanc gauche")


class MediaTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
