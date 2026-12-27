import base64
import json
import tempfile
import time
import unittest
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
from fastapi.testclient import TestClient
from PIL import Image

from vache_id.detection import Detection, is_cut, weakness
from vache_id.evaluation import retrieval_report
from vache_id.server import create_app
from vache_id.tracking import Tracker


def photo(seed: int, size: int = 96) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    with BytesIO() as buffer:
        Image.fromarray(pixels).save(buffer, format="PNG")
        return buffer.getvalue()


def clip(path: Path, seconds: int) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 4, (64, 64))
    for index in range(seconds * 4):
        writer.write(np.full((64, 64, 3), index * 3, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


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


class ApiTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.client = TestClient(create_app(self.root / "library", pretrained=False))

    def cow(self, name: str, seeds: list[int]) -> dict:
        cow = self.client.post("/api/cows", json={"name": name}).json()
        files = [("files", (f"{name}-{seed}.png", photo(seed), "image/png")) for seed in seeds]
        self.assertEqual(self.client.post(f"/api/cows/{cow['id']}/media", files=files).json()["added"], len(seeds))
        return cow

    def model(self) -> dict:
        response = self.client.post("/api/models", json={"backbone": "resnet"})
        self.assertEqual(response.status_code, 201)
        return response.json()

    def test_ingestion_deduplicates_and_reports_unreadable_files(self):
        cow = self.cow("Daisy", [1])
        self.assertEqual(self.client.post("/api/cows", json={"name": "daisy"}).status_code, 409)
        response = self.client.post(f"/api/cows/{cow['id']}/media", files=[
            ("files", ("again.png", photo(1), "image/png")),
            ("files", ("walk.avi", clip(self.root / "walk.avi", 3), "video/x-msvideo")),
            ("files", ("broken.jpg", b"not an image", "image/jpeg")),
        ]).json()
        self.assertEqual((response["added"], response["duplicates"]), (3, 1))
        self.assertEqual([item["file"] for item in response["files"] if item["error"]], ["broken.jpg"])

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
        self.assertEqual({match["name"] for match in cow["matches"]}, {"Daisy", "Bella"})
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

    def test_recognition_rejects_unsupported_files(self):
        model = self.model()
        response = self.client.post("/api/recognize", data={"model_id": model["id"]},
                                    files={"file": ("notes.txt", b"hello", "text/plain")})
        self.assertEqual(response.status_code, 415)

    def test_each_detected_cow_is_framed_tracked_and_recognized_on_its_own(self):
        self.cow("Daisy", [1])
        self.cow("Bella", [3])
        model = self.model()
        self.client = TestClient(create_app(self.root / "library", pretrained=False, detector=TileDetector()))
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
        self.assertEqual([cow["matches"][0]["name"] for cow in cows], ["Daisy", "Bella"])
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
        self.assertEqual(stream[-1], {"type": "done", "frames": 3, "tracks": 2})

    def test_live_camera_follows_each_cow_frame_after_frame_until_the_session_closes(self):
        self.cow("Daisy", [1])
        self.cow("Bella", [3])
        model = self.model()
        self.client = TestClient(create_app(self.root / "library", pretrained=False, detector=SightedTileDetector()))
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
                         [[(1, 1, "Daisy"), (2, 1, "Bella")], [(1, 2, "Daisy"), (2, 2, "Bella")]])
        self.assertEqual(seen[2]["cows"][1]["box"], [0.5, 0, 1, 1])
        self.assertEqual(send(BytesIO(b"not an image")).status_code, 400)

        self.assertEqual(self.client.delete(url.removesuffix("/frame")).status_code, 204)
        self.assertEqual(send(pair).status_code, 404)

    def test_phone_gets_the_herd_and_a_model_that_embeds_like_the_server(self):
        self.cow("Daisy", [1])
        self.cow("Bella", [3])
        model = self.model()

        stream = events(self.client.post("/api/live/gallery", data={"model_id": model["id"]}))
        self.assertEqual([event["type"] for event in stream], ["model", "indexing", "preparing", "gallery"])
        gallery = stream[-1]
        # Without the real detector the phone, like the server, takes the whole frame as one cow.
        self.assertIsNone(gallery["detector"])
        self.assertEqual(sorted(gallery["names"].values()), ["Bella", "Daisy"])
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

        self.assertEqual(self.client.delete(f"/api/models/{model['id']}").status_code, 204)
        self.assertEqual(list((self.root / "library" / "ondevice").glob(f"{model['id']}.*")), [])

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
        self.assertEqual([match["name"] for match in cow["matches"]], ["Daisy"])

    def test_training_creates_a_child_model_with_held_out_metrics(self):
        self.cow("Daisy", [1, 2, 3])
        self.cow("Bella", [4, 5, 6])
        self.cow("Rosa", [7, 8, 9])
        base = self.model()
        job = self.client.post("/api/training", json={
            "base_model_id": base["id"], "name": "Herd tuned", "scope": "head", "epochs": 1,
                "cows_per_batch": 2, "photos_per_cow": 2, "holdout": 0.34, "unknown_cows": 0.34,
        }).json()
        deadline = time.monotonic() + 120
        while job["status"] in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.2)
            job = self.client.get(f"/api/training/{job['id']}").json()
        self.assertEqual(job["status"], "completed", job["error"])
        self.assertEqual(job["split"], {"cows": 2, "train": 4, "validation": 2, "unknown_cows": 1, "unknown": 3})
        self.assertEqual(len(job["losses"]), 1)
        self.assertEqual(job["baseline"]["unknown_queries"], 3)
        self.assertIn("open_set_accuracy", job["epochs"][0])

        tuned = next(model for model in self.client.get("/api/models").json() if model["id"] == job["model_id"])
        self.assertEqual((tuned["name"], tuned["parent_id"]), ("Herd tuned", base["id"]))
        self.assertEqual(tuned["metrics"]["best_epoch"], 1)
        self.assertEqual(tuned["threshold"], tuned["metrics"]["epochs"][0]["threshold"])
        stream = events(self.client.post("/api/recognize", data={"model_id": tuned["id"]},
                                         files={"file": ("query.png", photo(9), "image/png")}))
        self.assertEqual(stream[-1]["type"], "done")

        self.assertEqual(self.client.delete(f"/api/models/{base['id']}").status_code, 204)
        self.assertIsNone(self.client.get("/api/models").json()[0]["parent_id"])


class EvaluationTests(unittest.TestCase):
    def test_report_ranks_cows_by_their_best_photo_and_scores_unknown_cows(self):
        vectors = np.array([[1, 0], [0.9, 0.436], [0, 1], [0.2, 0.98]], dtype=np.float32)
        cows = np.array([1, 1, 2, 2])
        report = retrieval_report(vectors, cows, vectors, cows, leave_one_out=True)
        self.assertEqual(report["rank1"], 1.0)
        self.assertEqual(report["genuine"], [0.9, 0.9, 0.98, 0.98])
        self.assertEqual(report["impostor"], [0.2, 0.6073, 0.436, 0.6073])
        self.assertGreater(report["threshold"], max(report["impostor"]))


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
