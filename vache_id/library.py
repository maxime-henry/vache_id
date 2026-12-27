import json
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from vache_id.media import fingerprint

COW_TABLE = """(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    number TEXT UNIQUE CHECK (number IS NULL OR (length(number) BETWEEN 1 AND 80 AND number NOT GLOB '*[^0-9]*')),
    name TEXT,
    created_at TEXT NOT NULL,
    birth_date TEXT,
    milk_exclusions TEXT NOT NULL DEFAULT '{}'
)"""
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS cows {COW_TABLE};
CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cow_id INTEGER NOT NULL REFERENCES cows(id) ON DELETE CASCADE,
    fingerprint TEXT NOT NULL UNIQUE,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL,
    box TEXT
);
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    backbone TEXT NOT NULL,
    embed_dim INTEGER NOT NULL,
    parent_id TEXT REFERENCES models(id) ON DELETE SET NULL,
    threshold REAL,
    settings TEXT NOT NULL,
    metrics TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    vector BLOB NOT NULL,
    PRIMARY KEY (model_id, photo_id)
);
CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
UNNAMED = "Sans numéro #"
NUMBER_LABEL = f"COALESCE(c.number, '{UNNAMED}' || c.id)"
COW_LABEL = f"{NUMBER_LABEL} || COALESCE(' · ' || c.name, '')"
COW_COLUMNS = f"""
    c.id, c.number, c.name, {COW_LABEL} AS label, c.number IS NULL AS unnamed, c.created_at,
    c.birth_date, c.milk_exclusions, COUNT(p.id) AS photos, MIN(p.id) AS cover_id
"""


class LibraryError(Exception):
    status = 400


class NotFound(LibraryError):
    status = 404


class Conflict(LibraryError):
    status = 409


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _clean_number(number: str) -> str:
    number = number.strip()
    if not number or len(number) > 80 or not number.isascii() or not number.isdecimal():
        raise LibraryError("Le numéro de boucle doit contenir uniquement des chiffres.")
    return number


def _clean_name(name: str | None) -> str | None:
    return (" ".join(name.split()) or None) if name is not None else None


class Library:
    def __init__(self, root: Path):
        self.root = root
        self.photo_dir = root / "photos"
        self.model_dir = root / "models"
        self.photo_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.path = root / "library.sqlite3"
        with self.connect() as db:
            db.executescript(SCHEMA)
            if "box" not in {row["name"] for row in db.execute("PRAGMA table_info(photos)")}:
                db.execute("ALTER TABLE photos ADD COLUMN box TEXT")
        self._migrate_cows()

    def _migrate_cows(self) -> None:
        with self.connect() as db:
            # Rebuild to drop the UNIQUE constraint on names without affecting photo/embedding foreign keys.
            db.execute("PRAGMA foreign_keys = OFF")
            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(cows)")}
            if "number" in columns:
                return
            db.execute(f"CREATE TABLE cows_with_numbers {COW_TABLE}")
            numeric = "length(name) BETWEEN 1 AND 80 AND name NOT GLOB '*[^0-9]*'"
            birth = "birth_date" if "birth_date" in columns else "NULL"
            exclusions = "milk_exclusions" if "milk_exclusions" in columns else "'{}'"
            db.execute(f"""
                INSERT INTO cows_with_numbers (id, number, name, created_at, birth_date, milk_exclusions)
                SELECT id, CASE WHEN {numeric} THEN name END,
                       CASE WHEN {numeric} THEN NULL ELSE name END, created_at, {birth}, {exclusions}
                FROM cows
            """)
            db.execute("UPDATE sqlite_sequence SET name = 'cows_with_numbers' WHERE name = 'cows' "
                       "AND NOT EXISTS (SELECT 1 FROM sqlite_sequence WHERE name = 'cows_with_numbers')")
            db.execute("UPDATE sqlite_sequence SET seq = MAX(seq, COALESCE("
                       "(SELECT seq FROM sqlite_sequence WHERE name = 'cows'), seq)) "
                       "WHERE name = 'cows_with_numbers'")
            db.execute("DROP TABLE cows")
            db.execute("ALTER TABLE cows_with_numbers RENAME TO cows")

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db

    @staticmethod
    def _cow(row: sqlite3.Row) -> dict:
        return {**dict(row), "unnamed": bool(row["unnamed"]), "milk_exclusions": json.loads(row["milk_exclusions"])}

    def cows(self) -> list[dict]:
        """Numbered cows by tag, then cows awaiting a tag, newest first."""
        with self.connect() as db:
            rows = db.execute(f"""
                SELECT {COW_COLUMNS} FROM cows c LEFT JOIN photos p ON p.cow_id = c.id
                GROUP BY c.id ORDER BY c.number IS NULL, length(c.number), c.number, c.id DESC
            """)
            return [self._cow(row) for row in rows]

    def cow(self, cow_id: int) -> dict:
        with self.connect() as db:
            row = db.execute(f"""
                SELECT {COW_COLUMNS} FROM cows c LEFT JOIN photos p ON p.cow_id = c.id WHERE c.id = ? GROUP BY c.id
            """, (cow_id,)).fetchone()
        if row is None:
            raise NotFound("Cette vache n'existe plus.")
        return self._cow(row)

    def create_cow(self, number: str | None, name: str | None = None) -> dict:
        number = _clean_number(number) if number is not None else None
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if number is not None and db.execute("SELECT 1 FROM cows WHERE number = ?", (number,)).fetchone():
                raise Conflict(f"Le numéro de boucle « {number} » est déjà attribué.")
            cow_id = db.execute(
                "INSERT INTO cows (number, name, created_at) VALUES (?, ?, ?)", (number, _clean_name(name), _now())
            ).lastrowid
        return self.cow(cow_id)

    def number_cow(self, cow_id: int, number: str, merge: bool = False) -> dict:
        """Assign a tag; a confirmed collision merges the cows under that tag."""
        number = _clean_number(number)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM cows WHERE id = ?", (cow_id,)).fetchone() is None:
                raise NotFound("Cette vache n'existe plus.")
            other = db.execute("SELECT id FROM cows WHERE number = ? AND id != ?", (number, cow_id)).fetchone()
            if other is None:
                db.execute("UPDATE cows SET number = ? WHERE id = ?", (number, cow_id))
            elif merge:
                self._merge(db, cow_id, other[0])
                cow_id = other[0]
            else:
                raise Conflict(f"Le numéro de boucle « {number} » est déjà attribué.")
        return self.cow(cow_id)

    def update_cow_profile(self, cow_id: int, *, name: str | None, birth_date: str | None,
                           fields: set[str], milk_exclusions: dict[str, str | None]) -> dict:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT name, birth_date, milk_exclusions FROM cows WHERE id = ?", (cow_id,)).fetchone()
            if row is None:
                raise NotFound("Cette vache n'existe plus.")
            exclusions = json.loads(row["milk_exclusions"])
            for teat, end in milk_exclusions.items():
                if end is None:
                    exclusions.pop(teat, None)
                else:
                    exclusions[teat] = end
            db.execute("UPDATE cows SET name = ?, birth_date = ?, milk_exclusions = ? WHERE id = ?",
                       (_clean_name(name) if "name" in fields else row["name"],
                        birth_date if "birth_date" in fields else row["birth_date"], json.dumps(exclusions), cow_id))
        return self.cow(cow_id)

    def merge_cows(self, cow_id: int, into: int) -> dict:
        """Move every photo of `cow_id` to `into` and delete `cow_id`: two records of the same cow become one."""
        if cow_id == into:
            raise LibraryError("Choisissez une autre vache.")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT COUNT(*) FROM cows WHERE id IN (?, ?)", (cow_id, into)).fetchone()[0] != 2:
                raise NotFound("Cette vache n'existe plus.")
            self._merge(db, cow_id, into)
        return self.cow(into)

    @staticmethod
    def _merge(db: sqlite3.Connection, cow_id: int, into: int) -> None:
        source = db.execute("SELECT number, name, birth_date, milk_exclusions FROM cows WHERE id = ?", (cow_id,)).fetchone()
        exclusions = json.loads(db.execute("SELECT milk_exclusions FROM cows WHERE id = ?", (into,)).fetchone()[0])
        for teat, end in json.loads(source["milk_exclusions"]).items():
            exclusions[teat] = max(end, exclusions.get(teat, end))
        db.execute("UPDATE photos SET cow_id = ? WHERE cow_id = ?", (into, cow_id))
        db.execute("DELETE FROM cows WHERE id = ?", (cow_id,))
        db.execute("UPDATE cows SET number = COALESCE(number, ?), name = COALESCE(name, ?), birth_date = COALESCE(birth_date, ?), "
                   "milk_exclusions = ? WHERE id = ?",
                   (source["number"], source["name"], source["birth_date"], json.dumps(exclusions), into))

    def delete_cow(self, cow_id: int) -> None:
        with self.connect() as db:
            photo_ids = [row[0] for row in db.execute("SELECT id FROM photos WHERE cow_id = ?", (cow_id,))]
            if db.execute("DELETE FROM cows WHERE id = ?", (cow_id,)).rowcount == 0:
                raise NotFound("Cette vache n'existe plus.")
        for photo_id in photo_ids:
            self._remove_photo_files(photo_id)

    def photos(self, cow_id: int | None = None) -> list[dict]:
        query = f"""
            SELECT p.id, p.cow_id, {COW_LABEL} AS cow, p.fingerprint, p.width, p.height, p.source, p.created_at, p.box
            FROM photos p JOIN cows c ON c.id = p.cow_id
        """
        with self.connect() as db:
            if cow_id is None:
                rows = db.execute(query + " ORDER BY p.id")
            else:
                self.cow(cow_id)
                rows = db.execute(query + " WHERE p.cow_id = ? ORDER BY p.id", (cow_id,))
            return [{**dict(row), "box": None if row["box"] is None else json.loads(row["box"])} for row in rows]

    def set_box(self, photo_id: int, box: list[int]) -> None:
        """Record where the cow is in a photo ([] when none was found) and drop embeddings of the old framing."""
        with self.connect() as db:
            db.execute("UPDATE photos SET box = ? WHERE id = ?", (json.dumps(box), photo_id))
            db.execute("DELETE FROM embeddings WHERE photo_id = ?", (photo_id,))

    def photo_image(self, photo: dict) -> Image.Image:
        """The photo cropped to its cow, or whole when no cow was located."""
        with Image.open(self.photo_path(photo["id"])) as source:
            image = source.convert("RGB")
        return image.crop(tuple(photo["box"])) if photo["box"] else image

    def add_photo(self, cow_id: int, image: Image.Image, source: str, box: list[int] | None = None) -> dict | None:
        """Store a normalized photo. Returns None when the exact image is already in the herd.

        `box` is where the cow is ([] when no cow was found); None leaves it to be located later.
        """
        files: tuple[Path, ...] = ()
        try:
            with self.connect() as db:
                if db.execute("SELECT 1 FROM cows WHERE id = ?", (cow_id,)).fetchone() is None:
                    raise NotFound("Cette vache n'existe plus.")
                inserted = db.execute("""
                    INSERT INTO photos (cow_id, fingerprint, width, height, source, created_at, box)
                    VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (fingerprint) DO NOTHING
                """, (cow_id, fingerprint(image), image.width, image.height, source, _now(),
                      None if box is None else json.dumps(box)))
                if inserted.rowcount == 0:
                    return None
                photo_id = inserted.lastrowid
                files = (self.photo_path(photo_id), self.photo_path(photo_id, thumbnail=True))
                image.save(files[0], quality=90)
                thumbnail = image.copy()
                thumbnail.thumbnail((480, 480))
                thumbnail.save(files[1], quality=85)
        except BaseException:
            for path in files:
                path.unlink(missing_ok=True)
            raise
        return {"id": photo_id, "cow_id": cow_id, "width": image.width, "height": image.height, "source": source,
                "box": box}

    def enroll(self, cow_id: int | None, views: list[tuple[Image.Image, str]]) -> dict:
        """Store cropped views of one cow as its photos; `cow_id` None makes them a new, unnamed cow.

        A new cow whose views are all already in the herd is not kept: then "cow" is None.
        """
        created = cow_id is None
        if created:
            cow_id = self.create_cow(None)["id"]
        added = duplicates = 0
        try:
            for image, source in views:
                # Each view is already cropped to its cow, so the whole image is the cow.
                if self.add_photo(cow_id, image, source, [0, 0, image.width, image.height]) is None:
                    duplicates += 1
                else:
                    added += 1
        except BaseException:
            if created:
                self.delete_cow(cow_id)
            raise
        if created and not added:
            self.delete_cow(cow_id)
            return {"cow": None, "added": 0, "duplicates": duplicates}
        return {"cow": self.cow(cow_id), "added": added, "duplicates": duplicates}

    def move_photo(self, photo_id: int, cow_id: int) -> None:
        with self.connect() as db:
            if db.execute("SELECT 1 FROM cows WHERE id = ?", (cow_id,)).fetchone() is None:
                raise NotFound("Cette vache n'existe plus.")
            if db.execute("UPDATE photos SET cow_id = ? WHERE id = ?", (cow_id, photo_id)).rowcount == 0:
                raise NotFound("Cette photo n'existe plus.")

    def delete_photo(self, photo_id: int) -> None:
        with self.connect() as db:
            if db.execute("DELETE FROM photos WHERE id = ?", (photo_id,)).rowcount == 0:
                raise NotFound("Cette photo n'existe plus.")
        self._remove_photo_files(photo_id)

    def photo_path(self, photo_id: int, thumbnail: bool = False) -> Path:
        return self.photo_dir / f"{photo_id}{'_thumb' if thumbnail else ''}.jpg"

    def _remove_photo_files(self, photo_id: int) -> None:
        self.photo_path(photo_id).unlink(missing_ok=True)
        self.photo_path(photo_id, thumbnail=True).unlink(missing_ok=True)

    def models(self) -> list[dict]:
        with self.connect() as db:
            return [self._model(row) for row in db.execute("SELECT * FROM models ORDER BY created_at, id")]

    def model(self, model_id: str) -> dict:
        with self.connect() as db:
            row = db.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if row is None:
            raise NotFound("Ce modèle n'existe plus.")
        return self._model(row)

    @staticmethod
    def _model(row: sqlite3.Row) -> dict:
        model = dict(row)
        model["settings"] = json.loads(model["settings"])
        model["metrics"] = json.loads(model["metrics"])
        return model

    def checkpoint_path(self, model_id: str) -> Path:
        return self.model_dir / f"{model_id}.pth"

    def add_model(self, *, name: str, backbone: str, embed_dim: int, parent_id: str | None,
                  settings: dict, metrics: dict, threshold: float | None,
                  write: Callable[[Path], None]) -> dict:
        model_id = uuid4().hex[:12]
        path = self.checkpoint_path(model_id)
        write(path)
        try:
            with self.connect() as db:
                db.execute("""
                    INSERT INTO models (id, name, backbone, embed_dim, parent_id, threshold, settings, metrics, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (model_id, _clean_name(name), backbone, embed_dim, parent_id, threshold,
                      json.dumps(settings), json.dumps(metrics), _now()))
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return self.model(model_id)

    def update_model(self, model_id: str, *, name: str | None = None, threshold: float | None = None,
                     metrics: dict | None = None) -> dict:
        changes = {}
        if name is not None:
            changes["name"] = _clean_name(name)
        if threshold is not None:
            changes["threshold"] = threshold
        if metrics is not None:
            changes["metrics"] = json.dumps(metrics)
        with self.connect() as db:
            if db.execute("SELECT 1 FROM models WHERE id = ?", (model_id,)).fetchone() is None:
                raise NotFound("Ce modèle n'existe plus.")
            for column, value in changes.items():
                db.execute(f"UPDATE models SET {column} = ? WHERE id = ?", (value, model_id))
        return self.model(model_id)

    def delete_model(self, model_id: str) -> None:
        with self.connect() as db:
            if db.execute("DELETE FROM models WHERE id = ?", (model_id,)).rowcount == 0:
                raise NotFound("Ce modèle n'existe plus.")
            db.execute("DELETE FROM preferences WHERE key = 'default_model' AND value = ?", (model_id,))
        self.checkpoint_path(model_id).unlink(missing_ok=True)

    def preference(self, key: str) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT value FROM preferences WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_preference(self, key: str, value: str) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO preferences VALUES (?, ?)", (key, value))

    def embeddings(self, model_id: str) -> dict[int, np.ndarray]:
        with self.connect() as db:
            rows = db.execute("SELECT photo_id, vector FROM embeddings WHERE model_id = ?", (model_id,))
            return {photo_id: np.frombuffer(vector, dtype="<f4") for photo_id, vector in rows}

    def store_embeddings(self, model_id: str, items: Iterable[tuple[int, np.ndarray]]) -> None:
        with self.connect() as db:
            db.executemany("""
                INSERT OR REPLACE INTO embeddings
                SELECT ?, id, ? FROM photos WHERE id = ? AND EXISTS (SELECT 1 FROM models WHERE id = ?)
            """, [(model_id, vector.astype("<f4").tobytes(), photo_id, model_id) for photo_id, vector in items])
