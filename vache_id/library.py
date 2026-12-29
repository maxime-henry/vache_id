import json
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from vache_id.census import VIEWS, view_of
from vache_id.evaluation import distinct_days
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
    box TEXT,
    origin TEXT,
    verified INTEGER NOT NULL DEFAULT 0,
    set_aside INTEGER NOT NULL DEFAULT 0,
    redundant INTEGER NOT NULL DEFAULT 0,
    captured_on TEXT,
    captured_known INTEGER NOT NULL DEFAULT 0,
    side TEXT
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
CREATE TABLE IF NOT EXISTS pending (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL,
    reason TEXT,
    tags TEXT NOT NULL DEFAULT '{{}}',
    model_id TEXT,
    vector BLOB
);
CREATE TABLE IF NOT EXISTS pending_views (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pending_id INTEGER NOT NULL REFERENCES pending(id) ON DELETE CASCADE,
    source TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    captured_on TEXT,
    captured_known INTEGER NOT NULL DEFAULT 0,
    side TEXT
);
"""
UNNAMED = "Sans numéro #"
# How a photo joined the herd. Confirmed ones (by the operator or two readings of her ear tag) are what a retraining
# learns from; the census adds views of cows the model recognized by itself.
ORIGINS = ("manual", "census", "confirmed", "tag")
CONFIRMED = ("confirmed", "tag")
# Below this many pixels on its short side, a cow's crop holds too little of her coat: worth filming again.
LOW_RES = 160
# Fewer photos than this cannot show both sides and the head.
FEW_PHOTOS = 3
# Which flank a view shows, as told by the operator (None: not said).
SIDES = ("left", "right")
# Views kept for one cow waiting to be identified.
PENDING_VIEWS = 12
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


def _cow_size(photo: sqlite3.Row) -> tuple[int, int]:
    """The width and height of the cow in a photo (of the whole photo when she was not located)."""
    box = json.loads(photo["box"]) if photo["box"] else None
    return (box[2] - box[0], box[3] - box[1]) if box else (photo["width"], photo["height"])


def _taken(taken: dict | None) -> tuple[str, bool, str | None]:
    """When a view was taken (see media.capture_day) and the flank it shows; by default the upload day, estimated."""
    taken = taken or {}
    return taken.get("captured_on") or _now()[:10], bool(taken.get("captured_known")), taken.get("side")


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
        self.pending_dir = root / "pending"
        for folder in (self.photo_dir, self.model_dir, self.pending_dir):
            folder.mkdir(parents=True, exist_ok=True)
        self.path = root / "library.sqlite3"
        with self.connect() as db:
            db.executescript(SCHEMA)
            taken = (("captured_on", "TEXT"), ("captured_known", "INTEGER NOT NULL DEFAULT 0"), ("side", "TEXT"))
            for table, added in (
                    ("photos", (("box", "TEXT"), ("origin", "TEXT"), ("verified", "INTEGER NOT NULL DEFAULT 0"),
                                ("set_aside", "INTEGER NOT NULL DEFAULT 0"),
                                ("redundant", "INTEGER NOT NULL DEFAULT 0"), *taken)),
                    ("pending_views", taken)):
                columns = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
                for column, kind in added:
                    if column not in columns:
                        db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
            # Photos from before capture days were kept: taken on their upload day at the latest.
            db.execute("UPDATE photos SET captured_on = substr(created_at, 1, 10) WHERE captured_on IS NULL")
            db.execute("UPDATE pending_views SET captured_on = (SELECT substr(created_at, 1, 10) FROM pending "
                       "WHERE id = pending_id) WHERE captured_on IS NULL")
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
    def _cow(row: sqlite3.Row, coverage: dict | None = None) -> dict:
        """A cow, with what her herd photos cover: how many days she was surely filmed, from which side (and which
        flank: "sides", "unknown" ones being for the operator to tell), and what to film
        next ("missions", most useful first). Set-aside photos count for nothing but their own mission."""
        stats = coverage or Library._no_coverage()
        days, sides = distinct_days(list(stats["days"])), stats["sides"]
        missions = []
        if not stats["active"]:
            missions.append("none")
        else:
            if stats["active"] < FEW_PHOTOS:
                missions.append("few")
            if days < 2:
                missions.append("one_day")
            missions += [f"no_{view}" for view in VIEWS if not stats["views"][view]]
            missing = [side for side in SIDES if not sides[side]]
            if stats["views"]["flank"] and missing:
                # A flank not told yet may be the missing one: ask before sending the operator to film.
                missions += ["side_unknown"] if sides["unknown"] else [f"no_{side}" for side in missing]
            if 2 * stats["low_res"] >= stats["active"]:
                missions.append("low_res")
        if stats["set_aside"]:
            missions.append("set_aside")
        return {**dict(row), "unnamed": bool(row["unnamed"]), "milk_exclusions": json.loads(row["milk_exclusions"]),
                "days": days, "views": stats["views"], "sides": sides, "low_res": stats["low_res"],
                "set_aside": stats["set_aside"], "missions": missions}

    @staticmethod
    def _no_coverage() -> dict:
        return {"days": set(), "views": dict.fromkeys(VIEWS, 0), "sides": dict.fromkeys((*SIDES, "unknown"), 0),
                "low_res": 0, "set_aside": 0, "active": 0}

    @staticmethod
    def _coverage(db: sqlite3.Connection, cow_id: int | None = None) -> dict[int, dict]:
        rows = db.execute("SELECT cow_id, width, height, box, captured_on, captured_known, side, set_aside FROM photos "
                          "WHERE redundant = 0"
                          + (" AND cow_id = ?" if cow_id is not None else ""), () if cow_id is None else (cow_id,))
        stats: dict[int, dict] = {}
        for row in rows:
            item = stats.setdefault(row["cow_id"], Library._no_coverage())
            if row["set_aside"]:
                item["set_aside"] += 1
                continue
            width, height = _cow_size(row)
            item["active"] += 1
            item["days"].add((row["captured_on"], bool(row["captured_known"])))
            view = view_of(width, height)
            item["views"][view] += 1
            if view == "flank":
                item["sides"][row["side"] or "unknown"] += 1
            item["low_res"] += min(width, height) < LOW_RES
        return stats

    def cows(self) -> list[dict]:
        """Numbered cows by tag, then cows awaiting a tag, newest first."""
        with self.connect() as db:
            rows = db.execute(f"""
                SELECT {COW_COLUMNS} FROM cows c LEFT JOIN photos p ON p.cow_id = c.id
                GROUP BY c.id ORDER BY c.number IS NULL, length(c.number), c.number, c.id DESC
            """).fetchall()
            coverage = self._coverage(db)
            return [self._cow(row, coverage.get(row["id"])) for row in rows]

    def cow(self, cow_id: int) -> dict:
        with self.connect() as db:
            row = db.execute(f"""
                SELECT {COW_COLUMNS} FROM cows c LEFT JOIN photos p ON p.cow_id = c.id WHERE c.id = ? GROUP BY c.id
            """, (cow_id,)).fetchone()
            coverage = self._coverage(db, cow_id) if row is not None else {}
        if row is None:
            raise NotFound("Cette vache n'existe plus.")
        return self._cow(row, coverage.get(cow_id))

    def cow_by_number(self, number: str) -> dict | None:
        number = _clean_number(number)
        with self.connect() as db:
            row = db.execute("SELECT id FROM cows WHERE number = ?", (number,)).fetchone()
        return self.cow(row[0]) if row else None

    def cow_for(self, cow_id: int | None, number: str | None) -> tuple[dict, bool]:
        """The cow an answer names: `cow_id`, else the cow with tag `number` (created if new), else a new cow without
        number. Returns (cow, whether it was created)."""
        if cow_id is not None:
            return self.cow(cow_id), False
        if number is not None and (cow := self.cow_by_number(number)) is not None:
            return cow, False
        return self.create_cow(number), True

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

    def photos(self, cow_id: int | None = None, *, active: bool = False) -> list[dict]:
        """Herd photos, oldest first. `active` leaves out photos the herd check set aside or found redundant (see
        set_aside, set_redundant)."""
        query = f"""
            SELECT p.id, p.cow_id, {COW_LABEL} AS cow, p.fingerprint, p.width, p.height, p.source, p.created_at, p.box,
                   p.origin, p.verified, p.set_aside, p.redundant, p.captured_on, p.captured_known, p.side
            FROM photos p JOIN cows c ON c.id = p.cow_id
        """
        where = ["p.set_aside = 0 AND p.redundant = 0"] if active else []
        with self.connect() as db:
            if cow_id is not None:
                self.cow(cow_id)
                where.append("p.cow_id = ?")
            rows = db.execute(query + (f" WHERE {' AND '.join(where)}" if where else "") + " ORDER BY p.id",
                              () if cow_id is None else (cow_id,))
            return [{**dict(row), "box": None if row["box"] is None else json.loads(row["box"]),
                     "view": view_of(*_cow_size(row)),
                     "verified": bool(row["verified"]), "set_aside": bool(row["set_aside"]),
                     "redundant": bool(row["redundant"]), "captured_known": bool(row["captured_known"])}
                    for row in rows]

    def _flag_exactly(self, column: str, photo_ids: Iterable[int]) -> int:
        chosen = sorted(set(photo_ids))
        with self.connect() as db:
            marks = ",".join("?" * len(chosen))
            flagged = f"id IN ({marks})" if chosen else "0"
            return db.execute(f"UPDATE photos SET {column} = ({flagged} AND verified = 0) "
                              f"WHERE {column} != ({flagged} AND verified = 0)", chosen + chosen).rowcount

    def set_aside(self, photo_ids: Iterable[int]) -> int:
        """Set aside exactly these photos (photos the operator kept stay in), returning how many changed. Set-aside
        photos stay with their cow but count for nothing: recognition, calibration and training leave them out."""
        return self._flag_exactly("set_aside", photo_ids)

    def set_redundant(self, photo_ids: Iterable[int]) -> int:
        """Mark exactly these photos as repeating a better view of their cow (photos the operator kept stay in),
        returning how many changed. Like set-aside photos they count for nothing, but nothing is wrong with them."""
        return self._flag_exactly("redundant", photo_ids)

    def keep_photo(self, photo_id: int) -> None:
        """The operator checked this photo: it is her, never to be set aside again."""
        with self.connect() as db:
            if db.execute("UPDATE photos SET verified = 1, set_aside = 0, redundant = 0 WHERE id = ?",
                          (photo_id,)).rowcount == 0:
                raise NotFound("Cette photo n'existe plus.")

    def confirmed_since(self, moment: str) -> int:
        """Photos confirmed (by the operator or by two readings of an ear tag) since `moment` (ISO time)."""
        with self.connect() as db:
            return db.execute(f"SELECT COUNT(*) FROM photos WHERE origin IN ({','.join('?' * len(CONFIRMED))}) "
                              "AND created_at >= ? AND set_aside = 0 AND redundant = 0",
                              (*CONFIRMED, moment)).fetchone()[0]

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

    def add_photo(self, cow_id: int, image: Image.Image, source: str, box: list[int] | None = None,
                  origin: str | None = None, taken: dict | None = None) -> dict | None:
        """Store a normalized photo. Returns None when the exact image is already in the herd.

        `box` is where the cow is ([] when no cow was found); None leaves it to be located later. `origin` is one of
        ORIGINS, `taken` when it was taken and the flank it shows (see _taken).
        """
        day, known, side = _taken(taken)
        files: tuple[Path, ...] = ()
        try:
            with self.connect() as db:
                if db.execute("SELECT 1 FROM cows WHERE id = ?", (cow_id,)).fetchone() is None:
                    raise NotFound("Cette vache n'existe plus.")
                inserted = db.execute("""
                    INSERT INTO photos (cow_id, fingerprint, width, height, source, created_at, box, origin,
                                        captured_on, captured_known, side)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (fingerprint) DO NOTHING
                """, (cow_id, fingerprint(image), image.width, image.height, source, _now(),
                      None if box is None else json.dumps(box), origin, day, known, side))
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
                "box": box, "origin": origin, "captured_on": day, "captured_known": known, "side": side}

    def enroll(self, cow_id: int | None, views: list[tuple], origin: str | None = None) -> dict:
        """Store cropped views of one cow as its photos, (image, source) or (image, source, taken: see _taken); `cow_id` None makes them a new, unnamed cow.

        A new cow whose views are all already in the herd is not kept: then "cow" is None. "photos" lists the ids
        added, so that an answer can be undone.
        """
        created = cow_id is None
        if created:
            cow_id = self.create_cow(None)["id"]
        added, duplicates = [], 0
        try:
            for image, source, *taken in views:
                # Each view is already cropped to its cow, so the whole image is the cow.
                photo = self.add_photo(cow_id, image, source, [0, 0, image.width, image.height], origin,
                                       *taken)
                if photo is None:
                    duplicates += 1
                else:
                    added.append(photo["id"])
        except BaseException:
            if created:
                self.delete_cow(cow_id)
            raise
        if created and not added:
            self.delete_cow(cow_id)
            return {"cow": None, "added": 0, "duplicates": duplicates, "photos": []}
        return {"cow": self.cow(cow_id), "added": len(added), "duplicates": duplicates, "photos": added}

    def move_photo(self, photo_id: int, cow_id: int) -> None:
        """Give a photo to the cow it shows: the operator says so, so it is never set aside afterwards."""
        with self.connect() as db:
            if db.execute("SELECT 1 FROM cows WHERE id = ?", (cow_id,)).fetchone() is None:
                raise NotFound("Cette vache n'existe plus.")
            if db.execute("UPDATE photos SET cow_id = ?, verified = 1, set_aside = 0, redundant = 0 WHERE id = ?",
                          (cow_id, photo_id)).rowcount == 0:
                raise NotFound("Cette photo n'existe plus.")

    def set_side(self, photo_id: int, side: str | None) -> None:
        """Which flank a herd photo shows, "left" or "right" (None: not said)."""
        with self.connect() as db:
            if db.execute("UPDATE photos SET side = ? WHERE id = ?", (side, photo_id)).rowcount == 0:
                raise NotFound("Cette photo n'existe plus.")

    def set_pending_side(self, view_id: int, side: str | None) -> None:
        with self.connect() as db:
            if db.execute("UPDATE pending_views SET side = ? WHERE id = ?", (side, view_id)).rowcount == 0:
                raise NotFound("Cette vue n'existe plus.")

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

    # Cows waiting to be identified ("À identifier"): the views of a cow a census could not settle, kept with the
    # readings of her ear tag until the operator says which cow she is.
    def pending_path(self, view_id: int, thumbnail: bool = False) -> Path:
        return self.pending_dir / f"{view_id}{'_thumb' if thumbnail else ''}.jpg"

    def add_pending(self, source: str, views: list[tuple], *, reason: str | None,
                    reads: list[dict], model_id: str | None, vector: np.ndarray | None) -> dict:
        """Queue a cow. `views` are JPEG files (or images) as in enroll(); `reads` are her ear-tag readings ({"view": the view read,
        "number", "score", "good"}, see eartags.decide)."""
        with self.connect() as db:
            pending_id = db.execute(
                "INSERT INTO pending (source, created_at, reason, tags, model_id, vector) VALUES (?, ?, ?, ?, ?, ?)",
                (source, _now(), reason, json.dumps({"reads": []}), model_id,
                 None if vector is None else vector.astype("<f4").tobytes())).lastrowid
        self.extend_pending(pending_id, views, reads)
        return self.pending_item(pending_id)

    def extend_pending(self, pending_id: int, views: list[tuple], reads: list[dict] = (),
                       vector: np.ndarray | None = None, model_id: str | None = None) -> None:
        """Add views of a queued cow seen again (PENDING_VIEWS at most), their tag readings, and her embedding, now
        averaged over both sightings. JPEG views are stored as they are: identified later, they give the same herd
        photos as a census that recognized her would have."""
        written: list[Path] = []
        try:
            with self.connect() as db:
                row = db.execute("SELECT tags, model_id, vector FROM pending WHERE id = ?", (pending_id,)).fetchone()
                if row is None:
                    raise NotFound("Cette vache a déjà été identifiée.")
                ids = []
                kept = db.execute("SELECT COUNT(*) FROM pending_views WHERE pending_id = ?", (pending_id,)).fetchone()[0]
                for view, source, *taken in views[:max(0, PENDING_VIEWS - kept)]:
                    if isinstance(view, Image.Image):
                        with BytesIO() as buffer:
                            view.save(buffer, format="JPEG", quality=95)
                            view = buffer.getvalue()
                    with Image.open(BytesIO(view)) as image:
                        thumbnail = image.convert("RGB")
                    view_id = db.execute(
                        "INSERT INTO pending_views (pending_id, source, width, height, captured_on, captured_known, side) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)", (pending_id, source, thumbnail.width, thumbnail.height,
                                                         *_taken(taken[0] if taken else None))).lastrowid
                    ids.append(view_id)
                    written += [self.pending_path(view_id), self.pending_path(view_id, thumbnail=True)]
                    written[-2].write_bytes(view)
                    thumbnail.thumbnail((320, 320))
                    thumbnail.save(written[-1], quality=85)
                tags = json.loads(row["tags"])
                # Readings name the view they were made on within this sighting: keep sightings apart.
                sighting = uuid4().hex[:8]
                tags["reads"] += [{**read, "view": f"{sighting}:{read['view']}"} for read in reads]
                if vector is not None and row["vector"] is not None and row["model_id"] == model_id:
                    vector = vector + np.frombuffer(row["vector"], dtype="<f4")
                    vector = vector / max(float(np.linalg.norm(vector)), 1e-8)
                db.execute("UPDATE pending SET tags = ?, model_id = COALESCE(?, model_id), vector = COALESCE(?, vector) "
                           "WHERE id = ?", (json.dumps(tags), model_id if vector is not None else None,
                                            None if vector is None else vector.astype("<f4").tobytes(), pending_id))
        except BaseException:
            for path in written:
                path.unlink(missing_ok=True)
            raise

    def _pending(self, db: sqlite3.Connection, row: sqlite3.Row) -> dict:
        views = db.execute("SELECT id, source, width, height, captured_on, captured_known, side FROM pending_views "
                           "WHERE pending_id = ? ORDER BY id", (row["id"],)).fetchall()
        return {"id": row["id"], "source": row["source"], "created_at": row["created_at"], "reason": row["reason"],
                "reads": json.loads(row["tags"])["reads"], "model_id": row["model_id"],
                "views": [{**dict(view), "captured_known": bool(view["captured_known"]),
                           "view": view_of(view["width"], view["height"])} for view in views]}

    def pending_items(self) -> list[dict]:
        with self.connect() as db:
            return [self._pending(db, row) for row in db.execute("SELECT * FROM pending ORDER BY id")]

    def pending_item(self, pending_id: int) -> dict:
        with self.connect() as db:
            row = db.execute("SELECT * FROM pending WHERE id = ?", (pending_id,)).fetchone()
            if row is None:
                raise NotFound("Cette vache a déjà été identifiée.")
            return self._pending(db, row)

    def pending_count(self) -> int:
        with self.connect() as db:
            return db.execute("SELECT COUNT(*) FROM pending").fetchone()[0]

    def pending_vectors(self, model_id: str) -> dict[int, np.ndarray]:
        """The embedding of each queued cow computed with `model_id` (cows queued with another model are missing)."""
        with self.connect() as db:
            rows = db.execute("SELECT id, vector FROM pending WHERE model_id = ? AND vector IS NOT NULL", (model_id,))
            return {row["id"]: np.frombuffer(row["vector"], dtype="<f4") for row in rows}

    def set_pending_vector(self, pending_id: int, model_id: str, vector: np.ndarray) -> None:
        with self.connect() as db:
            db.execute("UPDATE pending SET model_id = ?, vector = ? WHERE id = ?",
                       (model_id, vector.astype("<f4").tobytes(), pending_id))

    def pending_images(self, item: dict, keep: Iterable[int] | None = None) -> list[tuple[Image.Image, str, dict]]:
        """The views of a queued cow, as enroll() takes them (only those in `keep` when given)."""
        chosen = None if keep is None else set(keep)
        images = []
        for view in item["views"]:
            if chosen is None or view["id"] in chosen:
                with Image.open(self.pending_path(view["id"])) as source:
                    images.append((source.convert("RGB"), view["source"],
                                   {key: view[key] for key in ("captured_on", "captured_known", "side")}))
        return images

    def delete_pending(self, pending_id: int) -> None:
        with self.connect() as db:
            views = [row[0] for row in db.execute("SELECT id FROM pending_views WHERE pending_id = ?", (pending_id,))]
            if db.execute("DELETE FROM pending WHERE id = ?", (pending_id,)).rowcount == 0:
                raise NotFound("Cette vache a déjà été identifiée.")
        for view_id in views:
            self.pending_path(view_id).unlink(missing_ok=True)
            self.pending_path(view_id, thumbnail=True).unlink(missing_ok=True)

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
