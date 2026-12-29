from __future__ import annotations

import json
import sqlite3
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence


def pack_f32(vec: Sequence[float] | None) -> bytes | None:
    if vec is None:
        return None
    if hasattr(vec, "astype") and hasattr(vec, "tobytes"):
        return vec.astype("<f4", copy=False).tobytes()
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_f32(blob: bytes | None, dim: int | None) -> list[float] | None:
    if blob is None or not dim:
        return None
    expected = dim * 4
    if len(blob) != expected:
        return None
    return list(struct.unpack(f"<{dim}f", blob))


@dataclass
class FaceRecord:
    face_index: int
    det_score: float
    x1: float
    y1: float
    x2: float
    y2: float
    landmarks: list[list[float]] | None
    sharpness: float
    eyes_open_score: float | None = None
    eye_source: str = "none"
    emb_model: str | None = None
    emb: list[float] | None = None

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def center_x(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def center_y(self) -> float:
        return 0.5 * (self.y1 + self.y2)


@dataclass
class PhotoRecord:
    path: str
    size: int
    mtime: int
    sha256: str
    width: int
    height: int
    capture_ts: float | None
    ts_source: str  # 'exif' | 'filename' | 'none'
    gps_lat: float | None
    gps_lon: float | None
    sharpness: float
    scene_model: str | None = None
    scene_emb: list[float] | None = None
    f_number: float | None = None
    focal_length: float | None = None
    bg_sharpness: float | None = None
    faces: list[FaceRecord] = field(default_factory=list)


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS photos (
    path            TEXT PRIMARY KEY,
    size            INTEGER NOT NULL,
    mtime           INTEGER NOT NULL,
    sha256          TEXT NOT NULL,
    width           INTEGER NOT NULL,
    height          INTEGER NOT NULL,
    capture_ts      REAL,
    ts_source       TEXT NOT NULL,
    gps_lat         REAL,
    gps_lon         REAL,
    sharpness       REAL NOT NULL,
    f_number        REAL,
    focal_length    REAL,
    bg_sharpness    REAL,
    scene_model     TEXT,
    scene_dim       INTEGER,
    scene_emb       BLOB,
    updated_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS faces (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_path      TEXT NOT NULL REFERENCES photos(path) ON DELETE CASCADE,
    face_index      INTEGER NOT NULL,
    det_score       REAL NOT NULL,
    x1              REAL NOT NULL,
    y1              REAL NOT NULL,
    x2              REAL NOT NULL,
    y2              REAL NOT NULL,
    landmarks_json  TEXT,
    sharpness       REAL NOT NULL,
    eyes_open_score REAL,
    eye_source      TEXT,
    emb_model       TEXT,
    emb_dim         INTEGER,
    emb             BLOB
);

CREATE INDEX IF NOT EXISTS idx_faces_photo_path ON faces(photo_path);

CREATE TABLE IF NOT EXISTS text_embeddings (
    model           TEXT NOT NULL,
    label           TEXT NOT NULL,
    prompt          TEXT NOT NULL,
    dim             INTEGER NOT NULL,
    emb             BLOB NOT NULL,
    PRIMARY KEY (model, label)
);
"""


class PhotoCache:
    """SQLite cache with Rust-compatible little-endian float32 embedding BLOBs."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        # Safe additive migration for existing cache DBs
        existing_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(photos)").fetchall()}
        for col, col_type in (("f_number", "REAL"), ("focal_length", "REAL"), ("bg_sharpness", "REAL")):
            if col not in existing_cols:
                self.conn.execute(f"ALTER TABLE photos ADD COLUMN {col} {col_type}")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> PhotoCache:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def get_photo(
        self,
        path: str,
        size: int,
        mtime: int,
        expected_scene_model: str | None = None,
        expected_face_model: str | None = None,
    ) -> PhotoRecord | None:
        row = self.conn.execute(
            "SELECT * FROM photos WHERE path = ? AND size = ? AND mtime = ?",
            (path, size, mtime),
        ).fetchone()
        if row is None:
            return None
        if expected_scene_model is not None and row["scene_model"] != expected_scene_model:
            return None

        face_rows = self.conn.execute(
            "SELECT * FROM faces WHERE photo_path = ? ORDER BY face_index ASC",
            (path,),
        ).fetchall()

        faces: list[FaceRecord] = []
        for fr in face_rows:
            if expected_face_model is not None and fr["emb_model"] not in (None, expected_face_model):
                return None
            lm = json.loads(fr["landmarks_json"]) if fr["landmarks_json"] else None
            faces.append(
                FaceRecord(
                    face_index=fr["face_index"],
                    det_score=fr["det_score"],
                    x1=fr["x1"],
                    y1=fr["y1"],
                    x2=fr["x2"],
                    y2=fr["y2"],
                    landmarks=lm,
                    sharpness=fr["sharpness"],
                    eyes_open_score=fr["eyes_open_score"],
                    eye_source=fr["eye_source"] or "none",
                    emb_model=fr["emb_model"],
                    emb=unpack_f32(fr["emb"], fr["emb_dim"]),
                )
            )

        row_keys = set(row.keys())
        return PhotoRecord(
            path=row["path"],
            size=row["size"],
            mtime=row["mtime"],
            sha256=row["sha256"],
            width=row["width"],
            height=row["height"],
            capture_ts=row["capture_ts"],
            ts_source=row["ts_source"],
            gps_lat=row["gps_lat"],
            gps_lon=row["gps_lon"],
            sharpness=row["sharpness"],
            f_number=row["f_number"] if "f_number" in row_keys else None,
            focal_length=row["focal_length"] if "focal_length" in row_keys else None,
            bg_sharpness=row["bg_sharpness"] if "bg_sharpness" in row_keys else None,
            scene_model=row["scene_model"],
            scene_emb=unpack_f32(row["scene_emb"], row["scene_dim"]),
            faces=faces,
        )

    def upsert_photo(self, rec: PhotoRecord, commit: bool = True) -> None:
        scene_blob = pack_f32(rec.scene_emb)
        scene_dim = len(rec.scene_emb) if rec.scene_emb is not None else None
        self.conn.execute(
            """
            INSERT INTO photos (
                path, size, mtime, sha256, width, height,
                capture_ts, ts_source, gps_lat, gps_lon,
                sharpness, f_number, focal_length, bg_sharpness,
                scene_model, scene_dim, scene_emb, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                size = excluded.size,
                mtime = excluded.mtime,
                sha256 = excluded.sha256,
                width = excluded.width,
                height = excluded.height,
                capture_ts = excluded.capture_ts,
                ts_source = excluded.ts_source,
                gps_lat = excluded.gps_lat,
                gps_lon = excluded.gps_lon,
                sharpness = excluded.sharpness,
                f_number = excluded.f_number,
                focal_length = excluded.focal_length,
                bg_sharpness = excluded.bg_sharpness,
                scene_model = excluded.scene_model,
                scene_dim = excluded.scene_dim,
                scene_emb = excluded.scene_emb,
                updated_at = excluded.updated_at
            """,
            (
                rec.path,
                rec.size,
                rec.mtime,
                rec.sha256,
                rec.width,
                rec.height,
                rec.capture_ts,
                rec.ts_source,
                rec.gps_lat,
                rec.gps_lon,
                rec.sharpness,
                rec.f_number,
                rec.focal_length,
                rec.bg_sharpness,
                rec.scene_model,
                scene_dim,
                scene_blob,
                time.time(),
            ),
        )
        self.conn.execute("DELETE FROM faces WHERE photo_path = ?", (rec.path,))
        for face in rec.faces:
            emb_blob = pack_f32(face.emb)
            emb_dim = len(face.emb) if face.emb is not None else None
            lm_json = json.dumps(face.landmarks) if face.landmarks is not None else None
            self.conn.execute(
                """
                INSERT INTO faces (
                    photo_path, face_index, det_score, x1, y1, x2, y2,
                    landmarks_json, sharpness, eyes_open_score, eye_source,
                    emb_model, emb_dim, emb
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.path,
                    face.face_index,
                    face.det_score,
                    face.x1,
                    face.y1,
                    face.x2,
                    face.y2,
                    lm_json,
                    face.sharpness,
                    face.eyes_open_score,
                    face.eye_source,
                    face.emb_model,
                    emb_dim,
                    emb_blob,
                ),
            )
        if commit:
            self.conn.commit()

    def get_text_embeddings(self, model: str, labels: Iterable[str]) -> dict[str, tuple[str, list[float]]]:
        out: dict[str, tuple[str, list[float]]] = {}
        label_list = list(labels)
        if not label_list:
            return out
        placeholders = ",".join("?" for _ in label_list)
        rows = self.conn.execute(
            f"SELECT label, prompt, dim, emb FROM text_embeddings WHERE model = ? AND label IN ({placeholders})",
            [model, *label_list],
        ).fetchall()
        for row in rows:
            vec = unpack_f32(row["emb"], row["dim"])
            if vec is not None:
                out[row["label"]] = (row["prompt"], vec)
        return out

    def upsert_text_embedding(self, model: str, label: str, prompt: str, emb: Sequence[float]) -> None:
        blob = pack_f32(emb)
        assert blob is not None
        self.conn.execute(
            """
            INSERT INTO text_embeddings (model, label, prompt, dim, emb)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(model, label) DO UPDATE SET
                prompt = excluded.prompt,
                dim = excluded.dim,
                emb = excluded.emb
            """,
            (model, label, prompt, len(emb), blob),
        )
        self.conn.commit()
