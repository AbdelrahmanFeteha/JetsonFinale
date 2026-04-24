"""
inspection/local_db.py — Local SQLite backup for inspection results.

Mirrors the ground-station DB schema.  Every inspection is written here
immediately after the POST attempt, with sent=1 on success, sent=0 on failure.
"""

import sqlite3
from pathlib import Path

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "inspections_local.db"


def init_db(db_path: Path = _DEFAULT_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    _create_tables(conn)
    print(f"[INFO] Local SQLite DB: {db_path}")
    return conn


def _create_tables(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS inspections (
            inspection_id   TEXT PRIMARY KEY,
            timestamp       TEXT NOT NULL,
            height_cm       REAL NOT NULL,
            has_crack       INTEGER NOT NULL,
            confidence      REAL NOT NULL,
            dominant_frequency_hz REAL,
            created_at      TEXT NOT NULL,
            sent            INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS acoustic_results (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            inspection_id   TEXT UNIQUE NOT NULL REFERENCES inspections(inspection_id),
            has_crack       INTEGER NOT NULL,
            confidence      REAL NOT NULL,
            dominant_frequency_hz REAL,
            audio           TEXT,
            spectrogram     TEXT
        );

        CREATE TABLE IF NOT EXISTS visual_results (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            inspection_id   TEXT UNIQUE NOT NULL REFERENCES inspections(inspection_id),
            has_crack       INTEGER NOT NULL,
            confidence      REAL NOT NULL,
            severity_score  REAL,
            inference_seconds REAL,
            image           TEXT
        );

        CREATE TABLE IF NOT EXISTS crack_geometry (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            visual_result_id INTEGER UNIQUE NOT NULL REFERENCES visual_results(id),
            mask_area_px    INTEGER,
            length_px       INTEGER,
            avg_width_px    REAL,
            max_width_px    REAL,
            branch_points   INTEGER
        );
    """)
    conn.commit()


def save_inspection(conn: sqlite3.Connection, payload: dict, sent: bool) -> None:
    inspection_id = payload["inspection_id"]
    visual        = payload.get("visual", {})
    geometry      = visual.get("crack_geometry", {}) or {}

    with conn:
        conn.execute("""
            INSERT OR REPLACE INTO inspections
                (inspection_id, timestamp, height_cm, has_crack, confidence,
                 dominant_frequency_hz, created_at, sent)
            VALUES (?, ?, ?, ?, ?, ?, datetime('now'), ?)
        """, (
            inspection_id,
            payload["timestamp"],
            payload["height_cm"],
            int(payload["has_crack"]),
            payload["confidence"],
            payload.get("dominant_frequency_hz"),
            int(sent),
        ))

        conn.execute("""
            INSERT OR REPLACE INTO acoustic_results
                (inspection_id, has_crack, confidence, dominant_frequency_hz,
                 audio, spectrogram)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            inspection_id,
            int(payload["has_crack"]),
            payload["confidence"],
            payload.get("dominant_frequency_hz"),
            payload.get("audio"),
            payload.get("spectrogram"),
        ))

        conn.execute("""
            INSERT OR REPLACE INTO visual_results
                (inspection_id, has_crack, confidence, severity_score,
                 inference_seconds, image)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            inspection_id,
            int(visual.get("has_crack", False)),
            visual.get("confidence"),
            visual.get("severity_score"),
            visual.get("inference_seconds"),
            visual.get("image"),
        ))

        visual_result_id = conn.execute(
            "SELECT id FROM visual_results WHERE inspection_id = ?", (inspection_id,)
        ).fetchone()[0]

        conn.execute("""
            INSERT OR REPLACE INTO crack_geometry
                (visual_result_id, mask_area_px, length_px, avg_width_px,
                 max_width_px, branch_points)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            visual_result_id,
            geometry.get("mask_area_px"),
            geometry.get("length_px"),
            geometry.get("avg_width_px"),
            geometry.get("max_width_px"),
            geometry.get("branch_points"),
        ))
