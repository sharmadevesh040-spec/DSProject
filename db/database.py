"""SQLite persistence layer for digital content authenticity verifications.

Stores input hash, UTC timestamp, all individual signal scores, final verdict,
calibrated confidence, plain-English explanation, and structured JSON details.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from PIL import Image

from modules.config import load_config, resolve_path


def compute_input_hash(
    image: str | Path | Image.Image | bytes,
    caption: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 hash over image bytes and normalized caption."""
    hasher = hashlib.sha256()
    if isinstance(image, bytes):
        hasher.update(image)
    elif isinstance(image, (str, Path)):
        hasher.update(Path(image).read_bytes())
    else:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        hasher.update(buf.getvalue())
    hasher.update(b"|")
    hasher.update((caption or "").strip().encode("utf-8"))
    return hasher.hexdigest()


class VerificationDB:
    """SQLite database helper for storing and querying verification history."""

    def __init__(self, db_path: str | Path | None = None, config: dict[str, Any] | None = None) -> None:
        cfg = config or load_config()
        resolved = db_path or cfg.get("paths", {}).get("db_path", "db/authenticity.sqlite")
        self.db_path: Path = resolve_path(resolved)
        self.init_db()

    @contextlib.contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection, commit/rollback transaction, and close handle."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create the ``verifications`` table and indexes if they do not exist."""
        with self._session() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS verifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    input_hash TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    filename TEXT,
                    caption TEXT,
                    image_score REAL,
                    ela_score REAL,
                    metadata_score REAL,
                    text_score REAL,
                    sensationalism_score REAL,
                    crossverify_score REAL,
                    gradcam_score REAL,
                    fusion_score REAL,
                    verdict TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    explanation TEXT NOT NULL,
                    details_json TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_verifications_hash ON verifications(input_hash)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_verifications_ts ON verifications(timestamp DESC)"
            )

    def log_verification(
        self,
        input_hash: str,
        filename: str | None,
        caption: str | None,
        signal_scores: dict[str, float | None],
        verdict: str,
        confidence: float,
        explanation: str,
        details: dict[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> int:
        """Insert a verification record and return its integer row ID."""
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        details_str = json.dumps(details or {}, default=str)
        with self._session() as conn:
            cur = conn.execute(
                """
                INSERT INTO verifications (
                    input_hash, timestamp, filename, caption,
                    image_score, ela_score, metadata_score,
                    text_score, sensationalism_score, crossverify_score,
                    gradcam_score, fusion_score,
                    verdict, confidence, explanation, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    input_hash,
                    ts,
                    filename,
                    caption,
                    signal_scores.get("image_detector"),
                    signal_scores.get("ela"),
                    signal_scores.get("metadata"),
                    signal_scores.get("text_detector"),
                    signal_scores.get("sensationalism"),
                    signal_scores.get("crossverify"),
                    signal_scores.get("gradcam"),
                    signal_scores.get("fusion"),
                    verdict,
                    float(confidence),
                    explanation,
                    details_str,
                ),
            )
            return int(cur.lastrowid)

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        record = dict(row)
        raw_details = record.pop("details_json", None)
        if raw_details:
            try:
                record["details"] = json.loads(raw_details)
            except json.JSONDecodeError:
                record["details"] = {}
        else:
            record["details"] = {}
        return record

    def get_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return the most recent verification records ordered newest-first."""
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM verifications ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_by_id(self, record_id: int) -> dict[str, Any] | None:
        """Fetch a single verification record by primary key."""
        with self._session() as conn:
            row = conn.execute(
                "SELECT * FROM verifications WHERE id = ?",
                (int(record_id),),
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def find_by_hash(self, input_hash: str) -> list[dict[str, Any]]:
        """Lookup prior verifications matching an ``input_hash``."""
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM verifications WHERE input_hash = ? ORDER BY id DESC",
                (input_hash,),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def count(self) -> int:
        """Return total number of logged verifications."""
        with self._session() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM verifications").fetchone()
        return int(row["cnt"]) if row else 0
