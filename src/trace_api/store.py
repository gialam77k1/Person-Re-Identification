from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TraceStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS gallery_occurrences (
                    id TEXT PRIMARY KEY,
                    gallery_revision TEXT NOT NULL,
                    identity_id TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    camera_id INTEGER NOT NULL CHECK(camera_id BETWEEN 1 AND 6),
                    captured_at TEXT NOT NULL,
                    object_key TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_occurrence_revision_identity
                    ON gallery_occurrences(gallery_revision, identity_id, captured_at);

                CREATE TABLE IF NOT EXISTS gallery_state (
                    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
                    status TEXT NOT NULL,
                    active_collection TEXT,
                    active_revision TEXT,
                    desired_revision TEXT,
                    gallery_release TEXT,
                    processed INTEGER NOT NULL DEFAULT 0,
                    total INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    updated_at TEXT NOT NULL
                );
                INSERT OR IGNORE INTO gallery_state(
                    singleton, status, processed, total, updated_at
                ) VALUES (1, 'EMPTY', 0, 0, '');
                """
            )

    def add_revision(self, revision: str, rows: list[dict[str, Any]]) -> None:
        created_at = now_iso()
        with self.connect() as connection:
            connection.executemany(
                """
                INSERT INTO gallery_occurrences(
                    id, gallery_revision, identity_id, display_name, camera_id,
                    captured_at, object_key, content_type, source_name,
                    content_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        row["id"],
                        revision,
                        row["identity_id"],
                        row["display_name"],
                        row["camera_id"],
                        row["captured_at"],
                        row["object_key"],
                        row["content_type"],
                        row["source_name"],
                        row["content_sha256"],
                        created_at,
                    )
                    for row in rows
                ],
            )
            connection.execute(
                """
                UPDATE gallery_state
                SET desired_revision = ?, status = 'PENDING', processed = 0,
                    total = ?, error = NULL, updated_at = ?
                WHERE singleton = 1
                """,
                (revision, len(rows), created_at),
            )

    def state(self) -> dict[str, Any]:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM gallery_state WHERE singleton = 1").fetchone()
        return dict(row) if row else {}

    def update_state(self, **values: Any) -> dict[str, Any]:
        allowed = {
            "status",
            "active_collection",
            "active_revision",
            "desired_revision",
            "gallery_release",
            "processed",
            "total",
            "error",
        }
        selected = {key: value for key, value in values.items() if key in allowed}
        selected["updated_at"] = now_iso()
        assignments = ", ".join(f"{key} = ?" for key in selected)
        with self.connect() as connection:
            connection.execute(
                f"UPDATE gallery_state SET {assignments} WHERE singleton = 1",
                tuple(selected.values()),
            )
        return self.state()

    def occurrences(self, revision: str) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM gallery_occurrences
                WHERE gallery_revision = ? ORDER BY captured_at, id
                """,
                (revision,),
            ).fetchall()
        return [dict(row) for row in rows]

    def identity_occurrences(self, revision: str, identity_id: str) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, identity_id, display_name, camera_id, captured_at
                FROM gallery_occurrences
                WHERE gallery_revision = ? AND identity_id = ?
                ORDER BY captured_at, id
                """,
                (revision, identity_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def occurrence(self, occurrence_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM gallery_occurrences WHERE id = ?", (occurrence_id,)).fetchone()
        return dict(row) if row else None

    def revision_summary(self, revision: str | None) -> dict[str, int]:
        if not revision:
            return {"images": 0, "identities": 0, "cameras": 0}
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS images,
                       COUNT(DISTINCT identity_id) AS identities,
                       COUNT(DISTINCT camera_id) AS cameras
                FROM gallery_occurrences WHERE gallery_revision = ?
                """,
                (revision,),
            ).fetchone()
        return {key: int(row[key]) for key in ("images", "identities", "cameras")}
