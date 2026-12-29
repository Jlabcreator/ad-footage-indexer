"""Resumable SQLite checkpoint store for 600GB-scale batch pipeline runs."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")


def to_portable_work_path(path: Path, work_dir: Path) -> str:
    """Store work_dir-internal paths as OS-independent POSIX relative strings (e.g. proxies_l2/vid_x.mp4)."""
    try:
        rel = path.resolve().relative_to(work_dir.resolve())
        return rel.as_posix()
    except ValueError:
        return path.as_posix()


def resolve_work_path(
    work_dir: Path,
    stored_path: str | None,
    fallback_subdir: str = "",
) -> Path | None:
    """Resolve a stored proxy/contact-sheet path across Windows <-> macOS handoffs."""
    if not stored_path:
        return None
    norm = stored_path.strip().replace("\\", "/")
    if not norm:
        return None

    # 1. Preferred: relative path inside work_dir
    is_abs = norm.startswith("/") or bool(_WIN_DRIVE_RE.match(norm))
    if not is_abs:
        cand = work_dir / Path(*norm.split("/"))
        if cand.exists():
            return cand
        # Even if not yet created, return relative target unless fallback finds it
        if fallback_subdir:
            fb = work_dir / fallback_subdir / norm.rsplit("/", 1)[-1]
            if fb.exists():
                return fb
        return cand

    # 2. Same-OS legacy absolute path
    direct = Path(stored_path)
    if direct.exists():
        return direct

    # 3. Cross-OS handoff fallback: legacy Windows absolute path opened on macOS/Linux (or vice versa)
    parts = [p for p in norm.split("/") if p]
    for marker in ("proxies_l2", "contact_sheets", "proxies_l3"):
        if marker in parts:
            idx = parts.index(marker)
            cand = work_dir.joinpath(*parts[idx:])
            if cand.exists():
                return cand
    if fallback_subdir and parts:
        fb = work_dir / fallback_subdir / parts[-1]
        if fb.exists():
            return fb
    return direct

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS assets (
    asset_id TEXT PRIMARY KEY,
    local_abs_path TEXT NOT NULL,
    local_rel_path TEXT NOT NULL,
    parent_folder_hint TEXT NOT NULL,
    media_type TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'scanned',

    media_meta_json TEXT,
    cv_metrics_json TEXT,
    l1_dedup_rep_id TEXT,
    l2_proxy_local_path TEXT,
    l3_proxy_local_path TEXT,
    contact_sheet_local_path TEXT,

    l2_proxy_gcs_uri TEXT,
    l3_proxy_gcs_uri TEXT,
    contact_sheet_gcs_uri TEXT,

    l2_annotation_json TEXT,
    l2_model TEXT,
    l3_selected INTEGER NOT NULL DEFAULT 0,
    l3_reasons_json TEXT,
    l3_priority REAL NOT NULL DEFAULT 0.0,
    l3_annotation_json TEXT,
    l3_model TEXT,

    final_annotation_json TEXT,
    embedding_json TEXT,
    embedding_model TEXT,

    cluster_id TEXT,
    cluster_size INTEGER DEFAULT 1,
    is_cluster_best INTEGER DEFAULT 1,

    error_message TEXT,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_assets_status ON assets(status);
CREATE INDEX IF NOT EXISTS idx_assets_l3_selected ON assets(l3_selected);
CREATE INDEX IF NOT EXISTS idx_assets_media_type ON assets(media_type);

CREATE TABLE IF NOT EXISTS batch_jobs (
    job_key TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    model TEXT NOT NULL,
    input_gcs_uri TEXT NOT NULL,
    output_gcs_prefix TEXT NOT NULL,
    vertex_job_name TEXT,
    state TEXT NOT NULL DEFAULT 'CREATED',
    item_count INTEGER NOT NULL DEFAULT 0,
    stats_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class StateStore:
    """Thread-safe SQLite checkpoint state manager."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Idempotent migration for existing state.db files created before v0.2.0
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(assets)").fetchall()}
            if "l1_dedup_rep_id" not in cols:
                conn.execute("ALTER TABLE assets ADD COLUMN l1_dedup_rep_id TEXT")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=60.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO metadata(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def get_meta(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default

    def upsert_scanned_assets(self, rows: list[dict[str, Any]]) -> tuple[int, int]:
        """Insert newly discovered files; skip unchanged already-tracked files. Returns (inserted, skipped)."""
        now = time.time()
        inserted = 0
        skipped = 0
        with self._connect() as conn:
            existing_ids = {
                r["asset_id"] for r in conn.execute("SELECT asset_id FROM assets").fetchall()
            }
            to_insert = []
            for r in rows:
                if r["asset_id"] in existing_ids:
                    skipped += 1
                    continue
                to_insert.append(
                    (
                        r["asset_id"],
                        r["local_abs_path"],
                        r["local_rel_path"],
                        r["parent_folder_hint"],
                        r["media_type"],
                        r["file_size_bytes"],
                        r["mtime_ns"],
                        "scanned",
                        now,
                    )
                )
                inserted += 1
            if to_insert:
                conn.executemany(
                    """
                    INSERT INTO assets (
                        asset_id, local_abs_path, local_rel_path, parent_folder_hint,
                        media_type, file_size_bytes, mtime_ns, status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    to_insert,
                )
        return inserted, skipped

    def fetch_assets(
        self,
        where_clause: str = "1=1",
        params: tuple[Any, ...] = (),
        order_by: str = "local_rel_path ASC",
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM assets WHERE {where_clause} ORDER BY {order_by}", params
            ).fetchall()
            return [dict(r) for r in rows]

    def get_asset(self, asset_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM assets WHERE asset_id = ?", (asset_id,)).fetchone()
            return dict(row) if row else None

    def update_asset(self, asset_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [asset_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE assets SET {cols} WHERE asset_id = ?", vals)

    def bulk_update_assets(self, updates: list[tuple[str, dict[str, Any]]]) -> None:
        if not updates:
            return
        now = time.time()
        with self._connect() as conn:
            for asset_id, fields in updates:
                if not fields:
                    continue
                fields = dict(fields)
                fields["updated_at"] = now
                cols = ", ".join(f"{k} = ?" for k in fields)
                vals = list(fields.values()) + [asset_id]
                conn.execute(f"UPDATE assets SET {cols} WHERE asset_id = ?", vals)

    def count_by_status(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) as cnt FROM assets GROUP BY status"
            ).fetchall()
            return {r["status"]: r["cnt"] for r in rows}

    def total_assets(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) as cnt FROM assets").fetchone()
            return int(row["cnt"]) if row else 0

    def upsert_batch_job(
        self,
        job_key: str,
        stage: str,
        model: str,
        input_gcs_uri: str,
        output_gcs_prefix: str,
        vertex_job_name: str,
        state: str,
        item_count: int,
        stats: dict[str, Any] | None = None,
    ) -> None:
        now = time.time()
        stats_json = json.dumps(stats, ensure_ascii=False) if stats is not None else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO batch_jobs (
                    job_key, stage, model, input_gcs_uri, output_gcs_prefix,
                    vertex_job_name, state, item_count, stats_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_key) DO UPDATE SET
                    vertex_job_name = excluded.vertex_job_name,
                    state = excluded.state,
                    stats_json = COALESCE(excluded.stats_json, batch_jobs.stats_json),
                    updated_at = excluded.updated_at
                """,
                (
                    job_key,
                    stage,
                    model,
                    input_gcs_uri,
                    output_gcs_prefix,
                    vertex_job_name,
                    state,
                    item_count,
                    stats_json,
                    now,
                    now,
                ),
            )

    def get_batch_jobs(self, stage: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if stage:
                rows = conn.execute(
                    "SELECT * FROM batch_jobs WHERE stage = ? ORDER BY created_at ASC", (stage,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM batch_jobs ORDER BY created_at ASC"
                ).fetchall()
            return [dict(r) for r in rows]
