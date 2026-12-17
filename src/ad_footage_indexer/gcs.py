"""Google Cloud Storage parallel uploader, Batch JSONL reader/writer, and temporary artifact cleanup."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


class GCSManager:
    """Thin, resumable wrapper over google-cloud-storage for temporary Batch proxies and JSONLs."""

    def __init__(self, bucket_name: str, project: str | None = None) -> None:
        if not bucket_name:
            raise ValueError("ADINDEX_GCS_BUCKET 未配置，请在 .env 或命令行指定 GCS 存储桶名称。")
        from google.cloud import storage

        self.bucket_name = bucket_name.removeprefix("gs://").strip("/")
        self.client = storage.Client(project=project or None)
        self.bucket = self.client.bucket(self.bucket_name)

    def gcs_uri(self, blob_path: str) -> str:
        clean = blob_path.lstrip("/")
        return f"gs://{self.bucket_name}/{clean}"

    def list_existing_names(self, prefix: str) -> set[str]:
        clean = prefix.lstrip("/")
        return {blob.name for blob in self.client.list_blobs(self.bucket_name, prefix=clean)}

    def upload_file(self, local_path: Path, blob_path: str, content_type: str | None = None) -> str:
        clean = blob_path.lstrip("/")
        blob = self.bucket.blob(clean)
        blob.upload_from_filename(str(local_path), content_type=content_type)
        return self.gcs_uri(clean)

    def upload_text(self, text: str, blob_path: str, content_type: str = "application/jsonl") -> str:
        clean = blob_path.lstrip("/")
        blob = self.bucket.blob(clean)
        blob.upload_from_string(text.encode("utf-8"), content_type=content_type)
        return self.gcs_uri(clean)

    def upload_files_parallel(
        self,
        items: list[tuple[Path, str, str]],
        prefix_for_skip: str,
        max_workers: int = 16,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, str]:
        """Upload (local_path, blob_path, content_type) tuples in parallel, skipping existing blobs."""
        existing = self.list_existing_names(prefix_for_skip)
        results: dict[str, str] = {}
        pending: list[tuple[Path, str, str]] = []

        for local_path, blob_path, mime in items:
            clean = blob_path.lstrip("/")
            if clean in existing:
                results[clean] = self.gcs_uri(clean)
            else:
                pending.append((local_path, clean, mime))

        done = len(results)
        total = len(items)
        if on_progress:
            on_progress(done, total)

        if pending:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    pool.submit(self.upload_file, lp, bp, mime): bp
                    for lp, bp, mime in pending
                }
                for fut in as_completed(futs):
                    bp = futs[fut]
                    results[bp] = fut.result()
                    done += 1
                    if on_progress:
                        on_progress(done, total)
        return results

    def iter_jsonl_under_prefix(self, gcs_uri_prefix: str) -> Iterator[dict[str, Any]]:
        """Stream all JSONL output rows written by a Vertex AI Batch Prediction job in GCS."""
        prefix = gcs_uri_prefix
        if prefix.startswith("gs://"):
            _, rest = prefix.split("gs://", 1)
            bucket_part, _, path_part = rest.partition("/")
            bucket_name = bucket_part
            prefix = path_part
        else:
            bucket_name = self.bucket_name

        blobs = sorted(
            self.client.list_blobs(bucket_name, prefix=prefix.lstrip("/")),
            key=lambda b: b.name,
        )
        for blob in blobs:
            if not blob.name.endswith(".jsonl"):
                continue
            raw = blob.download_as_bytes().decode("utf-8", errors="replace")
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)

    def cleanup_prefix(self, prefix: str) -> tuple[int, int]:
        """Delete all temporary proxies and Batch JSONLs under a job prefix. Returns (count, bytes)."""
        clean = prefix.lstrip("/")
        blobs = list(self.client.list_blobs(self.bucket_name, prefix=clean))
        if not blobs:
            return 0, 0
        total_bytes = sum(int(b.size or 0) for b in blobs)
        # Batch delete in chunks of 100
        chunk_size = 100
        for i in range(0, len(blobs), chunk_size):
            batch = blobs[i : i + chunk_size]
            try:
                self.bucket.delete_blobs(batch)
            except Exception:  # noqa: BLE001
                for b in batch:
                    try:
                        b.delete()
                    except Exception as exc:  # noqa: BLE001
                        logging.getLogger(__name__).warning("Failed to delete GCS blob %s: %s", b.name, exc)
        return len(blobs), total_bytes
