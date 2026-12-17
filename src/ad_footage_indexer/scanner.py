"""Fast filesystem scanner, stratified sampler, and GCP Vertex AI Batch cost estimator."""

from __future__ import annotations

import hashlib
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ad_footage_indexer.config import AppConfig

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mts", ".m2ts"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

IGNORED_DIR_NAMES = {
    ".git",
    ".svn",
    "__pycache__",
    ".adindex_work",
    "adindex_output",
    "@eaDir",
    "$RECYCLE.BIN",
    "System Volume Information",
    ".Trashes",
    ".Spotlight-V100",
}


@dataclass
class ScanSummary:
    root_dir: Path
    total_files: int
    video_count: int
    image_count: int
    total_bytes: int
    video_bytes: int
    image_bytes: int
    skipped_small_or_hidden: int
    top_folders: dict[str, int]
    inserted_new: int = 0
    already_tracked: int = 0

    @property
    def total_gb(self) -> float:
        return self.total_bytes / (1024**3)


@dataclass
class CostEstimate:
    est_proxy_gb: float
    l2_flash_usd: float
    l3_frontier_usd: float
    l4_embed_usd: float
    gcs_temp_storage_usd: float
    total_usd: float
    total_cny_approx: float
    assumed_avg_video_sec: float
    escalation_count: int


def make_asset_id(media_type: str, rel_path: str, file_size: int, mtime_ns: int) -> str:
    """Create a deterministic, collision-resistant short ID without hashing 600GB raw bytes."""
    prefix = "vid" if media_type == "video" else "img"
    payload = f"{rel_path}|{file_size}|{mtime_ns}".encode()
    digest = hashlib.sha256(payload).hexdigest()[:14]
    return f"{prefix}_{digest}"


def build_folder_hint(rel_path: str) -> str:
    """Extract clean folder + filename stem hints (max 3 parent levels) for SKU/context clues."""
    p = Path(rel_path)
    parts = list(p.parent.parts[-3:])
    parts.append(p.stem)
    cleaned = [seg.strip() for seg in parts if seg and seg != "."]
    return " / ".join(cleaned)


def scan_directory(
    root_dir: Path,
    min_file_size_bytes: int = 10240,
    exclude_dirs: set[Path] | None = None,
) -> tuple[list[dict[str, Any]], ScanSummary]:
    """Walk root_dir recursively and discover all conventional video & image assets."""
    root = root_dir.resolve()
    excluded_resolved = {p.resolve() for p in (exclude_dirs or set())}

    records: list[dict[str, Any]] = []
    video_count = 0
    image_count = 0
    video_bytes = 0
    image_bytes = 0
    skipped = 0
    top_folders: dict[str, int] = defaultdict(int)

    for dirpath, dirnames, filenames in os.walk(root):
        cur_dir = Path(dirpath)
        # Prune ignored or output/work directories in-place
        kept_dirs: list[str] = []
        for d in dirnames:
            if d.startswith(".") or d in IGNORED_DIR_NAMES:
                continue
            cand = (cur_dir / d).resolve()
            if cand in excluded_resolved:
                continue
            kept_dirs.append(d)
        dirnames[:] = sorted(kept_dirs)

        for fname in sorted(filenames):
            # Skip macOS AppleDouble (._*), hidden files, Windows thumbs
            if fname.startswith((".", "._")) or fname in {"Thumbs.db", "desktop.ini"}:
                skipped += 1
                continue
            ext = Path(fname).suffix.lower()
            if ext in VIDEO_EXTENSIONS:
                media_type = "video"
            elif ext in IMAGE_EXTENSIONS:
                media_type = "image"
            else:
                continue

            fpath = cur_dir / fname
            try:
                st = fpath.stat()
            except OSError:
                skipped += 1
                continue

            if st.st_size < min_file_size_bytes:
                skipped += 1
                continue

            rel_path = fpath.relative_to(root).as_posix()
            asset_id = make_asset_id(media_type, rel_path, st.st_size, st.st_mtime_ns)
            top_folder = Path(rel_path).parts[0] if len(Path(rel_path).parts) > 1 else "(root)"
            top_folders[top_folder] += 1

            if media_type == "video":
                video_count += 1
                video_bytes += st.st_size
            else:
                image_count += 1
                image_bytes += st.st_size

            records.append(
                {
                    "asset_id": asset_id,
                    "local_abs_path": str(fpath),
                    "local_rel_path": rel_path,
                    "parent_folder_hint": build_folder_hint(rel_path),
                    "media_type": media_type,
                    "file_size_bytes": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                }
            )

    summary = ScanSummary(
        root_dir=root,
        total_files=len(records),
        video_count=video_count,
        image_count=image_count,
        total_bytes=video_bytes + image_bytes,
        video_bytes=video_bytes,
        image_bytes=image_bytes,
        skipped_small_or_hidden=skipped,
        top_folders=dict(sorted(top_folders.items(), key=lambda kv: -kv[1])),
    )
    return records, summary


def estimate_run_cost(
    summary: ScanSummary,
    cfg: AppConfig,
    avg_video_sec: float = 7.5,
    usd_to_cny: float = 7.25,
) -> CostEstimate:
    """Estimate compressed proxy size and GCP Vertex AI Batch 50%-off USD cost before running."""
    n_vid = summary.video_count
    n_img = summary.image_count
    n_total = max(1, summary.total_files)
    esc_ratio = cfg.escalation.max_ratio if cfg.escalation.enabled else 0.0
    esc_count = round(n_total * esc_ratio)
    esc_vid = round(n_vid * esc_ratio)
    esc_img = max(0, esc_count - esc_vid)

    # Compressed proxy disk / GCS upload footprint:
    # - 480p @ 2fps silent MP4 (~7.5s) ~ 0.45 MB; 2x2 WebP contact sheet ~ 0.10 MB
    # - L2 image 1024px WebP ~ 0.14 MB
    # - L3 escalated 720p @ 4fps MP4 ~ 1.4 MB; L3 image 1600px WebP ~ 0.30 MB
    proxy_mb = (
        n_vid * (0.45 + 0.10)
        + n_img * 0.14
        + esc_vid * 1.40
        + esc_img * 0.30
    )
    est_proxy_gb = round(proxy_mb / 1024.0, 2)

    # Token estimates:
    # - Gemini video static mode (~263 tokens/sec at default resolution) + ~450 text prompt tokens
    # - Image ~ 258 tokens + ~450 text prompt tokens
    # - Output JSON + LOW thinking on Flash ~ 700 output tokens; MEDIUM thinking on Neon ~ 1,600 output tokens
    l2_in_tokens = n_vid * (avg_video_sec * 263 + 450) + n_img * (258 + 450)
    l2_out_tokens = n_total * 700
    l2_usd = (
        (l2_in_tokens / 1e6) * cfg.pricing.flash_batch_input_per_m
        + (l2_out_tokens / 1e6) * cfg.pricing.flash_batch_output_per_m
    )

    l3_in_tokens = esc_vid * (avg_video_sec * 300 + 800) + esc_img * (516 + 800)
    l3_out_tokens = esc_count * 1600
    l3_usd = (
        (l3_in_tokens / 1e6) * cfg.pricing.frontier_batch_input_per_m
        + (l3_out_tokens / 1e6) * cfg.pricing.frontier_batch_output_per_m
    )

    if cfg.models.embedding_media == "video":
        l4_tokens = n_vid * (avg_video_sec * 263 + 160) + n_img * (258 + 160)
        l4_usd = (l4_tokens / 1e6) * cfg.pricing.embed_batch_video_per_m
    else:
        # 2x2 contact sheet WebP (258 tokens) + rich structured Chinese summary (~180 tokens)
        l4_tokens = n_total * (258 + 180)
        l4_usd = (l4_tokens / 1e6) * cfg.pricing.embed_batch_contact_sheet_per_m

    # GCS temporary storage for ~3 days ($0.02/GB-month)
    gcs_usd = est_proxy_gb * 0.02 * (3.0 / 30.0)
    total_usd = l2_usd + l3_usd + l4_usd + gcs_usd

    return CostEstimate(
        est_proxy_gb=est_proxy_gb,
        l2_flash_usd=round(l2_usd, 2),
        l3_frontier_usd=round(l3_usd, 2),
        l4_embed_usd=round(l4_usd, 2),
        gcs_temp_storage_usd=round(gcs_usd, 3),
        total_usd=round(total_usd, 2),
        total_cny_approx=round(total_usd * usd_to_cny, 1),
        assumed_avg_video_sec=avg_video_sec,
        escalation_count=esc_count,
    )


def select_stratified_sample(
    assets: list[dict[str, Any]],
    count: int = 20,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select a stratified sample balanced across top-level folders and video/image types."""
    if len(assets) <= count:
        return list(assets)

    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in assets:
        rel = item["local_rel_path"]
        top_folder = Path(rel).parts[0] if len(Path(rel).parts) > 1 else "(root)"
        buckets[(top_folder, item["media_type"])].append(item)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected: list[dict[str, Any]] = []
    bucket_keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < count and any(buckets[k] for k in bucket_keys):
        key = bucket_keys[idx % len(bucket_keys)]
        if buckets[key]:
            selected.append(buckets[key].pop())
        idx += 1
    return selected
