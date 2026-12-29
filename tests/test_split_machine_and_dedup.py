"""Tests for v0.2.0 split-machine Windows->Mac handoff, portable paths, L1.5 pHash pre-dedup, and zero-FFmpeg Mac cloud run."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from unittest.mock import patch

import numpy as np
from rich.console import Console

from ad_footage_indexer.clustering import select_l1_phash_pre_dedup
from ad_footage_indexer.config import AppConfig, PreprocessConfig
from ad_footage_indexer.pipeline import (
    estimate_work_dir_cost,
    run_cloud_batch_pipeline,
    run_offline_prep_stage,
    run_sample_preview,
)
from ad_footage_indexer.schemas import LocalCVMetrics, LocalMediaMeta
from ad_footage_indexer.state import (
    StateStore,
    resolve_work_path,
    to_portable_work_path,
)
from tests.test_end_to_end_export import FakeGCSManager, FakeGeminiRunner
from tests.test_preprocess_and_cv import _make_synthetic_image


def test_portable_work_path_roundtrip_and_windows_fallback(tmp_path: Path) -> None:
    win_work = tmp_path / "mac_received_handoff"
    l2 = win_work / "proxies_l2" / "vid_abc123.mp4"
    l2.parent.mkdir(parents=True, exist_ok=True)
    l2.write_bytes(b"fake-mp4")

    # 1. Portable relative POSIX serialization
    rel = to_portable_work_path(l2, win_work)
    assert rel == "proxies_l2/vid_abc123.mp4"
    resolved = resolve_work_path(win_work, rel, "proxies_l2")
    assert resolved is not None and resolved.resolve() == l2.resolve()

    # 2. Legacy Windows absolute backslash path opened on macOS/Linux
    legacy_win = r"D:\adindex_handoff\proxies_l2\vid_abc123.mp4"
    resolved_win = resolve_work_path(win_work, legacy_win, "proxies_l2")
    assert resolved_win is not None and resolved_win.resolve() == l2.resolve()


def test_l1_phash_pre_dedup_conservative_same_folder_only() -> None:
    m_vid = LocalMediaMeta(media_type="video", file_size_bytes=5_000_000, width=1080, height=1920, orientation="9:16", duration_sec=6.0)
    m_vid_long = LocalMediaMeta(media_type="video", file_size_bytes=9_000_000, width=1080, height=1920, orientation="9:16", duration_sec=14.0)

    items = [
        # Same folder, near-identical pHash (distance=1), close duration -> a2 sharper so a1 skipped
        ("a1", "Sony/day1/take1.mp4", m_vid, LocalCVMetrics(sharpness_score=55.0, shake_score=18.0, phash_hex="ffff0000ffff0000")),
        ("a2", "Sony/day1/take2.mp4", m_vid, LocalCVMetrics(sharpness_score=88.0, shake_score=8.0, phash_hex="ffff0000ffff0001")),
        # Same pHash but DIFFERENT folder -> must NOT merge
        ("a3", "Sony/day2/take1.mp4", m_vid, LocalCVMetrics(sharpness_score=60.0, shake_score=10.0, phash_hex="ffff0000ffff0000")),
        # Same folder & pHash but duration differs by 8s (>2.5s) -> must NOT merge
        ("a4", "Sony/day1/long_take.mp4", m_vid_long, LocalCVMetrics(sharpness_score=60.0, shake_score=10.0, phash_hex="ffff0000ffff0000")),
    ]
    skipped = select_l1_phash_pre_dedup(items, max_distance=4, max_duration_diff_sec=2.5)
    assert skipped == {"a1": "a2"}


def test_split_machine_windows_handoff_to_mac_zero_ffmpeg(tmp_path: Path) -> None:
    """Simulate Windows offline L1 prep -> copy work_dir to Mac (no raw files, no ffmpeg) -> sample + cloud Batch."""
    win_raw = tmp_path / "win_raw_600gb"
    win_work = tmp_path / "win_handoff"

    # Create 3 synthetic images: 2 identical Sony retakes in same folder + 1 MacBook hero
    _make_synthetic_image(win_raw / "Sony_ZVE10II" / "shot_01.jpg", 1600, 1200, color=(30, 80, 200))
    _make_synthetic_image(win_raw / "Sony_ZVE10II" / "shot_02.jpg", 1600, 1200, color=(30, 80, 200))
    _make_synthetic_image(win_raw / "MacBook_Pro" / "desk_01.jpg", 1920, 1080, color=(20, 25, 30))

    cfg = AppConfig()
    cfg.cloud.gcp_project = "new-300-gcp-proj"
    cfg.cloud.gcs_bucket = "new-300-temp-bucket"
    cfg.cloud.min_file_size_bytes = 512
    cfg.cloud.export_lancedb = True
    cfg.models.embedding_dim = 16
    cfg.escalation.max_ratio = 0.5
    cfg.preprocess = PreprocessConfig(l1_pre_dedup=True, l1_pre_dedup_phash_distance=4)

    console = Console(quiet=True)

    # Simulate Windows offline L1 prep (patch ensure_ffmpeg_available so this test works even on a Mac without ffmpeg)
    with patch("ad_footage_indexer.pipeline.ensure_ffmpeg_available", return_value=("ffmpeg", "ffprobe")), \
         patch("ad_footage_indexer.preprocess.ensure_ffmpeg_available", return_value=("ffmpeg", "ffprobe")), \
         patch("ad_footage_indexer.pipeline.resolve_video_encoder", return_value="libx264"), \
         patch("ad_footage_indexer.preprocess.resolve_video_encoder", return_value="libx264"):
        manifest = run_offline_prep_stage(win_raw, win_work, cfg, console)

    assert manifest["total_scanned"] == 3
    assert manifest["l1_dedup_skipped_count"] == 1
    assert manifest["active_for_cloud_count"] == 2
    assert (win_work / "handoff_manifest.json").exists()

    # Copy ONLY win_work to mac_work, and DELETE win_raw + overwrite local_abs_path with Windows drive paths
    mac_work = tmp_path / "mac_handoff"
    shutil.copytree(win_work, mac_work)
    shutil.rmtree(win_raw)

    store = StateStore(mac_work / "state.db")
    for row in store.fetch_assets():
        fake_win_raw = "D:\\600GB_素材\\" + row["local_rel_path"].replace("/", "\\")
        store.update_asset(row["asset_id"], local_abs_path=fake_win_raw)

    # On Mac: NO raw drive, NO ffmpeg installed!
    fake_gcs = FakeGCSManager("new-300-temp-bucket")
    fake_runner = FakeGeminiRunner(fake_gcs)
    mac_out = tmp_path / "mac_agent_bundle"

    with patch("ad_footage_indexer.pipeline.shutil.which", return_value=None):
        info, est = estimate_work_dir_cost(mac_work, cfg)
        assert info["active_count"] == 2
        assert info["l1_dedup_skipped"] == 1
        assert info["missing_proxy_files"] == 0
        assert est.total_usd >= 0.0

        # Step 2: Mac sample preview with input_dir=None (no raw drive, no ffmpeg)
        sample_dir = run_sample_preview(
            input_dir=None,
            work_dir=mac_work,
            cfg=cfg,
            console=console,
            count=2,
            runner=fake_runner,
        )
        assert (sample_dir / "sample_report.md").exists()

        # Step 3: Mac full cloud Batch (reuses L2 proxy URI for L3 Neon without needing raw drive or ffmpeg!)
        paths = run_cloud_batch_pipeline(
            work_dir=mac_work,
            output_dir=mac_out,
            cfg=cfg,
            console=console,
            gcs=fake_gcs,
            runner=fake_runner,
        )

    assert paths.sqlite_path.exists()
    assert paths.jsonl_path.exists()
    assert len(fake_gcs.cleaned_prefixes) == 1
    assert len(fake_gcs.blobs) == 0

    # Verify all 3 assets (2 cloud-analyzed + 1 L1.5 pre-dedup hydrated sibling) are in final catalog!
    jsonl_rows = [json.loads(ln) for ln in paths.jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(jsonl_rows) == 3
    skipped_hydrated = [r for r in jsonl_rows if r["l1_dedup_rep_id"]]
    assert len(skipped_hydrated) == 1
    assert skipped_hydrated[0]["local_abs_path"].startswith("D:\\600GB_素材\\")

    # Verify SQLite has all 3 assets and Sony retakes share 1 cluster with 1 best
    conn = sqlite3.connect(paths.sqlite_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 3
        sony_rows = conn.execute(
            "SELECT cluster_id, cluster_size, is_cluster_best FROM assets WHERE brand = 'Sony'"
        ).fetchall()
        assert len(sony_rows) == 2
        assert sony_rows[0][0] == sony_rows[1][0]
        assert sum(r[2] for r in sony_rows) == 1
    finally:
        conn.close()

    # Verify embeddings matrix covers all 3 hydrated rows
    vecs = np.load(paths.embeddings_npz_path)["vectors"]
    assert vecs.shape == (3, 16)
    summary = json.loads(paths.summary_json_path.read_text(encoding="utf-8"))
    assert summary["l1_pre_dedup_skipped_count"] == 1
    assert summary["lancedb_exported"] is True
    assert paths.lancedb_dir is not None and paths.lancedb_dir.exists()
