"""Real FFmpeg + OpenCV tests for scanner, cost estimation, preprocessing, proxies, and contact sheets."""

from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from ad_footage_indexer.config import AppConfig, PreprocessConfig
from ad_footage_indexer.preprocess import (
    build_l3_proxy_for_asset,
    ensure_ffmpeg_available,
    preprocess_single_asset,
)
from ad_footage_indexer.scanner import (
    estimate_run_cost,
    scan_directory,
    select_stratified_sample,
)


def _make_synthetic_video(path: Path, width: int = 720, height: int = 1280, duration: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin, _ = ensure_ffmpeg_available()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate=24:duration={duration}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, check=True)


def _make_synthetic_image(path: Path, width: int = 1920, height: int = 1080, color: tuple[int, int, int] = (30, 80, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (width, height), color=color)
    draw = ImageDraw.Draw(im)
    # Draw crisp geometric shapes for non-zero Laplacian sharpness and distinct pHash
    for i in range(10, min(width, height) - 40, 60):
        draw.rectangle([i, i, i + 45, i + 45], outline=(255, 255, 255), width=4)
    im.save(path, format="JPEG", quality=92)


def test_scan_ignores_appledouble_and_estimates_cost(tmp_path: Path) -> None:
    src = tmp_path / "footage"
    _make_synthetic_video(src / "Sony_ZVE10II" / "clip_01.mp4", 720, 1280, 3)
    _make_synthetic_image(src / "Lenovo_Legion" / "hero_01.jpg", 1920, 1080)
    # Hidden AppleDouble file and tiny bogus file must be ignored
    (src / "Sony_ZVE10II" / "._clip_01.mp4").write_bytes(b"0" * 20000)
    (src / "Lenovo_Legion" / "tiny.jpg").write_bytes(b"123")

    records, summary = scan_directory(src, min_file_size_bytes=1024)
    assert summary.total_files == 2
    assert summary.video_count == 1
    assert summary.image_count == 1
    assert summary.skipped_small_or_hidden == 2

    hints = {r["media_type"]: r["parent_folder_hint"] for r in records}
    assert "Sony_ZVE10II" in hints["video"]
    assert "Lenovo_Legion" in hints["image"]

    cfg = AppConfig()
    est = estimate_run_cost(summary, cfg)
    assert est.total_usd >= 0.0
    assert est.est_proxy_gb >= 0.0

    sample = select_stratified_sample(records, count=1)
    assert len(sample) == 1


def test_real_ffmpeg_preprocess_video_and_image(tmp_path: Path) -> None:
    src = tmp_path / "raw"
    work = tmp_path / "work"
    vid_path = src / "Fuji_XM5" / "unbox.mp4"
    img_path = src / "MacBook_Pro" / "desk.jpg"
    _make_synthetic_video(vid_path, width=720, height=1280, duration=3)
    _make_synthetic_image(img_path, width=1920, height=1080)

    records, _ = scan_directory(src, min_file_size_bytes=1024)
    by_type = {r["media_type"]: r for r in records}

    pcfg = PreprocessConfig()
    vres = preprocess_single_asset(by_type["video"], work, pcfg)
    assert vres.ok is True, vres.error
    assert vres.media is not None
    assert vres.media.orientation == "9:16"
    assert 2.5 <= vres.media.duration_sec <= 3.5
    assert vres.cv is not None
    assert vres.cv.sharpness_score > 10.0
    assert len(vres.cv.phash_hex) == 16
    assert len(vres.cv.dominant_colors_hex) == 3
    assert vres.l2_proxy_path is not None and vres.l2_proxy_path.exists()
    assert vres.contact_sheet_path is not None and vres.contact_sheet_path.exists()

    ires = preprocess_single_asset(by_type["image"], work, pcfg)
    assert ires.ok is True, ires.error
    assert ires.media is not None
    assert ires.media.orientation == "16:9"
    assert ires.cv is not None
    assert ires.cv.cv_camera_motion == "not_applicable"
    assert len(ires.cv.phash_hex) == 16
    assert ires.l2_proxy_path is not None and ires.l2_proxy_path.exists()

    # L3 high-res proxy creation
    l3_vid = build_l3_proxy_for_asset(by_type["video"], work, pcfg)
    l3_img = build_l3_proxy_for_asset(by_type["image"], work, pcfg)
    assert l3_vid.exists() and l3_vid.stat().st_size > 0
    assert l3_img.exists() and l3_img.stat().st_size > 0
