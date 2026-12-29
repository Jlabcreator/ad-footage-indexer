"""Local CPU preprocessing: FFprobe/EXIF metadata, OpenCV CV metrics, pHash, FFmpeg proxies, and 2x2 contact sheets."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageDraw, ImageOps

from ad_footage_indexer.config import PreprocessConfig
from ad_footage_indexer.schemas import LocalCVMetrics, LocalMediaMeta

EXIF_TAG_MAP = {v: k for k, v in ExifTags.TAGS.items()}
_HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}


@lru_cache(maxsize=8)
def _probe_encoder_works(ffmpeg_bin: str, encoder_name: str) -> bool:
    """Verify a hardware/software H.264 encoder can encode a dummy frame on this machine."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=128x128:d=0.1",
        "-frames:v",
        "1",
        "-c:v",
        encoder_name,
        "-pix_fmt",
        "yuv420p",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        return proc.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def resolve_video_encoder(ffmpeg_bin: str, requested: str = "auto") -> str:
    """Pick the fastest verified H.264 encoder available (NVENC -> VideoToolbox -> libx264)."""
    req = (requested or "auto").lower()
    if req == "libx264":
        return "libx264"
    if req == "nvenc":
        return "h264_nvenc" if _probe_encoder_works(ffmpeg_bin, "h264_nvenc") else "libx264"
    if req == "videotoolbox":
        return (
            "h264_videotoolbox"
            if _probe_encoder_works(ffmpeg_bin, "h264_videotoolbox")
            else "libx264"
        )
    # Auto order: NVIDIA NVENC (Windows/Linux GPU) -> Apple VideoToolbox (macOS) -> CPU libx264
    for cand in ("h264_nvenc", "h264_videotoolbox"):
        if _probe_encoder_works(ffmpeg_bin, cand):
            return cand
    return "libx264"


@lru_cache(maxsize=4)
def ffmpeg_supports_hdr_tonemap(ffmpeg_bin: str) -> bool:
    """Check whether FFmpeg has both zscale and tonemap filters compiled in."""
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        out = proc.stdout or ""
        return (" zscale " in out) and (" tonemap " in out)
    except Exception:  # noqa: BLE001
        return False


@dataclass
class PreprocessResult:
    asset_id: str
    ok: bool
    media: LocalMediaMeta | None = None
    cv: LocalCVMetrics | None = None
    l2_proxy_path: Path | None = None
    contact_sheet_path: Path | None = None
    error: str = ""


def ensure_ffmpeg_available() -> tuple[str, str]:
    """Verify ffmpeg and ffprobe binaries are installed and return their paths."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise RuntimeError(
            "未检测到 ffmpeg / ffprobe。请先安装 FFmpeg 并加入系统 PATH：\n"
            "  - macOS:   brew install ffmpeg\n"
            "  - Windows: winget install Gyan.FFmpeg\n"
            "  - Ubuntu:  sudo apt-get install -y ffmpeg"
        )
    return ffmpeg_bin, ffprobe_bin


def classify_orientation(width: int, height: int) -> tuple[str, float]:
    """Bucket aspect ratio into standard Douyin/editing orientations."""
    if width <= 0 or height <= 0:
        return "other", 0.0
    ratio = round(width / height, 4)
    candidates = [
        ("9:16", 9 / 16),
        ("16:9", 16 / 9),
        ("1:1", 1.0),
        ("4:3", 4 / 3),
        ("3:4", 3 / 4),
    ]
    best_name, best_val = min(candidates, key=lambda kv: abs(kv[1] - ratio))
    if abs(best_val - ratio) <= 0.12:
        return best_name, ratio
    return "other", ratio


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 3) if d > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return 0.0


def probe_video_meta(video_path: Path, ffprobe_bin: str = "ffprobe") -> LocalMediaMeta:
    """Extract physical metadata from a video file using ffprobe (respecting rotation)."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=30,
    )
    info = json.loads(proc.stdout or "{}")
    streams = info.get("streams") or []
    fmt = info.get("format") or {}

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not vstream:
        raise ValueError(f"No video stream found in {video_path}")

    width = int(vstream.get("width") or 0)
    height = int(vstream.get("height") or 0)

    # Check rotation tag or side_data displaymatrix (crucial for vertical 9:16 phone/camera clips)
    rotation = 0
    tags = vstream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = abs(int(tags["rotate"])) % 360
        except ValueError:
            rotation = 0
    else:
        for sd in vstream.get("side_data_list") or []:
            if "rotation" in sd:
                try:
                    rotation = abs(int(sd["rotation"])) % 360
                    break
                except (ValueError, TypeError):
                    pass
    if rotation in (90, 270):
        width, height = height, width

    orientation, aspect_ratio = classify_orientation(width, height)
    duration = 0.0
    for cand in (fmt.get("duration"), vstream.get("duration")):
        if cand:
            try:
                duration = round(float(cand), 3)
                break
            except ValueError:
                pass

    fps = _parse_fps(vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "")
    bitrate_bps = int(fmt.get("bit_rate") or vstream.get("bit_rate") or 0)
    fmt_tags = fmt.get("tags") or {}
    created_at = str(fmt_tags.get("creation_time") or tags.get("creation_time") or "")
    cam_make = str(fmt_tags.get("com.apple.quicktime.make") or fmt_tags.get("make") or "")
    cam_model = str(fmt_tags.get("com.apple.quicktime.model") or fmt_tags.get("model") or "")
    color_transfer = str(vstream.get("color_transfer") or "").lower()
    is_hdr = color_transfer in _HDR_TRANSFERS

    return LocalMediaMeta(
        media_type="video",
        file_size_bytes=video_path.stat().st_size,
        width=width,
        height=height,
        orientation=orientation,  # type: ignore[arg-type]
        aspect_ratio=aspect_ratio,
        duration_sec=duration,
        fps=fps,
        bitrate_kbps=bitrate_bps // 1000,
        codec=str(vstream.get("codec_name") or ""),
        has_audio=astream is not None,
        is_hdr=is_hdr,
        camera_exif_make=cam_make.strip(),
        camera_exif_model=cam_model.strip(),
        created_at=created_at.strip(),
    )


def probe_image_meta(image_path: Path) -> LocalMediaMeta:
    """Extract resolution and EXIF camera metadata from an image file."""
    with Image.open(image_path) as img:
        exif = img.getexif() or {}
        make = str(exif.get(EXIF_TAG_MAP.get("Make", -1), "") or "").strip()
        model = str(exif.get(EXIF_TAG_MAP.get("Model", -1), "") or "").strip()
        created = str(exif.get(EXIF_TAG_MAP.get("DateTimeOriginal", -1), "") or "").strip()
        if not created:
            created = str(exif.get(EXIF_TAG_MAP.get("DateTime", -1), "") or "").strip()
        img_t = ImageOps.exif_transpose(img)
        width, height = img_t.size
        codec = str(img.format or image_path.suffix.lstrip(".")).lower()

    orientation, aspect_ratio = classify_orientation(width, height)
    return LocalMediaMeta(
        media_type="image",
        file_size_bytes=image_path.stat().st_size,
        width=width,
        height=height,
        orientation=orientation,  # type: ignore[arg-type]
        aspect_ratio=aspect_ratio,
        duration_sec=0.0,
        fps=0.0,
        bitrate_kbps=0,
        codec=codec,
        has_audio=False,
        camera_exif_make=make,
        camera_exif_model=model,
        created_at=created,
    )


def compute_phash_hex(bgr_frame: np.ndarray) -> str:
    """Compute a 64-bit DCT perceptual hash (16 hex chars) using OpenCV."""
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    top_left = dct[:8, :8].flatten()
    # Exclude DC component (index 0) for lighting invariance
    median = float(np.median(top_left[1:]))
    bits = 0
    for i, val in enumerate(top_left):
        if val > median:
            bits |= 1 << (63 - i)
    return f"{bits:016x}"


def extract_dominant_colors_hex(bgr_frame: np.ndarray, k: int = 3) -> list[str]:
    """Compute top-k dominant colors via fast OpenCV K-means on a 64x64 thumbnail."""
    small = cv2.resize(bgr_frame, (64, 64), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32)
    if rgb.shape[0] < k:
        return []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, labels, centers = cv2.kmeans(rgb, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(-counts)
    hex_colors: list[str] = []
    for idx in order:
        r, g, b = [int(np.clip(round(c), 0, 255)) for c in centers[idx]]
        hex_colors.append(f"#{r:02x}{g:02x}{b:02x}")
    return hex_colors


def _frame_quality_stats(bgr_frame: np.ndarray) -> tuple[float, float, float, float, float]:
    """Return (laplacian_var, sharpness_0_100, brightness_mean, overexp_ratio, underexp_ratio)."""
    h, w = bgr_frame.shape[:2]
    if max(h, w) > 640:
        scale = 640.0 / max(h, w)
        bgr_frame = cv2.resize(bgr_frame, (max(1, int(w * scale)), max(1, int(h * scale))))
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Smooth log mapping: var ~ 20 -> ~25, var ~ 150 -> ~58, var ~ 600 -> ~80, var >= 1800 -> ~95+
    sharpness = float(np.clip(15.0 * math.log1p(lap_var) - 18.0, 0.0, 100.0))
    brightness = float(gray.mean())
    total_px = float(gray.size) or 1.0
    overexp = float((gray >= 248).sum()) / total_px
    underexp = float((gray <= 10).sum()) / total_px
    return lap_var, sharpness, brightness, overexp, underexp


def analyze_image_cv(image_path: Path) -> LocalCVMetrics:
    """Compute deterministic quality, color, and pHash metrics on an image."""
    with Image.open(image_path) as img:
        rgb = np.array(ImageOps.exif_transpose(img).convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    lap_var, sharp, bright, overexp, underexp = _frame_quality_stats(bgr)
    std_luma = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).std())
    is_blank = (bright < 12.0 or bright > 248.0) or std_luma < 4.5
    return LocalCVMetrics(
        sharpness_score=round(sharp, 2),
        laplacian_var=round(lap_var, 2),
        brightness_mean=round(bright, 2),
        overexposed_ratio=round(overexp, 4),
        underexposed_ratio=round(underexp, 4),
        is_black_or_blank=is_blank,
        motion_magnitude=0.0,
        shake_score=0.0,
        cv_camera_motion="not_applicable",
        scene_cut_count=0,
        dominant_colors_hex=extract_dominant_colors_hex(bgr, k=3),
        phash_hex=compute_phash_hex(bgr),
    )


def analyze_video_cv(video_path: Path, max_samples: int = 10) -> tuple[LocalCVMetrics, list[tuple[float, np.ndarray]]]:
    """Analyze a video proxy using OpenCV for sharpness, exposure, optical-flow motion, cuts, colors, and pHash."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 2.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list[tuple[float, np.ndarray]] = []

    if frame_count > 0:
        n = min(max_samples, frame_count)
        indices = sorted({round(i) for i in np.linspace(0, max(0, frame_count - 1), n)})
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append((round(idx / max(fps, 0.1), 2), frame))
    else:
        idx = 0
        while len(frames) < max_samples:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append((round(idx / max(fps, 0.1), 2), frame))
            idx += 1
    cap.release()

    if not frames:
        raise RuntimeError(f"No decodable frames in video: {video_path}")

    lap_vars, sharps, brights, overexps, underexps, stds = [], [], [], [], [], []
    best_frame = frames[len(frames) // 2][1]
    best_sharp = -1.0

    for _, fr in frames:
        lv, sh, br, oe, ue = _frame_quality_stats(fr)
        lap_vars.append(lv)
        sharps.append(sh)
        brights.append(br)
        overexps.append(oe)
        underexps.append(ue)
        stds.append(float(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).std()))
        if sh > best_sharp:
            best_sharp = sh
            best_frame = fr

    # Optical flow motion & scene cuts across consecutive sampled frames
    mags, dxs, dys, divs = [], [], [], []
    scene_cuts = 0
    prev_small_gray: np.ndarray | None = None
    prev_hist: np.ndarray | None = None

    for _, fr in frames:
        hsv = cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev_hist is not None:
            dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            if dist > 0.48:
                scene_cuts += 1
        prev_hist = hist

        gray_small = cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2GRAY)
        if prev_small_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_small_gray, gray_small, None, 0.5, 2, 11, 2, 5, 1.1, 0
            )
            fx, fy = flow[..., 0], flow[..., 1]
            mag = np.sqrt(fx * fx + fy * fy)
            mags.append(float(mag.mean()))
            dxs.append(float(np.median(fx)))
            dys.append(float(np.median(fy)))

            # Radial divergence from center to detect push_in / pull_out zoom
            h_s, w_s = gray_small.shape
            yy, xx = np.mgrid[0:h_s, 0:w_s]
            rx = (xx - w_s / 2.0) / max(w_s / 2.0, 1.0)
            ry = (yy - h_s / 2.0) / max(h_s / 2.0, 1.0)
            radial = fx * rx + fy * ry
            divs.append(float(np.mean(radial)))
        prev_small_gray = gray_small

    mean_mag = float(np.mean(mags)) if mags else 0.0
    # Jitter estimate: direction reversals + variance of global translation deltas
    shake_score = 0.0
    if len(dxs) >= 2:
        dx_arr = np.array(dxs)
        dy_arr = np.array(dys)
        accel = np.sqrt(np.diff(dx_arr) ** 2 + np.diff(dy_arr) ** 2)
        sign_flips = float(np.sum(np.diff(np.sign(dx_arr)) != 0) + np.sum(np.diff(np.sign(dy_arr)) != 0))
        shake_raw = float(accel.mean()) * 8.0 + (sign_flips / max(1, len(dxs) * 2)) * 25.0
        shake_score = float(np.clip(shake_raw, 0.0, 100.0))

    cv_motion = "static"
    if mean_mag >= 0.45:
        mean_dx = float(np.mean(dxs)) if dxs else 0.0
        mean_dy = float(np.mean(dys)) if dys else 0.0
        mean_div = float(np.mean(divs)) if divs else 0.0
        if shake_score >= 52.0 and mean_mag >= 2.2:
            cv_motion = "handheld_shaky"
        elif abs(mean_div) >= 0.35 and abs(mean_div) > 0.6 * max(abs(mean_dx), abs(mean_dy), 0.1):
            cv_motion = "push_in" if mean_div > 0 else "pull_out"
        elif abs(mean_dx) >= 0.8 and abs(mean_dx) >= abs(mean_dy) * 1.4:
            cv_motion = "pan"
        elif abs(mean_dy) >= 0.8 and abs(mean_dy) >= abs(mean_dx) * 1.4:
            cv_motion = "tilt"
        else:
            cv_motion = "handheld_smooth"

    mean_bright = float(np.mean(brights))
    is_blank = (mean_bright < 12.0 or mean_bright > 248.0) or float(np.mean(stds)) < 4.5

    metrics = LocalCVMetrics(
        sharpness_score=round(float(np.mean(sharps)), 2),
        laplacian_var=round(float(np.mean(lap_vars)), 2),
        brightness_mean=round(mean_bright, 2),
        overexposed_ratio=round(float(np.mean(overexps)), 4),
        underexposed_ratio=round(float(np.mean(underexps)), 4),
        is_black_or_blank=is_blank,
        motion_magnitude=round(mean_mag, 3),
        shake_score=round(shake_score, 2),
        cv_camera_motion=cv_motion,
        scene_cut_count=scene_cuts,
        dominant_colors_hex=extract_dominant_colors_hex(best_frame, k=3),
        phash_hex=compute_phash_hex(best_frame),
    )
    return metrics, frames


def _encoder_ffmpeg_args(encoder: str, crf: int) -> list[str]:
    if encoder == "h264_nvenc":
        return [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            str(crf),
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
        ]
    if encoder == "h264_videotoolbox":
        vt_q = max(35, min(75, 100 - crf * 2))
        return [
            "-c:v",
            "h264_videotoolbox",
            "-q:v",
            str(vt_q),
            "-pix_fmt",
            "yuv420p",
        ]
    return [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "2",
    ]


def transcode_video_proxy(
    src_path: Path,
    dst_path: Path,
    target_height: int,
    target_fps: float,
    crf: int,
    ffmpeg_bin: str = "ffmpeg",
    encoder: str = "libx264",
    is_hdr: bool = False,
    hdr_to_sdr: bool = True,
    hw_semaphore: threading.Semaphore | None = None,
) -> Path:
    """Transcode a raw camera/PC video clip to a tiny silent MP4 proxy for Vertex AI Batch.

    Supports GPU acceleration (NVENC / VideoToolbox) + HDR->SDR tonemapping with automatic safe
    per-clip fallback to SDR libx264 so exotic codecs never stall a 600GB batch.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    base_vf = f"scale=-2:'min(ih,{target_height})',fps={target_fps},scale=trunc(iw/2)*2:trunc(ih/2)*2"
    use_hdr_filter = is_hdr and hdr_to_sdr and ffmpeg_supports_hdr_tonemap(ffmpeg_bin)
    hdr_vf = (
        f"zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
        f"tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p,{base_vf}"
    )

    attempts: list[tuple[str, str]] = []
    if use_hdr_filter:
        attempts.append((encoder, hdr_vf))
    attempts.append((encoder, base_vf))
    if encoder != "libx264":
        attempts.append(("libx264", base_vf))

    last_err: Exception | None = None
    for enc, vf in attempts:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-an",
            "-vf",
            vf,
            *_encoder_ffmpeg_args(enc, crf),
            "-movflags",
            "+faststart",
            str(dst_path),
        ]
        use_sem = hw_semaphore is not None and enc == "h264_nvenc"
        try:
            if use_sem and hw_semaphore is not None:
                with hw_semaphore:
                    subprocess.run(
                        cmd,
                        check=True,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=180,
                    )
            else:
                subprocess.run(
                    cmd,
                    check=True,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=180,
                )
            return dst_path
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue
    assert last_err is not None
    raise last_err


def transcode_image_proxy(
    src_path: Path,
    dst_path: Path,
    max_dim: int,
    quality: int,
) -> Path:
    """Resize and convert a raw image to an EXIF-oriented lightweight WebP proxy."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        img.save(dst_path, format="WEBP", quality=quality, method=4)
    return dst_path


def build_video_contact_sheet(
    sampled_frames: list[tuple[float, np.ndarray]],
    dst_path: Path,
    tile_width: int = 480,
    quality: int = 82,
) -> Path:
    """Stitch 4 representative video frames into a crisp 2x2 WebP contact sheet with timestamps."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if not sampled_frames:
        raise ValueError("Cannot build contact sheet from empty frame list")

    # Pick 4 evenly distributed frames
    idxs = [round(i) for i in np.linspace(0, len(sampled_frames) - 1, 4)]
    chosen = [sampled_frames[i] for i in idxs]

    first_h, first_w = chosen[0][1].shape[:2]
    tile_h = max(64, round(tile_width * (first_h / max(first_w, 1))))
    canvas = Image.new("RGB", (tile_width * 2, tile_h * 2), color=(18, 18, 18))
    draw = ImageDraw.Draw(canvas)

    positions = [(0, 0), (tile_width, 0), (0, tile_h), (tile_width, tile_h)]
    for (ts, bgr), (ox, oy) in zip(chosen, positions):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(rgb).resize((tile_width, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(pil_im, (ox, oy))
        badge = f"{ts:.1f}s"
        draw.rectangle([ox + 6, oy + 6, ox + 64, oy + 26], fill=(0, 0, 0))
        draw.text((ox + 12, oy + 10), badge, fill=(255, 255, 255))

    canvas.save(dst_path, format="WEBP", quality=quality, method=4)
    return dst_path


def preprocess_single_asset(
    asset: dict[str, Any],
    work_dir: Path,
    cfg: PreprocessConfig,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    encoder: str | None = None,
    hw_semaphore: threading.Semaphore | None = None,
) -> PreprocessResult:
    """Run full L1 preprocessing for one video or image asset."""
    asset_id = asset["asset_id"]
    src_path = Path(asset["local_abs_path"])
    media_type = asset["media_type"]

    l2_dir = work_dir / "proxies_l2"
    cs_dir = work_dir / "contact_sheets"

    try:
        if media_type == "video":
            meta = probe_video_meta(src_path, ffprobe_bin=ffprobe_bin)
            enc = encoder or resolve_video_encoder(ffmpeg_bin, cfg.encoder)
            l2_proxy = l2_dir / f"{asset_id}.mp4"
            if not l2_proxy.exists():
                transcode_video_proxy(
                    src_path,
                    l2_proxy,
                    target_height=cfg.l2_video_height,
                    target_fps=cfg.l2_video_fps,
                    crf=cfg.l2_video_crf,
                    ffmpeg_bin=ffmpeg_bin,
                    encoder=enc,
                    is_hdr=meta.is_hdr,
                    hdr_to_sdr=cfg.hdr_to_sdr,
                    hw_semaphore=hw_semaphore,
                )
            cv_metrics, sampled_frames = analyze_video_cv(l2_proxy)
            cs_path = cs_dir / f"{asset_id}.webp"
            if not cs_path.exists():
                build_video_contact_sheet(
                    sampled_frames,
                    cs_path,
                    tile_width=cfg.contact_sheet_tile_width,
                    quality=cfg.contact_sheet_quality,
                )
            return PreprocessResult(
                asset_id=asset_id,
                ok=True,
                media=meta,
                cv=cv_metrics,
                l2_proxy_path=l2_proxy,
                contact_sheet_path=cs_path,
            )
        else:
            meta = probe_image_meta(src_path)
            l2_proxy = l2_dir / f"{asset_id}.webp"
            if not l2_proxy.exists():
                transcode_image_proxy(
                    src_path,
                    l2_proxy,
                    max_dim=cfg.l2_image_max_dim,
                    quality=cfg.l2_image_quality,
                )
            cv_metrics = analyze_image_cv(l2_proxy)
            return PreprocessResult(
                asset_id=asset_id,
                ok=True,
                media=meta,
                cv=cv_metrics,
                l2_proxy_path=l2_proxy,
                contact_sheet_path=l2_proxy,
            )
    except Exception as exc:  # noqa: BLE001
        return PreprocessResult(asset_id=asset_id, ok=False, error=str(exc))


def build_l3_proxy_for_asset(
    asset: dict[str, Any],
    work_dir: Path,
    cfg: PreprocessConfig,
    ffmpeg_bin: str = "ffmpeg",
    source_root: Path | None = None,
    encoder: str | None = None,
    hw_semaphore: threading.Semaphore | None = None,
) -> Path:
    """Create higher-fidelity proxy for L3 frontier re-verification (720p@4fps or 1600px WebP)."""
    asset_id = asset["asset_id"]
    src_path = Path(asset["local_abs_path"])
    if not src_path.exists() and source_root is not None and asset.get("local_rel_path"):
        cand = source_root / Path(*str(asset["local_rel_path"]).replace("\\", "/").split("/"))
        if cand.exists():
            src_path = cand
    l3_dir = work_dir / "proxies_l3"
    if asset["media_type"] == "video":
        dst = l3_dir / f"{asset_id}.mp4"
        if not dst.exists():
            enc = encoder or resolve_video_encoder(ffmpeg_bin, cfg.encoder)
            is_hdr = False
            if asset.get("media_meta_json"):
                try:
                    is_hdr = LocalMediaMeta.model_validate_json(asset["media_meta_json"]).is_hdr
                except Exception:  # noqa: BLE001
                    is_hdr = False
            transcode_video_proxy(
                src_path,
                dst,
                target_height=cfg.l3_video_height,
                target_fps=cfg.l3_video_fps,
                crf=cfg.l3_video_crf,
                ffmpeg_bin=ffmpeg_bin,
                encoder=enc,
                is_hdr=is_hdr,
                hdr_to_sdr=cfg.hdr_to_sdr,
                hw_semaphore=hw_semaphore,
            )
        return dst
    dst = l3_dir / f"{asset_id}.webp"
    if not dst.exists():
        transcode_image_proxy(
            src_path,
            dst,
            max_dim=cfg.l3_image_max_dim,
            quality=cfg.l3_image_quality,
        )
    return dst


def preprocess_batch_parallel(
    assets: list[dict[str, Any]],
    work_dir: Path,
    cfg: PreprocessConfig,
    on_complete: Callable[[PreprocessResult], None] | None = None,
) -> list[PreprocessResult]:
    """Run L1 preprocessing across all assets using a parallel thread pool with HW encoder awareness."""
    ffmpeg_bin, ffprobe_bin = ensure_ffmpeg_available()
    encoder = resolve_video_encoder(ffmpeg_bin, cfg.encoder)
    hw_sem = threading.Semaphore(cfg.hw_max_sessions) if encoder == "h264_nvenc" else None
    workers = cfg.resolved_workers()
    results: list[PreprocessResult] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(
                preprocess_single_asset,
                a,
                work_dir,
                cfg,
                ffmpeg_bin,
                ffprobe_bin,
                encoder,
                hw_sem,
            )
            for a in assets
        ]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            if on_complete:
                on_complete(res)
    return results
