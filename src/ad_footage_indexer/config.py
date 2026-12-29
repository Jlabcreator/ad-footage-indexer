"""Configuration management for ad-footage-indexer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ModelsConfig(BaseModel):
    """Gemini model selection and generation parameters (Dec 2026 Vertex AI defaults)."""

    flash_model: str = "gemini-3.8-flash"
    flash_thinking_level: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    flash_max_output_tokens: int = 4096

    frontier_model: str = "gemini-4-neon"
    frontier_thinking_level: Literal["LOW", "MEDIUM", "HIGH", "XHIGH"] = "MEDIUM"
    frontier_max_output_tokens: int = 8192

    embedding_model: str = "gemini-embedding-2"
    embedding_dim: int = Field(default=1536, ge=128, le=3072)
    embedding_media: Literal["contact_sheet", "video"] = "contact_sheet"


class PreprocessConfig(BaseModel):
    """Local CPU/GPU FFmpeg & OpenCV preprocessing parameters."""

    workers: int = Field(default=0, ge=0)
    encoder: Literal["auto", "nvenc", "videotoolbox", "libx264"] = "auto"
    hw_max_sessions: int = Field(default=3, ge=1, le=16)
    hdr_to_sdr: bool = True
    l1_pre_dedup: bool = True
    l1_pre_dedup_phash_distance: int = Field(default=4, ge=0, le=16)
    l1_pre_dedup_max_duration_diff_sec: float = Field(default=2.5, ge=0.0, le=30.0)

    l2_video_height: int = Field(default=480, ge=240, le=1080)
    l2_video_fps: float = Field(default=2.0, gt=0.2, le=15.0)
    l2_video_crf: int = Field(default=30, ge=18, le=40)
    l2_image_max_dim: int = Field(default=1024, ge=384, le=4096)
    l2_image_quality: int = Field(default=82, ge=40, le=98)

    l3_video_height: int = Field(default=720, ge=360, le=1440)
    l3_video_fps: float = Field(default=4.0, gt=0.5, le=30.0)
    l3_video_crf: int = Field(default=25, ge=16, le=36)
    l3_image_max_dim: int = Field(default=1600, ge=512, le=4096)
    l3_image_quality: int = Field(default=90, ge=50, le=98)

    contact_sheet_tile_width: int = Field(default=480, ge=240, le=1024)
    contact_sheet_quality: int = Field(default=82, ge=40, le=98)

    def resolved_workers(self) -> int:
        if self.workers > 0:
            return self.workers
        cpu_count = os.cpu_count() or 4
        return max(2, min(cpu_count, 12))


class EscalationConfig(BaseModel):
    """Smart L3 frontier escalation rules."""

    enabled: bool = True
    max_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    confidence_threshold: float = Field(default=0.78, ge=0.0, le=1.0)
    hook_score_threshold: int = Field(default=8, ge=1, le=10)
    recheck_borderline_rejects: bool = True


class ClusteringConfig(BaseModel):
    """Hybrid perceptual hash + semantic embedding clustering settings."""

    phash_max_distance: int = Field(default=8, ge=0, le=32)
    embedding_similarity_threshold: float = Field(default=0.90, ge=0.5, le=0.999)
    require_same_category: bool = True


class CloudConfig(BaseModel):
    """Google Cloud Storage & Vertex AI Batch operational settings."""

    provider: Literal["vertex", "gemini-api"] = "vertex"
    gcp_project: str = ""
    vertex_location: str = "global"
    gcs_bucket: str = ""
    gcs_prefix: str = "ad-footage-indexer"
    gemini_api_key: str = ""

    upload_workers: int = Field(default=16, ge=1, le=64)
    batch_poll_interval_sec: int = Field(default=30, ge=5, le=300)
    batch_max_rows_per_job: int = Field(default=50000, ge=100, le=1000000)
    auto_cleanup_gcs: bool = True
    export_lancedb: bool = True
    min_file_size_bytes: int = Field(default=10240, ge=0)


class SkuEntry(BaseModel):
    """Optional catalog SKU entry for camera / PC disambiguation."""

    sku_id: str
    category: str = ""
    brand: str = ""
    model: str = ""
    aliases: list[str] = Field(default_factory=list)
    visual_cues: str = ""


class PricingRates(BaseModel):
    """Reference per-1M-token USD pricing for scan cost estimates (Vertex AI Batch 50% off, Dec 2026)."""

    # Gemini 3.8 Flash introductory pricing through 2026-12-31 ($0.75/$3.75 standard -> $0.375/$1.875 batch)
    flash_batch_input_per_m: float = 0.375
    flash_batch_output_per_m: float = 1.875
    # Gemini 4 Neon ($3/$15 standard -> $1.50/$7.50 batch)
    frontier_batch_input_per_m: float = 1.50
    frontier_batch_output_per_m: float = 7.50
    # Gemini Embedding 2 (Batch: ~$0.10/M text/image, $6.00/M video)
    embed_batch_contact_sheet_per_m: float = 0.15
    embed_batch_video_per_m: float = 6.00


class AppConfig(BaseModel):
    """Top-level configuration object."""

    models: ModelsConfig = Field(default_factory=ModelsConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    escalation: EscalationConfig = Field(default_factory=EscalationConfig)
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)
    cloud: CloudConfig = Field(default_factory=CloudConfig)
    pricing: PricingRates = Field(default_factory=PricingRates)
    skus: list[SkuEntry] = Field(default_factory=list)


def load_skus(skus_path: Path | None) -> list[SkuEntry]:
    """Load optional SKU catalog YAML."""
    if not skus_path or not skus_path.exists():
        return []
    raw = yaml.safe_load(skus_path.read_text(encoding="utf-8")) or {}
    items = raw.get("skus", raw) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    return [SkuEntry.model_validate(item) for item in items]


def load_config(
    config_path: Path | None = None,
    skus_path: Path | None = None,
    env_file: Path | None = None,
) -> AppConfig:
    """Load configuration from .env, config.yaml, and optional skus.yaml."""
    if env_file and env_file.exists():
        load_dotenv(env_file, override=False)
    else:
        load_dotenv(override=False)

    data: dict = {}
    if config_path and config_path.exists():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    cloud_data = dict(data.get("cloud") or {})
    env_provider = os.getenv("ADINDEX_PROVIDER")
    if env_provider in ("vertex", "gemini-api"):
        cloud_data["provider"] = env_provider
    if os.getenv("GOOGLE_CLOUD_PROJECT"):
        cloud_data["gcp_project"] = os.environ["GOOGLE_CLOUD_PROJECT"]
    if os.getenv("GOOGLE_CLOUD_LOCATION"):
        cloud_data["vertex_location"] = os.environ["GOOGLE_CLOUD_LOCATION"]
    if os.getenv("ADINDEX_GCS_BUCKET"):
        cloud_data["gcs_bucket"] = os.environ["ADINDEX_GCS_BUCKET"]
    if os.getenv("ADINDEX_GCS_PREFIX"):
        cloud_data["gcs_prefix"] = os.environ["ADINDEX_GCS_PREFIX"]
    if os.getenv("GEMINI_API_KEY"):
        cloud_data["gemini_api_key"] = os.environ["GEMINI_API_KEY"]

    data["cloud"] = cloud_data
    cfg = AppConfig.model_validate(data)
    cfg.skus = load_skus(skus_path)
    return cfg
