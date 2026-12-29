"""Data schemas for local CV metrics, Gemini structured outputs, and final Agent catalog."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

PRODUCT_CATEGORIES = [
    "camera_mirrorless",
    "camera_compact",
    "camera_dslr",
    "camera_action",
    "camera_lens",
    "camera_accessory",
    "laptop_ultrabook",
    "laptop_gaming",
    "desktop_pc",
    "monitor",
    "pc_peripheral",
    "desk_setup",
    "mixed_3c",
    "non_product_lifestyle",
    "other",
]

AD_FUNNEL_ROLES = [
    "hook_visual",
    "unboxing",
    "appearance_hero",
    "feature_demo",
    "detail_closeup",
    "usage_lifestyle",
    "screen_or_sample",
    "comparison",
    "outro_cta_bg",
]

SHOT_SCALES = [
    "extreme_closeup",
    "closeup",
    "medium_closeup",
    "medium",
    "wide",
    "overhead_flatlay",
    "pov_handheld",
    "screen_capture",
]

CAMERA_MOTIONS = [
    "static",
    "push_in",
    "pull_out",
    "pan",
    "tilt",
    "orbit",
    "handheld_smooth",
    "handheld_shaky",
    "not_applicable",
]

MOTION_ENERGIES = ["low", "medium", "high"]

LIGHTING_MOODS = [
    "bright_studio",
    "natural_daylight",
    "warm_cozy",
    "dark_tech",
    "neon_gaming",
    "outdoor_street",
    "mixed",
]

TEXT_SAFE_ZONES = [
    "top",
    "bottom",
    "center",
    "top_and_bottom",
    "left",
    "right",
    "none",
]


class LocalMediaMeta(BaseModel):
    """Deterministic FFprobe / EXIF physical metadata."""

    media_type: Literal["video", "image"]
    file_size_bytes: int
    width: int = 0
    height: int = 0
    orientation: Literal["9:16", "16:9", "1:1", "4:3", "3:4", "other"] = "other"
    aspect_ratio: float = 0.0
    duration_sec: float = 0.0
    fps: float = 0.0
    bitrate_kbps: int = 0
    codec: str = ""
    has_audio: bool = False
    is_hdr: bool = False
    camera_exif_make: str = ""
    camera_exif_model: str = ""
    created_at: str = ""


class LocalCVMetrics(BaseModel):
    """Deterministic local CPU OpenCV quality, motion, color, and dedup signals."""

    sharpness_score: float = Field(
        default=0.0, description="Normalized 0-100 sharpness from Laplacian variance"
    )
    laplacian_var: float = 0.0
    brightness_mean: float = Field(default=0.0, description="0-255 mean luma")
    overexposed_ratio: float = Field(default=0.0, description="0-1 clipped highlights ratio")
    underexposed_ratio: float = Field(default=0.0, description="0-1 crushed shadows ratio")
    is_black_or_blank: bool = False
    motion_magnitude: float = Field(default=0.0, description="Mean optical flow magnitude (px/frame)")
    shake_score: float = Field(
        default=0.0, description="0-100 high-frequency jitter estimate (higher = shakier)"
    )
    cv_camera_motion: str = "static"
    scene_cut_count: int = 0
    dominant_colors_hex: list[str] = Field(default_factory=list)
    phash_hex: str = ""


class VLMAnnotation(BaseModel):
    """Structured Douyin 3C AD visual annotation produced by Gemini 3.8 Flash / 4 Neon."""

    category: str = "other"
    brand: str = "Unknown"
    model_visible: str = ""
    model_inferred: str = ""
    sku_id: str = ""
    product_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    model_ambiguous: bool = False

    ad_funnel_roles: list[str] = Field(default_factory=list)
    hook_score: int = Field(default=5, ge=1, le=10)
    usable_score: int = Field(default=5, ge=1, le=10)
    is_reject: bool = False
    reject_reasons: list[str] = Field(default_factory=list)

    best_segment_start_sec: float = Field(default=0.0, ge=0.0)
    best_segment_end_sec: float = Field(default=0.0, ge=0.0)

    shot_scale: str = "medium"
    camera_motion: str = "static"
    motion_energy: str = "medium"
    lighting_mood: str = "mixed"
    text_overlay_safe_zone: str = "top"
    vertical_crop_safe: bool = True
    subject_x_center: float = Field(default=0.5, ge=0.0, le=1.0)

    detailed_caption_zh: str = ""
    selling_points_zh: list[str] = Field(default_factory=list)
    visible_text_ocr: list[str] = Field(default_factory=list)
    objects_detected: list[str] = Field(default_factory=list)
    has_human_hand: bool = False
    has_human_face: bool = False
    verification_notes: str = ""

    @field_validator("category", mode="before")
    @classmethod
    def _validate_category(cls, v: Any) -> str:
        s = str(v or "other").strip()
        return s if s in PRODUCT_CATEGORIES else "other"

    @field_validator("ad_funnel_roles", mode="before")
    @classmethod
    def _validate_roles(cls, v: Any) -> list[str]:
        if not isinstance(v, list):
            return []
        cleaned = [str(x).strip() for x in v if str(x).strip() in AD_FUNNEL_ROLES]
        return list(dict.fromkeys(cleaned))

    @field_validator("shot_scale", mode="before")
    @classmethod
    def _validate_shot_scale(cls, v: Any) -> str:
        s = str(v or "medium").strip()
        return s if s in SHOT_SCALES else "medium"

    @field_validator("camera_motion", mode="before")
    @classmethod
    def _validate_camera_motion(cls, v: Any) -> str:
        s = str(v or "static").strip()
        return s if s in CAMERA_MOTIONS else "static"

    @field_validator("motion_energy", mode="before")
    @classmethod
    def _validate_motion_energy(cls, v: Any) -> str:
        s = str(v or "medium").strip()
        return s if s in MOTION_ENERGIES else "medium"

    @field_validator("lighting_mood", mode="before")
    @classmethod
    def _validate_lighting_mood(cls, v: Any) -> str:
        s = str(v or "mixed").strip()
        return s if s in LIGHTING_MOODS else "mixed"

    @field_validator("text_overlay_safe_zone", mode="before")
    @classmethod
    def _validate_safe_zone(cls, v: Any) -> str:
        s = str(v or "top").strip()
        return s if s in TEXT_SAFE_ZONES else "top"

    @field_validator("hook_score", "usable_score", mode="before")
    @classmethod
    def _clamp_score(cls, v: Any) -> int:
        try:
            n = round(float(v))
        except (TypeError, ValueError):
            n = 5
        return max(1, min(10, n))

    @field_validator("product_confidence", "subject_x_center", mode="before")
    @classmethod
    def _clamp_unit_float(cls, v: Any) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            f = 0.5
        return max(0.0, min(1.0, round(f, 4)))

    @field_validator("best_segment_start_sec", "best_segment_end_sec", mode="before")
    @classmethod
    def _non_negative_float(cls, v: Any) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            f = 0.0
        return max(0.0, round(f, 2))


# Explicit Vertex AI / Gemini OpenAPI-3.0 compatible JSON Schema (no $ref / anyOf / additionalProperties)
VLM_RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "category": {"type": "STRING", "enum": PRODUCT_CATEGORIES},
        "brand": {"type": "STRING"},
        "model_visible": {"type": "STRING"},
        "model_inferred": {"type": "STRING"},
        "sku_id": {"type": "STRING"},
        "product_confidence": {"type": "NUMBER"},
        "model_ambiguous": {"type": "BOOLEAN"},
        "ad_funnel_roles": {
            "type": "ARRAY",
            "items": {"type": "STRING", "enum": AD_FUNNEL_ROLES},
        },
        "hook_score": {"type": "INTEGER"},
        "usable_score": {"type": "INTEGER"},
        "is_reject": {"type": "BOOLEAN"},
        "reject_reasons": {"type": "ARRAY", "items": {"type": "STRING"}},
        "best_segment_start_sec": {"type": "NUMBER"},
        "best_segment_end_sec": {"type": "NUMBER"},
        "shot_scale": {"type": "STRING", "enum": SHOT_SCALES},
        "camera_motion": {"type": "STRING", "enum": CAMERA_MOTIONS},
        "motion_energy": {"type": "STRING", "enum": MOTION_ENERGIES},
        "lighting_mood": {"type": "STRING", "enum": LIGHTING_MOODS},
        "text_overlay_safe_zone": {"type": "STRING", "enum": TEXT_SAFE_ZONES},
        "vertical_crop_safe": {"type": "BOOLEAN"},
        "subject_x_center": {"type": "NUMBER"},
        "detailed_caption_zh": {"type": "STRING"},
        "selling_points_zh": {"type": "ARRAY", "items": {"type": "STRING"}},
        "visible_text_ocr": {"type": "ARRAY", "items": {"type": "STRING"}},
        "objects_detected": {"type": "ARRAY", "items": {"type": "STRING"}},
        "has_human_hand": {"type": "BOOLEAN"},
        "has_human_face": {"type": "BOOLEAN"},
        "verification_notes": {"type": "STRING"},
    },
    "required": [
        "category",
        "brand",
        "model_visible",
        "model_inferred",
        "sku_id",
        "product_confidence",
        "model_ambiguous",
        "ad_funnel_roles",
        "hook_score",
        "usable_score",
        "is_reject",
        "reject_reasons",
        "best_segment_start_sec",
        "best_segment_end_sec",
        "shot_scale",
        "camera_motion",
        "motion_energy",
        "lighting_mood",
        "text_overlay_safe_zone",
        "vertical_crop_safe",
        "subject_x_center",
        "detailed_caption_zh",
        "selling_points_zh",
        "visible_text_ocr",
        "objects_detected",
        "has_human_hand",
        "has_human_face",
        "verification_notes",
    ],
}


def parse_vlm_json(raw_text: str, duration_sec: float = 0.0) -> VLMAnnotation:
    """Parse VLM text response into a validated VLMAnnotation, clamping segment bounds."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    # Locate outermost JSON object if model prepended stray text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    data = json.loads(text)
    ann = VLMAnnotation.model_validate(data)
    if duration_sec > 0:
        ann.best_segment_start_sec = min(ann.best_segment_start_sec, round(duration_sec, 2))
        if ann.best_segment_end_sec <= ann.best_segment_start_sec or ann.best_segment_end_sec > duration_sec:
            ann.best_segment_end_sec = round(duration_sec, 2)
    else:
        ann.best_segment_start_sec = 0.0
        ann.best_segment_end_sec = 0.0
    return ann


class EnrichedAssetRecord(BaseModel):
    """Final merged record written to assets.jsonl and assets.sqlite for downstream mashup Agents."""

    asset_id: str
    local_abs_path: str
    local_rel_path: str
    parent_folder_hint: str
    contact_sheet_rel_path: str = ""

    # Physical & CV metrics
    media: LocalMediaMeta
    cv: LocalCVMetrics

    # Final reconciled VLM visual intelligence
    annotation: VLMAnnotation

    # Deduplication & retake clustering
    cluster_id: str = ""
    cluster_size: int = 1
    is_cluster_best: bool = True

    # Embedding metadata
    embedding_index: int = -1
    embedding_dim: int = 0

    # Provenance & escalation audit
    l1_dedup_rep_id: str = ""
    l2_model: str = ""
    l3_escalated: bool = False
    l3_reasons: list[str] = Field(default_factory=list)
    l3_model: str = ""
    embedding_model: str = ""
