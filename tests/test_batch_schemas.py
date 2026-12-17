"""Unit tests verifying Vertex AI Batch JSONL schemas for Gemini 3.8 Flash, Gemini 4 Neon, and Gemini Embedding 2."""

from __future__ import annotations

import json

from ad_footage_indexer.schemas import parse_vlm_json
from ad_footage_indexer.vertex_runner import (
    build_embedding_batch_jsonl_line,
    build_generate_batch_jsonl_line,
    parse_embedding_batch_output_line,
    parse_generate_batch_output_line,
)


def test_generate_batch_payload_flash_vs_neon_constraints() -> None:
    flash_row = build_generate_batch_jsonl_line(
        asset_id="vid_1",
        gcs_uri="gs://bucket/p/vid_1.mp4",
        mime_type="video/mp4",
        prompt_text="analyze this clip",
        model_name="gemini-3.8-flash",
        thinking_level="LOW",
        max_output_tokens=4096,
    )
    assert flash_row["key"] == "vid_1"
    gc_flash = flash_row["request"]["generationConfig"]
    assert gc_flash["thinkingConfig"]["thinkingLevel"] == "LOW"
    assert gc_flash["temperature"] == 0.1
    assert gc_flash["responseMimeType"] == "application/json"
    assert "responseSchema" in gc_flash

    neon_row = build_generate_batch_jsonl_line(
        asset_id="vid_1",
        gcs_uri="gs://bucket/p/vid_1_l3.mp4",
        mime_type="video/mp4",
        prompt_text="verify this clip",
        model_name="gemini-4-neon",
        thinking_level="MEDIUM",
        max_output_tokens=8192,
    )
    gc_neon = neon_row["request"]["generationConfig"]
    # Critical Dec 2026 Gemini 4 Neon rule: do NOT send temperature/topP/thinkingBudget/penalties
    assert "temperature" not in gc_neon
    assert "topP" not in gc_neon
    assert "thinkingBudget" not in gc_neon["thinkingConfig"]
    assert gc_neon["thinkingConfig"]["thinkingLevel"] == "MEDIUM"


def test_parse_generate_output_skips_thought_parts_and_clamps_segments() -> None:
    payload = {
        "category": "camera_mirrorless",
        "brand": "Sony",
        "model_visible": "ZV-E10 II",
        "model_inferred": "ZV-E10 II",
        "sku_id": "SONY_ZVE10_II",
        "product_confidence": 1.2,  # should clamp to 1.0
        "model_ambiguous": False,
        "ad_funnel_roles": ["hook_visual", "unboxing", "invalid_role"],
        "hook_score": 12,  # should clamp to 10
        "usable_score": 9,
        "is_reject": False,
        "reject_reasons": [],
        "best_segment_start_sec": 1.0,
        "best_segment_end_sec": 15.0,  # exceeds duration 6.5 -> clamp to 6.5
        "shot_scale": "closeup",
        "camera_motion": "push_in",
        "motion_energy": "medium",
        "lighting_mood": "bright_studio",
        "text_overlay_safe_zone": "top",
        "vertical_crop_safe": True,
        "subject_x_center": 0.48,
        "detailed_caption_zh": "一只手缓缓掀开索尼微单包装盒盖，机身金属质感清晰。",
        "selling_points_zh": ["轻便小巧", "反转屏"],
        "visible_text_ocr": ["SONY", "ZV-E10 II"],
        "objects_detected": ["camera", "box"],
        "has_human_hand": True,
        "has_human_face": False,
        "verification_notes": "",
    }
    output_row = {
        "key": "vid_001",
        "response": {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"thought": True, "text": "Let me inspect the logo carefully... not valid JSON {broken"},
                            {"text": json.dumps(payload, ensure_ascii=False)},
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 1800, "candidatesTokenCount": 420},
        },
    }

    aid, raw_text, usage, err = parse_generate_batch_output_line(output_row)
    assert err == ""
    assert aid == "vid_001"
    assert usage["promptTokenCount"] == 1800
    assert raw_text is not None

    ann = parse_vlm_json(raw_text, duration_sec=6.5)
    assert ann.product_confidence == 1.0
    assert ann.hook_score == 10
    assert ann.ad_funnel_roles == ["hook_visual", "unboxing"]
    assert ann.best_segment_end_sec == 6.5


def test_parse_generate_output_fallback_uri_and_status_error() -> None:
    uri = "gs://b/p/vid_99.mp4"
    err_row = {
        "request": {"contents": [{"role": "user", "parts": [{"fileData": {"fileUri": uri, "mimeType": "video/mp4"}}]}]},
        "status": {"code": 8, "message": "Resource exhausted"},
    }
    aid, text, _usage, err = parse_generate_batch_output_line(err_row, {uri: "vid_99"})
    assert aid == "vid_99"
    assert text is None
    assert "batch_status_error" in err


def test_embedding_2_batch_schema_and_parsing() -> None:
    row = build_embedding_batch_jsonl_line(
        asset_id="img_7",
        gcs_uri="gs://bucket/cs/img_7.webp",
        mime_type="image/webp",
        summary_text="产品:Sony ZV-E10 II | 画面描述:白底棚拍特写",
        output_dimensionality=1536,
    )
    assert row["key"] == "img_7"
    assert row["request"]["embed_content_config"] == {"output_dimensionality": 1536}
    assert "task_type" not in row["request"]["embed_content_config"]
    assert len(row["request"]["content"]["parts"]) == 2

    out_ok = {
        "key": "img_7",
        "response": {"tokenCount": "312", "embedding": {"values": [0.1, -0.2, 0.3]}},
    }
    aid, vec, err = parse_embedding_batch_output_line(out_ok)
    assert aid == "img_7" and err == "" and vec == [0.1, -0.2, 0.3]

    out_empty = {"key": "img_8", "response": {"embedding": {"values": []}}}
    aid2, vec2, err2 = parse_embedding_batch_output_line(out_empty)
    assert aid2 == "img_8" and vec2 is None and err2 == "empty_embedding_vector"
