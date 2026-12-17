"""Unit tests for smart L3 escalation selection, L2+L3 merge, and hybrid retake clustering."""

from __future__ import annotations

from ad_footage_indexer.clustering import cluster_retakes
from ad_footage_indexer.config import ClusteringConfig, EscalationConfig
from ad_footage_indexer.escalation import merge_l2_and_l3, select_escalation_batch
from ad_footage_indexer.schemas import LocalCVMetrics, LocalMediaMeta, VLMAnnotation


def _ann(**kwargs) -> VLMAnnotation:
    base = {
        "category": "camera_mirrorless",
        "brand": "Sony",
        "model_visible": "",
        "model_inferred": "ZV-E10 II",
        "sku_id": "",
        "product_confidence": 0.92,
        "model_ambiguous": False,
        "ad_funnel_roles": ["appearance_hero"],
        "hook_score": 6,
        "usable_score": 8,
        "is_reject": False,
        "detailed_caption_zh": "桌面旋转展示微单相机外观。",
    }
    base.update(kwargs)
    return VLMAnnotation(**base)


def test_escalation_respects_priority_and_max_ratio() -> None:
    cfg = EscalationConfig(enabled=True, max_ratio=0.2, confidence_threshold=0.78, hook_score_threshold=8)
    clean_cv = LocalCVMetrics(sharpness_score=70.0, shake_score=10.0)
    items = []
    # 10 total items -> max_ratio=0.2 caps at 2 escalated items
    # Item 0: low confidence + ambiguous (highest priority)
    items.append(({"asset_id": "a0", "parent_folder_hint": "Sony/clip0"}, clean_cv, _ann(product_confidence=0.45, model_ambiguous=True)))
    # Item 1: borderline reject conflict (CV sharp, L2 rejected)
    items.append(({"asset_id": "a1", "parent_folder_hint": "Sony/clip1"}, clean_cv, _ann(is_reject=True, usable_score=2)))
    # Item 2: top hook candidate
    items.append(({"asset_id": "a2", "parent_folder_hint": "Sony/clip2"}, clean_cv, _ann(hook_score=9)))
    # Items 3..9: normal clean items
    for i in range(3, 10):
        items.append(({"asset_id": f"a{i}", "parent_folder_hint": f"Sony/clip{i}"}, clean_cv, _ann()))

    selected = select_escalation_batch(items, cfg)
    assert len(selected) == 2
    assert selected[0].asset_id == "a0"
    assert "model_ambiguous" in selected[0].reasons
    assert selected[1].asset_id == "a2" or selected[1].asset_id == "a1"


def test_merge_l2_and_l3_preserves_non_empty_fallbacks() -> None:
    l2 = _ann(brand="Unknown", selling_points_zh=["机身轻巧"], detailed_caption_zh="手持黑色微单")
    l3 = _ann(
        brand="Fujifilm",
        model_visible="X-M5",
        model_inferred="X-M5",
        product_confidence=0.98,
        selling_points_zh=[],  # intentionally empty -> should keep L2 fallback
        verification_notes="高清帧确认顶盖刻字 X-M5",
    )
    merged = merge_l2_and_l3(l2, l3)
    assert merged.brand == "Fujifilm"
    assert merged.model_visible == "X-M5"
    assert merged.selling_points_zh == ["机身轻巧"]
    assert "X-M5" in merged.verification_notes


def test_hybrid_retake_clustering_phash_and_embedding() -> None:
    media_hi = LocalMediaMeta(media_type="video", file_size_bytes=5_000_000, width=1080, height=1920, duration_sec=6.0)
    media_lo = LocalMediaMeta(media_type="video", file_size_bytes=2_000_000, width=720, height=1280, duration_sec=6.0)

    # a1 & a2 share almost identical pHash (Hamming dist = 1), a2 has higher usable_score -> a2 wins cluster best
    # a3 & a4 have distinct pHashes but nearly identical embeddings (cosine > 0.99) -> clustered together
    # a5 has identical vector to a3 but different category -> stays separate when require_same_category=True
    items = [
        ("a1", media_lo, LocalCVMetrics(sharpness_score=50.0, phash_hex="ffff0000ffff0000"), _ann(usable_score=6), [1.0, 0.0, 0.0, 0.0]),
        ("a2", media_hi, LocalCVMetrics(sharpness_score=85.0, phash_hex="ffff0000ffff0001"), _ann(usable_score=9), [0.0, 1.0, 0.0, 0.0]),
        ("a3", media_hi, LocalCVMetrics(sharpness_score=60.0, phash_hex="0000ffff0000ffff"), _ann(usable_score=7), [0.0, 0.0, 0.99, 0.10]),
        ("a4", media_hi, LocalCVMetrics(sharpness_score=75.0, phash_hex="0f0f0f0f0f0f0f0f"), _ann(usable_score=8), [0.0, 0.0, 0.98, 0.14]),
        ("a5", media_hi, LocalCVMetrics(sharpness_score=75.0, phash_hex="a5a5a5a5a5a5a5a5"), _ann(category="laptop_gaming", usable_score=8), [0.0, 0.0, 0.99, 0.10]),
    ]
    res = cluster_retakes(items, ClusteringConfig(phash_max_distance=8, embedding_similarity_threshold=0.90, require_same_category=True))
    assert res["a1"].cluster_id == res["a2"].cluster_id
    assert res["a2"].is_cluster_best is True and res["a1"].is_cluster_best is False
    assert res["a1"].cluster_size == 2

    assert res["a3"].cluster_id == res["a4"].cluster_id
    assert res["a4"].is_cluster_best is True and res["a3"].is_cluster_best is False

    assert res["a5"].cluster_id != res["a3"].cluster_id
    assert res["a5"].cluster_size == 1 and res["a5"].is_cluster_best is True
