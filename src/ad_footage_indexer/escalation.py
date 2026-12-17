"""Smart L3 frontier escalation selector and L2+L3 result merger."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ad_footage_indexer.config import EscalationConfig
from ad_footage_indexer.schemas import LocalCVMetrics, VLMAnnotation

BRAND_HINT_RE = re.compile(
    r"(sony|canon|fuji|fujifilm|nikon|lumix|panasonic|leica|dji|gopro|insta360|ricoh|"
    r"apple|macbook|ipad|lenovo|legion|thinkpad|asus|rog|dell|alienware|hp|omen|msi|acer|huawei|xiaomi|"
    r"索尼|佳能|富士|尼康|松下|徕卡|理光|大疆|苹果|联想|拯救者|小新|华硕|天选|机械革命|华为|小米|戴尔|惠普)",
    re.IGNORECASE,
)


@dataclass
class EscalationDecision:
    asset_id: str
    priority: float
    reasons: list[str]


def score_escalation_candidate(
    asset: dict[str, Any],
    cv: LocalCVMetrics,
    l2: VLMAnnotation,
    cfg: EscalationConfig,
) -> EscalationDecision | None:
    """Evaluate whether a single asset warrants L3 Gemini 4 Neon high-res verification."""
    reasons: list[str] = []
    priority = 0.0

    # 1. Low product confidence
    if l2.product_confidence < cfg.confidence_threshold:
        reasons.append(f"low_product_confidence({l2.product_confidence:.2f})")
        priority += 3.0 + (1.0 - l2.product_confidence) * 2.0

    # 2. Ambiguous model / directory-vs-visual conflict
    if l2.model_ambiguous:
        reasons.append("model_ambiguous")
        priority += 2.5

    # 3. Folder hint names a known 3C brand, yet L2 returned Unknown
    hint = str(asset.get("parent_folder_hint") or "")
    if (not l2.brand or l2.brand.lower() == "unknown") and BRAND_HINT_RE.search(hint):
        reasons.append("brand_missing_despite_folder_hint")
        priority += 2.2

    # 4. Borderline CV vs VLM quality conflict
    if cfg.recheck_borderline_rejects:
        cv_looks_clean = (not cv.is_black_or_blank) and cv.sharpness_score >= 45.0 and cv.shake_score < 50.0
        cv_looks_bad = cv.is_black_or_blank or cv.sharpness_score < 18.0 or cv.shake_score >= 68.0
        if l2.is_reject and cv_looks_clean:
            reasons.append("borderline_reject_conflict_cv_clean")
            priority += 2.3
        elif (not l2.is_reject) and l2.usable_score >= 7 and cv_looks_bad:
            reasons.append("borderline_reject_conflict_cv_bad")
            priority += 2.1

    # 5. High-potential top-3s Douyin ad hook (verify so hero hooks are rock-solid)
    if (not l2.is_reject) and l2.hook_score >= cfg.hook_score_threshold:
        reasons.append(f"top_hook_candidate({l2.hook_score})")
        priority += 1.5 + 0.18 * l2.hook_score

    if not reasons:
        return None
    return EscalationDecision(asset_id=asset["asset_id"], priority=round(priority, 4), reasons=reasons)


def select_escalation_batch(
    items: list[tuple[dict[str, Any], LocalCVMetrics, VLMAnnotation]],
    cfg: EscalationConfig,
) -> list[EscalationDecision]:
    """Rank all candidates by priority and cap at cfg.max_ratio of total corpus."""
    if not cfg.enabled or cfg.max_ratio <= 0.0 or not items:
        return []

    candidates: list[EscalationDecision] = []
    for asset, cv, l2 in items:
        dec = score_escalation_candidate(asset, cv, l2, cfg)
        if dec is not None:
            candidates.append(dec)

    if not candidates:
        return []

    candidates.sort(key=lambda d: (-d.priority, d.asset_id))
    cap = max(1, round(len(items) * cfg.max_ratio))
    return candidates[:cap]


def merge_l2_and_l3(l2: VLMAnnotation, l3: VLMAnnotation) -> VLMAnnotation:
    """Merge L3 frontier adjudication over L2 draft, preserving non-empty L2 fallbacks."""
    merged_data = l3.model_dump()
    l2_data = l2.model_dump()

    # Keep L2 non-empty values if L3 left descriptive lists blank
    for list_field in ("ad_funnel_roles", "selling_points_zh", "visible_text_ocr", "objects_detected"):
        if not merged_data.get(list_field) and l2_data.get(list_field):
            merged_data[list_field] = l2_data[list_field]

    if not merged_data.get("detailed_caption_zh") and l2_data.get("detailed_caption_zh"):
        merged_data["detailed_caption_zh"] = l2_data["detailed_caption_zh"]

    if not merged_data.get("verification_notes"):
        merged_data["verification_notes"] = "L3 Frontier model verified and finalized annotation."

    return VLMAnnotation.model_validate(merged_data)
