"""Precision prompts for Douyin 3C AD footage analysis (L2 Flash, L3 Neon, L4 Embedding 2)."""

from __future__ import annotations

import json
from typing import Any

from ad_footage_indexer.config import SkuEntry
from ad_footage_indexer.schemas import LocalCVMetrics, LocalMediaMeta, VLMAnnotation


def _format_sku_catalog(skus: list[SkuEntry]) -> str:
    if not skus:
        return "（未提供固定 SKU 清单，请依据画面实物/Logo 与目录线索客观填写品牌与型号，sku_id 留空字符串。）"
    lines = ["【可选在投 SKU 词表（若画面与线索高度匹配请填入对应 sku_id，不匹配则留空）】"]
    for s in skus:
        aliases = "、".join(s.aliases) if s.aliases else "无"
        lines.append(
            f"- sku_id={s.sku_id} | category={s.category} | brand={s.brand} | model={s.model} "
            f"| 别名={aliases} | 外观特征={s.visual_cues}"
        )
    return "\n".join(lines)


def _format_local_context(
    asset: dict[str, Any],
    media: LocalMediaMeta,
    cv: LocalCVMetrics,
) -> str:
    exif_str = " ".join(x for x in [media.camera_exif_make, media.camera_exif_model] if x) or "无"
    return (
        "【本地预处理硬指标（供辅助判断，以画面真实内容为准）】\n"
        f"- 媒体类型: {media.media_type} | 分辨率: {media.width}x{media.height} ({media.orientation}) "
        f"| 时长: {media.duration_sec}s | 原片帧率: {media.fps}fps | 含音轨: {media.has_audio}\n"
        f"- 文件夹/文件名软线索: {asset.get('parent_folder_hint', '')}\n"
        f"- EXIF 拍摄设备信息: {exif_str}\n"
        f"- CV 清晰度(0-100): {cv.sharpness_score} | 亮度均值(0-255): {cv.brightness_mean} "
        f"| 过曝比: {cv.overexposed_ratio} | 欠曝比: {cv.underexposed_ratio} | 黑屏/纯色预警: {cv.is_black_or_blank}\n"
        f"- CV 光流运动幅值: {cv.motion_magnitude} | 抖动分(0-100): {cv.shake_score} "
        f"| CV 估计运镜: {cv.cv_camera_motion} | 内部切镜数: {cv.scene_cut_count}\n"
        f"- 主色调 Hex: {', '.join(cv.dominant_colors_hex)}"
    )


def build_l2_prompt(
    asset: dict[str, Any],
    media: LocalMediaMeta,
    cv: LocalCVMetrics,
    skus: list[SkuEntry],
) -> str:
    """Build the L2 Gemini 3.8 Flash structured analysis prompt."""
    return (
        "你是顶级抖音 3C 数码信息流广告（数码相机、镜头、笔记本电脑、台式机与外设）资深视觉编导与素材质检官。\n"
        "请仔细观看附带的视频切片或图片，为下游「自动混剪排序 Agent」输出精准、客观、无幻觉的结构化 JSON 标注。\n\n"
        f"{_format_local_context(asset, media, cv)}\n\n"
        f"{_format_sku_catalog(skus)}\n\n"
        "【严格标注规则】\n"
        "1. 产品与型号分辨：\n"
        "   - 文件夹/文件名仅作软线索！若目录名与画面真实产品冲突，一律以画面为准，并在 model_ambiguous 标 true。\n"
        "   - model_visible 只填画面里肉眼清晰可读的机身/屏幕型号文字（看不到就填 \"\"，严禁编造）。\n"
        "   - model_inferred 结合机身外观特征 + 目录线索给出最可能型号（无法确定就填 \"\" 并将 product_confidence 打低、model_ambiguous 设为 true）。\n"
        "2. 抖音 AD 广告漏斗角色（ad_funnel_roles 可多选 1~3 个最贴切的）：\n"
        "   - hook_visual: 视觉冲击强/开箱瞬间/高颜值翻转屏/炫酷灯效/强吸睛动作，适合放前 3 秒留人\n"
        "   - unboxing: 拆箱/掀盖/撕膜/取机仪式感\n"
        "   - appearance_hero: 外观全景/机身线条/轻薄厚度/接口颜值展示\n"
        "   - feature_demo: 实际操控演示（对焦、变焦、开机亮屏、跑软件/游戏、键鼠操作、散热演示）\n"
        "   - detail_closeup: 按键/滚轮/卡口/屏幕边框/金属拉丝等质感微距特写\n"
        "   - usage_lifestyle: 咖啡馆/户外街拍/办公桌面/出行携带等真实使用氛围\n"
        "   - screen_or_sample: 相机取景器/成片样张/电脑屏幕画质与参数界面展示\n"
        "   - comparison: 多机同框对比/大小重量对比\n"
        "   - outro_cta_bg: 画面留白干净、节奏稳，适合压结尾价格利益点或行动号召文字\n"
        "3. 打分与废片判定：\n"
        "   - hook_score (1-10): 放抖音前 3 秒的停顿吸睛力（8-10 仅给真正出片、构图惊艳或动作丝滑的镜头）。\n"
        "   - usable_score (1-10): 商业广告直接可用度（清晰度、曝光、构图、背景整洁度）。\n"
        "   - is_reject: 明显失焦糊片、严重抖动、黑场/误录、主体严重遮挡或杂乱不可用时标 true，并在 reject_reasons 列出原因。\n"
        "4. 剪辑入出点与 9:16 竖屏适配：\n"
        "   - 视频必须给出 5-10 秒内最精华、稳定、无废尾的裁切区间 best_segment_start_sec 与 best_segment_end_sec（单位秒，图片均填 0）。\n"
        "   - vertical_crop_safe: 如果这是 16:9 横屏素材，中心或单主体裁成抖音 9:16 竖屏后核心产品是否仍完整清晰；subject_x_center 给出核心主体水平中心位置(0最左, 0.5居中, 1最右)。\n"
        "   - text_overlay_safe_zone: 画面中哪一块最干净不挡主体，适合压抖音大字卖点字幕。\n"
        "5. detailed_caption_zh 用 1~2 句精炼中文说清「谁/什么手势 + 什么产品外观细节 + 做什么动作 + 什么背景光影」，让没看过原片的混剪 Agent 一眼能配文案。\n"
        "6. 请严格按给定 JSON Schema 输出纯 JSON。"
    )


def build_l3_escalation_prompt(
    asset: dict[str, Any],
    media: LocalMediaMeta,
    cv: LocalCVMetrics,
    l2_annotation: VLMAnnotation,
    escalation_reasons: list[str],
    skus: list[SkuEntry],
) -> str:
    """Build the L3 Gemini 4 Neon high-resolution verification & adjudication prompt."""
    l2_json = json.dumps(l2_annotation.model_dump(), ensure_ascii=False, indent=2)
    return (
        "你是最高级别的抖音 3C 广告素材终审专家（L3 Frontier 复核阶段）。\n"
        "你现在看到的是更高清/更高帧率的视频或图片代理。初筛模型（L2）对该素材存在不确定项或高价值复核触发条件。\n\n"
        f"【触发 L3 终审的原因】: {', '.join(escalation_reasons)}\n\n"
        f"{_format_local_context(asset, media, cv)}\n\n"
        f"{_format_sku_catalog(skus)}\n\n"
        f"【L2 初筛结果草稿（请逐项审慎核验并修正错误）】:\n{l2_json}\n\n"
        "【你的终审任务】\n"
        "1. 重点放大核对机身 Logo、型号丝印、按键布局、镜头标识、屏幕文字，准确修正 brand / model_visible / model_inferred / sku_id / product_confidence / model_ambiguous。\n"
        "2. 若触发了 borderline_reject_conflict，结合你肉眼看到的真实清晰度、构图与可用片段，给出最终的 is_reject、usable_score 与最佳裁切区间 best_segment_start_sec ~ best_segment_end_sec。\n"
        "3. 若触发了 top_hook_candidate，请严格把关该镜头是否真的够格当抖音信息流前 3 秒爆款钩子（不够惊艳请客观下调 hook_score）。\n"
        "4. 在 verification_notes 中用一句话简明记录你修正或确认了什么（例如：'高清帧确认机身丝印为 ZV-E10 II，修正型号并收紧最佳片段至 1.2s-4.8s'）。\n"
        "5. 严格按 JSON Schema 输出完整修订后的最终 JSON。"
    )


def build_embedding_summary_text(
    asset: dict[str, Any],
    media: LocalMediaMeta,
    cv: LocalCVMetrics,
    ann: VLMAnnotation,
) -> str:
    """Build compact, high-signal Chinese multimodal text paired with visual media for Gemini Embedding 2."""
    product_label = " ".join(
        x for x in [ann.brand, ann.model_visible or ann.model_inferred, ann.sku_id] if x and x != "Unknown"
    ).strip() or ann.category
    roles = ",".join(ann.ad_funnel_roles) if ann.ad_funnel_roles else "general"
    selling = "、".join(ann.selling_points_zh[:5])
    ocr = " ".join(ann.visible_text_ocr[:5])
    colors = ",".join(cv.dominant_colors_hex[:3])
    parts = [
        f"产品:{product_label}({ann.category})",
        f"方向:{media.orientation} 景别:{ann.shot_scale} 运镜:{ann.camera_motion} 节奏:{ann.motion_energy} 光影:{ann.lighting_mood}",
        f"广告角色:{roles} 钩子分:{ann.hook_score} 可用分:{ann.usable_score}",
        f"画面描述:{ann.detailed_caption_zh}",
    ]
    if selling:
        parts.append(f"卖点:{selling}")
    if ocr:
        parts.append(f"画面文字:{ocr}")
    if colors:
        parts.append(f"主色:{colors}")
    # Note: Gemini Embedding 2 handles multimodal inputs cleanly without legacy text-only task prefixes
    return " | ".join(parts)
