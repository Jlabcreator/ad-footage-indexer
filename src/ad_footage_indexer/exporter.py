"""Export complete Agent-ready bundle: assets.jsonl, assets.sqlite (FTS5), embeddings.npz, summary.json, agent_guide.md."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ad_footage_indexer.schemas import (
    AD_FUNNEL_ROLES,
    CAMERA_MOTIONS,
    LIGHTING_MOODS,
    PRODUCT_CATEGORIES,
    SHOT_SCALES,
    EnrichedAssetRecord,
)

CATALOG_SQL_SCHEMA = """
PRAGMA journal_mode=WAL;

DROP TABLE IF EXISTS asset_roles;
DROP TABLE IF EXISTS assets_fts;
DROP VIEW IF EXISTS usable_assets;
DROP VIEW IF EXISTS top_hooks;
DROP TABLE IF EXISTS assets;

CREATE TABLE assets (
    asset_id TEXT PRIMARY KEY,
    local_abs_path TEXT NOT NULL,
    local_rel_path TEXT NOT NULL,
    parent_folder_hint TEXT NOT NULL,
    contact_sheet_rel_path TEXT,

    media_type TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    orientation TEXT NOT NULL,
    aspect_ratio REAL NOT NULL,
    duration_sec REAL NOT NULL,
    fps REAL NOT NULL,
    has_audio INTEGER NOT NULL,
    created_at TEXT,

    sharpness_score REAL NOT NULL,
    brightness_mean REAL NOT NULL,
    is_black_or_blank INTEGER NOT NULL,
    motion_magnitude REAL NOT NULL,
    shake_score REAL NOT NULL,
    cv_camera_motion TEXT NOT NULL,
    scene_cut_count INTEGER NOT NULL,
    dominant_colors_json TEXT NOT NULL,
    phash_hex TEXT NOT NULL,

    category TEXT NOT NULL,
    brand TEXT NOT NULL,
    model_visible TEXT NOT NULL,
    model_inferred TEXT NOT NULL,
    sku_id TEXT NOT NULL,
    product_confidence REAL NOT NULL,
    model_ambiguous INTEGER NOT NULL,

    ad_funnel_roles_json TEXT NOT NULL,
    hook_score INTEGER NOT NULL,
    usable_score INTEGER NOT NULL,
    is_reject INTEGER NOT NULL,
    reject_reasons_json TEXT NOT NULL,
    best_segment_start_sec REAL NOT NULL,
    best_segment_end_sec REAL NOT NULL,

    shot_scale TEXT NOT NULL,
    camera_motion TEXT NOT NULL,
    motion_energy TEXT NOT NULL,
    lighting_mood TEXT NOT NULL,
    text_overlay_safe_zone TEXT NOT NULL,
    vertical_crop_safe INTEGER NOT NULL,
    subject_x_center REAL NOT NULL,

    detailed_caption_zh TEXT NOT NULL,
    selling_points_json TEXT NOT NULL,
    visible_text_ocr_json TEXT NOT NULL,
    objects_detected_json TEXT NOT NULL,
    has_human_hand INTEGER NOT NULL,
    has_human_face INTEGER NOT NULL,
    verification_notes TEXT NOT NULL,

    cluster_id TEXT NOT NULL,
    cluster_size INTEGER NOT NULL,
    is_cluster_best INTEGER NOT NULL,

    embedding_index INTEGER NOT NULL,
    embedding_dim INTEGER NOT NULL,

    l2_model TEXT,
    l3_escalated INTEGER NOT NULL,
    l3_model TEXT,
    embedding_model TEXT,
    raw_record_json TEXT NOT NULL
);

CREATE TABLE asset_roles (
    asset_id TEXT NOT NULL,
    role TEXT NOT NULL,
    PRIMARY KEY (asset_id, role)
);

CREATE INDEX idx_assets_cat_brand ON assets(category, brand);
CREATE INDEX idx_assets_sku ON assets(sku_id);
CREATE INDEX idx_assets_orient_usable ON assets(orientation, is_reject, usable_score DESC);
CREATE INDEX idx_assets_hook ON assets(is_reject, hook_score DESC, usable_score DESC);
CREATE INDEX idx_assets_cluster ON assets(cluster_id, is_cluster_best);
CREATE INDEX idx_assets_lighting_motion ON assets(lighting_mood, motion_energy, shot_scale);
CREATE INDEX idx_roles_role ON asset_roles(role, asset_id);

CREATE VIRTUAL TABLE assets_fts USING fts5(
    asset_id UNINDEXED,
    brand,
    model_visible,
    model_inferred,
    sku_id,
    category,
    detailed_caption_zh,
    selling_points_text,
    visible_text_ocr_text,
    parent_folder_hint,
    tokenize='unicode61'
);

CREATE VIEW usable_assets AS
SELECT * FROM assets
WHERE is_reject = 0 AND is_cluster_best = 1
ORDER BY usable_score DESC, hook_score DESC;

CREATE VIEW top_hooks AS
SELECT * FROM assets
WHERE is_reject = 0 AND is_cluster_best = 1 AND hook_score >= 7
ORDER BY hook_score DESC, usable_score DESC;
"""


@dataclass
class ExportPaths:
    output_dir: Path
    jsonl_path: Path
    sqlite_path: Path
    embeddings_npz_path: Path
    embeddings_index_path: Path
    summary_json_path: Path
    agent_guide_path: Path
    lancedb_dir: Path | None = None


def _build_summary(records: list[EnrichedAssetRecord]) -> dict[str, Any]:
    total = len(records)
    usable = [r for r in records if not r.annotation.is_reject]
    best_usable = [r for r in usable if r.is_cluster_best]
    videos = [r for r in records if r.media.media_type == "video"]
    images = [r for r in records if r.media.media_type == "image"]

    by_category = Counter(r.annotation.category for r in usable)
    by_brand = Counter(r.annotation.brand for r in usable)
    by_sku = Counter(r.annotation.sku_id for r in usable if r.annotation.sku_id)
    by_orientation = Counter(r.media.orientation for r in usable)
    by_lighting = Counter(r.annotation.lighting_mood for r in usable)
    by_role = Counter(role for r in usable for role in r.annotation.ad_funnel_roles)
    clusters = {r.cluster_id for r in records if r.cluster_id}
    multi_clusters = {r.cluster_id for r in records if r.cluster_size > 1}
    escalated_cnt = sum(1 for r in records if r.l3_escalated)
    embedded_cnt = sum(1 for r in records if r.embedding_index >= 0)
    l1_dedup_skipped_cnt = sum(1 for r in records if r.l1_dedup_rep_id)

    return {
        "total_assets": total,
        "videos": len(videos),
        "images": len(images),
        "usable_assets": len(usable),
        "usable_deduped_best": len(best_usable),
        "rejected_assets": total - len(usable),
        "total_video_duration_sec": round(sum(r.media.duration_sec for r in videos), 1),
        "total_clusters": len(clusters),
        "duplicate_retake_clusters": len(multi_clusters),
        "l1_pre_dedup_skipped_count": l1_dedup_skipped_cnt,
        "l3_escalated_count": escalated_cnt,
        "l3_escalated_ratio": round(escalated_cnt / max(total, 1), 4),
        "embedded_count": embedded_cnt,
        "models_used": {
            "l2": sorted({r.l2_model for r in records if r.l2_model}),
            "l3": sorted({r.l3_model for r in records if r.l3_model}),
            "embedding": sorted({r.embedding_model for r in records if r.embedding_model}),
        },
        "usable_by_category": dict(by_category.most_common()),
        "usable_by_brand": dict(by_brand.most_common(20)),
        "usable_by_sku": dict(by_sku.most_common(30)),
        "usable_by_orientation": dict(by_orientation.most_common()),
        "usable_by_ad_role": dict(by_role.most_common()),
        "usable_by_lighting_mood": dict(by_lighting.most_common()),
    }


def _render_agent_guide(summary: dict[str, Any], embedding_model: str, embedding_dim: int) -> str:
    def _fmt_counter(d: dict[str, int], limit: int = 12) -> str:
        if not d:
            return "- （无）"
        return "\n".join(f"- `{k}`: {v}" for k, v in list(d.items())[:limit])

    return f"""# Douyin 3C AD Footage Catalog — Agent Guide

本目录包含面向**抖音 3C（数码相机 / 电脑）信息流广告混剪排序 Agent** 的完整结构化索引与向量库。

## 1. 文件清单
- `assets.jsonl`：全量素材结构化档案（每行 1 条 JSON，含原片本机绝对路径 `local_abs_path` 与完整标注）。
- `assets.sqlite`：SQLite 索引库（含 `assets` 主表、`asset_roles` 广告角色关联表、`assets_fts` 全文检索、`usable_assets` 与 `top_hooks` 视图）。**推荐下游 Agent 优先通过 SQL 过滤选片，避免把全量 JSONL 塞进上下文。**
- `embeddings.npz` + `embeddings_index.json`：L2 归一化 `float32` 多模态向量矩阵（模型 `{embedding_model}`，维度 `{embedding_dim}`），用于跨模态语义搜片与相邻镜头防撞画面校验。
- `summary.json`：机器可读的库存分布统计。

## 2. 本次入库统计概览
- **总素材数**：{summary['total_assets']}（视频 {summary['videos']} 条，总时长 {summary['total_video_duration_sec']}s；图片 {summary['images']} 张）
- **可用素材数**：{summary['usable_assets']}（剔除废片 {summary['rejected_assets']} 条）
- **连拍/相似去重后精选代表素材**：{summary['usable_deduped_best']}（共 {summary['total_clusters']} 簇，其中含重复连拍的簇 {summary['duplicate_retake_clusters']} 个）
- **L3 旗舰模型二审精判**：{summary['l3_escalated_count']} 条（占比 {summary['l3_escalated_ratio']*100:.1f}%）
- **多模态向量覆盖**：{summary['embedded_count']} 条

### 可用素材品类分布
{_fmt_counter(summary['usable_by_category'])}

### 可用素材品牌分布
{_fmt_counter(summary['usable_by_brand'])}

### 可用素材画幅方向分布
{_fmt_counter(summary['usable_by_orientation'])}

### 可用素材广告漏斗角色分布
{_fmt_counter(summary['usable_by_ad_role'])}

## 3. 核心混剪字段说明
- `local_abs_path`：原片本地绝对路径，混剪渲染直接读取此原片。
- `ad_funnel_roles`：抖音广告结构角色：`{", ".join(AD_FUNNEL_ROLES)}`
- `hook_score`（1-10）：前 3 秒停顿吸睛分；`usable_score`（1-10）：画质/构图综合可用分；`is_reject`：是否废片。
- `best_segment_start_sec` / `best_segment_end_sec`：5-10 秒视频内最精华稳定片段入出点（秒），剪辑可直接按此裁切。
- `vertical_crop_safe` & `subject_x_center`（0~1）：横屏（16:9）素材能否安全裁成抖音 9:16 竖屏，以及核心主体水平中心坐标（用于智能居中裁切）。
- `text_overlay_safe_zone`：画面最干净适合压抖音卖点大字的区域。
- `shot_scale`（`{", ".join(SHOT_SCALES)}`）、`camera_motion`（`{", ".join(CAMERA_MOTIONS)}`）、`motion_energy`（`low/medium/high`）、`lighting_mood`（`{", ".join(LIGHTING_MOODS)}`）、`dominant_colors_json`：用于混剪时的景别错落、节奏卡点与光影色调连贯。
- `cluster_id` & `is_cluster_best`：**混剪排布同一条广告时，同一个 `cluster_id` 最多只取 1 条**（优先取 `is_cluster_best = 1`），彻底避免连续出现雷同连拍镜头。
- `category` 枚举：`{", ".join(PRODUCT_CATEGORIES)}`

## 4. 下游混剪 Agent 常用 SQL 示例（直接查 `assets.sqlite`）

### 示例 A：挑选一条某品牌/型号相机的「黄金 3 秒钩子」竖屏或可竖裁镜头
```sql
SELECT asset_id, local_abs_path, brand, model_inferred, hook_score, usable_score,
       best_segment_start_sec, best_segment_end_sec, lighting_mood, detailed_caption_zh
FROM assets a
JOIN asset_roles r ON a.asset_id = r.asset_id
WHERE a.is_reject = 0
  AND a.is_cluster_best = 1
  AND a.media_type = 'video'
  AND (a.orientation = '9:16' OR a.vertical_crop_safe = 1)
  AND r.role = 'hook_visual'
  AND a.category LIKE 'camera_%'
ORDER BY a.hook_score DESC, a.usable_score DESC
LIMIT 15;
```

### 示例 B：按广告漏斗（开箱 → 颜值外观 → 卖点演示 → 细节特写 → 结尾压字）按不同 `cluster_id` 选片
```sql
SELECT r.role, a.asset_id, a.cluster_id, a.local_abs_path, a.shot_scale, a.camera_motion,
       a.lighting_mood, a.best_segment_start_sec, a.best_segment_end_sec, a.detailed_caption_zh
FROM assets a
JOIN asset_roles r ON a.asset_id = r.asset_id
WHERE a.is_reject = 0 AND a.is_cluster_best = 1 AND a.brand = 'Sony'
  AND r.role IN ('unboxing', 'appearance_hero', 'feature_demo', 'detail_closeup', 'outro_cta_bg')
ORDER BY r.role, a.usable_score DESC;
```

### 示例 C：中文关键词全文搜画面与卖点
```sql
SELECT a.asset_id, a.local_abs_path, a.usable_score, a.detailed_caption_zh
FROM assets_fts f
JOIN assets a ON f.asset_id = a.asset_id
WHERE assets_fts MATCH '翻转屏 OR 轻薄 OR 质感'
  AND a.is_reject = 0 AND a.is_cluster_best = 1
ORDER BY a.usable_score DESC
LIMIT 20;
```

## 5. 下游 Agent 向量检索 & 相邻镜头防撞画面（Python 示例）
```python
import json, numpy as np

data = np.load("embeddings.npz")
vecs = data["vectors"]              # shape: (N, {embedding_dim}), 已 L2 归一化
idx_meta = json.load(open("embeddings_index.json", encoding="utf-8"))
id_to_row = idx_meta["id_to_row"]
row_to_id = idx_meta["row_to_id"]

# 1) 检查两条待相邻拼接的素材是否视觉过于雷同（建议相邻镜头余弦相似度 < 0.85）
sim = float(vecs[id_to_row["vid_a"]] @ vecs[id_to_row["vid_b"]])

# 2) 用查询向量（通过 {embedding_model} 在线编码 `task: search result | query: 你的脚本描述`）检索 Top-K 匹配镜头
# scores = vecs @ query_vec
# top_ids = [row_to_id[i] for i in np.argsort(-scores)[:10]]
```
"""


def _try_export_lancedb(
    records: list[EnrichedAssetRecord],
    matrix: np.ndarray,
    id_to_row: dict[str, int],
    output_dir: Path,
) -> Path | None:
    """Optionally export a LanceDB multimodal table (SQL scalar + vector hybrid search) if lancedb is installed."""
    if not id_to_row or matrix.shape[0] == 0:
        return None
    try:
        import lancedb
    except ImportError:
        return None

    lance_dir = output_dir / "lancedb"
    db = lancedb.connect(str(lance_dir))
    rows: list[dict[str, Any]] = []
    for rec in records:
        row_idx = id_to_row.get(rec.asset_id)
        if row_idx is None:
            continue
        a = rec.annotation
        m = rec.media
        c = rec.cv
        rows.append(
            {
                "asset_id": rec.asset_id,
                "local_abs_path": rec.local_abs_path,
                "local_rel_path": rec.local_rel_path,
                "media_type": m.media_type,
                "orientation": m.orientation,
                "duration_sec": float(m.duration_sec),
                "sharpness_score": float(c.sharpness_score),
                "shake_score": float(c.shake_score),
                "category": a.category,
                "brand": a.brand,
                "model_visible": a.model_visible,
                "model_inferred": a.model_inferred,
                "sku_id": a.sku_id,
                "ad_funnel_roles": ",".join(a.ad_funnel_roles),
                "hook_score": int(a.hook_score),
                "usable_score": int(a.usable_score),
                "is_reject": bool(a.is_reject),
                "best_segment_start_sec": float(a.best_segment_start_sec),
                "best_segment_end_sec": float(a.best_segment_end_sec),
                "shot_scale": a.shot_scale,
                "camera_motion": a.camera_motion,
                "lighting_mood": a.lighting_mood,
                "vertical_crop_safe": bool(a.vertical_crop_safe),
                "detailed_caption_zh": a.detailed_caption_zh,
                "cluster_id": rec.cluster_id,
                "cluster_size": int(rec.cluster_size),
                "is_cluster_best": bool(rec.is_cluster_best),
                "vector": matrix[row_idx].tolist(),
            }
        )
    if not rows:
        return None
    db.create_table("assets", data=rows, mode="overwrite")
    return lance_dir


def export_agent_bundle(
    records: list[EnrichedAssetRecord],
    embeddings_by_id: dict[str, list[float]],
    output_dir: Path,
    embedding_model: str,
    embedding_dim: int,
    export_lancedb: bool = False,
) -> ExportPaths:
    """Write the complete Agent bundle (JSONL + SQLite FTS5 + NPZ embeddings + summary + guide)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "assets.jsonl"
    sqlite_path = output_dir / "assets.sqlite"
    npz_path = output_dir / "embeddings.npz"
    emb_idx_path = output_dir / "embeddings_index.json"
    summary_path = output_dir / "summary.json"
    guide_path = output_dir / "agent_guide.md"

    # 1. Build normalized float32 embedding matrix and populate embedding_index on records
    ordered_records = sorted(records, key=lambda r: r.local_rel_path)
    vec_rows: list[np.ndarray] = []
    row_to_id: list[str] = []
    id_to_row: dict[str, int] = {}

    for rec in ordered_records:
        raw_vec = embeddings_by_id.get(rec.asset_id)
        if raw_vec:
            arr = np.asarray(raw_vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 1e-8:
                arr = arr / norm
            row_idx = len(vec_rows)
            vec_rows.append(arr)
            row_to_id.append(rec.asset_id)
            id_to_row[rec.asset_id] = row_idx
            rec.embedding_index = row_idx
            rec.embedding_dim = int(arr.shape[0])
        else:
            rec.embedding_index = -1
            rec.embedding_dim = 0

    if vec_rows:
        matrix = np.vstack(vec_rows).astype(np.float32)
        actual_dim = int(matrix.shape[1])
    else:
        matrix = np.zeros((0, embedding_dim), dtype=np.float32)
        actual_dim = embedding_dim

    np.savez_compressed(npz_path, vectors=matrix)
    emb_idx_path.write_text(
        json.dumps(
            {
                "model": embedding_model,
                "dimension": actual_dim,
                "count": len(row_to_id),
                "normalized": True,
                "row_to_id": row_to_id,
                "id_to_row": id_to_row,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. Write assets.jsonl
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in ordered_records:
            fh.write(rec.model_dump_json() + "\n")

    # 3. Write assets.sqlite with FTS5 and views
    if sqlite_path.exists():
        sqlite_path.unlink()
    conn = sqlite3.connect(sqlite_path)
    try:
        conn.executescript(CATALOG_SQL_SCHEMA)
        asset_rows = []
        role_rows = []
        fts_rows = []

        for rec in ordered_records:
            m = rec.media
            c = rec.cv
            a = rec.annotation
            raw_json = rec.model_dump_json()
            asset_rows.append(
                (
                    rec.asset_id,
                    rec.local_abs_path,
                    rec.local_rel_path,
                    rec.parent_folder_hint,
                    rec.contact_sheet_rel_path,
                    m.media_type,
                    m.file_size_bytes,
                    m.width,
                    m.height,
                    m.orientation,
                    m.aspect_ratio,
                    m.duration_sec,
                    m.fps,
                    1 if m.has_audio else 0,
                    m.created_at,
                    c.sharpness_score,
                    c.brightness_mean,
                    1 if c.is_black_or_blank else 0,
                    c.motion_magnitude,
                    c.shake_score,
                    c.cv_camera_motion,
                    c.scene_cut_count,
                    json.dumps(c.dominant_colors_hex, ensure_ascii=False),
                    c.phash_hex,
                    a.category,
                    a.brand,
                    a.model_visible,
                    a.model_inferred,
                    a.sku_id,
                    a.product_confidence,
                    1 if a.model_ambiguous else 0,
                    json.dumps(a.ad_funnel_roles, ensure_ascii=False),
                    a.hook_score,
                    a.usable_score,
                    1 if a.is_reject else 0,
                    json.dumps(a.reject_reasons, ensure_ascii=False),
                    a.best_segment_start_sec,
                    a.best_segment_end_sec,
                    a.shot_scale,
                    a.camera_motion,
                    a.motion_energy,
                    a.lighting_mood,
                    a.text_overlay_safe_zone,
                    1 if a.vertical_crop_safe else 0,
                    a.subject_x_center,
                    a.detailed_caption_zh,
                    json.dumps(a.selling_points_zh, ensure_ascii=False),
                    json.dumps(a.visible_text_ocr, ensure_ascii=False),
                    json.dumps(a.objects_detected, ensure_ascii=False),
                    1 if a.has_human_hand else 0,
                    1 if a.has_human_face else 0,
                    a.verification_notes,
                    rec.cluster_id,
                    rec.cluster_size,
                    1 if rec.is_cluster_best else 0,
                    rec.embedding_index,
                    rec.embedding_dim,
                    rec.l2_model,
                    1 if rec.l3_escalated else 0,
                    rec.l3_model,
                    rec.embedding_model,
                    raw_json,
                )
            )
            for role in a.ad_funnel_roles:
                role_rows.append((rec.asset_id, role))
            fts_rows.append(
                (
                    rec.asset_id,
                    a.brand,
                    a.model_visible,
                    a.model_inferred,
                    a.sku_id,
                    a.category,
                    a.detailed_caption_zh,
                    " ".join(a.selling_points_zh),
                    " ".join(a.visible_text_ocr),
                    rec.parent_folder_hint,
                )
            )

        conn.executemany(
            """
            INSERT INTO assets VALUES (
                ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
            )
            """,
            asset_rows,
        )
        if role_rows:
            conn.executemany("INSERT OR IGNORE INTO asset_roles(asset_id, role) VALUES (?, ?)", role_rows)
        if fts_rows:
            conn.executemany(
                """
                INSERT INTO assets_fts(
                    asset_id, brand, model_visible, model_inferred, sku_id, category,
                    detailed_caption_zh, selling_points_text, visible_text_ocr_text, parent_folder_hint
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                fts_rows,
            )
        conn.commit()
    finally:
        conn.close()

    # 4. Optional LanceDB multimodal vector + scalar hybrid index
    lancedb_dir: Path | None = None
    if export_lancedb:
        lancedb_dir = _try_export_lancedb(ordered_records, matrix, id_to_row, output_dir)

    # 5. Write summary.json and agent_guide.md
    summary = _build_summary(ordered_records)
    summary["lancedb_exported"] = lancedb_dir is not None
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    guide_path.write_text(
        _render_agent_guide(summary, embedding_model=embedding_model, embedding_dim=actual_dim),
        encoding="utf-8",
    )

    return ExportPaths(
        output_dir=output_dir,
        jsonl_path=jsonl_path,
        sqlite_path=sqlite_path,
        embeddings_npz_path=npz_path,
        embeddings_index_path=emb_idx_path,
        summary_json_path=summary_path,
        agent_guide_path=guide_path,
        lancedb_dir=lancedb_dir,
    )
