"""End-to-end mocked Vertex AI Batch + real FFmpeg/OpenCV + SQLite FTS5 + NPZ export & resumability tests."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console

from ad_footage_indexer.config import AppConfig, SkuEntry
from ad_footage_indexer.pipeline import run_full_batch_pipeline, run_sample_preview
from ad_footage_indexer.schemas import VLMAnnotation
from ad_footage_indexer.state import StateStore
from ad_footage_indexer.vertex_runner import BatchJobResult
from tests.test_preprocess_and_cv import _make_synthetic_image, _make_synthetic_video


class FakeGCSManager:
    """In-memory GCS emulator verifying uploads, JSONL streaming, and auto-cleanup."""

    def __init__(self, bucket_name: str = "test-bucket") -> None:
        self.bucket_name = bucket_name
        self.blobs: dict[str, bytes] = {}
        self.cleaned_prefixes: list[str] = []

    def gcs_uri(self, blob_path: str) -> str:
        return f"gs://{self.bucket_name}/{blob_path.lstrip('/')}"

    def upload_text(self, text: str, blob_path: str, content_type: str = "application/jsonl") -> str:
        clean = blob_path.lstrip("/")
        self.blobs[clean] = text.encode("utf-8")
        return self.gcs_uri(clean)

    def upload_files_parallel(
        self,
        items: list[tuple[Path, str, str]],
        prefix_for_skip: str,
        max_workers: int = 4,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, str]:
        out: dict[str, str] = {}
        for idx, (lp, bp, _mime) in enumerate(items, start=1):
            clean = bp.lstrip("/")
            self.blobs[clean] = lp.read_bytes()
            out[clean] = self.gcs_uri(clean)
            if on_progress:
                on_progress(idx, len(items))
        return out

    def iter_jsonl_under_prefix(self, gcs_uri_prefix: str) -> Iterator[dict[str, Any]]:
        prefix = gcs_uri_prefix.replace(f"gs://{self.bucket_name}/", "").lstrip("/")
        for name in sorted(self.blobs):
            if name.startswith(prefix) and name.endswith(".jsonl"):
                for line in self.blobs[name].decode("utf-8").splitlines():
                    if line.strip():
                        yield json.loads(line)

    def cleanup_prefix(self, prefix: str) -> tuple[int, int]:
        clean = prefix.lstrip("/")
        self.cleaned_prefixes.append(clean)
        to_del = [k for k in self.blobs if k.startswith(clean)]
        freed = sum(len(self.blobs[k]) for k in to_del)
        for k in to_del:
            del self.blobs[k]
        return len(to_del), freed


class FakeGeminiRunner:
    """In-memory Vertex AI Batch & online runner that writes realistic JSONL outputs into FakeGCSManager."""

    def __init__(self, gcs: FakeGCSManager) -> None:
        self.gcs = gcs
        self.submitted_jobs: list[str] = []
        self.online_calls: int = 0

    def _mock_annotation(self, prompt_text: str, is_l3: bool = False) -> dict[str, Any]:
        is_laptop = "MacBook" in prompt_text or "Lenovo" in prompt_text
        if is_laptop:
            return {
                "category": "laptop_gaming" if "Lenovo" in prompt_text else "laptop_ultrabook",
                "brand": "Lenovo" if "Lenovo" in prompt_text else "Apple",
                "model_visible": "Y9000P" if "Lenovo" in prompt_text else "MacBook Pro",
                "model_inferred": "拯救者 Y9000P" if "Lenovo" in prompt_text else "MacBook Pro 14",
                "sku_id": "LENOVO_LEGION_Y9000P" if "Lenovo" in prompt_text else "APPLE_MBP_14",
                "product_confidence": 0.95 if is_l3 else 0.90,
                "model_ambiguous": False,
                "ad_funnel_roles": ["appearance_hero", "feature_demo"],
                "hook_score": 7,
                "usable_score": 8,
                "is_reject": False,
                "reject_reasons": [],
                "best_segment_start_sec": 0.5,
                "best_segment_end_sec": 2.8,
                "shot_scale": "medium",
                "camera_motion": "pan",
                "motion_energy": "medium",
                "lighting_mood": "dark_tech",
                "text_overlay_safe_zone": "top",
                "vertical_crop_safe": True,
                "subject_x_center": 0.5,
                "detailed_caption_zh": "暗调科技感桌面展示轻薄铝合金笔记本电脑外观与窄边框屏幕。",
                "selling_points_zh": ["高刷窄边框", "金属质感"],
                "visible_text_ocr": ["LEGION" if "Lenovo" in prompt_text else "MacBook"],
                "objects_detected": ["laptop", "desk"],
                "has_human_hand": False,
                "has_human_face": False,
                "verification_notes": "L3高清复核确认型号" if is_l3 else "",
            }
        # Camera asset: trigger L3 on low confidence / high hook in L2
        return {
            "category": "camera_mirrorless",
            "brand": "Sony",
            "model_visible": "ZV-E10 II" if is_l3 else "",
            "model_inferred": "ZV-E10 II",
            "sku_id": "SONY_ZVE10_II",
            "product_confidence": 0.97 if is_l3 else 0.62,
            "model_ambiguous": not is_l3,
            "ad_funnel_roles": ["hook_visual", "unboxing"],
            "hook_score": 9,
            "usable_score": 9,
            "is_reject": False,
            "reject_reasons": [],
            "best_segment_start_sec": 0.3,
            "best_segment_end_sec": 2.7,
            "shot_scale": "closeup",
            "camera_motion": "push_in",
            "motion_energy": "medium",
            "lighting_mood": "bright_studio",
            "text_overlay_safe_zone": "top",
            "vertical_crop_safe": True,
            "subject_x_center": 0.5,
            "detailed_caption_zh": "明亮棚拍下近景推进展示索尼微单相机机身与翻转屏特写。",
            "selling_points_zh": ["翻转屏", "轻便微单"],
            "visible_text_ocr": ["SONY", "ZV-E10 II"],
            "objects_detected": ["camera"],
            "has_human_hand": True,
            "has_human_face": False,
            "verification_notes": "L3高清帧确认机身标识为 ZV-E10 II" if is_l3 else "",
        }

    def analyze_online_bytes(self, media_path: Path, mime_type: str, prompt_text: str, model_name: str, thinking_level: str, max_output_tokens: int, duration_sec: float = 0.0):
        self.online_calls += 1
        data = self._mock_annotation(prompt_text, is_l3=("gemini-4" in model_name))
        return VLMAnnotation.model_validate(data), {"total_token_count": 500}

    def embed_online_bytes(self, media_path: Path, mime_type: str, summary_text: str) -> list[float]:
        vec = [0.9, 0.1, 0.0, 0.0] if "Sony" in summary_text else [0.0, 0.1, 0.9, 0.0]
        return vec + [0.0] * 12

    def submit_or_resume_batch(
        self,
        store: StateStore,
        job_key: str,
        stage: str,
        model_name: str,
        input_gcs_uri: str,
        output_gcs_prefix: str,
        item_count: int,
        on_poll: Callable[[str, str], None] | None = None,
    ) -> BatchJobResult:
        existing = [j for j in store.get_batch_jobs(stage=stage) if j["job_key"] == job_key]
        if existing and existing[0]["state"] == "JOB_STATE_SUCCEEDED":
            return BatchJobResult(existing[0]["vertex_job_name"], "JOB_STATE_SUCCEEDED", existing[0]["output_gcs_prefix"], {})

        self.submitted_jobs.append(job_key)
        in_blob = input_gcs_uri.replace(f"gs://{self.gcs.bucket_name}/", "").lstrip("/")
        in_lines = [json.loads(ln) for ln in self.gcs.blobs[in_blob].decode("utf-8").splitlines() if ln.strip()]

        out_lines: list[str] = []
        for row in in_lines:
            key = row["key"]
            if stage == "l4_embed":
                parts = row["request"]["content"]["parts"]
                txt = next((p["text"] for p in parts if "text" in p), "")
                vec = [0.95, 0.05, 0.0, 0.0] if "Sony" in txt else [0.0, 0.05, 0.95, 0.0]
                out_lines.append(
                    json.dumps(
                        {"key": key, "response": {"tokenCount": "380", "embedding": {"values": vec + [0.0] * 12}}},
                        ensure_ascii=False,
                    )
                )
            else:
                parts = row["request"]["contents"][0]["parts"]
                txt = next((p["text"] for p in parts if "text" in p), "")
                ann = self._mock_annotation(txt, is_l3=(stage == "l3_frontier"))
                out_lines.append(
                    json.dumps(
                        {
                            "key": key,
                            "response": {
                                "candidates": [
                                    {
                                        "content": {
                                            "parts": [
                                                {"thought": True, "text": "internal thought"},
                                                {"text": json.dumps(ann, ensure_ascii=False)},
                                            ]
                                        }
                                    }
                                ]
                            },
                        },
                        ensure_ascii=False,
                    )
                )

        out_blob = output_gcs_prefix.replace(f"gs://{self.gcs.bucket_name}/", "").lstrip("/") + "predictions.jsonl"
        self.gcs.upload_text("\n".join(out_lines) + "\n", out_blob)

        vname = f"projects/test/locations/global/batchPredictionJobs/{job_key}"
        store.upsert_batch_job(
            job_key=job_key,
            stage=stage,
            model=model_name,
            input_gcs_uri=input_gcs_uri,
            output_gcs_prefix=output_gcs_prefix,
            vertex_job_name=vname,
            state="JOB_STATE_SUCCEEDED",
            item_count=item_count,
            stats={"successful_count": len(out_lines), "failed_count": 0},
        )
        return BatchJobResult(vname, "JOB_STATE_SUCCEEDED", output_gcs_prefix, {"successful_count": len(out_lines)})


def test_full_end_to_end_pipeline_and_resumability(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_600gb_sim"
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "agent_bundle"

    # Build 4 realistic synthetic assets (2 near-duplicate Sony videos + 2 laptop assets)
    _make_synthetic_video(raw_dir / "Sony_ZVE10II" / "take1.mp4", 720, 1280, 3)
    _make_synthetic_video(raw_dir / "Sony_ZVE10II" / "take2.mp4", 720, 1280, 3)
    _make_synthetic_image(raw_dir / "MacBook_Pro" / "desk_hero.jpg", 1920, 1080, color=(40, 40, 50))
    _make_synthetic_video(raw_dir / "Lenovo_Legion" / "gaming_pan.mp4", 1280, 720, 3)

    cfg = AppConfig()
    cfg.cloud.gcp_project = "demo-gcp"
    cfg.cloud.gcs_bucket = "test-bucket"
    cfg.cloud.min_file_size_bytes = 1024
    cfg.models.embedding_dim = 16
    cfg.escalation.max_ratio = 0.25  # 1 out of 4 escalated to Gemini 4 Neon
    cfg.skus = [SkuEntry(sku_id="SONY_ZVE10_II", category="camera_mirrorless", brand="Sony", model="ZV-E10 II")]

    console = Console(quiet=True)
    fake_gcs = FakeGCSManager("test-bucket")
    fake_runner = FakeGeminiRunner(fake_gcs)

    # First verify Step 2 sample preview works cleanly
    sample_dir = run_sample_preview(
        input_dir=raw_dir,
        work_dir=tmp_path / "sample_work",
        cfg=cfg,
        console=console,
        count=2,
        runner=fake_runner,
    )
    assert (sample_dir / "sample_report.md").exists()
    assert (sample_dir / "assets.sqlite").exists()

    # Now run full Step 3 Vertex AI Batch pipeline
    paths = run_full_batch_pipeline(
        input_dir=raw_dir,
        work_dir=work_dir,
        output_dir=out_dir,
        cfg=cfg,
        console=console,
        gcs=fake_gcs,
        runner=fake_runner,
    )

    assert paths.jsonl_path.exists()
    assert paths.sqlite_path.exists()
    assert paths.embeddings_npz_path.exists()
    assert paths.embeddings_index_path.exists()
    assert paths.summary_json_path.exists()
    assert paths.agent_guide_path.exists()

    # GCS temp proxies were auto-cleaned!
    assert len(fake_gcs.cleaned_prefixes) == 1
    assert len(fake_gcs.blobs) == 0

    # Verify JSONL contents & L3 escalation provenance
    jsonl_rows = [json.loads(line) for line in paths.jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(jsonl_rows) == 4
    escalated_rows = [r for r in jsonl_rows if r["l3_escalated"]]
    assert len(escalated_rows) == 1
    assert escalated_rows[0]["l3_model"] == "gemini-4-neon"
    assert escalated_rows[0]["annotation"]["model_visible"] == "ZV-E10 II"

    # Verify SQLite queries + FTS5 + views + retake clustering
    conn = sqlite3.connect(paths.sqlite_path)
    try:
        total = conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
        assert total == 4

        # Both identical Sony takes must be grouped into the same cluster with exactly 1 is_cluster_best=1
        sony_clusters = conn.execute(
            "SELECT cluster_id, cluster_size, is_cluster_best FROM assets WHERE brand = 'Sony'"
        ).fetchall()
        assert len(sony_clusters) == 2
        assert sony_clusters[0][0] == sony_clusters[1][0]
        assert sony_clusters[0][1] == 2
        assert sum(r[2] for r in sony_clusters) == 1

        # Top hooks view works
        hooks = conn.execute("SELECT asset_id, hook_score FROM top_hooks").fetchall()
        assert len(hooks) >= 1

        # FTS5 Chinese search works
        fts_hits = conn.execute(
            "SELECT asset_id FROM assets_fts WHERE assets_fts MATCH '翻转屏'"
        ).fetchall()
        assert len(fts_hits) == 2
    finally:
        conn.close()

    # Verify NPZ embeddings matrix is L2-normalized float32
    emb_data = np.load(paths.embeddings_npz_path)
    vecs = emb_data["vectors"]
    assert vecs.shape == (4, 16)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Verify crash resumability: re-running pipeline submits ZERO duplicate Vertex Batch jobs!
    jobs_before = len(fake_runner.submitted_jobs)
    assert jobs_before == 3  # l2_flash, l3_frontier, l4_embed
    run_full_batch_pipeline(
        input_dir=raw_dir,
        work_dir=work_dir,
        output_dir=out_dir,
        cfg=cfg,
        console=console,
        gcs=fake_gcs,
        runner=fake_runner,
    )
    assert len(fake_runner.submitted_jobs) == jobs_before
