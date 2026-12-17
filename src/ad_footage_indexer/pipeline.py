"""End-to-end resumable pipeline orchestrator for Scan -> Sample -> Full Vertex AI Batch -> Export -> GCS Cleanup."""

from __future__ import annotations

import json
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from ad_footage_indexer.clustering import cluster_retakes
from ad_footage_indexer.config import AppConfig
from ad_footage_indexer.escalation import (
    merge_l2_and_l3,
    score_escalation_candidate,
    select_escalation_batch,
)
from ad_footage_indexer.exporter import ExportPaths, export_agent_bundle
from ad_footage_indexer.gcs import GCSManager
from ad_footage_indexer.preprocess import (
    build_l3_proxy_for_asset,
    ensure_ffmpeg_available,
    preprocess_batch_parallel,
)
from ad_footage_indexer.prompts import (
    build_embedding_summary_text,
    build_l2_prompt,
    build_l3_escalation_prompt,
)
from ad_footage_indexer.scanner import (
    CostEstimate,
    ScanSummary,
    estimate_run_cost,
    scan_directory,
    select_stratified_sample,
)
from ad_footage_indexer.schemas import (
    EnrichedAssetRecord,
    LocalCVMetrics,
    LocalMediaMeta,
    VLMAnnotation,
    parse_vlm_json,
)
from ad_footage_indexer.state import StateStore
from ad_footage_indexer.vertex_runner import (
    GeminiRunner,
    build_embedding_batch_jsonl_line,
    build_generate_batch_jsonl_line,
    parse_embedding_batch_output_line,
    parse_generate_batch_output_line,
)


def _mime_for_path(path_str: str) -> str:
    ext = Path(path_str).suffix.lower()
    if ext == ".mp4":
        return "video/mp4"
    if ext == ".webp":
        return "image/webp"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    return "application/octet-stream"


def _get_or_create_run_id(store: StateStore) -> str:
    run_id = store.get_meta("run_id")
    if not run_id:
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        store.set_meta("run_id", run_id)
    return run_id


def run_scan_stage(
    input_dir: Path,
    work_dir: Path,
    cfg: AppConfig,
    console: Console,
    output_dir: Path | None = None,
) -> tuple[ScanSummary, CostEstimate]:
    """Step 1: Walk 600GB footage directory, update checkpoint DB, and print cost estimate."""
    store = StateStore(work_dir / "state.db")
    excluded = {work_dir.resolve()}
    if output_dir:
        excluded.add(output_dir.resolve())

    with console.status("[bold cyan]正在扫描本地素材目录...[/bold cyan]"):
        records, summary = scan_directory(
            input_dir,
            min_file_size_bytes=cfg.cloud.min_file_size_bytes,
            exclude_dirs=excluded,
        )
        inserted, skipped = store.upsert_scanned_assets(records)
        summary.inserted_new = inserted
        summary.already_tracked = skipped
        store.set_meta("input_dir", str(input_dir.resolve()))

    est = estimate_run_cost(summary, cfg)
    return summary, est


def _run_local_preprocess_for_assets(
    assets: list[dict[str, Any]],
    store: StateStore,
    work_dir: Path,
    cfg: AppConfig,
    console: Console,
) -> tuple[int, int]:
    """Run parallel local CPU FFprobe + OpenCV + FFmpeg L2 proxy & contact sheet generation."""
    if not assets:
        return 0, 0

    ok_cnt = 0
    err_cnt = 0
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]L1 本地预处理 (FFmpeg + CV)[/bold blue]"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("preprocess", total=len(assets))

        def _on_done(res: Any) -> None:
            nonlocal ok_cnt, err_cnt
            if res.ok and res.media and res.cv and res.l2_proxy_path and res.contact_sheet_path:
                store.update_asset(
                    res.asset_id,
                    status="preprocessed",
                    media_meta_json=res.media.model_dump_json(),
                    cv_metrics_json=res.cv.model_dump_json(),
                    l2_proxy_local_path=str(res.l2_proxy_path),
                    contact_sheet_local_path=str(res.contact_sheet_path),
                    error_message=None,
                )
                ok_cnt += 1
            else:
                store.update_asset(
                    res.asset_id,
                    status="error",
                    error_message=f"preprocess: {res.error}",
                )
                err_cnt += 1
            progress.advance(task)

        preprocess_batch_parallel(assets, work_dir, cfg.preprocess, on_complete=_on_done)
    return ok_cnt, err_cnt


def run_sample_preview(
    input_dir: Path,
    work_dir: Path,
    cfg: AppConfig,
    console: Console,
    count: int = 20,
    run_escalation: bool = True,
    run_embedding: bool = True,
    concurrency: int = 6,
    runner: GeminiRunner | None = None,
) -> Path:
    """Step 2: Stratified 20-clip online dry-run preview to verify accuracy before full 600GB Batch."""
    store = StateStore(work_dir / "state.db")
    all_assets = store.fetch_assets()
    if not all_assets:
        run_scan_stage(input_dir, work_dir, cfg, console)
        all_assets = store.fetch_assets()

    sample_assets = select_stratified_sample(all_assets, count=count)
    need_pre = [a for a in sample_assets if a["status"] == "scanned" or not a.get("l2_proxy_local_path")]
    if need_pre:
        _run_local_preprocess_for_assets(need_pre, store, work_dir, cfg, console)

    refreshed = [store.get_asset(a["asset_id"]) for a in sample_assets]
    ready = [a for a in refreshed if a and a.get("media_meta_json") and a.get("l2_proxy_local_path")]
    if not ready:
        raise RuntimeError("抽样素材全部预处理失败，请检查源文件与 FFmpeg 环境。")

    client = runner or GeminiRunner(cfg)
    ffmpeg_bin, _ = ensure_ffmpeg_available()

    results: list[EnrichedAssetRecord] = []
    embeddings: dict[str, list[float]] = {}

    def _process_one(a: dict[str, Any]) -> tuple[EnrichedAssetRecord, list[float] | None]:
        media = LocalMediaMeta.model_validate_json(a["media_meta_json"])
        cv = LocalCVMetrics.model_validate_json(a["cv_metrics_json"])
        l2_path = Path(a["l2_proxy_local_path"])
        prompt_l2 = build_l2_prompt(a, media, cv, cfg.skus)
        l2_ann, _ = client.analyze_online_bytes(
            media_path=l2_path,
            mime_type=_mime_for_path(str(l2_path)),
            prompt_text=prompt_l2,
            model_name=cfg.models.flash_model,
            thinking_level=cfg.models.flash_thinking_level,
            max_output_tokens=cfg.models.flash_max_output_tokens,
            duration_sec=media.duration_sec,
        )

        final_ann = l2_ann
        escalated = False
        esc_reasons: list[str] = []
        l3_model_used = ""
        if run_escalation and cfg.escalation.enabled:
            dec = score_escalation_candidate(a, cv, l2_ann, cfg.escalation)
            if dec is not None:
                escalated = True
                esc_reasons = dec.reasons
                l3_path = build_l3_proxy_for_asset(a, work_dir, cfg.preprocess, ffmpeg_bin=ffmpeg_bin)
                prompt_l3 = build_l3_escalation_prompt(a, media, cv, l2_ann, esc_reasons, cfg.skus)
                l3_ann, _ = client.analyze_online_bytes(
                    media_path=l3_path,
                    mime_type=_mime_for_path(str(l3_path)),
                    prompt_text=prompt_l3,
                    model_name=cfg.models.frontier_model,
                    thinking_level=cfg.models.frontier_thinking_level,
                    max_output_tokens=cfg.models.frontier_max_output_tokens,
                    duration_sec=media.duration_sec,
                )
                final_ann = merge_l2_and_l3(l2_ann, l3_ann)
                l3_model_used = cfg.models.frontier_model

        vec: list[float] | None = None
        if run_embedding:
            embed_path = (
                Path(a["contact_sheet_local_path"])
                if cfg.models.embedding_media == "contact_sheet"
                else l2_path
            )
            summary_txt = build_embedding_summary_text(a, media, cv, final_ann)
            vec = client.embed_online_bytes(
                media_path=embed_path,
                mime_type=_mime_for_path(str(embed_path)),
                summary_text=summary_txt,
            )

        rec = EnrichedAssetRecord(
            asset_id=a["asset_id"],
            local_abs_path=a["local_abs_path"],
            local_rel_path=a["local_rel_path"],
            parent_folder_hint=a["parent_folder_hint"],
            contact_sheet_rel_path=a.get("contact_sheet_local_path") or "",
            media=media,
            cv=cv,
            annotation=final_ann,
            l2_model=cfg.models.flash_model,
            l3_escalated=escalated,
            l3_reasons=esc_reasons,
            l3_model=l3_model_used,
            embedding_model=cfg.models.embedding_model if vec else "",
        )
        return rec, vec

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold green]抽样在线试跑 (Flash + 触发 Neon 二审 + Embedding 2)[/bold green]"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("sample", total=len(ready))
        with ThreadPoolExecutor(max_workers=min(concurrency, len(ready))) as pool:
            futs = [pool.submit(_process_one, a) for a in ready]
            for fut in as_completed(futs):
                rec, vec = fut.result()
                results.append(rec)
                if vec:
                    embeddings[rec.asset_id] = vec
                progress.advance(task)

    # Cluster sample & export sample preview bundle
    cluster_input = [
        (r.asset_id, r.media, r.cv, r.annotation, embeddings.get(r.asset_id))
        for r in results
    ]
    clusters = cluster_retakes(cluster_input, cfg.clustering)
    for r in results:
        c_ass = clusters.get(r.asset_id)
        if c_ass:
            r.cluster_id = c_ass.cluster_id
            r.cluster_size = c_ass.cluster_size
            r.is_cluster_best = c_ass.is_cluster_best

    sample_dir = work_dir / "sample_preview"
    export_agent_bundle(
        records=results,
        embeddings_by_id=embeddings,
        output_dir=sample_dir,
        embedding_model=cfg.models.embedding_model,
        embedding_dim=cfg.models.embedding_dim,
    )

    # Write a human-friendly Markdown table to inspect all 20 sample annotations quickly
    md_lines = [
        f"# 抽样试跑检验报告（共 {len(results)} 条）",
        "",
        "| 文件 | 类型 | 品类 / 品牌 / 型号 | 广告角色 | 钩子/可用 | 废片 | 二审 | 最佳片段 | 画面描述 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in sorted(results, key=lambda x: x.local_rel_path):
        a = r.annotation
        prod = f"{a.category} / {a.brand} / {a.model_visible or a.model_inferred or '-'}"
        roles = ", ".join(a.ad_funnel_roles) or "-"
        seg = f"{a.best_segment_start_sec}-{a.best_segment_end_sec}s" if r.media.media_type == "video" else "图片"
        l3_tag = "✅ Neon" if r.l3_escalated else "-"
        rej = f"是({','.join(a.reject_reasons)})" if a.is_reject else "否"
        cap = a.detailed_caption_zh.replace("|", "\\|")
        md_lines.append(
            f"| `{r.local_rel_path}` | {r.media.media_type} ({r.media.orientation}) | {prod} | {roles} | "
            f"{a.hook_score}/{a.usable_score} | {rej} | {l3_tag} | {seg} | {cap} |"
        )
    report_path = sample_dir / "sample_report.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return sample_dir


def _chunk_list(items: list[Any], chunk_size: int) -> list[list[Any]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def run_full_batch_pipeline(
    input_dir: Path,
    work_dir: Path,
    output_dir: Path,
    cfg: AppConfig,
    console: Console,
    keep_gcs: bool = False,
    skip_escalation: bool = False,
    skip_embedding: bool = False,
    gcs: GCSManager | None = None,
    runner: GeminiRunner | None = None,
) -> ExportPaths:
    """Step 3: Full 600GB resumable Vertex AI Batch pipeline (L1 -> GCS -> L2 Flash -> L3 Neon -> L4 Embed -> Export -> Cleanup)."""
    store = StateStore(work_dir / "state.db")
    run_id = _get_or_create_run_id(store)
    gcs_run_prefix = f"{cfg.cloud.gcs_prefix.strip('/')}/{run_id}"

    # Stage 1: Scan & Local L1 Preprocessing
    console.rule("[bold cyan]Stage 1/6: 扫描与本地 CPU 预处理 (FFmpeg + OpenCV + pHash)[/bold cyan]")
    run_scan_stage(input_dir, work_dir, cfg, console, output_dir=output_dir)
    pending_pre = store.fetch_assets("status = 'scanned'")
    if pending_pre:
        ok_cnt, err_cnt = _run_local_preprocess_for_assets(pending_pre, store, work_dir, cfg, console)
        console.print(f"L1 预处理完成: 成功 [green]{ok_cnt}[/green]，失败 [red]{err_cnt}[/red]")
    else:
        console.print("所有素材已完成 L1 预处理，直接断点续跑。")

    # Stage 2: Parallel GCS Upload of L2 proxies & contact sheets
    console.rule("[bold cyan]Stage 2/6: 上传压缩代理到 GCS 存储桶[/bold cyan]")
    gcs_mgr = gcs or GCSManager(bucket_name=cfg.cloud.gcs_bucket, project=cfg.cloud.gcp_project)
    llm_runner = runner or GeminiRunner(cfg)

    ready_for_upload = store.fetch_assets(
        "status IN ('preprocessed', 'uploaded', 'l2_done', 'l3_done', 'embedded') AND l2_proxy_local_path IS NOT NULL"
    )
    if not ready_for_upload:
        raise RuntimeError("没有可上传的已预处理素材。")

    upload_items: list[tuple[Path, str, str]] = []
    asset_l2_blob: dict[str, str] = {}
    asset_cs_blob: dict[str, str] = {}
    for a in ready_for_upload:
        aid = a["asset_id"]
        l2_local = Path(a["l2_proxy_local_path"])
        l2_blob = f"{gcs_run_prefix}/proxies_l2/{l2_local.name}"
        asset_l2_blob[aid] = l2_blob
        upload_items.append((l2_local, l2_blob, _mime_for_path(l2_local.name)))

        cs_local_str = a.get("contact_sheet_local_path") or ""
        if cs_local_str and Path(cs_local_str) != l2_local:
            cs_local = Path(cs_local_str)
            cs_blob = f"{gcs_run_prefix}/contact_sheets/{cs_local.name}"
            asset_cs_blob[aid] = cs_blob
            upload_items.append((cs_local, cs_blob, _mime_for_path(cs_local.name)))
        else:
            asset_cs_blob[aid] = l2_blob

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]并行上传代理至 GCS[/bold blue]"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("upload_l2", total=len(upload_items))

        def _upd(done: int, _total: int) -> None:
            progress.update(task, completed=done)

        uploaded_map = gcs_mgr.upload_files_parallel(
            upload_items,
            prefix_for_skip=f"{gcs_run_prefix}/",
            max_workers=cfg.cloud.upload_workers,
            on_progress=_upd,
        )

    uri_updates: list[tuple[str, dict[str, Any]]] = []
    for a in ready_for_upload:
        aid = a["asset_id"]
        upd: dict[str, Any] = {
            "l2_proxy_gcs_uri": uploaded_map[asset_l2_blob[aid]],
            "contact_sheet_gcs_uri": uploaded_map[asset_cs_blob[aid]],
        }
        if a["status"] == "preprocessed":
            upd["status"] = "uploaded"
        uri_updates.append((aid, upd))
    store.bulk_update_assets(uri_updates)

    # Stage 3: L2 Gemini 3.8 Flash Vertex AI Batch Prediction (100% coverage)
    console.rule(f"[bold cyan]Stage 3/6: L2 全量原生解析 — {cfg.models.flash_model} (Vertex Batch 5折)[/bold cyan]")
    need_l2 = store.fetch_assets("l2_annotation_json IS NULL AND l2_proxy_gcs_uri IS NOT NULL AND status != 'error'")
    if need_l2:
        chunks = _chunk_list(need_l2, cfg.cloud.batch_max_rows_per_job)
        for c_idx, chunk in enumerate(chunks, start=1):
            jsonl_lines: list[str] = []
            uri_to_aid: dict[str, str] = {}
            dur_by_aid: dict[str, float] = {}
            for a in chunk:
                media = LocalMediaMeta.model_validate_json(a["media_meta_json"])
                cv = LocalCVMetrics.model_validate_json(a["cv_metrics_json"])
                prompt = build_l2_prompt(a, media, cv, cfg.skus)
                uri = a["l2_proxy_gcs_uri"]
                uri_to_aid[uri] = a["asset_id"]
                dur_by_aid[a["asset_id"]] = media.duration_sec
                line_obj = build_generate_batch_jsonl_line(
                    asset_id=a["asset_id"],
                    gcs_uri=uri,
                    mime_type=_mime_for_path(uri),
                    prompt_text=prompt,
                    model_name=cfg.models.flash_model,
                    thinking_level=cfg.models.flash_thinking_level,
                    max_output_tokens=cfg.models.flash_max_output_tokens,
                )
                jsonl_lines.append(json.dumps(line_obj, ensure_ascii=False))

            in_blob = f"{gcs_run_prefix}/batch_inputs/l2_flash_part{c_idx}.jsonl"
            in_uri = gcs_mgr.upload_text("\n".join(jsonl_lines) + "\n", in_blob)
            out_prefix = gcs_mgr.gcs_uri(f"{gcs_run_prefix}/batch_outputs/l2_flash_part{c_idx}/")
            job_key = f"{run_id}_l2_flash_part{c_idx}"

            console.print(f"提交/恢复 L2 Batch 分片 {c_idx}/{len(chunks)}（{len(chunk)} 条素材）...")
            res = llm_runner.submit_or_resume_batch(
                store=store,
                job_key=job_key,
                stage="l2_flash",
                model_name=cfg.models.flash_model,
                input_gcs_uri=in_uri,
                output_gcs_prefix=out_prefix,
                item_count=len(chunk),
                on_poll=lambda name, st: console.print(f"  [dim]L2 Batch {name}: {st}[/dim]"),
            )

            updates_l2: list[tuple[str, dict[str, Any]]] = []
            parse_ok = 0
            parse_err = 0
            for row in gcs_mgr.iter_jsonl_under_prefix(res.output_gcs_prefix):
                aid, raw_text, _usage, err = parse_generate_batch_output_line(row, uri_to_aid)
                if not aid:
                    continue
                if err or not raw_text:
                    updates_l2.append((aid, {"error_message": f"l2_batch: {err}"}))
                    parse_err += 1
                    continue
                try:
                    ann = parse_vlm_json(raw_text, duration_sec=dur_by_aid.get(aid, 0.0))
                    ann_json = ann.model_dump_json()
                    updates_l2.append(
                        (
                            aid,
                            {
                                "status": "l2_done",
                                "l2_annotation_json": ann_json,
                                "l2_model": cfg.models.flash_model,
                                "final_annotation_json": ann_json,
                                "error_message": None,
                            },
                        )
                    )
                    parse_ok += 1
                except Exception as exc:  # noqa: BLE001
                    updates_l2.append((aid, {"error_message": f"l2_parse: {exc}"}))
                    parse_err += 1

            store.bulk_update_assets(updates_l2)
            console.print(f"L2 分片 {c_idx} 回写完成: 成功 [green]{parse_ok}[/green]，异常 [yellow]{parse_err}[/yellow]")
    else:
        console.print("所有素材已完成 L2 Flash 解析，跳过。")

    # Stage 4: Smart L3 Escalation (Gemini 4 Neon Vertex Batch on top <=15% ambiguous/high-value clips)
    console.rule(f"[bold cyan]Stage 4/6: L3 疑难与爆款钩子二审 — {cfg.models.frontier_model}[/bold cyan]")
    if cfg.escalation.enabled and not skip_escalation:
        l2_done_rows = store.fetch_assets("l2_annotation_json IS NOT NULL")
        # Only run selection if not already marked for L3
        already_selected = [a for a in l2_done_rows if a.get("l3_selected")]
        if not already_selected:
            eval_items = [
                (
                    a,
                    LocalCVMetrics.model_validate_json(a["cv_metrics_json"]),
                    VLMAnnotation.model_validate_json(a["l2_annotation_json"]),
                )
                for a in l2_done_rows
            ]
            decisions = select_escalation_batch(eval_items, cfg.escalation)
            if decisions:
                store.bulk_update_assets(
                    [
                        (
                            d.asset_id,
                            {
                                "l3_selected": 1,
                                "l3_priority": d.priority,
                                "l3_reasons_json": json.dumps(d.reasons, ensure_ascii=False),
                            },
                        )
                        for d in decisions
                    ]
                )
            console.print(
                f"智能筛选出 [bold magenta]{len(decisions)}[/bold magenta] / {len(l2_done_rows)} 条素材"
                f"（{len(decisions)/max(len(l2_done_rows),1)*100:.1f}%）进入 L3 高清二审。"
            )

        need_l3 = store.fetch_assets("l3_selected = 1 AND l3_annotation_json IS NULL")
        if need_l3:
            ffmpeg_bin, _ = ensure_ffmpeg_available()
            # Generate 720p@4fps / 1600px L3 proxies ONLY for escalated subset
            l3_upload_items: list[tuple[Path, str, str]] = []
            aid_to_l3_blob: dict[str, str] = {}
            with Progress(
                SpinnerColumn(),
                TextColumn("[bold magenta]生成 L3 高清代理 (720p@4fps / 1600px)[/bold magenta]"),
                BarColumn(),
                MofNCompleteColumn(),
                console=console,
            ) as progress:
                task = progress.add_task("l3_proxy", total=len(need_l3))
                with ThreadPoolExecutor(max_workers=cfg.preprocess.resolved_workers()) as pool:
                    fut_map = {
                        pool.submit(build_l3_proxy_for_asset, a, work_dir, cfg.preprocess, ffmpeg_bin): a
                        for a in need_l3
                    }
                    for fut in as_completed(fut_map):
                        a = fut_map[fut]
                        l3_path = fut.result()
                        blob = f"{gcs_run_prefix}/proxies_l3/{l3_path.name}"
                        aid_to_l3_blob[a["asset_id"]] = blob
                        l3_upload_items.append((l3_path, blob, _mime_for_path(l3_path.name)))
                        store.update_asset(a["asset_id"], l3_proxy_local_path=str(l3_path))
                        progress.advance(task)

            l3_uploaded = gcs_mgr.upload_files_parallel(
                l3_upload_items,
                prefix_for_skip=f"{gcs_run_prefix}/proxies_l3/",
                max_workers=cfg.cloud.upload_workers,
            )
            store.bulk_update_assets(
                [
                    (aid, {"l3_proxy_gcs_uri": l3_uploaded[blob]})
                    for aid, blob in aid_to_l3_blob.items()
                ]
            )

            need_l3_ready = store.fetch_assets("l3_selected = 1 AND l3_annotation_json IS NULL AND l3_proxy_gcs_uri IS NOT NULL")
            jsonl_l3: list[str] = []
            uri_to_aid_l3: dict[str, str] = {}
            dur_l3: dict[str, float] = {}
            l2_map: dict[str, VLMAnnotation] = {}

            for a in need_l3_ready:
                media = LocalMediaMeta.model_validate_json(a["media_meta_json"])
                cv = LocalCVMetrics.model_validate_json(a["cv_metrics_json"])
                l2_ann = VLMAnnotation.model_validate_json(a["l2_annotation_json"])
                reasons = json.loads(a.get("l3_reasons_json") or "[]")
                prompt = build_l3_escalation_prompt(a, media, cv, l2_ann, reasons, cfg.skus)
                uri = a["l3_proxy_gcs_uri"]
                uri_to_aid_l3[uri] = a["asset_id"]
                dur_l3[a["asset_id"]] = media.duration_sec
                l2_map[a["asset_id"]] = l2_ann
                line_obj = build_generate_batch_jsonl_line(
                    asset_id=a["asset_id"],
                    gcs_uri=uri,
                    mime_type=_mime_for_path(uri),
                    prompt_text=prompt,
                    model_name=cfg.models.frontier_model,
                    thinking_level=cfg.models.frontier_thinking_level,
                    max_output_tokens=cfg.models.frontier_max_output_tokens,
                )
                jsonl_l3.append(json.dumps(line_obj, ensure_ascii=False))

            in_uri_l3 = gcs_mgr.upload_text(
                "\n".join(jsonl_l3) + "\n",
                f"{gcs_run_prefix}/batch_inputs/l3_frontier.jsonl",
            )
            out_prefix_l3 = gcs_mgr.gcs_uri(f"{gcs_run_prefix}/batch_outputs/l3_frontier/")
            res_l3 = llm_runner.submit_or_resume_batch(
                store=store,
                job_key=f"{run_id}_l3_frontier",
                stage="l3_frontier",
                model_name=cfg.models.frontier_model,
                input_gcs_uri=in_uri_l3,
                output_gcs_prefix=out_prefix_l3,
                item_count=len(need_l3_ready),
                on_poll=lambda name, st: console.print(f"  [dim]L3 Batch {name}: {st}[/dim]"),
            )

            updates_l3: list[tuple[str, dict[str, Any]]] = []
            l3_ok = 0
            for row in gcs_mgr.iter_jsonl_under_prefix(res_l3.output_gcs_prefix):
                aid, raw_text, _usage, err = parse_generate_batch_output_line(row, uri_to_aid_l3)
                if not aid or err or not raw_text:
                    continue
                try:
                    l3_ann = parse_vlm_json(raw_text, duration_sec=dur_l3.get(aid, 0.0))
                    merged = merge_l2_and_l3(l2_map[aid], l3_ann)
                    updates_l3.append(
                        (
                            aid,
                            {
                                "status": "l3_done",
                                "l3_annotation_json": l3_ann.model_dump_json(),
                                "l3_model": cfg.models.frontier_model,
                                "final_annotation_json": merged.model_dump_json(),
                            },
                        )
                    )
                    l3_ok += 1
                except Exception as exc:  # noqa: BLE001
                    console.print(f"[yellow]L3 解析异常 ({aid}): {exc}，保留 L2 结果。[/yellow]")
            store.bulk_update_assets(updates_l3)
            console.print(f"L3 旗舰二审融合完成: 成功升级 [green]{l3_ok}[/green] 条。")
        else:
            console.print("无需执行新的 L3 旗舰二审。")
    else:
        console.print("已跳过 L3 二审阶段。")

    # Stage 5: L4 Gemini Embedding 2 Vertex AI Batch + Hybrid Retake Clustering
    console.rule(f"[bold cyan]Stage 5/6: L4 全量多模态向量化 ({cfg.models.embedding_model}) 与连拍聚类去重[/bold cyan]")
    if not skip_embedding:
        need_emb = store.fetch_assets("final_annotation_json IS NOT NULL AND embedding_json IS NULL")
        if need_emb:
            chunks_emb = _chunk_list(need_emb, cfg.cloud.batch_max_rows_per_job)
            for c_idx, chunk in enumerate(chunks_emb, start=1):
                emb_lines: list[str] = []
                uri_to_aid_emb: dict[str, str] = {}
                for a in chunk:
                    media = LocalMediaMeta.model_validate_json(a["media_meta_json"])
                    cv = LocalCVMetrics.model_validate_json(a["cv_metrics_json"])
                    ann = VLMAnnotation.model_validate_json(a["final_annotation_json"])
                    uri = (
                        a["contact_sheet_gcs_uri"]
                        if cfg.models.embedding_media == "contact_sheet"
                        else a["l2_proxy_gcs_uri"]
                    )
                    uri_to_aid_emb[uri] = a["asset_id"]
                    summary_txt = build_embedding_summary_text(a, media, cv, ann)
                    line_obj = build_embedding_batch_jsonl_line(
                        asset_id=a["asset_id"],
                        gcs_uri=uri,
                        mime_type=_mime_for_path(uri),
                        summary_text=summary_txt,
                        output_dimensionality=cfg.models.embedding_dim,
                    )
                    emb_lines.append(json.dumps(line_obj, ensure_ascii=False))

                in_uri_emb = gcs_mgr.upload_text(
                    "\n".join(emb_lines) + "\n",
                    f"{gcs_run_prefix}/batch_inputs/l4_embed_part{c_idx}.jsonl",
                )
                out_prefix_emb = gcs_mgr.gcs_uri(f"{gcs_run_prefix}/batch_outputs/l4_embed_part{c_idx}/")
                res_emb = llm_runner.submit_or_resume_batch(
                    store=store,
                    job_key=f"{run_id}_l4_embed_part{c_idx}",
                    stage="l4_embed",
                    model_name=cfg.models.embedding_model,
                    input_gcs_uri=in_uri_emb,
                    output_gcs_prefix=out_prefix_emb,
                    item_count=len(chunk),
                    on_poll=lambda name, st: console.print(f"  [dim]L4 Embed Batch {name}: {st}[/dim]"),
                )

                emb_updates: list[tuple[str, dict[str, Any]]] = []
                emb_ok = 0
                emb_empty = 0
                for row in gcs_mgr.iter_jsonl_under_prefix(res_emb.output_gcs_prefix):
                    aid, vec, err = parse_embedding_batch_output_line(row, uri_to_aid_emb)
                    if not aid:
                        continue
                    if err or not vec:
                        emb_empty += 1
                        continue
                    emb_updates.append(
                        (
                            aid,
                            {
                                "status": "embedded",
                                "embedding_json": json.dumps(vec),
                                "embedding_model": cfg.models.embedding_model,
                            },
                        )
                    )
                    emb_ok += 1
                store.bulk_update_assets(emb_updates)
                console.print(
                    f"L4 向量分片 {c_idx} 完成: 成功 [green]{emb_ok}[/green]，空向量/异常 [yellow]{emb_empty}[/yellow]"
                )

    # Stage 6: Hybrid Clustering + Export Agent Bundle
    console.rule("[bold cyan]Stage 6/6: 聚类去重并导出 Agent 完整数据包[/bold cyan]")
    export_paths = run_export_from_state(work_dir=work_dir, output_dir=output_dir, cfg=cfg, console=console)

    # Auto-cleanup temporary GCS artifacts
    if cfg.cloud.auto_cleanup_gcs and not keep_gcs:
        deleted_cnt, freed_bytes = gcs_mgr.cleanup_prefix(gcs_run_prefix)
        console.print(
            f"[green]已自动清理 GCS 临时文件[/green] (`{gcs_run_prefix}`): "
            f"删除 {deleted_cnt} 个对象，释放 {freed_bytes / (1024**2):.1f} MB。"
        )
    else:
        console.print(f"[yellow]已保留 GCS 临时文件[/yellow]: `gs://{gcs_mgr.bucket_name}/{gcs_run_prefix}`")

    return export_paths


def run_export_from_state(
    work_dir: Path,
    output_dir: Path,
    cfg: AppConfig,
    console: Console,
) -> ExportPaths:
    """Run hybrid pHash + embedding retake clustering and export the full Agent bundle from state.db."""
    store = StateStore(work_dir / "state.db")
    rows = store.fetch_assets("final_annotation_json IS NOT NULL")
    if not rows:
        raise RuntimeError("state.db 中尚无已标注完成的素材，无法导出。")

    parsed: list[tuple[dict[str, Any], LocalMediaMeta, LocalCVMetrics, VLMAnnotation, list[float] | None]] = []
    embeddings_by_id: dict[str, list[float]] = {}
    for r in rows:
        media = LocalMediaMeta.model_validate_json(r["media_meta_json"])
        cv = LocalCVMetrics.model_validate_json(r["cv_metrics_json"])
        ann = VLMAnnotation.model_validate_json(r["final_annotation_json"])
        vec = json.loads(r["embedding_json"]) if r.get("embedding_json") else None
        if vec:
            embeddings_by_id[r["asset_id"]] = vec
        parsed.append((r, media, cv, ann, vec))

    cluster_items = [
        (r["asset_id"], media, cv, ann, vec)
        for r, media, cv, ann, vec in parsed
    ]
    clusters = cluster_retakes(cluster_items, cfg.clustering)

    records: list[EnrichedAssetRecord] = []
    cluster_db_updates: list[tuple[str, dict[str, Any]]] = []
    for r, media, cv, ann, _vec in parsed:
        aid = r["asset_id"]
        c_ass = clusters[aid]
        cluster_db_updates.append(
            (
                aid,
                {
                    "cluster_id": c_ass.cluster_id,
                    "cluster_size": c_ass.cluster_size,
                    "is_cluster_best": 1 if c_ass.is_cluster_best else 0,
                },
            )
        )
        records.append(
            EnrichedAssetRecord(
                asset_id=aid,
                local_abs_path=r["local_abs_path"],
                local_rel_path=r["local_rel_path"],
                parent_folder_hint=r["parent_folder_hint"],
                contact_sheet_rel_path=r.get("contact_sheet_local_path") or "",
                media=media,
                cv=cv,
                annotation=ann,
                cluster_id=c_ass.cluster_id,
                cluster_size=c_ass.cluster_size,
                is_cluster_best=c_ass.is_cluster_best,
                l2_model=r.get("l2_model") or "",
                l3_escalated=bool(r.get("l3_annotation_json")),
                l3_reasons=json.loads(r.get("l3_reasons_json") or "[]"),
                l3_model=r.get("l3_model") or "",
                embedding_model=r.get("embedding_model") or "",
            )
        )
    store.bulk_update_assets(cluster_db_updates)

    paths = export_agent_bundle(
        records=records,
        embeddings_by_id=embeddings_by_id,
        output_dir=output_dir,
        embedding_model=cfg.models.embedding_model,
        embedding_dim=cfg.models.embedding_dim,
    )

    tbl = Table(title="Agent 完整数据包已导出", show_header=True)
    tbl.add_column("产物文件", style="cyan")
    tbl.add_column("路径")
    tbl.add_row("全量结构化 JSONL", str(paths.jsonl_path))
    tbl.add_row("SQLite + FTS5 索引库", str(paths.sqlite_path))
    tbl.add_row("多模态向量矩阵 (NPZ)", str(paths.embeddings_npz_path))
    tbl.add_row("向量行号映射 JSON", str(paths.embeddings_index_path))
    tbl.add_row("库存统计 JSON", str(paths.summary_json_path))
    tbl.add_row("下游混剪 Agent 说明书", str(paths.agent_guide_path))
    console.print(tbl)
    return paths
