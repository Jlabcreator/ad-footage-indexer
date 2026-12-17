"""Rich CLI entrypoint (`adindex`) for the 600GB Douyin 3C AD footage visual indexing pipeline."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ad_footage_indexer.config import load_config
from ad_footage_indexer.gcs import GCSManager
from ad_footage_indexer.pipeline import (
    run_export_from_state,
    run_full_batch_pipeline,
    run_sample_preview,
    run_scan_stage,
)
from ad_footage_indexer.scanner import CostEstimate, ScanSummary
from ad_footage_indexer.state import StateStore

app = typer.Typer(
    name="adindex",
    help="600GB 级抖音 3C 广告原素材视觉分辨与索引管线（本地 CV + Google Cloud Vertex AI Batch）",
    no_args_is_help=True,
)
console = Console()


def _render_scan_and_cost(summary: ScanSummary, est: CostEstimate) -> None:
    tbl = Table(title="1) 素材盘点与代理压缩预估", show_header=True)
    tbl.add_column("指标", style="cyan")
    tbl.add_column("数值", style="bold")
    tbl.add_row("扫描目录", str(summary.root_dir))
    tbl.add_row("素材总数", f"{summary.total_files:,}（新增 {summary.inserted_new:,} / 已记录 {summary.already_tracked:,}）")
    tbl.add_row("视频数量 / 原片体积", f"{summary.video_count:,} 条 / {summary.video_bytes / (1024**3):.2f} GB")
    tbl.add_row("图片数量 / 原片体积", f"{summary.image_count:,} 张 / {summary.image_bytes / (1024**3):.2f} GB")
    tbl.add_row("原始总体积 → 预计压缩上传代理", f"[yellow]{summary.total_gb:.2f} GB[/yellow] → [green]~{est.est_proxy_gb:.2f} GB[/green]")
    tbl.add_row("跳过隐藏/过小文件", f"{summary.skipped_small_or_hidden:,}")
    console.print(tbl)

    if summary.top_folders:
        ftbl = Table(title="主要一级子目录分布（Top 10）")
        ftbl.add_column("目录名", style="cyan")
        ftbl.add_column("素材数", justify="right")
        for folder, cnt in list(summary.top_folders.items())[:10]:
            ftbl.add_row(folder, f"{cnt:,}")
        console.print(ftbl)

    ctbl = Table(title="2) Google Cloud Vertex AI Batch (5折) 预估账单", show_header=True)
    ctbl.add_column("阶段", style="cyan")
    ctbl.add_column("预估费用 (USD)", justify="right")
    ctbl.add_row(f"L2 全量初筛（假设均长 {est.assumed_avg_video_sec:.1f}s）", f"${est.l2_flash_usd:.2f}")
    ctbl.add_row(f"L3 旗舰二审（上限 {est.escalation_count:,} 条）", f"${est.l3_frontier_usd:.2f}")
    ctbl.add_row("L4 全量多模态向量 (Embedding 2)", f"${est.l4_embed_usd:.2f}")
    ctbl.add_row("GCS 临时代理存储（约 3 天后自动清理）", f"${est.gcs_temp_storage_usd:.3f}")
    ctbl.add_row("[bold]预计总计[/bold]", f"[bold green]${est.total_usd:.2f}（约 ¥{est.total_cny_approx:.0f}）[/bold green]")
    console.print(ctbl)


@app.command()
def scan(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="本地 600GB 原素材根目录"),
    work_dir: Path = typer.Option(Path("./.adindex_work"), help="断点状态库与本地临时代理目录"),
    config: Path | None = typer.Option(None, "--config", "-c", help="config.yaml 路径"),
    skus: Path | None = typer.Option(None, "--skus", help="可选 SKU 词表 YAML"),
) -> None:
    """【第 1 步】只扫盘、零花费：统计素材规模、压缩后体积与 GCP Batch 预估费用。"""
    cfg = load_config(config_path=config, skus_path=skus)
    summary, est = run_scan_stage(input_dir, work_dir, cfg, console)
    _render_scan_and_cost(summary, est)
    console.print(
        Panel(
            "下一步建议先抽检 20 条在线验货（耗时约 30 秒，费用不到 ¥1）：\n"
            f"[bold cyan]adindex sample \"{input_dir}\" --count 20[/bold cyan]",
            title="安全三步走 · Step 1 完成",
        )
    )


@app.command()
def sample(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="本地原素材根目录"),
    count: int = typer.Option(20, "--count", "-n", min=1, max=200, help="分层抽样条数（默认 20）"),
    work_dir: Path = typer.Option(Path("./.adindex_work"), help="本地工作目录"),
    config: Path | None = typer.Option(None, "--config", "-c", help="config.yaml 路径"),
    skus: Path | None = typer.Option(None, "--skus", help="可选 SKU 词表 YAML"),
    provider: str | None = typer.Option(None, help="临时覆盖通道：vertex 或 gemini-api"),
    skip_escalation: bool = typer.Option(False, help="抽样时跳过 L3 Neon 二审"),
    skip_embedding: bool = typer.Option(False, help="抽样时跳过 L4 Embedding 2"),
) -> None:
    """【第 2 步】分层抽样 20 条在线直连试跑，快速验收模型打标精度与字段结构。"""
    cfg = load_config(config_path=config, skus_path=skus)
    if provider in ("vertex", "gemini-api"):
        cfg.cloud.provider = provider  # type: ignore[assignment]

    sample_dir = run_sample_preview(
        input_dir=input_dir,
        work_dir=work_dir,
        cfg=cfg,
        console=console,
        count=count,
        run_escalation=not skip_escalation,
        run_embedding=not skip_embedding,
    )
    console.print(
        Panel(
            f"抽样检验报告已生成：[bold green]{sample_dir / 'sample_report.md'}[/bold green]\n"
            f"抽样 Agent 数据包：[bold]{sample_dir}[/bold]\n\n"
            "确认标注质量满意后，运行第 3 步提交全量 Vertex AI Batch：\n"
            f"[bold cyan]adindex run \"{input_dir}\"[/bold cyan]",
            title="安全三步走 · Step 2 完成",
        )
    )


@app.command()
def run(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="本地 600GB 原素材根目录"),
    work_dir: Path = typer.Option(Path("./.adindex_work"), help="断点状态库与本地临时代理目录"),
    output_dir: Path = typer.Option(Path("./adindex_output"), help="最终 Agent 完整数据包输出目录"),
    config: Path | None = typer.Option(None, "--config", "-c", help="config.yaml 路径"),
    skus: Path | None = typer.Option(None, "--skus", help="可选 SKU 词表 YAML"),
    keep_gcs: bool = typer.Option(False, help="跑完后保留 GCS 临时代理文件（默认自动删除省存储费）"),
    skip_escalation: bool = typer.Option(False, help="跳过 L3 Gemini 4 Neon 二审"),
    skip_embedding: bool = typer.Option(False, help="跳过 L4 Gemini Embedding 2 向量化"),
    yes: bool = typer.Option(False, "--yes", "-y", help="跳过确认提示直接开始"),
) -> None:
    """【第 3 步】执行全量 600GB 断点续传 Vertex AI Batch 管线并导出 Agent 完整数据包。"""
    cfg = load_config(config_path=config, skus_path=skus)
    summary, est = run_scan_stage(input_dir, work_dir, cfg, console, output_dir=output_dir)
    _render_scan_and_cost(summary, est)

    if not yes:
        confirmed = typer.confirm(
            f"即将对 {summary.total_files:,} 条素材启动 Vertex AI Batch 全量整理（预估约 ${est.total_usd:.2f}），确认继续？",
            default=True,
        )
        if not confirmed:
            raise typer.Abort()

    run_full_batch_pipeline(
        input_dir=input_dir,
        work_dir=work_dir,
        output_dir=output_dir,
        cfg=cfg,
        console=console,
        keep_gcs=keep_gcs,
        skip_escalation=skip_escalation,
        skip_embedding=skip_embedding,
    )


@app.command()
def status(
    work_dir: Path = typer.Option(Path("./.adindex_work"), help="断点工作目录"),
) -> None:
    """查看当前断点续传进度与 Vertex AI Batch 作业状态。"""
    db_path = work_dir / "state.db"
    if not db_path.exists():
        console.print(f"[yellow]未找到状态库：{db_path}[/yellow]")
        raise typer.Exit(code=1)

    store = StateStore(db_path)
    counts = store.count_by_status()
    tbl = Table(title=f"素材断点进度（总计 {store.total_assets():,} 条）")
    tbl.add_column("状态", style="cyan")
    tbl.add_column("数量", justify="right")
    for st, cnt in sorted(counts.items()):
        tbl.add_row(st, f"{cnt:,}")
    console.print(tbl)

    jobs = store.get_batch_jobs()
    if jobs:
        jtbl = Table(title="Vertex AI Batch 作业记录")
        jtbl.add_column("Job Key", style="cyan")
        jtbl.add_column("阶段")
        jtbl.add_column("模型")
        jtbl.add_column("条数", justify="right")
        jtbl.add_column("状态", style="bold")
        for j in jobs:
            jtbl.add_row(j["job_key"], j["stage"], j["model"], f"{j['item_count']:,}", j["state"])
        console.print(jtbl)


@app.command("export")
def export_cmd(
    work_dir: Path = typer.Option(Path("./.adindex_work"), help="断点工作目录"),
    output_dir: Path = typer.Option(Path("./adindex_output"), help="Agent 数据包输出目录"),
    config: Path | None = typer.Option(None, "--config", "-c", help="config.yaml 路径"),
) -> None:
    """不重新调用云端 API，仅从本地 state.db 重新聚类并导出 Agent 完整数据包。"""
    cfg = load_config(config_path=config)
    run_export_from_state(work_dir=work_dir, output_dir=output_dir, cfg=cfg, console=console)


@app.command()
def cleanup(
    work_dir: Path = typer.Option(Path("./.adindex_work"), help="断点工作目录"),
    config: Path | None = typer.Option(None, "--config", "-c", help="config.yaml 路径"),
) -> None:
    """手动清理本次作业在 GCS 存储桶中残留的临时代理与 Batch JSONL 文件。"""
    cfg = load_config(config_path=config)
    store = StateStore(work_dir / "state.db")
    run_id = store.get_meta("run_id")
    if not run_id:
        console.print("[yellow]未找到 run_id，跳过清理。[/yellow]")
        return
    prefix = f"{cfg.cloud.gcs_prefix.strip('/')}/{run_id}"
    gcs = GCSManager(bucket_name=cfg.cloud.gcs_bucket, project=cfg.cloud.gcp_project)
    cnt, freed = gcs.cleanup_prefix(prefix)
    console.print(f"[green]清理完成[/green]：`gs://{gcs.bucket_name}/{prefix}` 删除 {cnt} 个对象，释放 {freed/(1024**2):.1f} MB。")


if __name__ == "__main__":
    app()
