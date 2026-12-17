"""Unified Google GenAI (Vertex AI / Gemini API) online sampler and Vertex AI Batch Prediction runner."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ad_footage_indexer.config import AppConfig
from ad_footage_indexer.schemas import (
    VLM_RESPONSE_JSON_SCHEMA,
    VLMAnnotation,
    parse_vlm_json,
)
from ad_footage_indexer.state import StateStore

TERMINAL_SUCCESS_STATES = {"JOB_STATE_SUCCEEDED", "SUCCEEDED"}
TERMINAL_FAILURE_STATES = {
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "FAILED",
    "CANCELLED",
    "EXPIRED",
}


def is_gemini_4_model(model_name: str) -> bool:
    """Return True for Gemini 4 family models (which reject temperature/top_p/thinking_budget)."""
    return "gemini-4" in (model_name or "").lower()


def build_generate_batch_jsonl_line(
    asset_id: str,
    gcs_uri: str,
    mime_type: str,
    prompt_text: str,
    model_name: str,
    thinking_level: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    """Construct a single Vertex AI Gemini Batch Prediction JSONL input object."""
    # Respect Dec 2026 Gemini 3.8 Flash & Gemini 4 Neon constraints:
    # - Never pass MINIMAL to 3.8 Flash or Gemini 4 Neon (causes HTTP 400)
    # - Never pass temperature / top_p / top_k / thinking_budget / penalties to Gemini 4 Neon
    gen_config: dict[str, Any] = {
        "responseMimeType": "application/json",
        "responseSchema": VLM_RESPONSE_JSON_SCHEMA,
        "maxOutputTokens": max_output_tokens,
        "thinkingConfig": {"thinkingLevel": thinking_level.upper()},
    }
    if not is_gemini_4_model(model_name):
        gen_config["temperature"] = 0.1

    return {
        "key": asset_id,
        "request": {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"fileData": {"fileUri": gcs_uri, "mimeType": mime_type}},
                        {"text": prompt_text},
                    ],
                }
            ],
            "generationConfig": gen_config,
        },
    }


def build_embedding_batch_jsonl_line(
    asset_id: str,
    gcs_uri: str,
    mime_type: str,
    summary_text: str,
    output_dimensionality: int = 1536,
) -> dict[str, Any]:
    """Construct a single Vertex AI gemini-embedding-2 Batch Prediction JSONL input object."""
    # Per Dec 2026 official Google Cloud docs:
    # - gemini-embedding-2 expects {"key", "request": {"content": {"parts": [...]}, "embed_content_config": {"output_dimensionality": ...}}}
    # - Do NOT pass task_type/title in embed_content_config (silently ignored on embedding-2)
    parts: list[dict[str, Any]] = [
        {"fileData": {"fileUri": gcs_uri, "mimeType": mime_type}},
    ]
    if summary_text.strip():
        parts.append({"text": summary_text.strip()})

    return {
        "key": asset_id,
        "request": {
            "content": {"parts": parts},
            "embed_content_config": {"output_dimensionality": output_dimensionality},
        },
    }


def _extract_file_uri_from_request(row: dict[str, Any]) -> str:
    req = row.get("request") or {}
    # generateContent uses contents[], embed_content uses content{}
    contents = req.get("contents")
    if isinstance(contents, list):
        for c in contents:
            for p in c.get("parts") or []:
                fd = p.get("fileData") or p.get("file_data") or {}
                if fd.get("fileUri") or fd.get("file_uri"):
                    return str(fd.get("fileUri") or fd.get("file_uri"))
    content = req.get("content")
    if isinstance(content, dict):
        for p in content.get("parts") or []:
            fd = p.get("fileData") or p.get("file_data") or {}
            if fd.get("fileUri") or fd.get("file_uri"):
                return str(fd.get("fileUri") or fd.get("file_uri"))
    return ""


def parse_generate_batch_output_line(
    row: dict[str, Any],
    uri_to_asset_id: dict[str, str] | None = None,
) -> tuple[str, str | None, dict[str, Any], str]:
    """Parse one Vertex AI generateContent Batch output JSONL row.

    Returns (asset_id, text_or_none, usage_metadata, error_str).
    Correctly skips thinking parts (`thought: true`) so JSON parsing never reads CoT prose.
    """
    asset_id = str(row.get("key") or row.get("custom_id") or "")
    if not asset_id and uri_to_asset_id:
        uri = _extract_file_uri_from_request(row)
        asset_id = uri_to_asset_id.get(uri, "")

    status = row.get("status")
    if isinstance(status, dict) and status.get("code") not in (None, 0):
        return asset_id, None, {}, f"batch_status_error({status.get('code')}): {status.get('message', '')}"
    if isinstance(status, str) and status.strip():
        return asset_id, None, {}, f"batch_status_error: {status}"

    resp = row.get("response") or {}
    usage = resp.get("usageMetadata") or resp.get("usage_metadata") or {}
    candidates = resp.get("candidates") or []
    if not candidates:
        return asset_id, None, usage, "empty_candidates"

    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    # Critical for Gemini 3.8 Flash / Gemini 4 Neon: skip thought parts!
    answer_texts = [
        str(p.get("text"))
        for p in parts
        if p.get("text") and not p.get("thought", False)
    ]
    if not answer_texts:
        # Fallback in case all parts lacked thought flag check
        answer_texts = [str(p.get("text")) for p in parts if p.get("text")]
    if not answer_texts:
        finish = candidates[0].get("finishReason") or "unknown"
        return asset_id, None, usage, f"no_text_parts(finishReason={finish})"

    return asset_id, "\n".join(answer_texts), usage, ""


def parse_embedding_batch_output_line(
    row: dict[str, Any],
    uri_to_asset_id: dict[str, str] | None = None,
) -> tuple[str, list[float] | None, str]:
    """Parse one Vertex AI gemini-embedding-2 Batch output JSONL row.

    Returns (asset_id, vector_or_none, error_str).
    """
    asset_id = str(row.get("key") or "")
    if not asset_id and uri_to_asset_id:
        uri = _extract_file_uri_from_request(row)
        asset_id = uri_to_asset_id.get(uri, "")

    status = row.get("status")
    if isinstance(status, dict) and status.get("code") not in (None, 0):
        return asset_id, None, f"embed_status_error({status.get('code')}): {status.get('message', '')}"
    if isinstance(status, str) and status.strip():
        return asset_id, None, f"embed_status_error: {status}"

    resp = row.get("response") or {}
    values = None
    if isinstance(resp.get("embedding"), dict):
        values = resp["embedding"].get("values")
    elif isinstance(resp.get("embeddings"), list) and resp["embeddings"]:
        first = resp["embeddings"][0]
        if isinstance(first, dict):
            values = first.get("values") or (first.get("embeddings") or {}).get("values")

    if not values or not isinstance(values, list):
        return asset_id, None, "empty_embedding_vector"
    return asset_id, [float(x) for x in values], ""


@dataclass
class BatchJobResult:
    vertex_job_name: str
    state: str
    output_gcs_prefix: str
    stats: dict[str, Any]


class GeminiRunner:
    """Wrapper over google-genai SDK for both online sample previews and Vertex AI GCS Batch jobs."""

    def __init__(self, cfg: AppConfig) -> None:
        from google import genai

        self.cfg = cfg
        if cfg.cloud.provider == "vertex":
            if not cfg.cloud.gcp_project:
                raise ValueError(
                    "GOOGLE_CLOUD_PROJECT 未配置。请在 .env 中填入你的 GCP Project ID，"
                    "并确保已运行 `gcloud auth application-default login`（或配置 GOOGLE_APPLICATION_CREDENTIALS）。"
                )
            self.client = genai.Client(
                vertexai=True,
                project=cfg.cloud.gcp_project,
                location=cfg.cloud.vertex_location or "global",
            )
        else:
            if not cfg.cloud.gemini_api_key:
                raise ValueError("GEMINI_API_KEY 未配置。")
            self.client = genai.Client(api_key=cfg.cloud.gemini_api_key)

    def analyze_online_bytes(
        self,
        media_path: Path,
        mime_type: str,
        prompt_text: str,
        model_name: str,
        thinking_level: str,
        max_output_tokens: int,
        duration_sec: float = 0.0,
    ) -> tuple[VLMAnnotation, dict[str, Any]]:
        """Run a direct online inference call (used for 20-clip sample dry-run & single-row retries)."""
        from google.genai import types

        raw_bytes = media_path.read_bytes()
        config_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": VLM_RESPONSE_JSON_SCHEMA,
            "max_output_tokens": max_output_tokens,
            "thinking_config": types.ThinkingConfig(thinking_level=thinking_level.upper()),
        }
        if not is_gemini_4_model(model_name):
            config_kwargs["temperature"] = 0.1

        resp = self.client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=raw_bytes, mime_type=mime_type),
                prompt_text,
            ],
            config=types.GenerateContentConfig(**config_kwargs),
        )
        # Prefer extracting non-thought text parts cleanly
        text = ""
        if resp.candidates:
            parts = resp.candidates[0].content.parts or []
            non_thought = [p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False)]
            text = "\n".join(non_thought)
        if not text:
            text = resp.text or ""

        ann = parse_vlm_json(text, duration_sec=duration_sec)
        usage: dict[str, Any] = {}
        if getattr(resp, "usage_metadata", None):
            um = resp.usage_metadata
            usage = {
                "prompt_token_count": getattr(um, "prompt_token_count", 0) or 0,
                "candidates_token_count": getattr(um, "candidates_token_count", 0) or 0,
                "thoughts_token_count": getattr(um, "thoughts_token_count", 0) or 0,
                "total_token_count": getattr(um, "total_token_count", 0) or 0,
            }
        return ann, usage

    def embed_online_bytes(
        self,
        media_path: Path,
        mime_type: str,
        summary_text: str,
    ) -> list[float]:
        """Run online Gemini Embedding 2 on a single asset (used for sample preview & empty-vector retries)."""
        from google.genai import types

        parts: list[Any] = [types.Part.from_bytes(data=media_path.read_bytes(), mime_type=mime_type)]
        if summary_text.strip():
            parts.append(summary_text.strip())

        resp = self.client.models.embed_content(
            model=self.cfg.models.embedding_model,
            contents=parts,
            config=types.EmbedContentConfig(output_dimensionality=self.cfg.models.embedding_dim),
        )
        if resp.embeddings and resp.embeddings[0].values:
            return [float(x) for x in resp.embeddings[0].values]
        raise RuntimeError("Online embed_content returned empty vector")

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
        """Submit a Vertex AI GCS Batch job (or resume polling if already submitted in state.db)."""
        from google.genai import types

        if self.cfg.cloud.provider != "vertex":
            raise RuntimeError("GCS Batch 模式仅支持 Vertex AI (ADINDEX_PROVIDER=vertex)。")

        existing = [j for j in store.get_batch_jobs(stage=stage) if j["job_key"] == job_key]
        vertex_job_name = ""
        if existing and existing[0]["state"] in TERMINAL_SUCCESS_STATES:
            stats = json.loads(existing[0]["stats_json"] or "{}")
            return BatchJobResult(
                vertex_job_name=existing[0]["vertex_job_name"],
                state=existing[0]["state"],
                output_gcs_prefix=existing[0]["output_gcs_prefix"],
                stats=stats,
            )

        if existing and existing[0]["vertex_job_name"] and existing[0]["state"] not in TERMINAL_FAILURE_STATES:
            vertex_job_name = existing[0]["vertex_job_name"]
        else:
            job = self.client.batches.create(
                model=model_name,
                src=input_gcs_uri,
                config=types.CreateBatchJobConfig(
                    dest=output_gcs_prefix,
                    display_name=job_key[:120],
                ),
            )
            vertex_job_name = job.name
            state_str = str(getattr(job.state, "name", job.state))
            store.upsert_batch_job(
                job_key=job_key,
                stage=stage,
                model=model_name,
                input_gcs_uri=input_gcs_uri,
                output_gcs_prefix=output_gcs_prefix,
                vertex_job_name=vertex_job_name,
                state=state_str,
                item_count=item_count,
            )

        poll_interval = self.cfg.cloud.batch_poll_interval_sec
        while True:
            job = self.client.batches.get(name=vertex_job_name)
            state_str = str(getattr(job.state, "name", job.state))
            stats: dict[str, Any] = {}
            dest_uri = output_gcs_prefix
            if getattr(job, "dest", None) and getattr(job.dest, "gcs_uri", None):
                dest_uri = job.dest.gcs_uri
            if getattr(job, "completion_stats", None):
                cs = job.completion_stats
                stats = {
                    "successful_count": getattr(cs, "successful_count", None),
                    "failed_count": getattr(cs, "failed_count", None),
                    "incomplete_count": getattr(cs, "incomplete_count", None),
                }
            store.upsert_batch_job(
                job_key=job_key,
                stage=stage,
                model=model_name,
                input_gcs_uri=input_gcs_uri,
                output_gcs_prefix=dest_uri,
                vertex_job_name=vertex_job_name,
                state=state_str,
                item_count=item_count,
                stats=stats,
            )
            if on_poll:
                on_poll(vertex_job_name, state_str)

            if state_str in TERMINAL_SUCCESS_STATES:
                return BatchJobResult(
                    vertex_job_name=vertex_job_name,
                    state=state_str,
                    output_gcs_prefix=dest_uri,
                    stats=stats,
                )
            if state_str in TERMINAL_FAILURE_STATES:
                err_msg = getattr(job, "error", "")
                raise RuntimeError(
                    f"Vertex AI Batch job {vertex_job_name} ended with {state_str}: {err_msg}"
                )
            time.sleep(poll_interval)
