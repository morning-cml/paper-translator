"""Pydantic request/response schemas for the PaperTranslator v2 Workbench REST API."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.tracks.pdf.renderer import BilingualLayout


class ArxivSubmitRequest(BaseModel):
    arxiv_ref: str = Field(min_length=3)
    source_lang: str = "en"
    target_lang: str = "zh"
    domain: str = "auto"
    pause_for_glossary_review: bool = False
    enable_critic: bool = False
    bilingual_layout: BilingualLayout = "side_by_side"
    output_mode: str = "dual_pdf"
    main_tex: str | None = None
    title: str | None = None
    provider: str | None = None
    model: str | None = None


class LocalPathSubmitRequest(BaseModel):
    local_path: str = Field(min_length=1)
    source_lang: str = "auto"
    target_lang: str = "zh"
    domain: str = "auto"
    pause_for_glossary_review: bool = False
    enable_critic: bool = False
    bilingual_layout: BilingualLayout = "side_by_side"
    output_mode: str = "dual_pdf"
    enable_yolo: bool = True
    enable_ocr: bool = True
    enable_vlm: bool | None = None
    main_tex: str | None = None
    title: str | None = None
    provider: str | None = None
    model: str | None = None


class BlockEditRequest(BaseModel):
    translated_text: str
    is_tagged: bool = True
    user_locked: bool = True
    note: str = ""
    rerender: bool = True


class BlockRetranslateRequest(BaseModel):
    model: str | None = None
    provider: str | None = None
    instruction: str = ""
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    lock_after: bool = False
    rerender: bool = True


class RetryFailedRequest(BaseModel):
    model: str | None = None
    instruction: str = ""
    rerender: bool = True


class ExportArtifactRequest(BaseModel):
    artifact_kind: str = "translated_pdf"
    filename: str | None = None


class BuildArtifactRequest(BaseModel):
    artifact_kind: Literal["bilingual_pdf", "bilingual_reflow_pdf", "bilingual_html"]
    bilingual_layout: BilingualLayout | None = None


class RevealArtifactRequest(BaseModel):
    artifact_kind: str | None = None
    path: str | None = None


class GlossaryUpsertRequest(BaseModel):
    source_term: str = Field(min_length=1)
    target_term: str = Field(min_length=1)
    source_lang: str = "en"
    target_lang: str = "zh"
    domain: str = "general"
    scope: str = "global"
    doc_id: str = ""
    note: str = ""
    user_locked: bool = True


class GlossaryUpdateRequest(BaseModel):
    source_term: str | None = None
    target_term: str | None = None
    domain: str | None = None
    scope: str | None = None
    note: str | None = None
    user_locked: bool | None = None


class GlossaryLegacyImportRequest(BaseModel):
    source_lang: str = "en"
    target_lang: str = "zh"
    domain: str = "computer_science"
    use_builtin: bool = False


class ConfigUpdateRequest(BaseModel):
    provider: str | None = None
    api_key: str | None = None
    clear_api_key: bool = False
    base_url: str | None = None
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    thinking: bool | None = None
    style: str | None = None
    source_lang: str | None = None
    target_lang: str | None = None
    domain: str | None = None
    batch_size: int | None = Field(default=None, ge=1, le=64)
    max_concurrency: int | None = Field(default=None, ge=1, le=64)
    timeout_seconds: float | None = Field(default=None, gt=0.0)
    max_retries: int | None = Field(default=None, ge=1, le=10)
    auto_glossary: bool | None = None
    auto_glossary_limit: int | None = Field(default=None, ge=0, le=200)
    pause_for_glossary_review: bool | None = None
    enable_critic: bool | None = None
    critic_model: str | None = None
    critic_mode: str | None = None
    enable_vlm: bool | None = None
    vlm_provider: str | None = None
    vlm_api_key: str | None = None
    clear_vlm_api_key: bool = False
    vlm_base_url: str | None = None
    vlm_model: str | None = None
    vlm_dpi: int | None = Field(default=None, ge=120, le=400)
    vlm_max_regions_per_doc: int | None = Field(default=None, ge=1, le=200)
    vlm_timeout_seconds: float | None = Field(default=None, gt=0.0)
    use_tm_cache: bool | None = None
    proxy: str | None = None
    use_system_proxy: bool | None = None
    verify_ssl: bool | None = None
    price_per_million_input: float | None = Field(default=None, ge=0.0)
    price_per_million_output: float | None = Field(default=None, ge=0.0)
    price_currency: str | None = None


class TokenExchangeRequest(BaseModel):
    token: str = Field(min_length=1)


def _safe_file_exists(raw_path: Any) -> bool:
    if not raw_path:
        return False
    try:
        return Path(str(raw_path)).is_file()
    except OSError:
        return False


def serialize_job_bundle(
    job: Any,
    manifest: Any | None,
    usage_summary: Any | None = None,
) -> dict[str, Any]:
    """Combine `JobRecord`, `JobArtifactManifest`, and `TokenUsageSummary` for API responses."""
    data = job.model_dump(mode="json")
    artifacts: dict[str, Any] = {}
    if manifest is not None:
        m = manifest.model_dump(mode="json")
        data["track"] = m["track"]
        data["title"] = m["title"]
        data["source_name"] = m["source_name"]
        data["arxiv_ref"] = m["arxiv_ref"]
        data["bilingual_layout"] = m["bilingual_layout"]
        data["output_mode"] = m["output_mode"]
        data["pause_for_glossary_review"] = m["pause_for_glossary_review"]
        data["enable_critic"] = m["enable_critic"]
        data["enable_vlm"] = m.get("enable_vlm", False)
        data["vlm_report"] = m.get("vlm_report")
        data["artifact_version"] = m["artifact_version"]
        data["partial_render_count"] = m["partial_render_count"]
        data["last_rendered_pages"] = m["last_rendered_pages"]
        data["failed_block_ids"] = m["failed_block_ids"]
        data["qa_summary"] = m["qa_summary"]
        data["warnings"] = m["warnings"]

        jid = job.job_id
        ver = m["artifact_version"]
        is_completed = str(data.get("status") or "") == "completed"
        track = str(m.get("track") or "")
        has_ir = _safe_file_exists(m.get("ir_json_path"))
        has_orig_pdf = _safe_file_exists(m.get("original_pdf_path"))
        has_tr_pdf = _safe_file_exists(m.get("translated_pdf_path"))

        for kind, field_name in (
            ("original_pdf", "original_pdf_path"),
            ("translated_pdf", "translated_pdf_path"),
            ("bilingual_pdf", "bilingual_pdf_path"),
            ("bilingual_reflow_pdf", "bilingual_reflow_pdf_path"),
            ("bilingual_html", "bilingual_html_path"),
            ("translated_output", "translated_output_path"),
            ("bilingual_output", "bilingual_output_path"),
            ("ir_json", "ir_json_path"),
            ("synctex_json", "synctex_json_path"),
            ("bilingual_synctex_json", "bilingual_synctex_json_path"),
        ):
            available = _safe_file_exists(m.get(field_name))
            if kind in {"bilingual_reflow_pdf", "bilingual_html"}:
                buildable = is_completed and has_ir
            elif kind == "bilingual_pdf":
                if track == "pdf":
                    buildable = is_completed and has_orig_pdf and has_tr_pdf
                elif track == "latex":
                    buildable = is_completed and has_ir
                else:
                    buildable = False
            else:
                buildable = False
            # `original_pdf` is immutable for a job — keep its URL version-stable so partial
            # writeback edits refresh ONLY the translated/bilingual panes in the browser.
            url = (
                f"/api/jobs/{jid}/files/{kind}"
                if (available and kind == "original_pdf")
                else (f"/api/jobs/{jid}/files/{kind}?v={ver}" if available else None)
            )
            artifacts[kind] = {
                "available": available,
                "buildable": buildable,
                "url": url,
            }
    data["artifacts"] = artifacts
    if usage_summary is not None:
        data["usage_summary"] = usage_summary.model_dump(mode="json")
    return data
