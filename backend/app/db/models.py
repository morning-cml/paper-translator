"""Pydantic data models for SQLite persistence layer (TM, Glossary, Jobs, Overrides, Ledger)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from app.ir.models import InlineSpan


class JobStatus(StrEnum):
    """Lifecycle states of a persistent translation job."""

    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_GLOSSARY_REVIEW = "awaiting_glossary_review"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobStage(StrEnum):
    """Current pipeline stage of a translation job."""

    INIT = "init"
    PROFILE = "profile"
    GLOSSARY = "glossary"
    TRANSLATE = "translate"
    CRITIC = "critic"
    DONE = "done"


class TMEntry(BaseModel):
    """Exact translation memory record stored in SQLite."""

    cache_key: str
    endpoint: str
    model: str
    source_lang: str
    target_lang: str
    domain: str
    params_hash: str
    prompt_version: str
    context_hash: str
    glossary_hash: str
    source_text: str
    source_plain: str
    target_text: str
    target_plain: str
    quality_score: float = 1.0
    hit_count: int = 0
    created_at: str
    updated_at: str
    last_used_at: str


class TMFuzzyMatch(BaseModel):
    """FTS5 fuzzy translation memory suggestion ranked by similarity."""

    entry: TMEntry
    similarity: float = Field(ge=0.0, le=1.0)
    bm25_rank: float


class GlossaryEntry(BaseModel):
    """Direction-aware, domain-scoped glossary term entry."""

    entry_id: int | None = None
    source_term: str
    source_norm: str
    target_term: str
    source_lang: str
    target_lang: str
    domain: str = "general"
    scope: str = "global"  # "global" | "domain" | "document"
    doc_id: str = ""
    note: str = ""
    source_kind: str = "manual"  # "manual" | "csv_import" | "auto_extracted"
    user_locked: bool = False
    created_at: str = ""
    updated_at: str = ""


class GlossaryImportReport(BaseModel):
    """Summary returned after importing a CSV glossary."""

    csv_path: str
    source_lang: str
    target_lang: str
    domain: str
    total_rows: int = 0
    unique_terms: int = 0
    inserted: int = 0
    updated: int = 0
    skipped_duplicates: int = 0
    skipped_locked: int = 0
    skipped_invalid: int = 0


class UserOverride(BaseModel):
    """Manually edited and user-locked translation override for a specific IR block."""

    doc_id: str
    block_id: str
    target_lang: str
    translated_tagged_text: str
    translated_spans: list[InlineSpan] | None = None
    user_locked: bool = True
    note: str = ""
    updated_at: str = ""


class JobRecord(BaseModel):
    """Persistent translation job queue entry."""

    job_id: str
    doc_id: str
    source_path: str = ""
    source_lang: str
    target_lang: str
    domain: str = ""
    status: JobStatus = JobStatus.QUEUED
    current_stage: JobStage = JobStage.INIT
    total_blocks: int = 0
    completed_blocks: int = 0
    failed_blocks: int = 0
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    error_message: str = ""
    created_at: str = ""
    updated_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None


class JobCheckpoint(BaseModel):
    """Per-stage checkpoint snapshot enabling pause/resume and crash recovery."""

    job_id: str
    step_name: str
    payload: dict[str, Any]
    updated_at: str = ""


class TokenLedgerEntry(BaseModel):
    """Single LLM API call token and cost ledger record."""

    ledger_id: int | None = None
    job_id: str = ""
    doc_id: str = ""
    stage: str
    provider: str = ""
    endpoint: str = ""
    model: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    estimated: bool = False
    cost_usd: float = Field(default=0.0, ge=0.0)
    currency: str = "USD"
    latency_ms: float = Field(default=0.0, ge=0.0)
    created_at: str = ""


class TokenUsageSummary(BaseModel):
    """Aggregated token and cost summary across calls, stages, and models."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    estimated_calls: int = 0
    total_cost: float = 0.0
    currency: str = "USD"
    by_stage: dict[str, dict[str, Any]] = Field(default_factory=dict)
    by_model: dict[str, dict[str, Any]] = Field(default_factory=dict)
