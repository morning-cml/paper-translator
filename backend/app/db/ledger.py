"""SQLite Token & Cost Ledger for tracking per-job, per-stage, and per-model LLM spend."""

from __future__ import annotations

import sqlite3
from typing import Any

from .database import WorkbenchDB, utc_now_iso
from .models import TokenLedgerEntry, TokenUsageSummary


def calculate_cost(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    price_per_million_input: float,
    price_per_million_output: float,
    cached_tokens: int = 0,
    price_per_million_cached_input: float | None = None,
) -> float:
    """Compute API call cost from per-million token prices (including optional cache-hit rate)."""
    pt = max(0, int(prompt_tokens))
    ct = max(0, int(completion_tokens))
    if price_per_million_cached_input is not None:
        cached = min(pt, max(0, int(cached_tokens)))
        uncached = pt - cached
        in_cost = (uncached / 1_000_000.0) * max(0.0, price_per_million_input) + (
            cached / 1_000_000.0
        ) * max(0.0, price_per_million_cached_input)
    else:
        in_cost = (pt / 1_000_000.0) * max(0.0, price_per_million_input)
    out_cost = (ct / 1_000_000.0) * max(0.0, price_per_million_output)
    return round(in_cost + out_cost, 8)


class TokenLedgerStore:
    """Persistent token and cost accounting ledger."""

    def __init__(self, db: WorkbenchDB) -> None:
        self.db = db

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> TokenLedgerEntry:
        return TokenLedgerEntry(
            ledger_id=int(row["ledger_id"]),
            job_id=row["job_id"],
            doc_id=row["doc_id"],
            stage=row["stage"],
            provider=row["provider"],
            endpoint=row["endpoint"],
            model=row["model"],
            prompt_tokens=int(row["prompt_tokens"]),
            completion_tokens=int(row["completion_tokens"]),
            total_tokens=int(row["total_tokens"]),
            cached_tokens=int(row["cached_tokens"]),
            estimated=bool(row["estimated"]),
            cost_usd=float(row["cost_usd"]),
            currency=row["currency"],
            latency_ms=float(row["latency_ms"]),
            created_at=row["created_at"],
        )

    def record(
        self,
        *,
        stage: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int | None = None,
        cached_tokens: int = 0,
        estimated: bool = False,
        cost_usd: float | None = None,
        price_per_million_input: float = 0.0,
        price_per_million_output: float = 0.0,
        price_per_million_cached_input: float | None = None,
        currency: str = "USD",
        latency_ms: float = 0.0,
        job_id: str = "",
        doc_id: str = "",
        provider: str = "",
        endpoint: str = "",
    ) -> TokenLedgerEntry:
        pt = max(0, int(prompt_tokens))
        ct = max(0, int(completion_tokens))
        tt = max(0, int(total_tokens)) if total_tokens is not None else (pt + ct)
        cached = max(0, int(cached_tokens))
        computed_cost = (
            float(cost_usd)
            if cost_usd is not None
            else calculate_cost(
                prompt_tokens=pt,
                completion_tokens=ct,
                price_per_million_input=price_per_million_input,
                price_per_million_output=price_per_million_output,
                cached_tokens=cached,
                price_per_million_cached_input=price_per_million_cached_input,
            )
        )
        now = utc_now_iso()
        with self.db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO token_ledger (
                    job_id, doc_id, stage, provider, endpoint, model,
                    prompt_tokens, completion_tokens, total_tokens, cached_tokens,
                    estimated, cost_usd, currency, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    doc_id,
                    stage,
                    provider,
                    endpoint.strip().rstrip("/").lower(),
                    model,
                    pt,
                    ct,
                    tt,
                    max(0, int(cached_tokens)),
                    1 if estimated else 0,
                    computed_cost,
                    currency,
                    max(0.0, float(latency_ms)),
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM token_ledger WHERE ledger_id = ?",
                (cur.lastrowid,),
            ).fetchone()
        return self._row_to_entry(row)

    def list_entries(
        self,
        *,
        job_id: str | None = None,
        doc_id: str | None = None,
        stage: str | None = None,
        limit: int = 500,
        newest_first: bool = False,
    ) -> list[TokenLedgerEntry]:
        clauses: list[str] = []
        params: list[object] = []
        if job_id is not None:
            clauses.append("job_id = ?")
            params.append(job_id)
        if doc_id is not None:
            clauses.append("doc_id = ?")
            params.append(doc_id)
        if stage is not None:
            clauses.append("stage = ?")
            params.append(stage)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        direction = "DESC" if newest_first else "ASC"
        sql = f"SELECT * FROM token_ledger {where} ORDER BY ledger_id {direction} LIMIT ?"
        params.append(limit)
        with self.db.read() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def summarize(
        self,
        *,
        job_id: str | None = None,
        doc_id: str | None = None,
    ) -> TokenUsageSummary:
        entries = self.list_entries(job_id=job_id, doc_id=doc_id, limit=100_000)
        summary = TokenUsageSummary()
        by_stage: dict[str, dict[str, Any]] = {}
        by_model: dict[str, dict[str, Any]] = {}

        for e in entries:
            summary.calls += 1
            summary.prompt_tokens += e.prompt_tokens
            summary.completion_tokens += e.completion_tokens
            summary.total_tokens += e.total_tokens
            summary.cached_tokens += e.cached_tokens
            if e.estimated:
                summary.estimated_calls += 1
            summary.total_cost += e.cost_usd
            summary.currency = e.currency

            st = by_stage.setdefault(
                e.stage,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cost": 0.0,
                },
            )
            st["calls"] += 1
            st["prompt_tokens"] += e.prompt_tokens
            st["completion_tokens"] += e.completion_tokens
            st["total_tokens"] += e.total_tokens
            st["cost"] = round(st["cost"] + e.cost_usd, 8)

            md = by_model.setdefault(
                e.model,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cost": 0.0,
                },
            )
            md["calls"] += 1
            md["prompt_tokens"] += e.prompt_tokens
            md["completion_tokens"] += e.completion_tokens
            md["total_tokens"] += e.total_tokens
            md["cost"] = round(md["cost"] + e.cost_usd, 8)

        summary.total_cost = round(summary.total_cost, 8)
        summary.by_stage = by_stage
        summary.by_model = by_model
        return summary
