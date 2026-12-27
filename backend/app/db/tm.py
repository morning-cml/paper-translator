"""SQLite WAL + FTS5 Translation Memory with composite cache keys and self-healing (#22)."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from difflib import SequenceMatcher
from typing import Any

from app.languages import normalize_lang_code, strip_protocol_tags

from .database import WorkbenchDB, utc_now_iso
from .models import TMEntry, TMFuzzyMatch

_CJK_CHAR_RE = re.compile(r"([\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7a3\uf900-\ufaff])")
_TOKEN_RE = re.compile(
    r"[A-Za-z0-9\u00c0-\u024f\u0400-\u04ff]+|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7a3]"
)


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def fts_tokenize_text(text: str) -> str:
    """Prepare text for SQLite FTS5 `unicode61` indexing across Latin, Cyrillic, and CJK."""
    plain = strip_protocol_tags(text or "", drop_protected_content=False)
    # Separate CJK/Kana/Hangul characters so single chars and phrases are searchable in unicode61
    spaced = _CJK_CHAR_RE.sub(r" \1 ", plain)
    return " ".join(spaced.split())


def _build_safe_fts_query(query_text: str, *, max_terms: int = 16) -> str:
    """Convert arbitrary academic text into a syntax-error-proof FTS5 OR query."""
    tokenized = fts_tokenize_text(query_text)
    raw_tokens = _TOKEN_RE.findall(tokenized)
    seen: set[str] = set()
    terms: list[str] = []
    # Prefer longer informative tokens first while preserving uniqueness
    ordered = sorted(raw_tokens, key=lambda t: (-len(t), t.casefold()))
    for tok in ordered:
        folded = tok.casefold()
        if folded in seen:
            continue
        # Skip single ASCII characters (noise) while keeping single CJK ideographs
        if len(tok) == 1 and ord(tok) < 0x0250:
            continue
        seen.add(folded)
        escaped = tok.replace('"', '""')
        terms.append(f'"{escaped}"')
        if len(terms) >= max_terms:
            break
    if not terms:
        return ""
    return f"source_fts : ({' OR '.join(terms)})"


def canonicalize_glossary_terms(
    terms: Sequence[tuple[str, str]] | Mapping[str, str] | None,
) -> list[list[str]]:
    """Return deterministic sorted [[source_norm, target_term], ...] pairs for hashing."""
    if not terms:
        return []
    pairs: dict[str, str] = {}
    items = terms.items() if isinstance(terms, Mapping) else terms
    for src, tgt in items:
        s = src.strip().casefold()
        t = tgt.strip()
        if s and t:
            pairs[s] = t
    return [[s, pairs[s]] for s in sorted(pairs.keys())]


class TranslationMemoryStore:
    """SQLite-backed Translation Memory with exact composite keys, FTS5 fuzzy match & healing."""

    def __init__(self, db: WorkbenchDB) -> None:
        self.db = db
        self.invalidated_count = 0

    @staticmethod
    def build_key_parts(
        *,
        endpoint: str,
        model: str,
        source_lang: str,
        target_lang: str,
        domain: str,
        generation_params: Mapping[str, Any] | None,
        context_summary: str,
        matched_glossary_terms: Sequence[tuple[str, str]] | Mapping[str, str] | None,
        prompt_version: str,
        source_text: str,
    ) -> dict[str, str]:
        """Compute composite SHA-256 cache key and component hashes covering all #22 dimensions."""
        norm_endpoint = endpoint.strip().rstrip("/").lower()
        norm_model = model.strip()
        norm_src = normalize_lang_code(source_lang, allow_auto=True)
        norm_tgt = normalize_lang_code(target_lang, allow_auto=False)
        norm_domain = (domain or "general").strip().lower()
        norm_prompt = prompt_version.strip()
        norm_context = " ".join((context_summary or "").split())

        params_hash = _sha256_json(dict(generation_params or {}))
        context_hash = _sha256_json(norm_context)
        glossary_hash = _sha256_json(canonicalize_glossary_terms(matched_glossary_terms))

        cache_key = _sha256_json(
            {
                "endpoint": norm_endpoint,
                "model": norm_model,
                "source_lang": norm_src,
                "target_lang": norm_tgt,
                "domain": norm_domain,
                "params_hash": params_hash,
                "context_hash": context_hash,
                "glossary_hash": glossary_hash,
                "prompt_version": norm_prompt,
                "source_text": source_text,
            }
        )
        return {
            "cache_key": cache_key,
            "endpoint": norm_endpoint,
            "model": norm_model,
            "source_lang": norm_src,
            "target_lang": norm_tgt,
            "domain": norm_domain,
            "params_hash": params_hash,
            "context_hash": context_hash,
            "glossary_hash": glossary_hash,
            "prompt_version": norm_prompt,
        }

    @classmethod
    def make_cache_key(
        cls,
        *,
        endpoint: str,
        model: str,
        source_lang: str,
        target_lang: str,
        domain: str,
        generation_params: Mapping[str, Any] | None,
        context_summary: str,
        matched_glossary_terms: Sequence[tuple[str, str]] | Mapping[str, str] | None,
        prompt_version: str,
        source_text: str,
    ) -> str:
        return cls.build_key_parts(
            endpoint=endpoint,
            model=model,
            source_lang=source_lang,
            target_lang=target_lang,
            domain=domain,
            generation_params=generation_params,
            context_summary=context_summary,
            matched_glossary_terms=matched_glossary_terms,
            prompt_version=prompt_version,
            source_text=source_text,
        )["cache_key"]

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> TMEntry:
        return TMEntry(
            cache_key=row["cache_key"],
            endpoint=row["endpoint"],
            model=row["model"],
            source_lang=row["source_lang"],
            target_lang=row["target_lang"],
            domain=row["domain"],
            params_hash=row["params_hash"],
            prompt_version=row["prompt_version"],
            context_hash=row["context_hash"],
            glossary_hash=row["glossary_hash"],
            source_text=row["source_text"],
            source_plain=row["source_plain"],
            target_text=row["target_text"],
            target_plain=row["target_plain"],
            quality_score=float(row["quality_score"]),
            hit_count=int(row["hit_count"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_used_at=row["last_used_at"],
        )

    def get_exact(
        self,
        cache_key: str,
        *,
        validator: Callable[[str], bool] | None = None,
        bump_hits: bool = True,
    ) -> TMEntry | None:
        """Look up an exact cache key; self-heal by deleting corrupt/invalid entries (#22)."""
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM translation_memory WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None

        entry = self._row_to_entry(row)
        is_valid = bool(entry.target_text and entry.target_text.strip())
        if is_valid and entry.target_text.strip() == entry.source_text.strip():
            is_valid = False
        if is_valid and validator is not None:
            is_valid = bool(validator(entry.target_text))

        if not is_valid:
            self.delete(cache_key)
            self.invalidated_count += 1
            return None

        if bump_hits:
            now = utc_now_iso()
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    UPDATE translation_memory
                    SET hit_count = hit_count + 1, last_used_at = ?
                    WHERE cache_key = ?
                    """,
                    (now, cache_key),
                )
            entry.hit_count += 1
            entry.last_used_at = now
        return entry

    def put(
        self,
        *,
        endpoint: str,
        model: str,
        source_lang: str,
        target_lang: str,
        domain: str,
        generation_params: Mapping[str, Any] | None,
        context_summary: str,
        matched_glossary_terms: Sequence[tuple[str, str]] | Mapping[str, str] | None,
        prompt_version: str,
        source_text: str,
        target_text: str,
        quality_score: float = 1.0,
        validator: Callable[[str], bool] | None = None,
    ) -> str | None:
        """Persist a validated translation; strictly refuses empty, fallback, or invalid outputs."""
        if not source_text or not source_text.strip():
            return None
        if not target_text or not target_text.strip():
            return None
        if source_text.strip() == target_text.strip():
            return None
        if validator is not None and not validator(target_text):
            return None

        parts = self.build_key_parts(
            endpoint=endpoint,
            model=model,
            source_lang=source_lang,
            target_lang=target_lang,
            domain=domain,
            generation_params=generation_params,
            context_summary=context_summary,
            matched_glossary_terms=matched_glossary_terms,
            prompt_version=prompt_version,
            source_text=source_text,
        )
        source_plain = strip_protocol_tags(source_text, drop_protected_content=False).strip()
        target_plain = strip_protocol_tags(target_text, drop_protected_content=False).strip()
        source_fts = fts_tokenize_text(source_plain)
        target_fts = fts_tokenize_text(target_plain)
        now = utc_now_iso()

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO translation_memory (
                    cache_key, endpoint, model, source_lang, target_lang, domain,
                    params_hash, prompt_version, context_hash, glossary_hash,
                    source_text, source_plain, source_fts,
                    target_text, target_plain, target_fts,
                    quality_score, hit_count, created_at, updated_at, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    target_text = excluded.target_text,
                    target_plain = excluded.target_plain,
                    target_fts = excluded.target_fts,
                    quality_score = excluded.quality_score,
                    updated_at = excluded.updated_at,
                    last_used_at = excluded.last_used_at
                """,
                (
                    parts["cache_key"],
                    parts["endpoint"],
                    parts["model"],
                    parts["source_lang"],
                    parts["target_lang"],
                    parts["domain"],
                    parts["params_hash"],
                    parts["prompt_version"],
                    parts["context_hash"],
                    parts["glossary_hash"],
                    source_text,
                    source_plain,
                    source_fts,
                    target_text,
                    target_plain,
                    target_fts,
                    float(quality_score),
                    now,
                    now,
                    now,
                ),
            )
        return parts["cache_key"]

    def delete(self, cache_key: str) -> bool:
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM translation_memory WHERE cache_key = ?",
                (cache_key,),
            )
            return cur.rowcount > 0

    def count(self) -> int:
        with self.db.read() as conn:
            row = conn.execute("SELECT COUNT(*) FROM translation_memory").fetchone()
            return int(row[0]) if row else 0

    def search_fuzzy(
        self,
        query_text: str,
        *,
        target_lang: str,
        source_lang: str = "auto",
        domain: str | None = None,
        min_similarity: float = 0.5,
        limit: int = 5,
        candidate_pool: int = 40,
    ) -> list[TMFuzzyMatch]:
        """Search similar prior translations using FTS5 BM25 + sequence similarity reranking."""
        fts_query = _build_safe_fts_query(query_text)
        if not fts_query:
            return []

        norm_tgt = normalize_lang_code(target_lang, allow_auto=False)
        norm_src = normalize_lang_code(source_lang, allow_auto=True)
        query_plain = strip_protocol_tags(query_text, drop_protected_content=False).strip()
        if not query_plain:
            return []

        where_clauses = ["translation_memory_fts MATCH ?", "tm.target_lang = ?"]
        params: list[Any] = [fts_query, norm_tgt]
        if norm_src != "auto":
            where_clauses.append("tm.source_lang = ?")
            params.append(norm_src)
        if domain:
            where_clauses.append("tm.domain = ?")
            params.append(domain.strip().lower())

        sql = f"""
            SELECT tm.*, bm25(translation_memory_fts) AS rank
            FROM translation_memory_fts
            JOIN translation_memory AS tm ON tm.id = translation_memory_fts.rowid
            WHERE {' AND '.join(where_clauses)}
            ORDER BY rank
            LIMIT ?
        """
        params.append(max(limit, candidate_pool))

        with self.db.read() as conn:
            rows = conn.execute(sql, params).fetchall()

        q_fold = query_plain.casefold()
        q_tokens = set(_TOKEN_RE.findall(fts_tokenize_text(q_fold)))
        matches: list[TMFuzzyMatch] = []
        for row in rows:
            entry = self._row_to_entry(row)
            cand_fold = entry.source_plain.casefold()
            seq_ratio = SequenceMatcher(None, q_fold, cand_fold).ratio()
            c_tokens = set(_TOKEN_RE.findall(fts_tokenize_text(cand_fold)))
            if q_tokens and c_tokens:
                jaccard = len(q_tokens & c_tokens) / len(q_tokens | c_tokens)
                similarity = max(seq_ratio, 0.5 * seq_ratio + 0.5 * jaccard)
            else:
                similarity = seq_ratio
            similarity = min(1.0, max(0.0, similarity))
            if similarity >= min_similarity:
                matches.append(
                    TMFuzzyMatch(
                        entry=entry,
                        similarity=round(similarity, 4),
                        bm25_rank=float(row["rank"]),
                    )
                )

        matches.sort(key=lambda m: (-m.similarity, m.bm25_rank))
        return matches[:limit]
