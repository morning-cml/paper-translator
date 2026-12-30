"""Tests for SQLite WAL + FTS5 storage: TM, Glossary, Overrides, Jobs, and Token Ledger."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from app.config import BUILTIN_CS_GLOSSARY_CSV, DEFAULT_LEGACY_GLOSSARY_CSV
from app.db import (
    GlossaryStore,
    JobQueueStore,
    JobStage,
    JobStatus,
    TokenLedgerStore,
    TranslationMemoryStore,
    UserOverrideStore,
    WorkbenchDB,
    calculate_cost,
)
from app.ir import InlineSpan, TextStyle


def test_sqlite_wal_mode_fts5_and_transaction_rollback(tmp_path: Path) -> None:
    db_path = tmp_path / "workbench.db"
    with WorkbenchDB(db_path) as db:
        assert db.journal_mode == "wal"
        assert db.fts5_enabled is True

        # Outer transaction rollback leaves zero partial state
        with pytest.raises(RuntimeError), db.transaction() as conn:
            conn.execute(
                "INSERT INTO app_config (key, value_json, updated_at) VALUES (?, ?, ?)",
                ("k1", '"v1"', "2026-01-01T00:00:00+00:00"),
            )
            raise RuntimeError("boom")
        assert db.load_config_dict() == {}

        # Nested savepoint rollback preserves outer transaction work
        with db.transaction() as conn:
            conn.execute(
                "INSERT INTO app_config (key, value_json, updated_at) VALUES (?, ?, ?)",
                ("outer", '"ok"', "2026-01-01T00:00:00+00:00"),
            )
            with pytest.raises(ValueError), db.transaction() as inner_conn:
                inner_conn.execute(
                    "INSERT INTO app_config (key, value_json, updated_at) VALUES (?, ?, ?)",
                    ("inner", '"bad"', "2026-01-01T00:00:00+00:00"),
                )
                raise ValueError("rollback inner")
        loaded = db.load_config_dict()
        assert loaded == {"outer": "ok"}


def test_tm_composite_cache_key_covers_all_required_dimensions() -> None:
    """V1 regression #22: every semantic & generation dimension affects the cache key."""
    base_kwargs = dict(
        endpoint="https://api.deepseek.com",
        model="deepseek-chat",
        source_lang="en",
        target_lang="zh",
        domain="computer_science",
        generation_params={"temperature": 0.2, "thinking": False, "style": "academic"},
        context_summary="Title: Neural Attention\nSection: 1 Intro",
        matched_glossary_terms=[("neural network", "神经网络"), ("attention", "注意力")],
        prompt_version="v2.1",
        source_text='We study <i id="1">attention</i>.',
    )
    base_key = TranslationMemoryStore.make_cache_key(**base_kwargs)

    # Same semantics with reordered glossary terms & trailing slash -> IDENTICAL key
    same_key = TranslationMemoryStore.make_cache_key(
        **{
            **base_kwargs,
            "endpoint": "HTTPS://API.DEEPSEEK.COM/",
            "matched_glossary_terms": [("Attention", "注意力"), ("Neural Network", "神经网络")],
        }
    )
    assert same_key == base_key

    # Mutating ANY single dimension MUST produce a different cache key
    mutations = [
        {"endpoint": "https://api.openai.com/v1"},
        {"model": "gpt-4o-mini"},
        {"source_lang": "de"},
        {"target_lang": "ja"},
        {"domain": "biomedicine"},
        {"generation_params": {"temperature": 0.7, "thinking": False, "style": "academic"}},
        {"generation_params": {"temperature": 0.2, "thinking": True, "style": "academic"}},
        {"generation_params": {"temperature": 0.2, "thinking": False, "style": "concise"}},
        {"context_summary": "Title: Different Paper"},
        {"matched_glossary_terms": [("neural network", "人工神经网络")]},
        {"prompt_version": "v2.2"},
        {"source_text": 'We evaluate <i id="1">attention</i>.'},
    ]
    for patch in mutations:
        mutated_key = TranslationMemoryStore.make_cache_key(**{**base_kwargs, **patch})
        assert mutated_key != base_key, f"Cache key failed to change for {patch!r}"


def test_tm_refuses_failed_fallback_and_self_heals_corrupt_entries(tmp_path: Path) -> None:
    """V1 regression #22: never store failed/fallback results; auto-delete corrupt cache hits."""
    with WorkbenchDB(tmp_path / "tm.db") as db:
        tm = TranslationMemoryStore(db)
        common = dict(
            endpoint="https://api.deepseek.com",
            model="deepseek-chat",
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
            generation_params={"temperature": 0.2, "thinking": False, "style": "academic"},
            context_summary="Paper A",
            matched_glossary_terms=[("neural network", "神经网络")],
            prompt_version="v2.1",
            source_text='We train a <i id="1">neural network</i>.',
        )

        # Refuses empty, unchanged fallback, and validator-failing translations
        assert tm.put(**common, target_text="") is None
        assert tm.put(**common, target_text="   ") is None
        assert tm.put(**common, target_text=common["source_text"]) is None
        assert tm.put(**common, target_text="bad", validator=lambda _: False) is None
        assert tm.count() == 0

        # Valid translation persists and increments hit_count
        key = tm.put(**common, target_text='我们训练了一个<i id="1">神经网络</i>。')
        assert key is not None
        assert tm.count() == 1
        hit = tm.get_exact(key, validator=lambda t: '<i id="1">' in t and "</i>" in t)
        assert hit is not None
        assert hit.hit_count == 1

        # Simulate on-disk corruption (dropped closing tag) -> self-healing auto-deletes row
        with db.transaction() as conn:
            conn.execute(
                "UPDATE translation_memory SET target_text = ? WHERE cache_key = ?",
                ("我们训练了一个<i id=\"1\">神经网络。", key),
            )
        corrupt_hit = tm.get_exact(key, validator=lambda t: '<i id="1">' in t and "</i>" in t)
        assert corrupt_hit is None
        assert tm.invalidated_count == 1
        assert tm.count() == 0


def test_tm_fts5_fuzzy_search_latin_cjk_and_special_syntax(tmp_path: Path) -> None:
    with WorkbenchDB(tmp_path / "fts.db") as db:
        tm = TranslationMemoryStore(db)
        common = dict(
            endpoint="https://api.deepseek.com",
            model="deepseek-chat",
            domain="computer_science",
            generation_params={"temperature": 0.2},
            context_summary="ctx",
            matched_glossary_terms=[],
            prompt_version="v2.1",
        )
        tm.put(
            **common,
            source_lang="en",
            target_lang="zh",
            source_text="We evaluate multi-head self-attention mechanisms on long sequences.",
            target_text="我们在长序列上评估了多头自注意力机制。",
        )
        tm.put(
            **common,
            source_lang="en",
            target_lang="fr",
            source_text="We evaluate multi-head self-attention mechanisms on long sequences.",
            target_text="Nous évaluons les mécanismes d'auto-attention multi-têtes.",
        )
        tm.put(
            **common,
            source_lang="zh",
            target_lang="ja",
            source_text="基于深度学习的医学图像分割方法显著提升了准确率。",
            target_text="深層学習に基づく医用画像セグメンテーション手法は精度を大幅に向上させた。",
        )

        # Latin fuzzy match strictly filtered to target_lang='zh'
        zh_matches = tm.search_fuzzy(
            "We evaluate multi-head self-attention on very long sequences (p < 0.05) NOT OR AND!",
            source_lang="en",
            target_lang="zh",
            min_similarity=0.5,
        )
        assert len(zh_matches) == 1
        assert zh_matches[0].entry.target_lang == "zh"
        assert zh_matches[0].similarity >= 0.65

        # CJK fuzzy match works via CJK-aware FTS5 tokenization
        ja_matches = tm.search_fuzzy(
            "基于深度学习的医学图像分割方法大幅提升了准确率",
            source_lang="zh",
            target_lang="ja",
            min_similarity=0.5,
        )
        assert len(ja_matches) == 1
        assert ja_matches[0].entry.target_lang == "ja"

        # Punctuation / FTS5 operators never trigger OperationalError
        assert (
            tm.search_fuzzy(
                '*** "quoted" (a:b) NEAR/3 NOT AND OR ^+-',
                source_lang="en",
                target_lang="zh",
            )
            == []
        )

        # FTS5 MATCH is strictly scoped to `source_fts` (target-only words do not match)
        assert (
            tm.search_fuzzy(
                "多头自注意力机制",
                source_lang="en",
                target_lang="zh",
                min_similarity=0.0,
            )
            == []
        )


def test_glossary_strict_direction_filtering_and_legacy_csv_readonly_import(tmp_path: Path) -> None:
    """V1 regression #18 + read-only legacy cs_terms.csv import deduplicating `throughput`."""
    assert DEFAULT_LEGACY_GLOSSARY_CSV.is_file(), (
        f"Expected legacy read-only CSV at {DEFAULT_LEGACY_GLOSSARY_CSV}"
    )
    stat_before = DEFAULT_LEGACY_GLOSSARY_CSV.stat()

    with WorkbenchDB(tmp_path / "glossary.db") as db:
        store = GlossaryStore(db)
        report = store.import_csv_readonly(
            DEFAULT_LEGACY_GLOSSARY_CSV,
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
        )
        is_builtin_seed = (
            DEFAULT_LEGACY_GLOSSARY_CSV.resolve() == BUILTIN_CS_GLOSSARY_CSV.resolve()
        )
        if is_builtin_seed:
            assert report.total_rows == 183
            assert report.unique_terms == 183
            assert report.inserted == 183
            assert report.skipped_duplicates == 0
        else:
            assert report.total_rows == 184
            assert report.unique_terms == 183
            assert report.inserted == 183
            assert report.skipped_duplicates == 1  # duplicate `throughput` deduplicated

        # Legacy/seed CSV was strictly read-only (unchanged mtime and size)
        stat_after = DEFAULT_LEGACY_GLOSSARY_CSV.stat()
        assert stat_before.st_mtime_ns == stat_after.st_mtime_ns
        assert stat_before.st_size == stat_after.st_size

        # Always verify duplicate-row deduplication even when legacy v1 repo is absent
        dup_csv = tmp_path / "dup_throughput.csv"
        dup_csv.write_text(
            "en,zh,note\nthroughput,吞吐量,first\nthroughput,吞吐率,dup\nlatency,延迟,\n",
            encoding="utf-8",
        )
        with WorkbenchDB(tmp_path / "dup_check.db") as dup_db:
            dup_rep = GlossaryStore(dup_db).import_csv_readonly(
                dup_csv,
                source_lang="en",
                target_lang="zh",
                domain="computer_science",
            )
            assert dup_rep.total_rows == 3
            assert dup_rep.unique_terms == 2
            assert dup_rep.inserted == 2
            assert dup_rep.skipped_duplicates == 1

        # Direction isolation #18: en->zh terms MUST NOT leak into other language pairs
        for bad_src, bad_tgt in (
            ("en", "fr"),
            ("en", "de"),
            ("en", "ja"),
            ("en", "ko"),
            ("zh", "en"),
        ):
            matcher_other = store.build_matcher(
                source_lang=bad_src,
                target_lang=bad_tgt,
                domain="computer_science",
            )
            assert len(matcher_other) == 0
            assert matcher_other.prompt_block(["We train a convolutional neural network."]) == ""

        # Longest-first + word-boundary matching for en->zh
        matcher_zh = store.build_matcher(
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
        )
        hits = matcher_zh.relevant_terms(
            "We trained a convolutional neural network with high throughput on indexed items."
        )
        matched_map = {s.lower(): t for s, t in hits}
        assert matched_map["convolutional neural network"] == "卷积神经网络"
        assert matched_map["throughput"] == "吞吐量"
        # Word boundary prevents 'index' from matching 'indexed'
        assert "index" not in matched_map

        # User-locked glossary override survives CSV re-import and auto-extraction
        store.upsert_entry(
            source_term="throughput",
            target_term="处理吞吐率",
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
            scope="domain",
            user_locked=True,
        )
        report2 = store.import_csv_readonly(
            DEFAULT_LEGACY_GLOSSARY_CSV,
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
        )
        assert report2.skipped_locked == 1
        matcher_zh2 = store.build_matcher(
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
        )
        assert dict(matcher_zh2.relevant_terms("throughput"))["throughput"] == "处理吞吐率"


def test_user_overrides_jobs_checkpoints_and_token_ledger(tmp_path: Path) -> None:
    with WorkbenchDB(tmp_path / "ops.db") as db:
        # 1. User overrides with rich InlineSpans
        overrides = UserOverrideStore(db)
        span = InlineSpan(span_id="s1", text="人工锁定译文", style=TextStyle(bold=True))
        saved = overrides.set_override(
            doc_id="doc-1",
            block_id="b1",
            target_lang="zh",
            translated_tagged_text='<b id="1">人工锁定译文</b>',
            translated_spans=[span],
            user_locked=True,
            note="Reviewer verified",
        )
        assert saved.user_locked is True
        fetched = overrides.get_override("doc-1", "b1", "zh")
        assert fetched is not None
        assert fetched.translated_spans is not None
        assert fetched.translated_spans[0].style.bold is True
        assert overrides.unlock_override("doc-1", "b1", "zh") is True
        assert overrides.get_override("doc-1", "b1", "zh").user_locked is False

        # 2. Job queue + FIFO claim + checkpoints + redacted config
        jobs = JobQueueStore(db)
        j1 = jobs.create_job(
            doc_id="doc-1",
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
            config_snapshot={"api_key": "sk-must-redact", "model": "deepseek-chat"},
        )
        j2 = jobs.create_job(doc_id="doc-2", source_lang="zh", target_lang="ja")
        assert j1.config_snapshot["api_key"] == "***REDACTED***"

        claimed = jobs.claim_next_queued()
        assert claimed is not None
        assert claimed.job_id == j1.job_id
        assert claimed.status == JobStatus.RUNNING

        jobs.save_checkpoint(j1.job_id, "stage1_profile", {"discipline": "computer_science"})
        jobs.save_checkpoint(j1.job_id, "stage2_glossary", {"approved": False})
        cp = jobs.get_checkpoint(j1.job_id, "stage1_profile")
        assert cp is not None and cp.payload["discipline"] == "computer_science"

        jobs.update_job(
            j1.job_id,
            status=JobStatus.COMPLETED,
            current_stage=JobStage.DONE,
            total_blocks=10,
            completed_blocks=10,
        )
        assert jobs.get_job(j1.job_id).finished_at is not None
        assert jobs.delete_job(j1.job_id) is True
        # Cascade deletes checkpoints
        assert jobs.list_checkpoints(j1.job_id) == []
        assert jobs.claim_next_queued().job_id == j2.job_id

        # 3. Token & cost ledger
        ledger = TokenLedgerStore(db)
        ledger.record(
            job_id=j2.job_id,
            doc_id="doc-2",
            stage="glossary",
            model="deepseek-chat",
            prompt_tokens=1000,
            completion_tokens=200,
            price_per_million_input=0.5,
            price_per_million_output=1.5,
        )
        ledger.record(
            job_id=j2.job_id,
            doc_id="doc-2",
            stage="translate",
            model="deepseek-chat",
            prompt_tokens=2000,
            completion_tokens=1000,
            cached_tokens=500,
            price_per_million_input=0.5,
            price_per_million_output=1.5,
        )
        summary = ledger.summarize(job_id=j2.job_id)
        assert summary.calls == 2
        assert summary.prompt_tokens == 3000
        assert summary.completion_tokens == 1200
        assert summary.total_tokens == 4200
        assert summary.cached_tokens == 500
        expected_cost = calculate_cost(
            prompt_tokens=3000,
            completion_tokens=1200,
            price_per_million_input=0.5,
            price_per_million_output=1.5,
        )
        assert summary.total_cost == pytest.approx(expected_cost, abs=1e-8)
        assert set(summary.by_stage.keys()) == {"glossary", "translate"}
        assert "deepseek-chat" in summary.by_model

        # Resuming a FAILED job back to RUNNING clears stale finished_at
        jobs.update_job(j2.job_id, status=JobStatus.FAILED, error_message="temporary")
        assert jobs.get_job(j2.job_id).finished_at is not None
        restarted = jobs.update_job(j2.job_id, status=JobStatus.RUNNING, error_message="")
        assert restarted.status == JobStatus.RUNNING
        assert restarted.finished_at is None


def test_glossary_cyrillic_and_accented_latin_word_boundaries() -> None:
    with WorkbenchDB(":memory:") as db:
        gs = GlossaryStore(db)
        gs.upsert_entry(
            source_term="метод",
            target_term="method",
            source_lang="ru",
            target_lang="en",
        )
        gs.upsert_entry(
            source_term="école",
            target_term="school",
            source_lang="fr",
            target_lang="en",
        )
        ru_matcher = gs.build_matcher(source_lang="ru", target_lang="en")
        assert ru_matcher.relevant_terms("методика анализа") == []
        assert ru_matcher.relevant_terms("новый метод анализа") == [("метод", "method")]

        fr_matcher = gs.build_matcher(source_lang="fr", target_lang="en")
        assert fr_matcher.relevant_terms("médecole moderne") == []
        assert fr_matcher.relevant_terms("une école moderne") == [("école", "school")]


def test_multiprocess_sqlite_wal_concurrent_writes(tmp_path: Path) -> None:
    """Real multi-process write contention against a shared file-backed WAL workbench.db."""
    db_path = tmp_path / "shared_wal.db"
    worker_code = (
        "import sys; "
        "from app.db import WorkbenchDB, TranslationMemoryStore; "
        "db = WorkbenchDB(sys.argv[1]); "
        "tm = TranslationMemoryStore(db); "
        "wid = sys.argv[2]; "
        "[tm.put(endpoint='https://api.deepseek.com', model='deepseek-chat', "
        "source_lang='en', target_lang='zh', domain='cs', generation_params={}, "
        "context_summary='', matched_glossary_terms=[], prompt_version='v2.1', "
        "source_text=f'Concurrent source sentence {wid}-{i}.', "
        "target_text=f'并发译文句子{wid}-{i}。') for i in range(20)]; "
        "db.close()"
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_code, str(db_path), str(w)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for w in range(4)
    ]
    for proc in procs:
        rc = proc.wait(timeout=30)
        stderr = proc.stderr.read() if proc.stderr else ""
        assert rc == 0, f"Worker failed with rc={rc}: {stderr}"

    with WorkbenchDB(db_path) as db:
        assert db.journal_mode == "wal"
        assert TranslationMemoryStore(db).count() == 80


def test_wal_pragma_retry_recovers_from_transient_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cold-start PRAGMA journal_mode = WAL retries transient SQLite lock errors."""
    import sqlite3

    from app.db import database as db_mod

    attempts = {"wal": 0}
    orig_retry = db_mod._retry_on_sqlite_lock

    def _fast_retry(fn, *, max_retries=8, base_delay=0.02):
        return orig_retry(fn, max_retries=max_retries, base_delay=0.001)

    monkeypatch.setattr(db_mod, "_retry_on_sqlite_lock", _fast_retry)

    real_connect = sqlite3.connect

    class _FlakyWALConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def execute(self, sql: str, *args, **kwargs):
            if "journal_mode = WAL" in sql and attempts["wal"] < 2:
                attempts["wal"] += 1
                raise sqlite3.OperationalError("database is locked")
            return self._inner.execute(sql, *args, **kwargs)

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def __setattr__(self, name: str, value) -> None:
            if name == "_inner":
                super().__setattr__(name, value)
            else:
                setattr(self._inner, name, value)

    monkeypatch.setattr(
        db_mod.sqlite3,
        "connect",
        lambda *a, **kw: _FlakyWALConn(real_connect(*a, **kw)),
    )

    db_path = tmp_path / "flaky_wal.db"
    with WorkbenchDB(db_path) as db:
        assert attempts["wal"] == 2
        assert db.journal_mode == "wal"
        assert db.fts5_enabled is True


def test_calculate_cost_and_ledger_account_for_deepseek_cache_hits() -> None:
    """Verify DeepSeek Flash cached vs uncached input pricing in CNY (off-peak & peak)."""
    off_peak_cost = calculate_cost(
        prompt_tokens=1_000_000,
        completion_tokens=500_000,
        cached_tokens=400_000,
        price_per_million_input=1.0,
        price_per_million_output=4.0,
        price_per_million_cached_input=0.02,
    )
    assert off_peak_cost == pytest.approx(2.608, abs=1e-8)

    peak_cost = calculate_cost(
        prompt_tokens=1_000_000,
        completion_tokens=500_000,
        cached_tokens=400_000,
        price_per_million_input=2.0,
        price_per_million_output=8.0,
        price_per_million_cached_input=0.04,
    )
    assert peak_cost == pytest.approx(5.216, abs=1e-8)

    # Defensive clamp when cached_tokens > prompt_tokens
    clamped_cost = calculate_cost(
        prompt_tokens=100_000,
        completion_tokens=0,
        cached_tokens=200_000,
        price_per_million_input=2.0,
        price_per_million_output=8.0,
        price_per_million_cached_input=0.04,
    )
    assert clamped_cost == pytest.approx(0.004, abs=1e-8)

    with WorkbenchDB(":memory:") as db:
        ledger = TokenLedgerStore(db)
        entry = ledger.record(
            job_id="j_ds",
            stage="translate",
            provider="deepseek",
            model="deepseek-flash",
            prompt_tokens=1_000_000,
            completion_tokens=500_000,
            cached_tokens=400_000,
            price_per_million_input=1.0,
            price_per_million_output=4.0,
            price_per_million_cached_input=0.02,
            currency="CNY",
        )
        assert entry.currency == "CNY"
        assert entry.cost_usd == pytest.approx(2.608, abs=1e-8)
        summary = ledger.summarize(job_id="j_ds")
        assert summary.currency == "CNY"
        assert summary.cached_tokens == 400_000
        assert summary.total_cost == pytest.approx(2.608, abs=1e-8)
