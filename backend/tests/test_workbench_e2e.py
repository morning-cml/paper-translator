"""End-to-end integration tests for the M4 PaperTranslator v2 Workbench backend & launcher.

Covers:
1. Track B Multi-Page PDF full interactive lifecycle:
   - Upload 3-page PDF with cross-page link & TOC -> pause for glossary review -> inspect &
     lock custom glossary term -> approve & resume -> complete translation -> inspect blocks
   - Manual edit & lock (`user_locked=True`) on page 1 -> FAST SINGLE-PAGE PARTIAL PDF
     WRITEBACK (`pages_rerendered == [1]`), asserting edited Chinese text appears on page 1,
     untouched pages 0 & 2 remain intact, cross-page GOTO link & TOC remain valid, and
     bilingual PDF reflects the edit
   - One-click retranslate on page 2 with custom model & instruction -> asserts custom model
     invoked, token ledger recorded, and partial writeback updated page 2 only
   - Atomic artifact export (`POST /api/jobs/{id}/export`)
2. Track A LaTeX / arXiv upload & compilation:
   - Mocked arXiv tar.gz fetch via `POST /api/jobs/arxiv` -> compiles with TeX Live 2026 ->
     SyncTeX endpoint returns block locations -> edit block & recompile cleanly
3. Track C Markdown upload + Glossary CSV import/export + legacy cs_terms.csv import +
   SQLite FTS5 TM search + Pause/Cancel immediate interruption + SSE streaming + live
   loopback `LocalServerRunner` HTTP smoke test.
"""

from __future__ import annotations

import asyncio
import io
import tarfile
import time
import unicodedata
from pathlib import Path

import httpx
import pymupdf
import pytest

from app.brain.client import MockLLMClient
from app.config import BUILTIN_CS_GLOSSARY_CSV, DEFAULT_LEGACY_GLOSSARY_CSV
from app.db.ledger import TokenLedgerStore
from app.main import create_app
from desktop.launcher import LocalServerRunner

TEST_PORT = 8765
TEST_TOKEN = "e2e-workbench-token-0123456789abcdef"
BASE_URL = f"http://127.0.0.1:{TEST_PORT}"
AUTH_HEADERS = {"X-Workbench-Token": TEST_TOKEN}


def _make_three_page_academic_pdf(path: Path) -> Path:
    """Create a 3-page synthetic academic PDF with cross-page GOTO link and TOC bookmarks."""
    doc = pymupdf.open()

    p0 = doc.new_page(width=595, height=842)
    p0.insert_text(
        (72, 90),
        "1. Introduction to Productive Failure",
        fontsize=14,
        fontname="helv",
    )
    p0.insert_text(
        (72, 130),
        "We investigate productive failure in classroom experiments across 120 students.",
        fontsize=11,
        fontname="helv",
    )
    p0.insert_text(
        (72, 170),
        "See Section 2 on the next page for methodology details.",
        fontsize=11,
        fontname="helv",
    )

    p1 = doc.new_page(width=595, height=842)
    p1.insert_text(
        (72, 90),
        "2. Experimental Methodology",
        fontsize=14,
        fontname="helv",
    )
    p1.insert_text(
        (72, 135),
        "Participants solved structured algebra problems before receiving direct instruction.",
        fontsize=11,
        fontname="helv",
    )

    p2 = doc.new_page(width=595, height=842)
    p2.insert_text(
        (72, 90),
        "3. Discussion and Conclusion",
        fontsize=14,
        fontname="helv",
    )
    p2.insert_text(
        (72, 135),
        "Our quantitative evaluation demonstrates 24.5 percent higher conceptual transfer.",
        fontsize=11,
        fontname="helv",
    )

    # Cross-page internal GOTO link from page 0 -> page 1 + TOC bookmarks
    # Re-index doc[0] after creating all pages (PyMuPDF invalidates earlier Page refs)
    doc[0].insert_link(
        {
            "kind": pymupdf.LINK_GOTO,
            "from": pymupdf.Rect(72, 158, 220, 176),
            "page": 1,
            "to": pymupdf.Point(72, 90),
        }
    )
    doc.set_toc(
        [
            [1, "1. Introduction", 1],
            [1, "2. Methodology", 2],
            [1, "3. Conclusion", 3],
        ]
    )
    doc.save(str(path))
    doc.close()
    return path


async def _wait_for_job_status(
    client: httpx.AsyncClient,
    job_id: str,
    target_statuses: set[str],
    *,
    timeout: float = 45.0,
) -> dict:
    deadline = time.monotonic() + timeout
    last_job: dict = {}
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/jobs/{job_id}", headers=AUTH_HEADERS)
        assert resp.status_code == 200
        last_job = resp.json()["job"]
        if last_job["status"] in target_statuses:
            return last_job
        if last_job["status"] == "failed" and "failed" not in target_statuses:
            raise AssertionError(
                f"Job {job_id} unexpectedly failed: {last_job.get('error_message')}"
            )
        await asyncio.sleep(0.08)
    raise TimeoutError(
        f"Job {job_id} stayed at {last_job.get('status')!r}, expected {target_statuses!r}"
    )


@pytest.mark.asyncio
async def test_e2e_pdf_glossary_review_partial_writeback_retranslate_export(
    tmp_path: Path,
) -> None:
    pdf_path = _make_three_page_academic_pdf(tmp_path / "sample_paper.pdf")
    recorded_calls: list[dict] = []

    def _factory(cfg, db):
        ledger = TokenLedgerStore(db)

        def _handler(messages, stage):
            recorded_calls.append({"stage": stage, "model": cfg.model, "messages": list(messages)})
            user_text = messages[-1]["content"]
            if stage == "glossary":
                return "[[1]] 生产性失败"
            if stage == "retranslate":
                if "保留专业术语" in user_text:
                    return "定量评估表明概念迁移提升了 24.5%（自定义模型精译）。"
                return "重译后的学术段落内容。"
            # Deterministic stage 3 batch translation with distinct page signatures
            helper = MockLLMClient(model=cfg.model, target_lang=cfg.target_lang)
            return helper._translate_batch_fallback(user_text, cfg.target_lang) if hasattr(
                helper, "_translate_batch_fallback"
            ) else _mock_stage3_response(user_text)

        return MockLLMClient(
            model=cfg.model or "mock-v2",
            target_lang=cfg.target_lang,
            ledger=ledger,
            handler=_handler,
        )

    def _mock_stage3_response(user_text: str) -> str:
        import re

        segment_part = (
            user_text.split("Segments to translate:", 1)[1]
            if "Segments to translate:" in user_text
            else user_text
        )
        items = re.findall(
            r"\[\[(\d+)\]\]\s*(.*?)"
            r"(?=\n+(?:\[Section:|\[Prev context:|\[Next context:|\[\[\d+\]\])|\Z)",
            segment_part,
            re.DOTALL,
        )
        out_lines = []
        for idx_s, seg in items:
            s_low = seg.lower()
            if "introduction" in s_low:
                out_lines.append(f"[[{idx_s}]] 1. 生产性失败引言")
            elif "120 students" in s_low:
                out_lines.append(f"[[{idx_s}]] 我们在 120 名学生中研究了生产性失败精译的课堂效果。")
            elif "methodology details" in s_low:
                out_lines.append(f"[[{idx_s}]] 详见下一页第 2 节的方法说明。")
            elif "experimental methodology" in s_low:
                out_lines.append(f"[[{idx_s}]] 2. 实验方法设计")
            elif "algebra problems" in s_low:
                out_lines.append(f"[[{idx_s}]] 参与者在直接讲授前先解决结构化代数问题。")
            elif "discussion" in s_low:
                out_lines.append(f"[[{idx_s}]] 3. 讨论与结论")
            elif "24.5" in s_low:
                out_lines.append(f"[[{idx_s}]] 我们的定量评估显示概念迁移提高了 24.5%。")
            else:
                out_lines.append(f"[[{idx_s}]] 本段展示了核心学术研究结论。")
        return "\n".join(out_lines)

    app = create_app(
        data_dir=tmp_path / "data",
        frontend_dist_dir=None,
        auth_token=TEST_TOKEN,
        port=TEST_PORT,
        llm_client_factory=_factory,
        start_worker=True,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        # 1. Upload 3-page PDF with pause_for_glossary_review=true (explicit mock provider)
        r_up = await client.post(
            "/api/jobs/upload",
            files={"file": ("sample_paper.pdf", pdf_path.read_bytes(), "application/pdf")},
            data={
                "source_lang": "en",
                "target_lang": "zh",
                "pause_for_glossary_review": "true",
                "enable_yolo": "false",
                "enable_ocr": "false",
                "bilingual_layout": "side_by_side",
                "provider": "mock",
            },
            headers=AUTH_HEADERS,
        )
        assert r_up.status_code == 201, r_up.text
        job_id = r_up.json()["job"]["job_id"]

        # 2. Wait for glossary review pause
        paused_job = await _wait_for_job_status(client, job_id, {"awaiting_glossary_review"})
        doc_id = paused_job["doc_id"]
        assert doc_id and not doc_id.startswith("pending_")

        # 3. Inspect glossary, add & lock a custom term, then approve & resume
        r_add_term = await client.post(
            "/api/glossary",
            json={
                "source_term": "productive failure",
                "target_term": "生产性失败精译",
                "source_lang": "en",
                "target_lang": "zh",
                "domain": "general",
                "scope": "document",
                "doc_id": doc_id,
                "user_locked": True,
            },
            headers=AUTH_HEADERS,
        )
        assert r_add_term.status_code == 201

        r_approve = await client.post(
            f"/api/jobs/{job_id}/glossary/approve",
            headers=AUTH_HEADERS,
        )
        assert r_approve.status_code == 200

        done_job = await _wait_for_job_status(client, job_id, {"completed"})
        assert done_job["artifacts"]["original_pdf"]["available"] is True
        assert done_job["artifacts"]["translated_pdf"]["available"] is True
        assert done_job["artifacts"]["bilingual_pdf"]["available"] is True
        assert done_job["artifacts"]["bilingual_html"]["available"] is True
        v_initial = done_job["artifact_version"]

        # 4. Inspect blocks across all 3 pages
        r_blks = await client.get(f"/api/jobs/{job_id}/blocks", headers=AUTH_HEADERS)
        assert r_blks.status_code == 200
        blks_data = r_blks.json()
        assert len(blks_data["pages"]) == 3
        blocks = blks_data["blocks"]
        assert len(blocks) >= 3

        # Verify glossary match shows up on page 0 block mentioning productive failure
        pf_blocks = [b for b in blocks if "productive failure" in b["source_text"].lower()]
        assert pf_blocks
        assert any(
            g["target_term"] == "生产性失败精译"
            for b in pf_blocks
            for g in b["matched_glossary"]
        )

        # Pick a translatable block strictly on page 1 (middle page)
        p1_block = next(
            b
            for b in blocks
            if b["page_indices"] == [1]
            and b["translatable"]
            and "algebra" in b["source_text"].lower()
        )
        p2_block = next(
            b
            for b in blocks
            if b["page_indices"] == [2]
            and b["translatable"]
            and "24.5" in b["source_text"]
        )

        # 5. Manual edit & lock on page 1 -> FAST SINGLE-PAGE PARTIAL PDF WRITEBACK
        unique_edit = "人工精修唯一验证段落九八七"
        r_edit = await client.patch(
            f"/api/jobs/{job_id}/blocks/{p1_block['block_id']}",
            json={
                "translated_text": unique_edit,
                "is_tagged": False,
                "user_locked": True,
                "note": "Manual terminology polish",
                "rerender": True,
            },
            headers=AUTH_HEADERS,
        )
        assert r_edit.status_code == 200, r_edit.text
        edit_res = r_edit.json()
        assert edit_res["block"]["user_locked"] is True
        assert edit_res["block"]["translated_text"] == unique_edit
        assert edit_res["writeback"]["pages_rerendered"] == [1]
        assert edit_res["writeback"]["artifact_version"] == v_initial + 1

        # Verify translated PDF content directly: page 1 has edited text, pages 0 & 2 intact,
        # cross-page GOTO link & TOC preserved!
        r_pdf = await client.get(
            f"/api/jobs/{job_id}/files/translated_pdf",
            headers=AUTH_HEADERS,
        )
        assert r_pdf.status_code == 200
        with pymupdf.open(stream=r_pdf.content, filetype="pdf") as tr_doc:
            assert len(tr_doc) == 3
            p0_txt = unicodedata.normalize("NFKC", tr_doc[0].get_text())
            p1_txt = unicodedata.normalize("NFKC", tr_doc[1].get_text())
            p2_txt = unicodedata.normalize("NFKC", tr_doc[2].get_text())
            assert "人工精修唯一验证段落九八七" in p1_txt
            assert "120" in p0_txt
            assert "24.5" in p2_txt
            # Cross-page GOTO link from page 0 -> page 1 survived partial page 1 replacement!
            p0_gotos = [lk for lk in tr_doc[0].get_links() if lk.get("kind") == pymupdf.LINK_GOTO]
            assert any(lk.get("page") == 1 for lk in p0_gotos)
            assert len(tr_doc.get_toc(simple=True)) == 3

        # Verify bilingual PDF also reflects the edited text on page 1
        r_bi = await client.get(
            f"/api/jobs/{job_id}/files/bilingual_pdf",
            headers=AUTH_HEADERS,
        )
        assert r_bi.status_code == 200
        with pymupdf.open(stream=r_bi.content, filetype="pdf") as bi_doc:
            assert len(bi_doc) == 3
            bi_p1 = unicodedata.normalize("NFKC", bi_doc[1].get_text())
            assert "人工精修唯一验证段落九八七" in bi_p1

        # 6. One-click retranslate on page 2 with custom model & instruction
        r_retr = await client.post(
            f"/api/jobs/{job_id}/blocks/{p2_block['block_id']}/retranslate",
            json={
                "model": "custom-refine-model",
                "instruction": "保留专业术语并更简洁",
                "lock_after": True,
                "rerender": True,
            },
            headers=AUTH_HEADERS,
        )
        assert r_retr.status_code == 200, r_retr.text
        retr_res = r_retr.json()
        assert retr_res["model"] == "custom-refine-model"
        assert "自定义模型精译" in (retr_res["block"]["translated_text"] or "")
        assert retr_res["writeback"]["pages_rerendered"] == [2]

        # Confirm custom instruction & model reached LLM and ledger recorded it
        assert any(
            c["stage"] == "retranslate"
            and c["model"] == "custom-refine-model"
            and "保留专业术语并更简洁" in c["messages"][-1]["content"]
            for c in recorded_calls
        )
        r_ledger = await client.get(
            f"/api/ledger/summary?job_id={job_id}",
            headers=AUTH_HEADERS,
        )
        assert r_ledger.status_code == 200
        ledger_sum = r_ledger.json()["summary"]
        assert ledger_sum["calls"] >= 2
        assert "retranslate" in ledger_sum["by_stage"]
        assert "custom-refine-model" in ledger_sum["by_model"]

        # 7. Export translated PDF atomically into data/exports/
        r_exp = await client.post(
            f"/api/jobs/{job_id}/export",
            json={"artifact_kind": "translated_pdf", "filename": "paper_final_zh.pdf"},
            headers=AUTH_HEADERS,
        )
        assert r_exp.status_code == 200
        exp_path = Path(r_exp.json()["path"])
        assert exp_path.is_file()
        assert exp_path.stat().st_size > 1000

        # 8. Verify SSE event history recorded lifecycle & partial render events
        recent = app.state.event_bus.recent_events(job_id=job_id)
        ev_names = {ev.event for ev in recent}
        assert "glossary_ready" in ev_names
        assert "job_completed" in ev_names
        assert "block_updated" in ev_names
        assert "render_completed" in ev_names


@pytest.mark.asyncio
async def test_e2e_arxiv_latex_compile_synctex_and_edit_recompile(tmp_path: Path) -> None:
    from app.tracks.latex import discover_texlive_toolchain

    if not discover_texlive_toolchain().available:
        pytest.skip("TeX Live toolchain not available")

    # Build a synthetic arXiv tar.gz source archive served over httpx.MockTransport
    tex_src = r"""\documentclass{article}
\title{Neural Translation Verification}
\author{Alice Researcher}
\begin{document}
\maketitle
\begin{abstract}
We present a concise framework for verifiable document translation with energy $E = mc^2$.
\end{abstract}
\section{Introduction}
This paper evaluates multi-stage translation pipelines on academic manuscripts.
\end{document}
"""
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(name="main.tex")
        encoded = tex_src.encode("utf-8")
        info.size = len(encoded)
        tf.addfile(info, io.BytesIO(encoded))
    tar_bytes = tar_buf.getvalue()

    def _arxiv_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=tar_bytes,
            headers={"Content-Type": "application/x-gzip"},
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_arxiv_handler))

    def _factory(cfg, db):
        return MockLLMClient(
            model="mock-latex-v2",
            target_lang=cfg.target_lang,
            ledger=TokenLedgerStore(db),
        )

    app = create_app(
        data_dir=tmp_path / "data",
        frontend_dist_dir=None,
        auth_token=TEST_TOKEN,
        port=TEST_PORT,
        llm_client_factory=_factory,
        http_client=mock_http,
        start_worker=True,
    )

    try:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
        ):
            r_sub = await client.post(
                "/api/jobs/arxiv",
                json={
                    "arxiv_ref": "2305.12345",
                    "source_lang": "en",
                    "target_lang": "zh",
                },
                headers=AUTH_HEADERS,
            )
            assert r_sub.status_code == 201
            job_id = r_sub.json()["job"]["job_id"]

            done = await _wait_for_job_status(client, job_id, {"completed"}, timeout=90.0)
            assert done["track"] == "latex"
            assert done["artifacts"]["translated_pdf"]["available"] is True
            assert done["artifacts"]["bilingual_pdf"]["available"] is True

            # SyncTeX endpoint returns valid block locations
            r_st = await client.get(f"/api/jobs/{job_id}/synctex", headers=AUTH_HEADERS)
            assert r_st.status_code == 200
            assert r_st.json()["available"] is True
            assert len(r_st.json()["block_locations"]) >= 1

            # Inspect blocks, edit intro paragraph, and recompile cleanly
            r_blks = await client.get(f"/api/jobs/{job_id}/blocks", headers=AUTH_HEADERS)
            blocks = r_blks.json()["blocks"]
            intro_blk = next(
                b for b in blocks if "multi-stage translation" in b["source_text"].lower()
            )
            r_edit = await client.patch(
                f"/api/jobs/{job_id}/blocks/{intro_blk['block_id']}",
                json={
                    "translated_text": "源码级精修验证段落六五四。",
                    "is_tagged": False,
                    "user_locked": True,
                    "note": "LaTeX override",
                    "rerender": True,
                },
                headers=AUTH_HEADERS,
            )
            assert r_edit.status_code == 200, r_edit.text

            r_pdf = await client.get(
                f"/api/jobs/{job_id}/files/translated_pdf",
                headers=AUTH_HEADERS,
            )
            assert r_pdf.status_code == 200
            with pymupdf.open(stream=r_pdf.content, filetype="pdf") as compiled_doc:
                full_txt = "\n".join(pg.get_text() for pg in compiled_doc)
                assert "源码级精修验证段落六五四" in full_txt
    finally:
        await mock_http.aclose()


@pytest.mark.asyncio
async def test_e2e_track_c_markdown_glossary_csv_tm_search_and_cancel(tmp_path: Path) -> None:
    def _factory(cfg, db):
        return MockLLMClient(
            model="mock-track-c",
            target_lang=cfg.target_lang,
            ledger=TokenLedgerStore(db),
        )

    app = create_app(
        data_dir=tmp_path / "data",
        frontend_dist_dir=None,
        auth_token=TEST_TOKEN,
        port=TEST_PORT,
        llm_client_factory=_factory,
        start_worker=True,
    )

    md_content = (
        b"# Transformer Scaling Laws\n\n"
        b"Transformer architectures exhibit predictable scaling across training compute.\n\n"
        b"- Attention mechanisms improve long-range dependency modeling.\n"
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        # 1. Track C Markdown upload -> completes with translated + bilingual + bilingual_html
        r_up = await client.post(
            "/api/jobs/upload",
            files={"file": ("notes.md", md_content, "text/markdown")},
            data={"source_lang": "en", "target_lang": "zh"},
            headers=AUTH_HEADERS,
        )
        assert r_up.status_code == 201
        job_id = r_up.json()["job"]["job_id"]
        done = await _wait_for_job_status(client, job_id, {"completed"})
        assert done["track"] == "markdown"
        assert done["artifacts"]["translated_output"]["available"] is True
        assert done["artifacts"]["bilingual_html"]["available"] is True

        # 2. TM FTS5 fuzzy search finds our freshly translated sentence!
        r_tm = await client.get(
            "/api/tm/search?q=Transformer+architectures+scaling&source_lang=en&target_lang=zh",
            headers=AUTH_HEADERS,
        )
        assert r_tm.status_code == 200
        assert r_tm.json()["total"] >= 1

        # 3. Glossary CSV import (with duplicates) & CSV export
        csv_bytes = (
            "en,zh,note\n"
            "attention mechanism,注意力机制,core\n"
            "attention mechanism,注意力机制,dup\n"
            "scaling law,缩放定律,\n"
        ).encode()
        r_imp = await client.post(
            "/api/glossary/import-csv",
            files={"file": ("terms.csv", csv_bytes, "text/csv")},
            data={"source_lang": "en", "target_lang": "zh", "domain": "computer_science"},
            headers=AUTH_HEADERS,
        )
        assert r_imp.status_code == 200
        rep = r_imp.json()["report"]
        assert rep["unique_terms"] == 2
        assert rep["skipped_duplicates"] == 1

        r_exp = await client.get(
            "/api/glossary/export-csv?source_lang=en&target_lang=zh",
            headers=AUTH_HEADERS,
        )
        assert r_exp.status_code == 200
        assert "attention mechanism" in r_exp.text
        assert "缩放定律" in r_exp.text

        # 4. Read-only legacy v1 cs_terms.csv (or bundled seed CSV) import works cleanly
        if DEFAULT_LEGACY_GLOSSARY_CSV.is_file():
            r_leg = await client.post(
                "/api/glossary/import-legacy",
                json={"source_lang": "en", "target_lang": "zh", "domain": "computer_science"},
                headers=AUTH_HEADERS,
            )
            assert r_leg.status_code == 200
            leg_rep = r_leg.json()["report"]
            assert leg_rep["unique_terms"] >= 150
            is_builtin_seed = (
                DEFAULT_LEGACY_GLOSSARY_CSV.resolve() == BUILTIN_CS_GLOSSARY_CSV.resolve()
            )
            if is_builtin_seed:
                assert leg_rep["unique_terms"] == 183
                assert leg_rep["skipped_duplicates"] == 0
            else:
                assert leg_rep["skipped_duplicates"] >= 1

        # 5. EventBus SSE subscription emits connected + replay frames cleanly
        gen = app.state.event_bus.subscribe(job_id=job_id, replay_recent=True)
        try:
            first_frame = await anext(gen)
            assert "event: connected" in first_frame
            second_frame = await anext(gen)
            assert "data:" in second_frame
        finally:
            await gen.aclose()


@pytest.mark.asyncio
async def test_immediate_job_cancellation(tmp_path: Path) -> None:
    def _slow_factory(cfg, db):
        return MockLLMClient(
            model="mock-slow",
            target_lang=cfg.target_lang,
            delay_seconds=5.0,
            ledger=TokenLedgerStore(db),
        )

    app = create_app(
        data_dir=tmp_path / "data",
        frontend_dist_dir=None,
        auth_token=TEST_TOKEN,
        port=TEST_PORT,
        llm_client_factory=_slow_factory,
        start_worker=True,
    )

    md_bytes = b"# Slow Cancel Test\n\nThis paragraph takes five seconds unless cancelled.\n"
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        r_up = await client.post(
            "/api/jobs/upload",
            files={"file": ("slow.md", md_bytes, "text/markdown")},
            data={"source_lang": "en", "target_lang": "zh"},
            headers=AUTH_HEADERS,
        )
        job_id = r_up.json()["job"]["job_id"]
        await asyncio.sleep(0.15)

        t0 = time.monotonic()
        r_cancel = await client.post(f"/api/jobs/{job_id}/cancel", headers=AUTH_HEADERS)
        elapsed = time.monotonic() - t0
        assert r_cancel.status_code == 200
        assert r_cancel.json()["job"]["status"] == "cancelled"
        # Immediate Task.cancel() finishes far faster than the 5s delay (#20)
        assert elapsed < 2.0


@pytest.mark.asyncio
async def test_failed_block_retry_and_block_filters(tmp_path: Path) -> None:
    """Verify one-click retry-failed repairs a QA-failing block and partially writes back."""
    pdf_path = _make_three_page_academic_pdf(tmp_path / "retry_paper.pdf")
    attempt_state = {"retranslate_calls": 0}

    def _factory(cfg, db):
        ledger = TokenLedgerStore(db)

        def _handler(messages, stage):
            user_text = messages[-1]["content"]
            if stage == "retranslate":
                attempt_state["retranslate_calls"] += 1
                return "定量评估表明概念迁移显著提高了 24.5%，实验结果具有统计显著性。"
            import re

            segment_part = (
                user_text.split("Segments to translate:", 1)[1]
                if "Segments to translate:" in user_text
                else user_text
            )
            items = re.findall(
                r"\[\[(\d+)\]\]\s*(.*?)"
                r"(?=\n+(?:\[Section:|\[Prev context:|\[Next context:|\[\[\d+\]\])|\Z)",
                segment_part,
                re.DOTALL,
            )
            lines = []
            for idx_s, seg in items:
                if "24.5" in seg:
                    # Deliberately omit 24.5 on first pass to trigger a missing_numbers QA error
                    lines.append(f"[[{idx_s}]] 我们的定量评估显示概念迁移显著提高。")
                else:
                    lines.append(f"[[{idx_s}]] 本段展示了核心学术研究与方法结论。")
            return "\n".join(lines)

        return MockLLMClient(
            model="mock-retry",
            target_lang=cfg.target_lang,
            ledger=ledger,
            handler=_handler,
        )

    app = create_app(
        data_dir=tmp_path / "data",
        frontend_dist_dir=None,
        auth_token=TEST_TOKEN,
        port=TEST_PORT,
        llm_client_factory=_factory,
        start_worker=True,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        r_up = await client.post(
            "/api/jobs/upload",
            files={"file": ("retry_paper.pdf", pdf_path.read_bytes(), "application/pdf")},
            data={
                "source_lang": "en",
                "target_lang": "zh",
                "enable_yolo": "false",
                "enable_ocr": "false",
            },
            headers=AUTH_HEADERS,
        )
        assert r_up.status_code == 201
        job_id = r_up.json()["job"]["job_id"]
        await _wait_for_job_status(client, job_id, {"completed"})

        # Confirm page_index & failed_only filters work
        r_p1 = await client.get(f"/api/jobs/{job_id}/blocks?page_index=1", headers=AUTH_HEADERS)
        assert r_p1.status_code == 200
        assert all(1 in b["page_indices"] for b in r_p1.json()["blocks"])

        # Force-introduce a broken edit on page 2 to simulate a failed/QA-error block
        r_all = await client.get(f"/api/jobs/{job_id}/blocks?page_index=2", headers=AUTH_HEADERS)
        p2_blk = next(b for b in r_all.json()["blocks"] if "24.5" in b["source_text"])
        r_bad = await client.patch(
            f"/api/jobs/{job_id}/blocks/{p2_blk['block_id']}",
            json={
                "translated_text": "缺少数字的残缺译文",
                "is_tagged": False,
                "user_locked": False,
                "note": "simulate qa failure",
                "rerender": False,
            },
            headers=AUTH_HEADERS,
        )
        assert r_bad.status_code == 200
        assert r_bad.json()["block"]["failed"] is True

        r_failed = await client.get(
            f"/api/jobs/{job_id}/blocks?failed_only=true", headers=AUTH_HEADERS
        )
        assert any(b["block_id"] == p2_blk["block_id"] for b in r_failed.json()["blocks"])

        # One-click retry-failed repairs it and partially re-renders page 2!
        r_retry = await client.post(
            f"/api/jobs/{job_id}/retry-failed",
            json={"instruction": "完整保留所有数字", "rerender": True},
            headers=AUTH_HEADERS,
        )
        assert r_retry.status_code == 200
        res = r_retry.json()
        assert p2_blk["block_id"] in res["retried_block_ids"]
        assert attempt_state["retranslate_calls"] >= 1
        assert 2 in res["writeback"]["pages_rerendered"]

        r_after = await client.get(
            f"/api/jobs/{job_id}/blocks?failed_only=true", headers=AUTH_HEADERS
        )
        assert not any(b["block_id"] == p2_blk["block_id"] for b in r_after.json()["blocks"])


def test_live_local_server_runner_smoke(tmp_path: Path) -> None:
    """Start real uvicorn server on 127.0.0.1, probe endpoints over TCP, and stop cleanly."""
    runner = LocalServerRunner(
        data_dir=tmp_path / "data",
        preferred_port=0,
    )
    runner.start(ready_timeout=15.0)
    try:
        with httpx.Client(trust_env=False, timeout=5.0, follow_redirects=False) as client:
            h = client.get(f"{runner.base_url}/api/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"

            # Unauth rejected
            assert client.get(f"{runner.base_url}/api/jobs").status_code == 401

            # Bootstrap -> authenticated root + API
            boot = client.get(runner.bootstrap_url)
            assert boot.status_code == 303
            root = client.get(f"{runner.base_url}/")
            assert root.status_code == 200
            assert runner.auth_token in root.text

            cfg = client.get(
                f"{runner.base_url}/api/config",
                headers={"X-Workbench-Token": runner.auth_token},
            )
            assert cfg.status_code == 200
            assert "config" in cfg.json()

            # Real chunked HTTP SSE stream over TCP loopback
            with client.stream(
                "GET",
                f"{runner.base_url}/api/events",
                headers={"X-Workbench-Token": runner.auth_token},
            ) as sse:
                assert sse.status_code == 200
                assert "text/event-stream" in (sse.headers.get("content-type") or "")
                event_line = ""
                for ln in sse.iter_lines():
                    if ln.startswith("event:"):
                        event_line = ln
                        break
                assert event_line == "event: connected"
    finally:
        runner.stop()


def test_partial_pdf_writeback_rotated_formula_inplace_no_file_proliferation(
    tmp_path: Path,
) -> None:
    """Guard rotated (90/270) partial PDF writeback + inline formula XObjects + all 3 bilingual
    layouts + Windows zero self-lock file proliferation across multiple consecutive edits (#33).
    """
    from app.ir.enums import SpanKind
    from app.ir.models import InlineSpan
    from app.tracks.pdf.extractor import PdfExtractionOptions, extract_pdf_to_ir
    from app.tracks.pdf.layout import to_visual_rect
    from app.tracks.pdf.renderer import (
        PdfRenderOptions,
        build_bilingual_pdf,
        render_translated_pdf,
        rerender_pdf_pages,
        update_bilingual_pdf_pages,
    )

    src_pdf = tmp_path / "rotated_formula.pdf"
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page(width=595, height=842)
    for i, rot in enumerate((0, 90, 270)):
        pg = doc[i]
        pg.set_rotation(rot)
        pg.insert_text(
            pymupdf.Point(80, 100) * pg.derotation_matrix,
            f"Section {i + 1}: Rotated Partial Test",
            fontsize=14,
            fontname="helv",
            rotate=rot,
        )
        pg.insert_text(
            pymupdf.Point(80, 145) * pg.derotation_matrix,
            f"Result is (F4,314 = 3.21) on page {i + 1} with ref [1].",
            fontsize=11,
            fontname="helv",
            rotate=rot,
        )
        pg.insert_text(
            pymupdf.Point(80, 300) * pg.derotation_matrix,
            f"[1] Footnote anchor on page {i + 1}.",
            fontsize=11,
            fontname="helv",
            rotate=rot,
        )
    # Cross-page GOTO links with exact visual destination y=300
    p0, p1, p2 = doc[0], doc[1], doc[2]
    p0.insert_link(
        {
            "kind": pymupdf.LINK_GOTO,
            "from": pymupdf.Rect(80, 90, 200, 106),
            "page": 1,
            "to": pymupdf.Point(80, 300) * p1.derotation_matrix,
        }
    )
    p1.insert_link(
        {
            "kind": pymupdf.LINK_GOTO,
            "from": pymupdf.Rect(80, 90, 200, 106) * p1.derotation_matrix,
            "page": 2,
            "to": pymupdf.Point(80, 300) * p2.derotation_matrix,
        }
    )
    doc.set_toc([[1, "Sec 1", 1], [1, "Sec 2 Rot90", 2], [1, "Sec 3 Rot270", 3]])
    doc.save(str(src_pdf))
    doc.close()

    ir = extract_pdf_to_ir(
        src_pdf,
        options=PdfExtractionOptions(enable_yolo=False, enable_ocr=False),
    )
    with pymupdf.open(str(src_pdf)) as sd:
        w_f = next(w for w in sd[1].get_text("words") if "F4,314" in w[4])
        f_vis = to_visual_rect(pymupdf.Rect(w_f[:4]), sd[1])

    for b in ir.iter_all_blocks():
        if b.translatable and b.spans:
            pnos = [a.page_index for a in b.anchors]
            if 1 in pnos and "F4,314" in b.plain_text():
                b.translated_spans = [
                    InlineSpan(span_id=f"{b.block_id}_t0", text="初版公式 ", style=b.base_style),
                    InlineSpan(
                        span_id=f"{b.block_id}_m0",
                        kind=SpanKind.INLINE_MATH,
                        text="(F4,314",
                        bbox=f_vis,
                        style=b.base_style,
                    ),
                    InlineSpan(span_id=f"{b.block_id}_t1", text=" 结束。", style=b.base_style),
                ]
            else:
                b.translated_spans = [
                    InlineSpan(
                        span_id=f"{b.block_id}_t0",
                        text=f"初版译文_{b.block_id}",
                        style=b.base_style,
                    )
                ]

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    tr_pdf = out_dir / "paper_zh.pdf"
    r0 = render_translated_pdf(ir, src_pdf, tr_pdf, options=PdfRenderOptions(target_lang="zh"))
    assert Path(r0.output_path) == tr_pdf

    bi_paths = {}
    for layout in ("side_by_side", "interleaved", "top_bottom"):
        bp = out_dir / f"paper_bi_{layout}.pdf"
        build_bilingual_pdf(src_pdf, tr_pdf, bp, layout=layout)
        bi_paths[layout] = bp

    # Perform 3 consecutive in-place partial edits across rotated pages 1 (90°) and 2 (270°)
    p1_fblk = next(
        b
        for b in ir.iter_all_blocks()
        if any(a.page_index == 1 for a in b.anchors) and "F4,314" in b.plain_text()
    )
    p2_blk = next(
        b
        for b in ir.iter_all_blocks()
        if any(a.page_index == 2 for a in b.anchors) and b.translatable
    )

    for step in (1, 2):
        p1_fblk.translated_spans = [
            InlineSpan(
                span_id=f"e1_{step}_a",
                text=f"旋转局部第{step}次 ",
                style=p1_fblk.base_style,
            ),
            InlineSpan(
                span_id=f"{p1_fblk.block_id}_m0",
                kind=SpanKind.INLINE_MATH,
                text="(F4,314",
                bbox=f_vis,
                style=p1_fblk.base_style,
            ),
            InlineSpan(span_id=f"e1_{step}_b", text=" 校验。", style=p1_fblk.base_style),
        ]
        rep = rerender_pdf_pages(
            ir,
            src_pdf,
            tr_pdf,
            [1],
            output_pdf_path=tr_pdf,
            options=PdfRenderOptions(target_lang="zh"),
        )
        # Strict in-place update: ZERO `paper_zh (1).pdf` proliferation on Windows!
        assert Path(rep.output_path) == tr_pdf
        assert rep.rendered_page_indices == [1]
        assert rep.formulas_stamped == 1

    p2_blk.translated_spans = [
        InlineSpan(span_id="e2_a", text="二百七十度旋转更新验证", style=p2_blk.base_style)
    ]
    rep2 = rerender_pdf_pages(
        ir,
        src_pdf,
        tr_pdf,
        [2],
        output_pdf_path=tr_pdf,
        options=PdfRenderOptions(target_lang="zh"),
    )
    assert Path(rep2.output_path) == tr_pdf

    # Update all 3 bilingual layouts in-place
    for layout, bp in bi_paths.items():
        brep = update_bilingual_pdf_pages(
            src_pdf, tr_pdf, bp, [1, 2], output_pdf_path=bp, layout=layout
        )
        assert Path(brep.output_path) == bp

    # Verify ZERO orphan `(1).pdf` copies were generated in out_dir AND zero 8MB font bloat!
    expected_files = {"paper_zh.pdf", *(p.name for p in bi_paths.values())}
    actual_files = {p.name for p in out_dir.iterdir()}
    assert actual_files == expected_files
    assert tr_pdf.stat().st_size < 512 * 1024, (
        f"Unexpected font bloat after partial writeback: {tr_pdf.stat().st_size} bytes"
    )

    # Verify translated PDF content, rotations, formula integrity, zero ghost text, TOC
    with pymupdf.open(str(tr_pdf)) as tdoc:
        assert [pg.rotation for pg in tdoc] == [0, 90, 270]
        p1_txt = unicodedata.normalize("NFKC", tdoc[1].get_text())
        p2_txt = unicodedata.normalize("NFKC", tdoc[2].get_text())
        assert "旋转局部第2次" in p1_txt
        assert "F4,314" in p1_txt
        assert "初版公式" not in p1_txt
        assert "二百七十度旋转更新验证" in p2_txt
        assert len(tdoc.get_toc(simple=True)) == 3

    # Verify all 3 bilingual layouts updated in-place AND preserved link destinations + TOC
    for layout, bp in bi_paths.items():
        with pymupdf.open(str(bp)) as bdoc:
            t1_idx = 3 if layout == "interleaved" else 1
            t2_idx = 5 if layout == "interleaved" else 2
            t1_txt = unicodedata.normalize("NFKC", bdoc[t1_idx].get_text())
            t2_txt = unicodedata.normalize("NFKC", bdoc[t2_idx].get_text())
            assert "旋转局部第2次" in t1_txt and "F4,314" in t1_txt
            assert "二百七十度旋转更新验证" in t2_txt
            assert len(bdoc.get_toc(simple=True)) == 3
            # Incoming link on untouched page 0 preserved its destination y (~300)
            p0_gotos = [lk for lk in bdoc[0].get_links() if lk.get("kind") == pymupdf.LINK_GOTO]
            assert p0_gotos
            assert p0_gotos[0].get("to") is not None
            assert abs(float(p0_gotos[0]["to"].y) - 300.0) <= 5.0


@pytest.mark.asyncio
async def test_workbench_provider_switch_ledger_order_locked_retry_and_state_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fixes for:
    1. retranslate_block switching provider resolves new provider base_url/api_key cleanly;
    2. GET /api/ledger/summary?limit=N returns N MOST RECENT entries (not oldest);
    3. retry_failed_blocks strictly skips `user_locked=True` blocks;
    4. approve_glossary and resume return 409 Conflict on already-completed jobs.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-retranslate-env-1122")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-job-env-3344")
    captured: list[tuple[str, str, str, str]] = []

    def _factory(cfg, db):
        captured.append((cfg.provider, cfg.base_url, cfg.model, cfg.api_key))
        return MockLLMClient(
            model=cfg.model or "mock-v2",
            target_lang=cfg.target_lang,
            ledger=TokenLedgerStore(db),
        )

    app = create_app(
        data_dir=tmp_path / "data",
        frontend_dist_dir=None,
        auth_token=TEST_TOKEN,
        port=TEST_PORT,
        llm_client_factory=_factory,
        start_worker=True,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        r_up = await client.post(
            "/api/jobs/upload",
            files={
                "file": (
                    "guards.md",
                    b"# Guard Test\n\nExperimental accuracy reaches 88.5 percent.\n",
                    "text/markdown",
                )
            },
            data={"source_lang": "en", "target_lang": "zh"},
            headers=AUTH_HEADERS,
        )
        assert r_up.status_code == 201
        jid = r_up.json()["job"]["job_id"]
        await _wait_for_job_status(client, jid, {"completed"})

        # 1. Retranslate switching provider -> must resolve OpenAI base_url & OPENAI_API_KEY
        blks = (await client.get(f"/api/jobs/{jid}/blocks", headers=AUTH_HEADERS)).json()["blocks"]
        bid = next(b["block_id"] for b in blks if "88.5" in b["source_text"])
        captured.clear()
        r_ret = await client.post(
            f"/api/jobs/{jid}/blocks/{bid}/retranslate",
            json={
                "provider": "openai",
                "model": "gpt-4o",
                "instruction": "academic tone",
                "rerender": False,
            },
            headers=AUTH_HEADERS,
        )
        assert r_ret.status_code == 200
        assert captured[-1] == (
            "openai",
            "https://api.openai.com/v1",
            "gpt-4o",
            "sk-openai-retranslate-env-1122",
        )

        # 2. Ledger summary returns the N MOST RECENT entries (chronological)
        ledger = app.state.workbench.ledger_store
        for i in range(1, 21):
            ledger.record(
                stage=f"stage_{i:02d}",
                model="m",
                prompt_tokens=i,
                completion_tokens=i,
                job_id=jid,
            )
        r_led = await client.get(
            f"/api/ledger/summary?job_id={jid}&limit=5",
            headers=AUTH_HEADERS,
        )
        assert r_led.status_code == 200
        stages = [e["stage"] for e in r_led.json()["recent_entries"]]
        assert stages == ["stage_16", "stage_17", "stage_18", "stage_19", "stage_20"]

        # 3. retry_failed_blocks strictly protects user_locked=True blocks
        manual_txt = "用户锁定人工精修版本"
        r_lock = await client.patch(
            f"/api/jobs/{jid}/blocks/{bid}",
            json={
                "translated_text": manual_txt,
                "is_tagged": False,
                "user_locked": True,
                "note": "keep user wording",
                "rerender": False,
            },
            headers=AUTH_HEADERS,
        )
        assert r_lock.status_code == 200
        assert r_lock.json()["block"]["user_locked"] is True

        r_retry = await client.post(
            f"/api/jobs/{jid}/retry-failed",
            json={"rerender": False},
            headers=AUTH_HEADERS,
        )
        assert r_retry.status_code == 200
        assert bid not in r_retry.json()["retried_block_ids"]
        assert bid in r_retry.json()["skipped_locked_block_ids"]
        blk_after = next(
            b
            for b in (await client.get(f"/api/jobs/{jid}/blocks", headers=AUTH_HEADERS)).json()[
                "blocks"
            ]
            if b["block_id"] == bid
        )
        assert blk_after["user_locked"] is True
        assert blk_after["translated_text"] == manual_txt

        # 4. State-machine guards reject approve_glossary and resume on completed jobs (409)
        r_app = await client.post(f"/api/jobs/{jid}/glossary/approve", headers=AUTH_HEADERS)
        assert r_app.status_code == 409
        r_res = await client.post(f"/api/jobs/{jid}/resume", headers=AUTH_HEADERS)
        assert r_res.status_code == 409
        assert (await client.get(f"/api/jobs/{jid}", headers=AUTH_HEADERS)).json()["job"][
            "status"
        ] == "completed"


@pytest.mark.asyncio
async def test_bilingual_and_reflow_on_demand_build_layout_switch_and_disk_check(
    tmp_path: Path,
) -> None:
    """Verify disk-checked artifact availability, on-demand rebuild, and layout switching."""
    pdf_path = _make_three_page_academic_pdf(tmp_path / "bilingual_controls.pdf")

    def _factory(cfg, db):
        return MockLLMClient(
            model="mock-bilingual-ctrl",
            target_lang=cfg.target_lang,
            ledger=TokenLedgerStore(db),
        )

    app = create_app(
        data_dir=tmp_path / "data",
        frontend_dist_dir=None,
        auth_token=TEST_TOKEN,
        port=TEST_PORT,
        llm_client_factory=_factory,
        start_worker=True,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        # 1. Track B PDF job completes with both bilingual_pdf & bilingual_reflow_pdf available
        r_up = await client.post(
            "/api/jobs/upload",
            files={"file": ("bilingual_controls.pdf", pdf_path.read_bytes(), "application/pdf")},
            data={
                "source_lang": "en",
                "target_lang": "zh",
                "enable_yolo": "false",
                "enable_ocr": "false",
                "bilingual_layout": "side_by_side",
            },
            headers=AUTH_HEADERS,
        )
        assert r_up.status_code == 201
        pdf_jid = r_up.json()["job"]["job_id"]
        done_pdf = await _wait_for_job_status(client, pdf_jid, {"completed"})
        assert done_pdf["artifacts"]["bilingual_pdf"]["available"] is True
        assert done_pdf["artifacts"]["bilingual_pdf"]["buildable"] is True
        assert done_pdf["artifacts"]["bilingual_reflow_pdf"]["available"] is True
        assert done_pdf["artifacts"]["bilingual_reflow_pdf"]["buildable"] is True

        # 2. Delete both files from disk -> GET /jobs/{id} honestly reports available=False,
        #    buildable=True (no false-positive 404s)
        manifest = app.state.workbench.workspace.load_manifest(pdf_jid)
        assert manifest is not None
        assert manifest.bilingual_pdf_path and manifest.bilingual_reflow_pdf_path
        Path(manifest.bilingual_pdf_path).unlink()
        Path(manifest.bilingual_reflow_pdf_path).unlink()

        after_del = (await client.get(f"/api/jobs/{pdf_jid}", headers=AUTH_HEADERS)).json()["job"]
        assert after_del["artifacts"]["bilingual_pdf"]["available"] is False
        assert after_del["artifacts"]["bilingual_pdf"]["buildable"] is True
        assert after_del["artifacts"]["bilingual_reflow_pdf"]["available"] is False
        assert after_del["artifacts"]["bilingual_reflow_pdf"]["buildable"] is True

        # 3. On-demand build bilingual_pdf with layout switch -> interleaved (3 * 2 = 6 pages!)
        r_build_bi = await client.post(
            f"/api/jobs/{pdf_jid}/artifacts/build",
            json={"artifact_kind": "bilingual_pdf", "bilingual_layout": "interleaved"},
            headers=AUTH_HEADERS,
        )
        assert r_build_bi.status_code == 200, r_build_bi.text
        built_job = r_build_bi.json()["job"]
        assert built_job["bilingual_layout"] == "interleaved"
        assert built_job["artifacts"]["bilingual_pdf"]["available"] is True
        assert built_job["artifact_version"] > after_del["artifact_version"]

        r_bi_file = await client.get(
            f"/api/jobs/{pdf_jid}/files/bilingual_pdf", headers=AUTH_HEADERS
        )
        assert r_bi_file.status_code == 200
        with pymupdf.open(stream=r_bi_file.content, filetype="pdf") as bi_doc:
            assert len(bi_doc) == 6

        # 4. Layout switch -> top_bottom (3 portrait tall pages)
        r_build_tb = await client.post(
            f"/api/jobs/{pdf_jid}/artifacts/build",
            json={"artifact_kind": "bilingual_pdf", "bilingual_layout": "top_bottom"},
            headers=AUTH_HEADERS,
        )
        assert r_build_tb.status_code == 200, r_build_tb.text
        assert r_build_tb.json()["job"]["bilingual_layout"] == "top_bottom"
        r_tb_file = await client.get(
            f"/api/jobs/{pdf_jid}/files/bilingual_pdf", headers=AUTH_HEADERS
        )
        with pymupdf.open(stream=r_tb_file.content, filetype="pdf") as tb_doc:
            assert len(tb_doc) == 3
            assert tb_doc[0].rect.height > tb_doc[0].rect.width * 2.0

        # 5. On-demand build bilingual_reflow_pdf restores missing reflow PDF cleanly
        r_build_rf = await client.post(
            f"/api/jobs/{pdf_jid}/artifacts/build",
            json={"artifact_kind": "bilingual_reflow_pdf"},
            headers=AUTH_HEADERS,
        )
        assert r_build_rf.status_code == 200, r_build_rf.text
        assert r_build_rf.json()["job"]["artifacts"]["bilingual_reflow_pdf"]["available"] is True

        # 6. Transparent self-healing GET on missing bilingual_pdf & bilingual_reflow_pdf
        manifest2 = app.state.workbench.workspace.load_manifest(pdf_jid)
        assert manifest2 is not None
        assert manifest2.bilingual_pdf_path and manifest2.bilingual_reflow_pdf_path
        Path(manifest2.bilingual_pdf_path).unlink()
        Path(manifest2.bilingual_reflow_pdf_path).unlink()

        r_auto_bi = await client.get(
            f"/api/jobs/{pdf_jid}/files/bilingual_pdf", headers=AUTH_HEADERS
        )
        assert r_auto_bi.status_code == 200
        r_auto_rf = await client.get(
            f"/api/jobs/{pdf_jid}/files/bilingual_reflow_pdf", headers=AUTH_HEADERS
        )
        assert r_auto_rf.status_code == 200

        # 7. Track C Markdown: bilingual_pdf unavailable & not buildable (400),
        #    bilingual_reflow_pdf available & buildable
        r_md = await client.post(
            "/api/jobs/upload",
            files={"file": ("track_c.md", b"# Heading\n\nParagraph text.\n", "text/markdown")},
            data={"source_lang": "en", "target_lang": "zh"},
            headers=AUTH_HEADERS,
        )
        assert r_md.status_code == 201
        md_jid = r_md.json()["job"]["job_id"]
        done_md = await _wait_for_job_status(client, md_jid, {"completed"})
        assert done_md["artifacts"]["bilingual_pdf"]["available"] is False
        assert done_md["artifacts"]["bilingual_pdf"]["buildable"] is False
        assert done_md["artifacts"]["bilingual_reflow_pdf"]["available"] is True
        assert done_md["artifacts"]["bilingual_reflow_pdf"]["buildable"] is True

        r_md_bi = await client.post(
            f"/api/jobs/{md_jid}/artifacts/build",
            json={"artifact_kind": "bilingual_pdf"},
            headers=AUTH_HEADERS,
        )
        assert r_md_bi.status_code == 400

        # Delete Track C reflow PDF and rebuild via API
        md_manifest = app.state.workbench.workspace.load_manifest(md_jid)
        assert md_manifest is not None and md_manifest.bilingual_reflow_pdf_path
        Path(md_manifest.bilingual_reflow_pdf_path).unlink()
        r_md_rf = await client.post(
            f"/api/jobs/{md_jid}/artifacts/build",
            json={"artifact_kind": "bilingual_reflow_pdf"},
            headers=AUTH_HEADERS,
        )
        assert r_md_rf.status_code == 200
        assert r_md_rf.json()["job"]["artifacts"]["bilingual_reflow_pdf"]["available"] is True

        # 8. Uncompleted job (awaiting glossary review) rejects build cleanly with 400
        r_wait = await client.post(
            "/api/jobs/upload",
            files={"file": ("wait.md", b"# Wait\n\nGlossary review test.\n", "text/markdown")},
            data={
                "source_lang": "en",
                "target_lang": "zh",
                "pause_for_glossary_review": "true",
            },
            headers=AUTH_HEADERS,
        )
        assert r_wait.status_code == 201
        wait_jid = r_wait.json()["job"]["job_id"]
        await _wait_for_job_status(client, wait_jid, {"awaiting_glossary_review"})
        r_wait_build = await client.post(
            f"/api/jobs/{wait_jid}/artifacts/build",
            json={"artifact_kind": "bilingual_reflow_pdf"},
            headers=AUTH_HEADERS,
        )
        assert r_wait_build.status_code == 400

        # 9. Lazy reflow dirty rebuild after block edit (> reflow_sync_max_pages) + HTML self-heal
        app.state.workbench.reflow_sync_max_pages = 2  # 3-page PDF triggers lazy dirty flag
        blks = (await client.get(f"/api/jobs/{pdf_jid}/blocks", headers=AUTH_HEADERS)).json()[
            "blocks"
        ]
        target_blk = next(b for b in blks if b["translatable"])
        sentinel_edit = "LAZY_REFLOW_SENTINEL_2026"
        r_ed = await client.patch(
            f"/api/jobs/{pdf_jid}/blocks/{target_blk['block_id']}",
            json={
                "translated_text": f"人工精修测试 {sentinel_edit}",
                "is_tagged": False,
                "user_locked": True,
                "note": "lazy reflow verify",
                "rerender": True,
            },
            headers=AUTH_HEADERS,
        )
        assert r_ed.status_code == 200, r_ed.text
        m_dirty = app.state.workbench.workspace.load_manifest(pdf_jid)
        assert m_dirty is not None and m_dirty.bilingual_reflow_dirty is True
        r_lazy_rf = await client.get(
            f"/api/jobs/{pdf_jid}/files/bilingual_reflow_pdf", headers=AUTH_HEADERS
        )
        assert r_lazy_rf.status_code == 200
        with pymupdf.open(stream=r_lazy_rf.content, filetype="pdf") as lazy_doc:
            joined = "\n".join(p.get_text("text") for p in lazy_doc)
            assert sentinel_edit in joined
        m_clean = app.state.workbench.workspace.load_manifest(pdf_jid)
        assert m_clean is not None and m_clean.bilingual_reflow_dirty is False

        # Delete bilingual_html on disk -> export & GET self-heal cleanly
        assert m_clean.bilingual_html_path
        Path(m_clean.bilingual_html_path).unlink()
        r_exp_html = await client.post(
            f"/api/jobs/{pdf_jid}/export",
            json={"artifact_kind": "bilingual_html"},
            headers=AUTH_HEADERS,
        )
        assert r_exp_html.status_code == 200, r_exp_html.text

        # 10. Track A (LaTeX) bilingual_pdf on-demand build, export & GET self-healing
        from app.tracks.latex.compiler import discover_texlive_toolchain

        if discover_texlive_toolchain().available:
            tex_src = (
                "\\documentclass{article}\n"
                "\\title{Track A Bilingual Control Test}\n"
                "\\author{Tester}\n"
                "\\begin{document}\n"
                "\\maketitle\n"
                "\\section{Introduction}\n"
                "This paragraph validates Track A bilingual rebuild and self-healing export.\n"
                "\\end{document}\n"
            )
            r_tex = await client.post(
                "/api/jobs/upload",
                files={"file": ("track_a_ctrl.tex", tex_src.encode("utf-8"), "text/plain")},
                data={"source_lang": "en", "target_lang": "zh"},
                headers=AUTH_HEADERS,
            )
            assert r_tex.status_code == 201
            tex_jid = r_tex.json()["job"]["job_id"]
            done_tex = await _wait_for_job_status(client, tex_jid, {"completed"}, timeout=90.0)
            assert done_tex["artifacts"]["bilingual_pdf"]["available"] is True
            assert done_tex["artifacts"]["bilingual_pdf"]["buildable"] is True

            tex_m = app.state.workbench.workspace.load_manifest(tex_jid)
            assert tex_m is not None and tex_m.bilingual_pdf_path
            Path(tex_m.bilingual_pdf_path).unlink()

            # Export missing Track A bilingual_pdf self-heals instead of 404
            r_tex_exp = await client.post(
                f"/api/jobs/{tex_jid}/export",
                json={"artifact_kind": "bilingual_pdf"},
                headers=AUTH_HEADERS,
            )
            assert r_tex_exp.status_code == 200, r_tex_exp.text

            # Delete again -> GET /files/bilingual_pdf self-heals cleanly
            Path(tex_m.bilingual_pdf_path).unlink()
            r_tex_get = await client.get(
                f"/api/jobs/{tex_jid}/files/bilingual_pdf", headers=AUTH_HEADERS
            )
            assert r_tex_get.status_code == 200
            assert r_tex_get.content.startswith(b"%PDF")

            # Delete again -> explicit POST /artifacts/build succeeds & bumps artifact_version
            Path(tex_m.bilingual_pdf_path).unlink()
            r_tex_bld = await client.post(
                f"/api/jobs/{tex_jid}/artifacts/build",
                json={"artifact_kind": "bilingual_pdf"},
                headers=AUTH_HEADERS,
            )
            assert r_tex_bld.status_code == 200, r_tex_bld.text
            assert r_tex_bld.json()["job"]["artifacts"]["bilingual_pdf"]["available"] is True


@pytest.mark.asyncio
async def test_config_api_deepseek_lock_dynamic_pricing_and_manual_override(
    tmp_path: Path,
) -> None:
    """Verify REST /api/config enforces DeepSeek flash lock, dynamic pricing & manual override."""
    app = create_app(
        data_dir=tmp_path / "data",
        frontend_dist_dir=None,
        auth_token=TEST_TOKEN,
        port=TEST_PORT,
        start_worker=False,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        # 1. GET /api/config exposes locked deepseek-flash, provider model lists, and live pricing
        r0 = await client.get("/api/config", headers=AUTH_HEADERS)
        assert r0.status_code == 200
        body0 = r0.json()
        assert body0["config"]["provider"] == "deepseek"
        assert body0["config"]["model"] == "deepseek-flash"
        assert body0["config"]["price_currency"] == "CNY"
        assert body0["config"]["pricing_auto"] is True
        assert body0["config"]["price_manual_override"] is False
        assert body0["providers"]["deepseek"]["locked_model"] is True
        assert body0["providers"]["deepseek"]["models"] == ["deepseek-flash"]
        assert body0["providers"]["openai"]["locked_model"] is False
        assert "gpt-4o" in body0["providers"]["openai"]["models"]
        assert body0["deepseek_pricing"]["currency"] == "CNY"
        assert body0["deepseek_pricing"]["concurrency_limit"] == 2500

        # 2. Attempting to change DeepSeek model to deepseek-chat / deepseek-pro stays locked
        for bad_model in ("deepseek-chat", "deepseek-pro", "deepseek-reasoner"):
            r_lock = await client.put(
                "/api/config",
                json={"provider": "deepseek", "model": bad_model},
                headers=AUTH_HEADERS,
            )
            assert r_lock.status_code == 200
            assert r_lock.json()["config"]["model"] == "deepseek-flash"

        # 3. Manual pricing override persists until explicitly restored to auto
        r_man = await client.put(
            "/api/config",
            json={
                "provider": "deepseek",
                "price_manual_override": True,
                "price_per_million_input": 1.6,
                "price_per_million_output": 6.4,
                "price_currency": "CNY",
            },
            headers=AUTH_HEADERS,
        )
        assert r_man.status_code == 200
        cfg_man = r_man.json()["config"]
        assert cfg_man["price_manual_override"] is True
        assert cfg_man["pricing_auto"] is False
        assert cfg_man["price_per_million_input"] == 1.6
        assert cfg_man["price_per_million_output"] == 6.4

        r_auto = await client.put(
            "/api/config",
            json={"provider": "deepseek", "price_manual_override": False},
            headers=AUTH_HEADERS,
        )
        assert r_auto.status_code == 200
        cfg_auto = r_auto.json()["config"]
        assert cfg_auto["price_manual_override"] is False
        assert cfg_auto["pricing_auto"] is True
        assert cfg_auto["price_per_million_input"] == body0["deepseek_pricing"]["input_price"]
        assert cfg_auto["price_per_million_output"] == body0["deepseek_pricing"]["output_price"]

        # 4. Switching to OpenAI selects chosen model & resets DeepSeek CNY pricing cleanly
        r_oa = await client.put(
            "/api/config",
            json={"provider": "openai", "model": "gpt-4.1"},
            headers=AUTH_HEADERS,
        )
        assert r_oa.status_code == 200
        cfg_oa = r_oa.json()["config"]
        assert cfg_oa["provider"] == "openai"
        assert cfg_oa["model"] == "gpt-4.1"
        assert cfg_oa["price_currency"] == "USD"
        assert cfg_oa["price_per_million_input"] == 0.0
        assert cfg_oa["price_per_million_output"] == 0.0


@pytest.mark.asyncio
async def test_live_edge_cdp_workbench_ui_redesign_export_settings_and_inline_edit(
    tmp_path: Path,
) -> None:
    """Headless Edge CDP E2E test verifying the full redesigned workbench UI:
    1. Right-side BlockInspector completely removed;
    2. Left sidebar bilingual layout dropdown removed;
    3. Topbar keeps ONLY 2 view tabs ('双栏同步校对' & '流式双语校对') and clean actions;
    4. Settings modal: strictly fits within viewport at 1024x680 & 1280x720 with sticky
       header/footer & scrollable body reaching the VLM section; DeepSeek locked to
       deepseek-flash, non-DeepSeek dropdown without forced default, dynamic Beijing-time
       CNY pricing, and double-click-only unlock & persistence;
    5. In-place paragraph editing in '流式双语校对' triggers partial single-page PDF writeback;
    6. '导出成品' opens full-page ExportPage (NOT a narrow modal) with live PDF/HTML/Track-C
       previews, auto-fit width for wide side_by_side spreads, layout-switch preview rebuild,
       on-demand '生成预览', zero automatic exports, explicit manual export, and clean return
       to proofreading modes with zero console errors / JS exceptions.
    """
    import json
    import os
    import socket
    import subprocess

    import websockets

    from app.main import DEFAULT_FRONTEND_DIST

    if not (DEFAULT_FRONTEND_DIST / "index.html").is_file():
        pytest.skip("frontend/dist/index.html not built")

    edge_candidates = [
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
        / "Microsoft"
        / "Edge"
        / "Application"
        / "msedge.exe",
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        / "Microsoft"
        / "Edge"
        / "Application"
        / "msedge.exe",
    ]
    edge_exe = next((p for p in edge_candidates if p.is_file()), None)
    if edge_exe is None:
        pytest.skip("Microsoft Edge binary not installed")

    pdf_path = _make_three_page_academic_pdf(tmp_path / "cdp_paper.pdf")
    exports_dir = tmp_path / "data" / "exports"

    runner = LocalServerRunner(
        data_dir=tmp_path / "data",
        frontend_dist_dir=DEFAULT_FRONTEND_DIST,
        preferred_port=0,
    )
    runner.app.state.workbench.llm_client_factory = lambda cfg, db: MockLLMClient(
        model="mock-cdp-e2e",
        target_lang=cfg.target_lang,
        ledger=TokenLedgerStore(db),
    )
    runner.start(ready_timeout=15.0)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        cdp_port = int(s.getsockname()[1])

    user_data_dir = tmp_path / "edge_profile"
    proc = subprocess.Popen(
        [
            str(edge_exe),
            "--headless=new",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={user_data_dir}",
            "--window-size=1440,900",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            runner.bootstrap_url,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ws_url: str | None = None
        for _ in range(60):
            try:
                r = httpx.get(f"http://127.0.0.1:{cdp_port}/json", timeout=1.0)
                pages = [p for p in r.json() if p.get("type") == "page"]
                if pages:
                    ws_url = pages[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                pass
            await asyncio.sleep(0.15)
        assert ws_url, "Edge CDP debug target did not become ready"

        console_errors: list[str] = []
        js_exceptions: list[str] = []
        msg_id = 0

        async with websockets.connect(ws_url, max_size=10_000_000) as ws:
            for method in ("Runtime.enable", "Console.enable"):
                msg_id += 1
                await ws.send(json.dumps({"id": msg_id, "method": method}))

            async def cdp_eval(expr: str):
                nonlocal msg_id
                msg_id += 1
                target_id = msg_id
                await ws.send(
                    json.dumps(
                        {
                            "id": target_id,
                            "method": "Runtime.evaluate",
                            "params": {
                                "expression": expr,
                                "returnByValue": True,
                                "awaitPromise": True,
                            },
                        }
                    )
                )
                while True:
                    raw = json.loads(await ws.recv())
                    if raw.get("method") == "Runtime.consoleAPICalled":
                        params = raw.get("params", {})
                        if params.get("type") == "error":
                            console_errors.append(str(params))
                    elif raw.get("method") == "Runtime.exceptionThrown":
                        js_exceptions.append(str(raw.get("params")))
                    elif raw.get("id") == target_id:
                        return raw.get("result", {}).get("result", {}).get("value")

            async def wait_eval(expr: str, predicate, timeout: float = 12.0):
                deadline = time.monotonic() + timeout
                last_val = None
                while time.monotonic() < deadline:
                    last_val = await cdp_eval(expr)
                    if predicate(last_val):
                        return last_val
                    await asyncio.sleep(0.15)
                raise AssertionError(
                    f"Timed out waiting for browser condition; last={last_val!r}; "
                    f"console_errors={console_errors!r}; js_exceptions={js_exceptions!r}"
                )

            # 1. Verify topbar has ONLY 2 center tabs, right inspector gone, sidebar layout gone
            shell_check = await wait_eval(
                """
                (() => {
                  const segs = Array.from(
                    document.querySelectorAll('.wb-topbar-center .segmented button')
                  ).map(b => ({mode: b.dataset.mode, text: (b.textContent || '').trim()}));
                  const topActionTexts = Array.from(
                    document.querySelectorAll('.wb-topbar-actions button')
                  ).map(b => (b.textContent || '').trim());
                  const inspectorCount = document.querySelectorAll('.wb-inspector').length;
                  const sidebarSelectTexts = Array.from(
                    document.querySelectorAll('.wb-sidebar select')
                  ).map(s => s.textContent || '');
                  if (segs.length === 0) return null;
                  return {segs, topActionTexts, inspectorCount, sidebarSelectTexts};
                })()
                """,
                lambda v: isinstance(v, dict),
            )
            assert shell_check["segs"] == [
                {"mode": "dual_pdf", "text": "双栏同步校对"},
                {"mode": "bilingual_stream", "text": "流式双语校对"},
            ]
            assert shell_check["inspectorCount"] == 0
            assert not any("导出 HTML" in t for t in shell_check["topActionTexts"])
            assert len(shell_check["sidebarSelectTexts"]) == 3
            assert not any(
                "左右并排" in s or "对照:" in s for s in shell_check["sidebarSelectTexts"]
            )

            # 2. Settings Modal: DeepSeek lock, dynamic pricing, dblclick unlock & OpenAI dropdown
            await cdp_eval("""
                Array.from(document.querySelectorAll('.wb-topbar-actions button'))
                  .find(b => (b.textContent || '').includes('设置'))
                  .click()
            """)
            settings_init = await wait_eval(
                """
                (() => {
                  const m = document.querySelector('[data-modal="settings"]');
                  if (!m) return null;
                  const modelEl = m.querySelector('[data-field="model"]');
                  const inEl = m.querySelector('[data-price-field="input"]');
                  const outEl = m.querySelector('[data-price-field="output"]');
                  if (!modelEl || !inEl || !outEl) return null;
                  return {
                    hasDefaultModelLabel: (m.textContent || '').includes('默认模型'),
                    modelTag: modelEl.tagName,
                    modelValue: modelEl.value,
                    modelDisabled: Boolean(modelEl.disabled),
                    inReadOnly: Boolean(inEl.readOnly),
                    outReadOnly: Boolean(outEl.readOnly),
                    inVal: Number(inEl.value),
                    outVal: Number(outEl.value),
                    modalText: m.textContent || '',
                  };
                })()
                """,
                lambda v: isinstance(v, dict),
            )
            assert settings_init["hasDefaultModelLabel"] is False
            assert settings_init["modelTag"] == "INPUT"
            assert settings_init["modelValue"] == "deepseek-flash"
            assert settings_init["modelDisabled"] is True
            assert settings_init["inReadOnly"] is True
            assert settings_init["outReadOnly"] is True
            assert settings_init["inVal"] in {1.0, 2.0}
            assert settings_init["outVal"] in {4.0, 8.0}
            assert "连点两下可修改" in settings_init["modalText"]

            # Verify SettingsModal viewport containment, sticky header/footer & scrollable body
            # at BOTH 1024x680 and 1280x720!
            async def set_viewport(width: int, height: int) -> None:
                nonlocal msg_id
                msg_id += 1
                await ws.send(
                    json.dumps(
                        {
                            "id": msg_id,
                            "method": "Emulation.setDeviceMetricsOverride",
                            "params": {
                                "width": width,
                                "height": height,
                                "deviceScaleFactor": 1,
                                "mobile": False,
                            },
                        }
                    )
                )
                await wait_eval(
                    "({w: window.innerWidth, h: window.innerHeight})",
                    lambda v: v == {"w": width, "h": height},
                )

            async def clear_viewport() -> None:
                nonlocal msg_id
                msg_id += 1
                await ws.send(
                    json.dumps({"id": msg_id, "method": "Emulation.clearDeviceMetricsOverride"})
                )
                await wait_eval("window.innerWidth", lambda w: w >= 1350)

            for vp_w, vp_h in ((1024, 680), (1280, 720)):
                await set_viewport(vp_w, vp_h)
                modal_geo = await wait_eval(
                    """
                    (() => {
                      const panel = document.querySelector('[data-modal="settings"]');
                      const header = panel?.querySelector('.modal-header');
                      const body = panel?.querySelector('.modal-body');
                      const footer = panel?.querySelector('.modal-footer');
                      const saveBtn = panel?.querySelector('button[type="submit"]');
                      const vlm = panel?.querySelector('[data-section="vlm"]');
                      if (!panel || !header || !body || !footer || !saveBtn || !vlm) return null;
                      body.scrollTop = 0;
                      const pr = panel.getBoundingClientRect();
                      const hr = header.getBoundingClientRect();
                      const br = body.getBoundingClientRect();
                      const fr = footer.getBoundingClientRect();
                      const sr = saveBtn.getBoundingClientRect();
                      const overflowY = getComputedStyle(body).overflowY;
                      const scrollHeight = body.scrollHeight;
                      const clientHeight = body.clientHeight;
                      // Verify save button is unobstructed at its visual center
                      const hitEl = document.elementFromPoint(
                        sr.left + sr.width / 2,
                        sr.top + sr.height / 2
                      );
                      const saveHit = Boolean(
                        hitEl && (hitEl === saveBtn || saveBtn.contains(hitEl))
                      );
                      // Scroll to bottom: VLM reaches view while header/footer stay fixed
                      body.scrollTop = body.scrollHeight;
                      const scrolledTop = body.scrollTop;
                      const vlmRect = vlm.getBoundingClientRect();
                      const hrAfter = header.getBoundingClientRect();
                      const srAfter = saveBtn.getBoundingClientRect();
                      body.scrollTop = 0;
                      return {
                        vw: window.innerWidth,
                        vh: window.innerHeight,
                        panelTop: pr.top,
                        panelBottom: pr.bottom,
                        panelLeft: pr.left,
                        panelRight: pr.right,
                        headerTop: hr.top,
                        headerTopAfter: hrAfter.top,
                        bodyBottom: br.bottom,
                        footerBottom: fr.bottom,
                        saveTop: sr.top,
                        saveBottom: sr.bottom,
                        saveBottomAfter: srAfter.bottom,
                        saveHeight: sr.height,
                        saveHit,
                        overflowY,
                        scrollHeight,
                        clientHeight,
                        scrolledTop,
                        vlmTopAfter: vlmRect.top,
                        vlmBottomAfter: vlmRect.bottom,
                      };
                    })()
                    """,
                    lambda v: isinstance(v, dict),
                )
                assert modal_geo["panelTop"] >= 0, (vp_w, vp_h, modal_geo)
                assert modal_geo["panelBottom"] <= modal_geo["vh"] + 0.5, (vp_w, vp_h, modal_geo)
                assert modal_geo["panelLeft"] >= 0, (vp_w, vp_h, modal_geo)
                assert modal_geo["panelRight"] <= modal_geo["vw"] + 0.5, (vp_w, vp_h, modal_geo)
                assert modal_geo["saveHeight"] >= 24, (vp_w, vp_h, modal_geo)
                assert modal_geo["saveHit"] is True, (vp_w, vp_h, modal_geo)
                assert modal_geo["saveBottom"] <= modal_geo["vh"] + 0.5, (vp_w, vp_h, modal_geo)
                assert modal_geo["footerBottom"] <= modal_geo["vh"] + 0.5, (vp_w, vp_h, modal_geo)
                assert modal_geo["overflowY"] in {"auto", "scroll"}, (vp_w, vp_h, modal_geo)
                assert modal_geo["scrollHeight"] > modal_geo["clientHeight"] + 10, (
                    vp_w,
                    vp_h,
                    modal_geo,
                )
                assert modal_geo["scrolledTop"] > 10, (vp_w, vp_h, modal_geo)
                # Sticky header & footer did not scroll out of bounds
                assert abs(modal_geo["headerTopAfter"] - modal_geo["headerTop"]) < 1.5
                assert modal_geo["saveBottomAfter"] <= modal_geo["vh"] + 0.5
                # VLM section reached cleanly inside scrollable modal-body viewport
                assert modal_geo["vlmBottomAfter"] <= modal_geo["bodyBottom"] + 2.0, (
                    vp_w,
                    vp_h,
                    modal_geo,
                )

            await clear_viewport()

            # Verify Escape closes SettingsModal, QualityCostModal, and GlossaryTMDrawer cleanly,
            # and verify QualityCostModal & GlossaryTMDrawer fit inside 1024x680 viewport too!
            async def press_escape() -> None:
                nonlocal msg_id
                for ev_type in ("keyDown", "keyUp"):
                    msg_id += 1
                    await ws.send(
                        json.dumps(
                            {
                                "id": msg_id,
                                "method": "Input.dispatchKeyEvent",
                                "params": {"type": ev_type, "key": "Escape", "code": "Escape"},
                            }
                        )
                    )

            await press_escape()
            await wait_eval(
                "Boolean(document.querySelector('[data-modal=\"settings\"]'))",
                lambda v: v is False,
            )

            await set_viewport(1024, 680)
            for btn_label, modal_name in (("质量与费用", "quality"), ("术语与记忆", "glossary")):
                await cdp_eval(f"""
                    Array.from(document.querySelectorAll('.wb-topbar-actions button'))
                      .find(b => (b.textContent || '').includes('{btn_label}'))
                      .click()
                """)
                m_geo = await wait_eval(
                    f"""
                    (() => {{
                      const p = document.querySelector('[data-modal="{modal_name}"]');
                      const b = p?.querySelector('.modal-body');
                      if (!p || !b) return null;
                      const pr = p.getBoundingClientRect();
                      return {{
                        top: pr.top, bottom: pr.bottom, left: pr.left, right: pr.right,
                        vw: window.innerWidth, vh: window.innerHeight,
                        overflowY: getComputedStyle(b).overflowY,
                      }};
                    }})()
                    """,
                    lambda v: isinstance(v, dict),
                )
                assert m_geo["top"] >= 0 and m_geo["bottom"] <= m_geo["vh"] + 0.5, m_geo
                assert m_geo["left"] >= 0 and m_geo["right"] <= m_geo["vw"] + 0.5, m_geo
                assert m_geo["overflowY"] in {"auto", "scroll"}, m_geo
                await press_escape()
                await wait_eval(
                    f"Boolean(document.querySelector('[data-modal=\"{modal_name}\"]'))",
                    lambda v: v is False,
                )

            await clear_viewport()
            # Re-open Settings to continue single-click / double-click / OpenAI verification
            await cdp_eval("""
                Array.from(document.querySelectorAll('.wb-topbar-actions button'))
                  .find(b => (b.textContent || '').includes('设置'))
                  .click()
            """)
            await wait_eval(
                "Boolean(document.querySelector('[data-modal=\"settings\"]'))",
                lambda v: v is True,
            )

            # Single-click MUST keep price inputs locked read-only
            await cdp_eval("""
                (() => {
                  document.querySelector('[data-price-field="input"]').click();
                  document.querySelector('[data-price-field="output"]').click();
                })()
            """)
            still_locked = await cdp_eval("""
                ({
                  inRO: document.querySelector('[data-price-field="input"]').readOnly,
                  outRO: document.querySelector('[data-price-field="output"]').readOnly,
                })
            """)
            assert still_locked == {"inRO": True, "outRO": True}

            # Double-click unlocks BOTH price inputs -> edit -> save -> reopen stays locked!
            await cdp_eval("""
                (() => {
                  const inEl = document.querySelector('[data-price-field="input"]');
                  const outEl = document.querySelector('[data-price-field="output"]');
                  inEl.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
                  outEl.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
                })()
            """)
            unlocked = await wait_eval(
                """
                ({
                  inRO: document.querySelector('[data-price-field="input"]').readOnly,
                  outRO: document.querySelector('[data-price-field="output"]').readOnly,
                })
                """,
                lambda v: isinstance(v, dict) and v["inRO"] is False and v["outRO"] is False,
            )
            assert unlocked == {"inRO": False, "outRO": False}

            await cdp_eval("""
                (() => {
                  const inEl = document.querySelector('[data-price-field="input"]');
                  const outEl = document.querySelector('[data-price-field="output"]');
                  const p = HTMLInputElement.prototype;
                  const setter = Object.getOwnPropertyDescriptor(p, 'value').set;
                  setter.call(inEl, '1.8');
                  inEl.dispatchEvent(new Event('input', { bubbles: true }));
                  inEl.dispatchEvent(new Event('change', { bubbles: true }));
                  setter.call(outEl, '6.5');
                  outEl.dispatchEvent(new Event('input', { bubbles: true }));
                  outEl.dispatchEvent(new Event('change', { bubbles: true }));
                })()
            """)
            await wait_eval(
                """
                ({
                  inVal: document.querySelector('[data-price-field="input"]')?.value,
                  outVal: document.querySelector('[data-price-field="output"]')?.value,
                })
                """,
                lambda v: v == {"inVal": "1.8", "outVal": "6.5"},
            )
            submit_sel = '[data-modal="settings"] button[type="submit"]'
            await cdp_eval(f"document.querySelector('{submit_sel}').click()")
            await wait_eval(
                "Boolean(document.querySelector('[data-modal=\"settings\"]'))",
                lambda v: v is False,
            )

            # Re-open Settings: custom prices persisted AND inputs start locked read-only again!
            await cdp_eval("""
                Array.from(document.querySelectorAll('.wb-topbar-actions button'))
                  .find(b => (b.textContent || '').includes('设置'))
                  .click()
            """)
            reopened_manual = await wait_eval(
                """
                (() => {
                  const m = document.querySelector('[data-modal="settings"]');
                  const inEl = m?.querySelector('[data-price-field="input"]');
                  const outEl = m?.querySelector('[data-price-field="output"]');
                  if (!inEl || !outEl) return null;
                  return {
                    inRO: Boolean(inEl.readOnly),
                    outRO: Boolean(outEl.readOnly),
                    inVal: Number(inEl.value),
                    outVal: Number(outEl.value),
                  };
                })()
                """,
                lambda v: isinstance(v, dict) and v["inVal"] == 1.8 and v["outVal"] == 6.5,
            )
            assert reopened_manual["inRO"] is True
            assert reopened_manual["outRO"] is True

            # Click "恢复自动时段单价" -> restores auto prices & re-locks inputs
            await cdp_eval("document.querySelector('[data-action=\"reset-auto-pricing\"]').click()")
            relocked = await wait_eval(
                """
                ({
                  inRO: document.querySelector('[data-price-field="input"]').readOnly,
                  outRO: document.querySelector('[data-price-field="output"]').readOnly,
                  inVal: Number(document.querySelector('[data-price-field="input"]').value),
                  outVal: Number(document.querySelector('[data-price-field="output"]').value),
                })
                """,
                lambda v: (
                    isinstance(v, dict)
                    and v["inRO"] is True
                    and v["outRO"] is True
                    and v["inVal"] in {1.0, 2.0}
                    and v["outVal"] in {4.0, 8.0}
                ),
            )
            assert relocked["inRO"] is True

            # Switch Provider to openai -> selectable dropdown starts empty (NO forced default!)
            await cdp_eval("""
                (() => {
                  const sel = document.querySelector(
                    '[data-modal="settings"] [data-field="provider"]'
                  );
                  const p = HTMLSelectElement.prototype;
                  const setter = Object.getOwnPropertyDescriptor(p, 'value').set;
                  setter.call(sel, 'openai');
                  sel.dispatchEvent(new Event('change', { bubbles: true }));
                })()
            """)
            openai_state = await wait_eval(
                """
                (() => {
                  const m = document.querySelector('[data-modal="settings"]');
                  const modelEl = m?.querySelector('[data-field="model"]');
                  if (!modelEl || modelEl.tagName !== 'SELECT') return null;
                  const opts = Array.from(modelEl.options).map(o => o.value);
                  return {value: modelEl.value, opts};
                })()
                """,
                lambda v: isinstance(v, dict),
            )
            assert openai_state["value"] == ""
            assert "gpt-4o" in openai_state["opts"]
            assert "gpt-4.1" in openai_state["opts"]
            assert "deepseek-chat" not in openai_state["opts"]

            # Submitting OpenAI with empty model is blocked by inline validation
            await cdp_eval(f"document.querySelector('{submit_sel}').click()")
            val_msg = await wait_eval(
                "document.querySelector('[data-modal=\"settings\"]')?.textContent || ''",
                lambda txt: "请先为当前服务商选择一个模型" in txt,
            )
            assert "请先为当前服务商选择一个模型" in val_msg

            # Switch back to DeepSeek, restore auto pricing, and save cleanly
            await cdp_eval("""
                (() => {
                  const sel = document.querySelector(
                    '[data-modal="settings"] [data-field="provider"]'
                  );
                  const p = HTMLSelectElement.prototype;
                  const setter = Object.getOwnPropertyDescriptor(p, 'value').set;
                  setter.call(sel, 'deepseek');
                  sel.dispatchEvent(new Event('change', { bubbles: true }));
                })()
            """)
            await wait_eval(
                "document.querySelector('[data-modal=\"settings\"] [data-field=\"model\"]')?.value",
                lambda v: v == "deepseek-flash",
            )
            await cdp_eval("document.querySelector('[data-action=\"reset-auto-pricing\"]').click()")
            await cdp_eval(f"document.querySelector('{submit_sel}').click()")
            await wait_eval(
                "Boolean(document.querySelector('[data-modal=\"settings\"]'))",
                lambda v: v is False,
            )

            # 3. Upload & complete a 3-page Track B PDF job with realistic long title
            long_pdf_name = (
                "1. Understanding Human-AI Collaboration in Music Therapy "
                "Through Co-Design with Therapists.pdf"
            )
            hdrs = {"X-Workbench-Token": runner.auth_token}
            with httpx.Client(trust_env=False, timeout=30.0) as hc:
                up = hc.post(
                    f"{runner.base_url}/api/jobs/upload",
                    headers=hdrs,
                    files={"file": (long_pdf_name, pdf_path.read_bytes(), "application/pdf")},
                    data={
                        "source_lang": "en",
                        "target_lang": "zh",
                        "enable_yolo": "false",
                        "enable_ocr": "false",
                        "bilingual_layout": "side_by_side",
                    },
                )
                assert up.status_code == 201
                pdf_jid = up.json()["job"]["job_id"]
                for _ in range(120):
                    jb = hc.get(f"{runner.base_url}/api/jobs/{pdf_jid}", headers=hdrs).json()["job"]
                    if jb["status"] in {"completed", "failed"}:
                        break
                    await asyncio.sleep(0.1)
                assert jb["status"] == "completed"

            # Verify topbar geometry at 1440x900 & 1024x680 and full remaining viewer width
            async def check_topbar_and_layout() -> None:
                geo = await wait_eval(
                    """
                    (() => {
                      const bar = document.querySelector('.wb-topbar')?.getBoundingClientRect();
                      const brand = document.querySelector('.wb-brand')?.getBoundingClientRect();
                      const center = document.querySelector('.wb-topbar-center')
                        ?.getBoundingClientRect();
                      const actions = document.querySelector('.wb-topbar-actions')
                        ?.getBoundingClientRect();
                      const main = document.querySelector('.wb-main')?.getBoundingClientRect();
                      const btns = Array.from(
                        document.querySelectorAll('.wb-topbar-center .segmented button')
                      ).map(b => {
                        const r = b.getBoundingClientRect();
                        return {y: r.y, h: r.height};
                      });
                      if (!bar || !brand || !center || !actions || !main || btns.length !== 2) {
                        return null;
                      }
                      return {
                        vw: window.innerWidth, tbH: bar.height,
                        brandRight: brand.right, centerLeft: center.left,
                        centerRight: center.right, actionsLeft: actions.left,
                        actionsRight: actions.right, mainRight: main.right,
                        inspectorCount: document.querySelectorAll('.wb-inspector').length,
                        btns,
                      };
                    })()
                    """,
                    lambda v: isinstance(v, dict),
                )
                assert geo["inspectorCount"] == 0
                assert geo["mainRight"] >= geo["vw"] - 2.0, geo
                assert geo["brandRight"] <= geo["centerLeft"] + 1.0, geo
                assert geo["centerRight"] <= geo["actionsLeft"] + 1.0, geo
                assert geo["actionsRight"] <= geo["vw"] + 1.0, geo
                for btn in geo["btns"]:
                    assert btn["y"] >= 0 and btn["y"] + btn["h"] <= geo["tbH"] + 1.0, geo
                    assert btn["h"] <= 34.0, geo

            await check_topbar_and_layout()
            msg_id += 1
            await ws.send(
                json.dumps(
                    {
                        "id": msg_id,
                        "method": "Emulation.setDeviceMetricsOverride",
                        "params": {
                            "width": 1024,
                            "height": 680,
                            "deviceScaleFactor": 1,
                            "mobile": False,
                        },
                    }
                )
            )
            await wait_eval("window.innerWidth", lambda w: w == 1024)
            await check_topbar_and_layout()
            msg_id += 1
            await ws.send(
                json.dumps({"id": msg_id, "method": "Emulation.clearDeviceMetricsOverride"})
            )
            await wait_eval("window.innerWidth", lambda w: w >= 1350)

            # 4. In-place paragraph editing inside 流式双语校对 (zero right sidebar!)
            await cdp_eval(
                "document.querySelector('button[data-mode=\"bilingual_stream\"]').click()"
            )
            target_bid = await wait_eval(
                """
                (() => {
                  const rows = Array.from(
                    document.querySelectorAll('.bilingual-row[data-block-id]')
                  );
                  const target = rows.find(r => (r.textContent || '').includes('algebra'));
                  if (!target) return null;
                  target.click();
                  return target.dataset.blockId;
                })()
                """,
                lambda v: isinstance(v, str) and len(v) > 0,
            )
            inline_sentinel = "流式就地精修回写校验九五二七"
            await wait_eval(
                f"Boolean(document.querySelector('[data-inline-editor=\"{target_bid}\"]'))",
                lambda ok: ok is True,
            )
            assert await cdp_eval("document.querySelectorAll('.wb-inspector').length") == 0

            await cdp_eval(f"""
                (() => {{
                  const ta = document.querySelector('[data-inline-textarea="{target_bid}"]');
                  const p = HTMLTextAreaElement.prototype;
                  const setter = Object.getOwnPropertyDescriptor(p, 'value').set;
                  setter.call(ta, '{inline_sentinel}');
                  ta.dispatchEvent(new Event('input', {{ bubbles: true }}));
                  ta.dispatchEvent(new Event('change', {{ bubbles: true }}));
                }})()
            """)
            await cdp_eval(f"document.querySelector('[data-inline-save=\"{target_bid}\"]').click()")
            await wait_eval(
                f"""
                (() => {{
                  const ed = document.querySelector('[data-inline-editor="{target_bid}"]');
                  const sel = '.bilingual-row[data-block-id="{target_bid}"]';
                  const row = document.querySelector(sel);
                  const txt = row ? (row.textContent || '') : '';
                  return !ed && txt.includes('{inline_sentinel}');
                }})()
                """,
                lambda ok: ok is True,
                timeout=15.0,
            )

            # Verify partial writeback persisted edited text into translated PDF on disk!
            with httpx.Client(trust_env=False, timeout=15.0) as hc:
                tr_pdf_resp = hc.get(
                    f"{runner.base_url}/api/jobs/{pdf_jid}/files/translated_pdf",
                    headers=hdrs,
                )
                assert tr_pdf_resp.status_code == 200
                with pymupdf.open(stream=tr_pdf_resp.content, filetype="pdf") as tdoc:
                    p1_text = unicodedata.normalize("NFKC", tdoc[1].get_text())
                    assert inline_sentinel in p1_text

            # 5. Full-page ExportPage with live PDF/HTML previews & ZERO automatic exports
            assert not list(exports_dir.glob("*"))
            await cdp_eval("document.querySelector('[data-action=\"open-export-page\"]').click()")
            export_page_state = await wait_eval(
                """
                (() => {
                  const page = document.querySelector('[data-page="export"]');
                  if (!page) return null;
                  const rect = page.getBoundingClientRect();
                  const exportBtn = document.querySelector('[data-action="open-export-page"]');
                  const activeTabs = Array.from(
                    document.querySelectorAll('.wb-topbar-center .segmented button.active')
                  ).length;
                  return {
                    hasOldModal: Boolean(document.querySelector('[data-modal="export"]')),
                    vw: window.innerWidth,
                    vh: window.innerHeight,
                    pageWidth: rect.width,
                    pageHeight: rect.height,
                    exportBtnActive: Boolean(exportBtn?.classList.contains('active')),
                    exportBtnPressed: exportBtn?.getAttribute('aria-pressed'),
                    activeTabs,
                    hasCat1: Boolean(page.querySelector('[data-export-category="translated"]')),
                    hasCat2: Boolean(page.querySelector('[data-export-category="bilingual_pdf"]')),
                    hasCat3: Boolean(
                      page.querySelector('[data-export-category="bilingual_reflow_pdf"]')
                    ),
                    hasHtml: Boolean(page.querySelector('[data-export-category="bilingual_html"]')),
                    text: page.textContent || '',
                  };
                })()
                """,
                lambda v: isinstance(v, dict),
            )
            assert export_page_state["hasOldModal"] is False
            assert export_page_state["pageWidth"] >= export_page_state["vw"] - 2.0
            assert export_page_state["pageHeight"] >= export_page_state["vh"] - 60.0
            assert export_page_state["exportBtnActive"] is True
            assert export_page_state["exportBtnPressed"] == "true"
            assert export_page_state["activeTabs"] == 0
            assert export_page_state["hasCat1"] is True
            assert export_page_state["hasCat2"] is True
            assert export_page_state["hasCat3"] is True
            assert export_page_state["hasHtml"] is True
            assert "第一类" in export_page_state["text"] and "译文版" in export_page_state["text"]
            assert (
                "第二类" in export_page_state["text"]
                and "双语拼版 PDF" in export_page_state["text"]
            )
            assert (
                "第三类" in export_page_state["text"]
                and "流式双语 PDF" in export_page_state["text"]
            )

            # Category 1: Live translated PDF preview, page nav & zoom, ZERO auto-export
            cat1_preview = await wait_eval(
                """
                (() => {
                  const pane = document.querySelector(
                    '[data-export-preview="translated"] .pdf-pane'
                  );
                  const canvas = pane?.querySelector('canvas');
                  if (!pane || pane.dataset.pdfCanvasReady !== 'true' || !canvas) return null;
                  return {
                    pages: Number(pane.dataset.pdfPages || 0),
                    zoom: Number(pane.dataset.pdfZoom || 0),
                    cw: canvas.width,
                    ch: canvas.height,
                  };
                })()
                """,
                lambda v: isinstance(v, dict) and v["pages"] == 3 and v["cw"] > 0 and v["ch"] > 0,
                timeout=15.0,
            )
            assert cat1_preview["pages"] == 3
            await cdp_eval("document.querySelector('[data-preview-nav=\"next\"]').click()")
            await wait_eval(
                "document.querySelector('[data-preview-page-indicator]')?.textContent || ''",
                lambda txt: "第 2 / 3 页" in txt,
            )
            await cdp_eval("document.querySelector('[data-preview-nav=\"prev\"]').click()")
            await wait_eval(
                "document.querySelector('[data-preview-page-indicator]')?.textContent || ''",
                lambda txt: "第 1 / 3 页" in txt,
            )
            await cdp_eval("document.querySelector('[data-preview-zoom=\"in\"]').click()")
            cat1_zoomed = await wait_eval(
                """
                Number(
                  document.querySelector(
                    '[data-export-preview="translated"] .pdf-pane'
                  )?.dataset.pdfZoom || 0
                )
                """,
                lambda z: z > cat1_preview["zoom"] + 0.05,
            )
            assert cat1_zoomed > cat1_preview["zoom"]

            # Still ZERO automatic exports after opening ExportPage and previewing!
            await asyncio.sleep(0.35)
            assert list(exports_dir.glob("*")) == []

            # Explicit manual export of Category 1 (translated PDF)
            await cdp_eval("document.querySelector('[data-export-action=\"translated\"]').click()")
            await wait_eval(
                "document.querySelector('[data-export-result]')?.dataset.exportResult || ''",
                lambda k: k == "translated_pdf",
            )
            assert len(list(exports_dir.glob("*.pdf"))) == 1

            # Category 2: Preview wide side_by_side bilingual PDF -> auto-fits width cleanly!
            # Also verify Track B PDF strictly exposes ONLY the 3 PDF layouts (no latex_inline).
            await cdp_eval(
                "document.querySelector('[data-export-category=\"bilingual_pdf\"]').click()"
            )
            cat2_pdf_opts = await cdp_eval("""
                Array.from(
                  document.querySelectorAll('[data-export-layout="bilingual_pdf"] option')
                ).map(o => o.value)
            """)
            assert cat2_pdf_opts == ["side_by_side", "interleaved", "top_bottom"]
            cat2_side = await wait_eval(
                """
                (() => {
                  const pane = document.querySelector(
                    '[data-export-preview="bilingual_pdf"] .pdf-pane'
                  );
                  const scrollArea = pane?.querySelector('.pdf-scroll-area');
                  const canvas = pane?.querySelector('canvas');
                  if (!pane || pane.dataset.pdfCanvasReady !== 'true' || !scrollArea || !canvas) {
                    return null;
                  }
                  const cr = canvas.getBoundingClientRect();
                  return {
                    pages: Number(pane.dataset.pdfPages || 0),
                    zoom: Number(pane.dataset.pdfZoom || 0),
                    canvasVisW: cr.width,
                    scrollAreaW: scrollArea.clientWidth,
                  };
                })()
                """,
                lambda v: (
                    isinstance(v, dict)
                    and v["pages"] == 3
                    and v["canvasVisW"] > 0
                    and v["canvasVisW"] <= v["scrollAreaW"] + 4.0
                ),
                timeout=15.0,
            )
            assert cat2_side["zoom"] < 1.0, cat2_side
            assert cat2_side["zoom"] < cat1_zoomed, (cat2_side, cat1_zoomed)

            # Shrinking viewport 1440x900 -> 1024x680 MUST auto-refit wide side_by_side spread
            # cleanly without horizontal clipping, and keep preview toolbar on a single row!
            await set_viewport(1024, 680)
            cat2_resized = await wait_eval(
                """
                (() => {
                  const pane = document.querySelector(
                    '[data-export-preview="bilingual_pdf"] .pdf-pane'
                  );
                  const scrollArea = pane?.querySelector('.pdf-scroll-area');
                  const canvas = pane?.querySelector('canvas');
                  const tb = document.querySelector('.export-preview-toolbar');
                  const tbBtn = tb?.querySelector('[data-export-toolbar-action]');
                  if (
                    !pane || pane.dataset.pdfCanvasReady !== 'true' || !scrollArea || !canvas ||
                    !tb || !tbBtn
                  ) {
                    return null;
                  }
                  const cr = canvas.getBoundingClientRect();
                  const tbr = tb.getBoundingClientRect();
                  const br = tbBtn.getBoundingClientRect();
                  return {
                    zoom: Number(pane.dataset.pdfZoom || 0),
                    canvasVisW: cr.width,
                    scrollAreaW: scrollArea.clientWidth,
                    tbHeight: tbr.height,
                    tbBtnRight: br.right,
                    vw: window.innerWidth,
                  };
                })()
                """,
                lambda v: (
                    isinstance(v, dict)
                    and v["zoom"] < cat2_side["zoom"] - 0.05
                    and v["canvasVisW"] <= v["scrollAreaW"] + 4.0
                ),
                timeout=12.0,
            )
            assert cat2_resized["canvasVisW"] <= cat2_resized["scrollAreaW"] + 4.0, cat2_resized
            assert cat2_resized["tbBtnRight"] <= cat2_resized["vw"] + 1.0, cat2_resized
            assert cat2_resized["tbHeight"] <= 52.0, cat2_resized
            await clear_viewport()

            # Switch layout to interleaved -> auto-rebuilds to 6 pages, ZERO auto-export!
            await cdp_eval("""
                (() => {
                  const sel = document.querySelector('[data-export-layout="bilingual_pdf"]');
                  const p = HTMLSelectElement.prototype;
                  const setter = Object.getOwnPropertyDescriptor(p, 'value').set;
                  setter.call(sel, 'interleaved');
                  sel.dispatchEvent(new Event('change', { bubbles: true }));
                })()
            """)
            cat2_interleaved = await wait_eval(
                """
                (() => {
                  const pane = document.querySelector(
                    '[data-export-preview="bilingual_pdf"] .pdf-pane'
                  );
                  if (!pane || pane.dataset.pdfCanvasReady !== 'true') return null;
                  return {
                    pages: Number(pane.dataset.pdfPages || 0),
                    zoom: Number(pane.dataset.pdfZoom || 0),
                  };
                })()
                """,
                lambda v: isinstance(v, dict) and v["pages"] == 6,
                timeout=15.0,
            )
            assert cat2_interleaved["pages"] == 6
            # Still NO interleaved file written to data/exports/ before explicit export click!
            assert list(exports_dir.glob("*interleaved*.pdf")) == []

            # Now explicitly export Category 2 (interleaved bilingual PDF)
            await cdp_eval(
                "document.querySelector('[data-export-action=\"bilingual_pdf\"]').click()"
            )
            bi_exp_path = await wait_eval(
                """
                (() => {
                  const res = document.querySelector('[data-export-result="bilingual_pdf"]');
                  return res ? (res.textContent || '') : '';
                })()
                """,
                lambda txt: "interleaved" in txt and ".pdf" in txt,
                timeout=15.0,
            )
            assert "interleaved" in bi_exp_path
            interleaved_files = list(exports_dir.glob("*interleaved*.pdf"))
            assert len(interleaved_files) == 1
            with pymupdf.open(str(interleaved_files[0])) as idoc:
                assert len(idoc) == 6

            # Category 3: Delete reflow PDF on disk, refresh via back+reopen -> verify '生成预览'
            # builds live preview WITHOUT auto-exporting, then explicit export succeeds!
            pdf_manifest = runner.app.state.workbench.workspace.load_manifest(pdf_jid)
            assert pdf_manifest is not None and pdf_manifest.bilingual_reflow_pdf_path
            Path(pdf_manifest.bilingual_reflow_pdf_path).unlink()

            await cdp_eval("document.querySelector('[data-action=\"back-to-proofread\"]').click()")
            await wait_eval(
                "Boolean(document.querySelector('[data-page=\"export\"]'))",
                lambda v: v is False,
            )
            await cdp_eval("document.querySelector('[data-action=\"open-export-page\"]').click()")
            await wait_eval(
                "Boolean(document.querySelector('[data-page=\"export\"]'))",
                lambda v: v is True,
            )
            await cdp_eval(
                "document.querySelector('[data-export-category=\"bilingual_reflow_pdf\"]').click()"
            )
            await wait_eval(
                "Boolean(document.querySelector('[data-preview-build=\"bilingual_reflow_pdf\"]'))",
                lambda ok: ok is True,
                timeout=10.0,
            )
            await cdp_eval(
                "document.querySelector('[data-preview-build=\"bilingual_reflow_pdf\"]').click()"
            )
            cat3_preview = await wait_eval(
                """
                (() => {
                  const pane = document.querySelector(
                    '[data-export-preview="bilingual_reflow_pdf"] .pdf-pane'
                  );
                  const canvas = pane?.querySelector('canvas');
                  if (!pane || pane.dataset.pdfCanvasReady !== 'true' || !canvas) return null;
                  return {pages: Number(pane.dataset.pdfPages || 0), cw: canvas.width};
                })()
                """,
                lambda v: isinstance(v, dict) and v["pages"] >= 1 and v["cw"] > 0,
                timeout=15.0,
            )
            assert cat3_preview["pages"] >= 1
            # Preview generation MUST NOT auto-export!
            assert list(exports_dir.glob("*bilingual_reflow*.pdf")) == []

            await cdp_eval(
                "document.querySelector('[data-export-action=\"bilingual_reflow_pdf\"]').click()"
            )
            await wait_eval(
                "document.querySelector('[data-export-result]')?.dataset.exportResult || ''",
                lambda k: k == "bilingual_reflow_pdf",
                timeout=15.0,
            )
            assert len(list(exports_dir.glob("*bilingual_reflow*.pdf"))) == 1

            # Auxiliary: Live Bilingual HTML iframe preview -> ZERO auto-export -> explicit export!
            await cdp_eval(
                "document.querySelector('[data-export-category=\"bilingual_html\"]').click()"
            )
            html_iframe = await wait_eval(
                """
                (() => {
                  const frame = document.querySelector('[data-preview-iframe="bilingual_html"]');
                  if (!frame) return null;
                  const r = frame.getBoundingClientRect();
                  const docStr = frame.getAttribute('srcdoc') || '';
                  if (!docStr || r.width < 200 || r.height < 150) return null;
                  return {
                    w: r.width,
                    h: r.height,
                    hasTitle: docStr.includes('Bilingual Reading Edition'),
                    hasEditedText: docStr.includes('流式就地精修回写校验九五二七'),
                  };
                })()
                """,
                lambda v: isinstance(v, dict),
                timeout=12.0,
            )
            assert html_iframe["hasTitle"] is True
            assert html_iframe["hasEditedText"] is True
            assert list(exports_dir.glob("*.html")) == []

            await cdp_eval(
                "document.querySelector('[data-export-action=\"bilingual_html\"]').click()"
            )
            await wait_eval(
                "document.querySelector('[data-export-result]')?.dataset.exportResult || ''",
                lambda k: k == "bilingual_html",
                timeout=15.0,
            )
            assert len(list(exports_dir.glob("*.html"))) == 1

            # Verify ExportPage fits cleanly at 1024x680 with zero right-edge clipping
            await set_viewport(1024, 680)
            exp_narrow = await wait_eval(
                """
                (() => {
                  const page = document.querySelector('[data-page="export"]');
                  const sidebar = page?.querySelector('.export-sidebar');
                  const main = page?.querySelector('.export-preview-main');
                  const tbBtn = page?.querySelector('[data-export-toolbar-action]');
                  if (!page || !sidebar || !main || !tbBtn) return null;
                  const pr = page.getBoundingClientRect();
                  const sr = sidebar.getBoundingClientRect();
                  const mr = main.getBoundingClientRect();
                  const br = tbBtn.getBoundingClientRect();
                  return {
                    vw: window.innerWidth,
                    vh: window.innerHeight,
                    pageRight: pr.right,
                    pageBottom: pr.bottom,
                    sidebarWidth: sr.width,
                    mainWidth: mr.width,
                    tbBtnRight: br.right,
                  };
                })()
                """,
                lambda v: isinstance(v, dict),
            )
            assert exp_narrow["pageRight"] <= exp_narrow["vw"] + 1.0, exp_narrow
            assert exp_narrow["pageBottom"] <= exp_narrow["vh"] + 1.0, exp_narrow
            assert exp_narrow["tbBtnRight"] <= exp_narrow["vw"] + 1.0, exp_narrow
            assert exp_narrow["mainWidth"] >= 600, exp_narrow
            await clear_viewport()

            # Verify seamless switching back via topbar tabs ('双栏同步校对' & '流式双语校对')
            await cdp_eval("document.querySelector('button[data-mode=\"dual_pdf\"]').click()")
            await wait_eval(
                """
                ({
                  inExport: Boolean(document.querySelector('[data-page="export"]')),
                  dualActive: document.querySelector('button[data-mode="dual_pdf"]')
                    ?.classList.contains('active'),
                  hasSidebar: Boolean(document.querySelector('.wb-sidebar')),
                })
                """,
                lambda v: v == {"inExport": False, "dualActive": True, "hasSidebar": True},
            )
            # Confirm shared PdfCanvasPane renders both Original & Translated PDFs in DualPaneViewer
            dual_ready = await wait_eval(
                """
                (() => {
                  const panes = Array.from(document.querySelectorAll('.dual-pane-grid .pdf-pane'));
                  if (panes.length !== 2) return null;
                  return panes.map(p => ({
                    ready: p.dataset.pdfCanvasReady === 'true',
                    pages: Number(p.dataset.pdfPages || 0),
                  }));
                })()
                """,
                lambda v: (
                    isinstance(v, list)
                    and len(v) == 2
                    and all(p["ready"] and p["pages"] == 3 for p in v)
                ),
                timeout=15.0,
            )
            assert len(dual_ready) == 2

            await cdp_eval("document.querySelector('[data-action=\"open-export-page\"]').click()")
            await wait_eval(
                "Boolean(document.querySelector('[data-page=\"export\"]'))",
                lambda v: v is True,
            )
            await cdp_eval(
                "document.querySelector('button[data-mode=\"bilingual_stream\"]').click()"
            )
            await wait_eval(
                """
                ({
                  inExport: Boolean(document.querySelector('[data-page="export"]')),
                  streamActive: document.querySelector('button[data-mode="bilingual_stream"]')
                    ?.classList.contains('active'),
                })
                """,
                lambda v: v == {"inExport": False, "streamActive": True},
            )

            # 6. Track C Markdown: Track C preview, Cat 2 disabled, Cat 3 & HTML preview + export
            with httpx.Client(trust_env=False, timeout=30.0) as hc:
                up2 = hc.post(
                    f"{runner.base_url}/api/jobs/upload",
                    headers=hdrs,
                    files={
                        "file": (
                            "cdp_notes.md",
                            b"# CDP Notes\n\nMarkdown export page preview verification.\n",
                            "text/markdown",
                        )
                    },
                    data={"source_lang": "en", "target_lang": "zh"},
                )
                assert up2.status_code == 201
                md_jid = up2.json()["job"]["job_id"]
                for _ in range(120):
                    jb2 = hc.get(f"{runner.base_url}/api/jobs/{md_jid}", headers=hdrs).json()["job"]
                    if jb2["status"] in {"completed", "failed"}:
                        break
                    await asyncio.sleep(0.1)
                assert jb2["status"] == "completed"

            await wait_eval(
                """
                (() => {
                  const cards = Array.from(document.querySelectorAll('.job-card'));
                  const mdCard = cards.find(el => (el.textContent || '').includes('cdp_notes'));
                  if (!mdCard) return false;
                  mdCard.click();
                  return true;
                })()
                """,
                lambda ok: ok is True,
            )
            await cdp_eval("document.querySelector('[data-action=\"open-export-page\"]').click()")
            md_page = await wait_eval(
                """
                (() => {
                  const p = document.querySelector('[data-page="export"]');
                  if (!p || !(p.textContent || '').includes('cdp_notes')) return null;
                  const biBtn = p.querySelector('[data-export-action="bilingual_pdf"]');
                  const rfBtn = p.querySelector('[data-export-action="bilingual_reflow_pdf"]');
                  const trackC = p.querySelector('[data-trackc-preview="true"]');
                  return {
                    biDisabled: Boolean(biBtn?.disabled),
                    rfDisabled: Boolean(rfBtn?.disabled),
                    hasTrackCPreview: Boolean(trackC),
                    text: p.textContent || '',
                  };
                })()
                """,
                lambda v: isinstance(v, dict) and v["hasTrackCPreview"] is True,
            )
            assert md_page["biDisabled"] is True
            assert md_page["rfDisabled"] is False
            assert "第三类" in md_page["text"]

            # Preview Category 3 reflow PDF for Track C Markdown, then export!
            await cdp_eval(
                "document.querySelector('[data-export-category=\"bilingual_reflow_pdf\"]').click()"
            )
            await wait_eval(
                """
                document.querySelector(
                  '[data-export-preview="bilingual_reflow_pdf"] .pdf-pane'
                )?.dataset.pdfCanvasReady
                """,
                lambda r: r == "true",
                timeout=15.0,
            )
            await cdp_eval(
                "document.querySelector('[data-export-action=\"bilingual_reflow_pdf\"]').click()"
            )
            await wait_eval(
                "document.querySelector('[data-export-result]')?.dataset.exportResult || ''",
                lambda k: k == "bilingual_reflow_pdf",
                timeout=15.0,
            )
            assert len(list(exports_dir.glob("cdp_notes*bilingual_reflow*.pdf"))) == 1

            # Also verify HTML preview works cleanly for Track C Markdown
            await cdp_eval(
                "document.querySelector('[data-export-category=\"bilingual_html\"]').click()"
            )
            await wait_eval(
                "Boolean(document.querySelector('[data-preview-iframe=\"bilingual_html\"]')?.getAttribute('srcdoc'))",
                lambda ok: ok is True,
                timeout=12.0,
            )

            # 7. Multi-job switcher inside ExportPage: switch between PDF, Track C Markdown,
            #    non-completed awaiting_glossary_review job, and Track A LaTeX (if available)
            with httpx.Client(trust_env=False, timeout=60.0) as hc:
                up_wait = hc.post(
                    f"{runner.base_url}/api/jobs/upload",
                    headers=hdrs,
                    files={
                        "file": (
                            "cdp_wait.md",
                            b"# Waiting Job\n\nGlossary review pause check.\n",
                            "text/markdown",
                        )
                    },
                    data={
                        "source_lang": "en",
                        "target_lang": "zh",
                        "pause_for_glossary_review": "true",
                    },
                )
                assert up_wait.status_code == 201
                wait_jid = up_wait.json()["job"]["job_id"]
                for _ in range(120):
                    jw = hc.get(f"{runner.base_url}/api/jobs/{wait_jid}", headers=hdrs).json()[
                        "job"
                    ]
                    if jw["status"] in {"awaiting_glossary_review", "completed", "failed"}:
                        break
                    await asyncio.sleep(0.1)
                assert jw["status"] == "awaiting_glossary_review"

                from app.tracks.latex.compiler import discover_texlive_toolchain

                tex_jid: str | None = None
                if discover_texlive_toolchain().available:
                    tex_src = (
                        "\\documentclass{article}\n"
                        "\\title{CDP LaTeX Export Preview}\n"
                        "\\author{Tester}\n"
                        "\\begin{document}\n"
                        "\\maketitle\n"
                        "\\section{Intro}\n"
                        "Track A LaTeX export page preview verification paragraph.\n"
                        "\\end{document}\n"
                    )
                    up_tex = hc.post(
                        f"{runner.base_url}/api/jobs/upload",
                        headers=hdrs,
                        files={"file": ("cdp_latex.tex", tex_src.encode("utf-8"), "text/plain")},
                        data={"source_lang": "en", "target_lang": "zh"},
                    )
                    assert up_tex.status_code == 201
                    tex_jid = up_tex.json()["job"]["job_id"]
                    for _ in range(300):
                        jt = hc.get(f"{runner.base_url}/api/jobs/{tex_jid}", headers=hdrs).json()[
                            "job"
                        ]
                        if jt["status"] in {"completed", "failed"}:
                            break
                        await asyncio.sleep(0.2)
                    assert jt["status"] == "completed"

            # Wait until ExportPage multi-job dropdown receives the new jobs via SSE
            await wait_eval(
                f"""
                Array.from(
                  document.querySelectorAll('[data-export-job-select] option')
                ).some(o => o.value === '{wait_jid}')
                """,
                lambda ok: ok is True,
                timeout=10.0,
            )
            if tex_jid is not None:
                await wait_eval(
                    f"""
                    Array.from(
                      document.querySelectorAll('[data-export-job-select] option')
                    ).some(o => o.value === '{tex_jid}')
                    """,
                    lambda ok: ok is True,
                    timeout=10.0,
                )

            async def switch_export_job(target_jid: str) -> None:
                await cdp_eval(f"""
                    (() => {{
                      const sel = document.querySelector('[data-export-job-select]');
                      const p = HTMLSelectElement.prototype;
                      const setter = Object.getOwnPropertyDescriptor(p, 'value').set;
                      setter.call(sel, '{target_jid}');
                      sel.dispatchEvent(new Event('change', {{ bubbles: true }}));
                    }})()
                """)

            # Switch to non-completed job -> all export buttons disabled & status notice shown
            await switch_export_job(wait_jid)
            wait_state = await wait_eval(
                """
                (() => {
                  const p = document.querySelector('[data-page="export"]');
                  if (!p || !(p.textContent || '').includes('awaiting_glossary_review')) {
                    return null;
                  }
                  const btns = Array.from(p.querySelectorAll('[data-export-action]'));
                  return {
                    allDisabled: btns.length === 4 && btns.every(b => b.disabled),
                  };
                })()
                """,
                lambda v: isinstance(v, dict),
                timeout=10.0,
            )
            assert wait_state["allDisabled"] is True

            # Switch back to PDF then Track C Markdown -> verify NO stale PDF text in Track C view
            await switch_export_job(pdf_jid)
            await wait_eval(
                """
                document.querySelector(
                  '[data-export-preview="translated"] .pdf-pane'
                )?.dataset.pdfCanvasReady
                """,
                lambda r: r == "true",
                timeout=15.0,
            )
            await switch_export_job(md_jid)
            md_switched = await wait_eval(
                """
                (() => {
                  const docEl = document.querySelector('.export-trackc-doc');
                  if (!docEl) return null;
                  const txt = docEl.textContent || '';
                  if (!txt || txt.includes('正在加载')) return null;
                  return {
                    hasStalePdfSentinel: txt.includes('流式就地精修回写校验九五二七'),
                    blockCount: docEl.querySelectorAll('.export-trackc-block').length,
                  };
                })()
                """,
                lambda v: isinstance(v, dict) and v["blockCount"] >= 1,
                timeout=10.0,
            )
            assert md_switched["hasStalePdfSentinel"] is False

            # Track A LaTeX job via ExportPage job switcher:
            # 1) 4-mode layout selector (side_by_side default + interleaved/top_bottom/latex_inline)
            # 2) Auto-fit width on side_by_side & clean portrait zoom on interleaved/top_bottom/
            #    latex_inline, with ZERO auto-export
            # 3) Home page `双栏同步校对` (`dual_pdf`) renders BOTH Original PDF & Translated PDF!
            if tex_jid is not None:
                exports_before_tex = {p.name for p in exports_dir.glob("*")}
                await switch_export_job(tex_jid)
                await wait_eval(
                    """
                    document.querySelector(
                      '[data-export-preview="translated"] .pdf-pane'
                    )?.dataset.pdfCanvasReady
                    """,
                    lambda r: r == "true",
                    timeout=15.0,
                )
                await cdp_eval(
                    "document.querySelector('[data-export-category=\"bilingual_pdf\"]').click()"
                )
                tex_side = await wait_eval(
                    """
                    (() => {
                      const sel = document.querySelector('[data-export-layout="bilingual_pdf"]');
                      const pane = document.querySelector(
                        '[data-export-preview="bilingual_pdf"] .pdf-pane'
                      );
                      const scrollArea = pane?.querySelector('.pdf-scroll-area');
                      const canvas = pane?.querySelector('canvas');
                      if (
                        !sel || !pane || pane.dataset.pdfCanvasReady !== 'true' ||
                        !scrollArea || !canvas
                      ) {
                        return null;
                      }
                      const cr = canvas.getBoundingClientRect();
                      return {
                        options: Array.from(sel.options).map(o => o.value),
                        value: sel.value,
                        pages: Number(pane.dataset.pdfPages || 0),
                        zoom: Number(pane.dataset.pdfZoom || 0),
                        canvasVisW: cr.width,
                        canvasVisH: cr.height,
                        scrollAreaW: scrollArea.clientWidth,
                      };
                    })()
                    """,
                    lambda v: (
                        isinstance(v, dict)
                        and v["pages"] >= 1
                        and v["canvasVisW"] > 0
                        and v["canvasVisW"] <= v["scrollAreaW"] + 4.0
                    ),
                    timeout=20.0,
                )
                assert tex_side["options"] == [
                    "side_by_side",
                    "interleaved",
                    "top_bottom",
                    "latex_inline",
                ]
                assert tex_side["value"] == "side_by_side"
                assert tex_side["zoom"] < 1.0, tex_side
                assert tex_side["canvasVisW"] > tex_side["canvasVisH"], tex_side

                async def switch_tex_layout(next_layout: str) -> None:
                    await cdp_eval(f"""
                        (() => {{
                          const sel = document.querySelector(
                            '[data-export-layout="bilingual_pdf"]'
                          );
                          const p = HTMLSelectElement.prototype;
                          const setter = Object.getOwnPropertyDescriptor(p, 'value').set;
                          setter.call(sel, '{next_layout}');
                          sel.dispatchEvent(new Event('change', {{ bubbles: true }}));
                        }})()
                    """)

                # Switch to interleaved -> 2x pages, clean portrait zoom
                await switch_tex_layout("interleaved")
                tex_inter = await wait_eval(
                    """
                    (() => {
                      const pane = document.querySelector(
                        '[data-export-preview="bilingual_pdf"] .pdf-pane'
                      );
                      const canvas = pane?.querySelector('canvas');
                      const title = document.querySelector('.export-preview-title')?.textContent;
                      if (
                        !pane || pane.dataset.pdfCanvasReady !== 'true' || !canvas ||
                        !(title || '').includes('前后交替页')
                      ) {
                        return null;
                      }
                      const cr = canvas.getBoundingClientRect();
                      return {
                        pages: Number(pane.dataset.pdfPages || 0),
                        zoom: Number(pane.dataset.pdfZoom || 0),
                        w: cr.width,
                        h: cr.height,
                      };
                    })()
                    """,
                    lambda v: (
                        isinstance(v, dict)
                        and v["pages"] == tex_side["pages"] * 2
                        and v["zoom"] > tex_side["zoom"] + 0.05
                    ),
                    timeout=20.0,
                )
                assert tex_inter["h"] > tex_inter["w"], tex_inter

                # Switch to top_bottom -> tall portrait pages, clean portrait zoom
                await switch_tex_layout("top_bottom")
                tex_tb = await wait_eval(
                    """
                    (() => {
                      const pane = document.querySelector(
                        '[data-export-preview="bilingual_pdf"] .pdf-pane'
                      );
                      const canvas = pane?.querySelector('canvas');
                      const title = document.querySelector('.export-preview-title')?.textContent;
                      if (
                        !pane || pane.dataset.pdfCanvasReady !== 'true' || !canvas ||
                        !(title || '').includes('上下对照')
                      ) {
                        return null;
                      }
                      const cr = canvas.getBoundingClientRect();
                      return {
                        pages: Number(pane.dataset.pdfPages || 0),
                        zoom: Number(pane.dataset.pdfZoom || 0),
                        w: cr.width,
                        h: cr.height,
                      };
                    })()
                    """,
                    lambda v: (
                        isinstance(v, dict)
                        and v["pages"] == tex_side["pages"]
                        and v["h"] > v["w"] * 1.8
                    ),
                    timeout=20.0,
                )
                assert tex_tb["zoom"] > tex_side["zoom"] + 0.05, tex_tb

                # Switch to latex_inline -> LaTeX source-compiled inline bilingual portrait PDF
                await switch_tex_layout("latex_inline")
                tex_inline = await wait_eval(
                    """
                    (() => {
                      const pane = document.querySelector(
                        '[data-export-preview="bilingual_pdf"] .pdf-pane'
                      );
                      const canvas = pane?.querySelector('canvas');
                      const title = document.querySelector('.export-preview-title')?.textContent;
                      const sel = document.querySelector('[data-export-layout="bilingual_pdf"]');
                      const err = document.querySelector('.qa-issue-item.error')?.textContent;
                      const status = document.querySelector('.export-status-banner')?.textContent;
                      const cr = canvas ? canvas.getBoundingClientRect() : null;
                      return {
                        ready: Boolean(pane && pane.dataset.pdfCanvasReady === 'true' && canvas),
                        title: title || '',
                        paneHeader: pane?.querySelector('.pdf-pane-header')?.textContent || '',
                        emptyText: pane?.querySelector('.empty-state')?.textContent || '',
                        selVal: sel ? sel.value : null,
                        err: err || '',
                        status: status || '',
                        pages: Number(pane?.dataset.pdfPages || 0),
                        zoom: Number(pane?.dataset.pdfZoom || 0),
                        w: cr ? cr.width : 0,
                        h: cr ? cr.height : 0,
                      };
                    })()
                    """,
                    lambda v: (
                        isinstance(v, dict)
                        and v["ready"] is True
                        and "LaTeX 源码段下双语" in v["title"]
                        and v["pages"] >= 1
                        and v["h"] > v["w"]
                    ),
                    timeout=45.0,
                )
                assert tex_inline["zoom"] > tex_side["zoom"] + 0.05, tex_inline

                # Switching layouts MUST NEVER auto-export files into data/exports/!
                assert {p.name for p in exports_dir.glob("*")} == exports_before_tex

                # Verify Track A unlocks home page `双栏同步校对` (`dual_pdf`) with BOTH
                # Original PDF and Translated PDF rendered side-by-side!
                await cdp_eval("document.querySelector('button[data-mode=\"dual_pdf\"]').click()")
                tex_dual = await wait_eval(
                    """
                    (() => {
                      if (document.querySelector('[data-page="export"]')) return null;
                      const panes = Array.from(
                        document.querySelectorAll('.dual-pane-grid .pdf-pane')
                      );
                      if (panes.length !== 2) return null;
                      const infos = panes.map(p => ({
                        title: (p.querySelector('.pdf-pane-header')?.textContent || '').trim(),
                        ready: p.dataset.pdfCanvasReady === 'true',
                        pages: Number(p.dataset.pdfPages || 0),
                      }));
                      if (!infos.every(i => i.ready && i.pages >= 1)) return null;
                      return infos;
                    })()
                    """,
                    lambda v: isinstance(v, list) and len(v) == 2,
                    timeout=20.0,
                )
                assert "原文 PDF" in tex_dual[0]["title"], tex_dual
                assert "译文 PDF" in tex_dual[1]["title"], tex_dual

                # Verify unequal-page-count Track A dual_pdf sync view (2p original vs 1p
                # translated): navigating to page 2 renders left page 2 & clamps right cleanly!
                tex_manifest = runner.app.state.workbench.workspace.load_manifest(tex_jid)
                assert tex_manifest is not None and tex_manifest.original_pdf_path
                unequal_doc = pymupdf.open()
                up0 = unequal_doc.new_page(width=612, height=792)
                up0.insert_text((72, 90), "UNEQUAL_ORIG_PAGE_1", fontsize=14)
                up1 = unequal_doc.new_page(width=612, height=792)
                up1.insert_text((72, 90), "UNEQUAL_ORIG_PAGE_2", fontsize=14)
                unequal_doc.save(tex_manifest.original_pdf_path)
                unequal_doc.close()

                # Remount DualPaneViewer PDF panes so original_pdf reloads with 2 pages
                await cdp_eval(
                    "document.querySelector('button[data-mode=\"bilingual_stream\"]').click()"
                )
                await wait_eval(
                    "Boolean(document.querySelector('.bilingual-stream'))",
                    lambda ok: ok is True,
                )
                await cdp_eval("document.querySelector('button[data-mode=\"dual_pdf\"]').click()")
                await wait_eval(
                    """
                    (() => {
                      const panes = Array.from(
                        document.querySelectorAll('.dual-pane-grid .pdf-pane')
                      );
                      if (panes.length !== 2) return null;
                      if (
                        panes[0].dataset.pdfCanvasReady !== 'true' ||
                        panes[1].dataset.pdfCanvasReady !== 'true'
                      ) return null;
                      return {
                        p0: Number(panes[0].dataset.pdfPages || 0),
                        p1: Number(panes[1].dataset.pdfPages || 0),
                      };
                    })()
                    """,
                    lambda v: v == {"p0": 2, "p1": 1},
                    timeout=15.0,
                )
                # Click next page (the second button in .viewer-toolbar-group) -> page 2 / 2
                await cdp_eval(
                    "document.querySelectorAll('.viewer-toolbar-group button')[1].click()"
                )
                unequal_p2 = await wait_eval(
                    """
                    (() => {
                      const panes = Array.from(
                        document.querySelectorAll('.dual-pane-grid .pdf-pane')
                      );
                      if (panes.length !== 2) return null;
                      const res = panes.map(p => ({
                        ready: p.dataset.pdfCanvasReady === 'true',
                        pages: Number(p.dataset.pdfPages || 0),
                        renderedPage: Number(p.dataset.pdfRenderedPage || 0),
                        header: (p.querySelector('.pdf-pane-header')?.textContent || '').trim(),
                      }));
                      if (!res.every(r => r.ready)) return null;
                      return res;
                    })()
                    """,
                    lambda v: (
                        isinstance(v, list)
                        and len(v) == 2
                        and v[0]["renderedPage"] == 2
                        and v[1]["renderedPage"] == 1
                    ),
                    timeout=15.0,
                )
                assert "第 2 / 2 页" in unequal_p2[0]["header"], unequal_p2
                assert "已至末页" in unequal_p2[1]["header"], unequal_p2

            assert console_errors == [], f"Console errors during Edge CDP test: {console_errors}"
            assert js_exceptions == [], f"JS exceptions during Edge CDP test: {js_exceptions}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        runner.stop()


@pytest.mark.asyncio
async def test_e2e_track_a_hybrid_original_pdf_4mode_bilingual_and_writeback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Comprehensive Track A E2E integration test covering:
    1. arXiv official PDF download persisted verbatim as original_pdf + default side_by_side;
    2. arXiv PDF download failure -> automatic fallback to local original LaTeX compile;
    3. Complete original_pdf unavailability -> graceful fallback to latex_inline (never fails);
    4. Local .tex -> original_pdf + default side_by_side -> 4-mode switching (interleaved,
       top_bottom, latex_inline, side_by_side) + on-demand original_pdf re-acquisition;
    5. Track B PDF strictly rejects latex_inline with HTTP 400;
    6. Block edit writeback refreshes bilingual_pdf respecting active bilingual_layout
       (both side_by_side and latex_inline).
    """
    from app.services import workbench as wb_mod
    from app.tracks.latex import compiler as latex_compiler
    from app.tracks.latex import pipeline as latex_pipeline_mod
    from app.tracks.latex.compiler import discover_texlive_toolchain

    if not discover_texlive_toolchain().available:
        pytest.skip("TeX Live toolchain not available")

    import zipfile

    tex_src = r"""\documentclass{article}
\title{Hybrid Track A Bilingual Composition}
\author{Alice Researcher}
\begin{document}
\maketitle
\section{Introduction}
This paper evaluates hybrid side-by-side bilingual PDF composition for LaTeX manuscripts.
\end{document}
"""
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(name="main.tex")
        encoded = tex_src.encode("utf-8")
        info.size = len(encoded)
        tf.addfile(info, io.BytesIO(encoded))
    tar_bytes = tar_buf.getvalue()

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("paper/main.tex", tex_src)
    zip_bytes = zip_buf.getvalue()

    # Build a distinct mocked official arXiv PDF (2 pages to also exercise unequal 2p vs 1p!)
    mock_pdf_doc = pymupdf.open()
    p0 = mock_pdf_doc.new_page(width=612, height=792)
    p0.insert_text((72, 100), "OFFICIAL_ARXIV_PDF_SENTINEL_PAGE_1", fontsize=14)
    p1 = mock_pdf_doc.new_page(width=612, height=792)
    p1.insert_text((72, 100), "OFFICIAL_ARXIV_PDF_SENTINEL_PAGE_2", fontsize=14)
    official_pdf_bytes = mock_pdf_doc.tobytes()
    mock_pdf_doc.close()

    pdf_reqs_by_id: dict[str, int] = {}

    def _arxiv_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/e-print/" in url:
            return httpx.Response(
                200, content=tar_bytes, headers={"Content-Type": "application/x-gzip"}
            )
        if "/pdf/" in url:
            for aid in ("2305.11111", "2305.22222", "2305.33333"):
                if aid in url:
                    pdf_reqs_by_id[aid] = pdf_reqs_by_id.get(aid, 0) + 1
        if "/pdf/2305.11111.pdf" in url:
            return httpx.Response(
                200, content=official_pdf_bytes, headers={"Content-Type": "application/pdf"}
            )
        # 2305.22222 & 2305.33333 simulate arXiv PDF download failure (HTTP 503 / HTML)
        return httpx.Response(503, content=b"Service Unavailable")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_arxiv_handler))

    # Spy on compile_latex_with_self_healing & compile_original_latex_project call counts
    # to guarantee zero double-compile on default side_by_side & zero redundant retries!
    compile_modes_called: list[str] = []
    real_compile_healed = latex_pipeline_mod.compile_latex_with_self_healing

    async def _spy_compile_healed(*args, **kwargs):
        compile_modes_called.append(str(kwargs.get("mode", "translated")))
        return await real_compile_healed(*args, **kwargs)

    monkeypatch.setattr(
        latex_pipeline_mod, "compile_latex_with_self_healing", _spy_compile_healed
    )

    orig_compile_calls = {"count": 0}
    real_compile_orig = wb_mod.compile_original_latex_project

    async def _spy_compile_orig(*args, **kwargs):
        orig_compile_calls["count"] += 1
        return await real_compile_orig(*args, **kwargs)

    monkeypatch.setattr(wb_mod, "compile_original_latex_project", _spy_compile_orig)

    def _factory(cfg, db):
        return MockLLMClient(
            model="mock-track-a-4mode",
            target_lang=cfg.target_lang,
            ledger=TokenLedgerStore(db),
        )

    local_dir_proj = tmp_path / "local_dir_tex"
    local_dir_proj.mkdir()
    (local_dir_proj / "main.tex").write_text(tex_src, encoding="utf-8")

    app = create_app(
        data_dir=tmp_path / "data",
        frontend_dist_dir=None,
        auth_token=TEST_TOKEN,
        port=TEST_PORT,
        llm_client_factory=_factory,
        http_client=mock_http,
        start_worker=True,
    )
    app.state.workbench.path_whitelist.add_read_root(local_dir_proj)

    try:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
        ):
            # 1. arXiv job with official PDF download succeeding (2p official vs 1p translated!)
            compile_modes_called.clear()
            orig_compile_calls["count"] = 0
            r_ax1 = await client.post(
                "/api/jobs/arxiv",
                json={"arxiv_ref": "2305.11111", "source_lang": "en", "target_lang": "zh"},
                headers=AUTH_HEADERS,
            )
            assert r_ax1.status_code == 201
            ax1_id = r_ax1.json()["job"]["job_id"]
            done_ax1 = await _wait_for_job_status(client, ax1_id, {"completed"}, timeout=90.0)
            assert done_ax1["bilingual_layout"] == "side_by_side"
            assert done_ax1["artifacts"]["original_pdf"]["available"] is True
            assert done_ax1["artifacts"]["translated_pdf"]["available"] is True
            assert done_ax1["artifacts"]["bilingual_pdf"]["available"] is True
            # Default side_by_side MUST compile translated LaTeX ONCE (no inline/local orig build)!
            assert compile_modes_called == ["translated"]
            assert orig_compile_calls["count"] == 0
            assert pdf_reqs_by_id.get("2305.11111") == 1

            # Verify original_pdf came verbatim from official arXiv download (2 pages + sentinel)
            r_ax1_orig = await client.get(
                f"/api/jobs/{ax1_id}/files/original_pdf", headers=AUTH_HEADERS
            )
            assert r_ax1_orig.status_code == 200
            with pymupdf.open(stream=r_ax1_orig.content, filetype="pdf") as d_orig:
                assert len(d_orig) == 2
                assert "OFFICIAL_ARXIV_PDF_SENTINEL_PAGE_1" in d_orig[0].get_text()
                assert "OFFICIAL_ARXIV_PDF_SENTINEL_PAGE_2" in d_orig[1].get_text()

            # Verify default side_by_side composed unequal 2p official + 1p translated cleanly!
            r_ax1_bi = await client.get(
                f"/api/jobs/{ax1_id}/files/bilingual_pdf", headers=AUTH_HEADERS
            )
            assert r_ax1_bi.status_code == 200
            with pymupdf.open(stream=r_ax1_bi.content, filetype="pdf") as d_bi:
                assert len(d_bi) == 2
                assert d_bi[0].rect.width > d_bi[0].rect.height
                assert "OFFICIAL_ARXIV_PDF_SENTINEL_PAGE_1" in d_bi[0].get_text()
                assert "OFFICIAL_ARXIV_PDF_SENTINEL_PAGE_2" in d_bi[1].get_text()

            # 2. arXiv job where PDF download fails -> falls back to compiling original LaTeX ONCE!
            orig_compile_calls["count"] = 0
            r_ax2 = await client.post(
                "/api/jobs/arxiv",
                json={"arxiv_ref": "2305.22222", "source_lang": "en", "target_lang": "zh"},
                headers=AUTH_HEADERS,
            )
            assert r_ax2.status_code == 201
            ax2_id = r_ax2.json()["job"]["job_id"]
            done_ax2 = await _wait_for_job_status(client, ax2_id, {"completed"}, timeout=90.0)
            assert done_ax2["bilingual_layout"] == "side_by_side"
            assert done_ax2["artifacts"]["original_pdf"]["available"] is True
            # No redundant arXiv retry: 2 endpoints tried ONCE + 1 local original compile!
            assert pdf_reqs_by_id.get("2305.22222") == 2
            assert orig_compile_calls["count"] == 1
            r_ax2_orig = await client.get(
                f"/api/jobs/{ax2_id}/files/original_pdf", headers=AUTH_HEADERS
            )
            assert r_ax2_orig.status_code == 200
            with pymupdf.open(stream=r_ax2_orig.content, filetype="pdf") as d_orig2:
                assert len(d_orig2) >= 1
                assert "Hybrid Track A Bilingual Composition" in d_orig2[0].get_text()

            # 2b. Local .zip upload & local directory submission both acquire original_pdf cleanly
            r_zip = await client.post(
                "/api/jobs/upload",
                files={"file": ("bundle.zip", zip_bytes, "application/zip")},
                data={"source_lang": "en", "target_lang": "zh"},
                headers=AUTH_HEADERS,
            )
            assert r_zip.status_code == 201
            done_zip = await _wait_for_job_status(
                client, r_zip.json()["job"]["job_id"], {"completed"}, timeout=90.0
            )
            assert done_zip["bilingual_layout"] == "side_by_side"
            assert done_zip["artifacts"]["original_pdf"]["available"] is True

            r_dir = await client.post(
                "/api/jobs/local",
                json={
                    "local_path": str(local_dir_proj),
                    "source_lang": "en",
                    "target_lang": "zh",
                },
                headers=AUTH_HEADERS,
            )
            assert r_dir.status_code == 201
            done_dir = await _wait_for_job_status(
                client, r_dir.json()["job"]["job_id"], {"completed"}, timeout=90.0
            )
            assert done_dir["bilingual_layout"] == "side_by_side"
            assert done_dir["artifacts"]["original_pdf"]["available"] is True

            # 3. Local .tex end-to-end: original_pdf + default side_by_side + 4-mode switching +
            #    on-demand original_pdf re-acquisition + block edit writeback in both modes!
            r_loc = await client.post(
                "/api/jobs/upload",
                files={"file": ("local_4mode.tex", tex_src.encode("utf-8"), "text/plain")},
                data={"source_lang": "en", "target_lang": "zh"},
                headers=AUTH_HEADERS,
            )
            assert r_loc.status_code == 201
            loc_id = r_loc.json()["job"]["job_id"]
            done_loc = await _wait_for_job_status(client, loc_id, {"completed"}, timeout=90.0)
            assert done_loc["bilingual_layout"] == "side_by_side"
            assert done_loc["artifacts"]["original_pdf"]["available"] is True

            # Switch to interleaved -> 2x pages
            r_il = await client.post(
                f"/api/jobs/{loc_id}/artifacts/build",
                json={"artifact_kind": "bilingual_pdf", "bilingual_layout": "interleaved"},
                headers=AUTH_HEADERS,
            )
            assert r_il.status_code == 200, r_il.text
            assert r_il.json()["job"]["bilingual_layout"] == "interleaved"
            r_il_pdf = await client.get(
                f"/api/jobs/{loc_id}/files/bilingual_pdf", headers=AUTH_HEADERS
            )
            with pymupdf.open(stream=r_il_pdf.content, filetype="pdf") as d_il:
                assert len(d_il) == 2
                assert "Hybrid Track A Bilingual Composition" in d_il[0].get_text()

            # Switch to top_bottom -> double-height portrait
            r_tb = await client.post(
                f"/api/jobs/{loc_id}/artifacts/build",
                json={"artifact_kind": "bilingual_pdf", "bilingual_layout": "top_bottom"},
                headers=AUTH_HEADERS,
            )
            assert r_tb.status_code == 200, r_tb.text
            assert r_tb.json()["job"]["bilingual_layout"] == "top_bottom"
            r_tb_pdf = await client.get(
                f"/api/jobs/{loc_id}/files/bilingual_pdf", headers=AUTH_HEADERS
            )
            with pymupdf.open(stream=r_tb_pdf.content, filetype="pdf") as d_tb:
                assert len(d_tb) == 1
                assert d_tb[0].rect.height > d_tb[0].rect.width * 2.0

            # Switch to latex_inline -> LaTeX source-compiled inline bilingual portrait PDF
            r_in = await client.post(
                f"/api/jobs/{loc_id}/artifacts/build",
                json={"artifact_kind": "bilingual_pdf", "bilingual_layout": "latex_inline"},
                headers=AUTH_HEADERS,
            )
            assert r_in.status_code == 200, r_in.text
            assert r_in.json()["job"]["bilingual_layout"] == "latex_inline"
            r_in_pdf = await client.get(
                f"/api/jobs/{loc_id}/files/bilingual_pdf", headers=AUTH_HEADERS
            )
            with pymupdf.open(stream=r_in_pdf.content, filetype="pdf") as d_in:
                assert len(d_in) >= 1
                assert d_in[0].rect.height > d_in[0].rect.width
                in_txt = "\n".join(pg.get_text() for pg in d_in)
                assert "hybrid side-by-side" in in_txt.lower()

            # Block edit writeback while active layout is latex_inline -> refreshes latex_inline!
            blks = (
                await client.get(f"/api/jobs/{loc_id}/blocks", headers=AUTH_HEADERS)
            ).json()["blocks"]
            intro_blk = next(b for b in blks if "hybrid side-by-side" in b["source_text"].lower())
            sentinel_inline = "源码段下精修验证一二三"
            r_ed1 = await client.patch(
                f"/api/jobs/{loc_id}/blocks/{intro_blk['block_id']}",
                json={
                    "translated_text": sentinel_inline,
                    "is_tagged": False,
                    "user_locked": True,
                    "note": "inline writeback check",
                    "rerender": True,
                },
                headers=AUTH_HEADERS,
            )
            assert r_ed1.status_code == 200, r_ed1.text
            r_in_after = await client.get(
                f"/api/jobs/{loc_id}/files/bilingual_pdf", headers=AUTH_HEADERS
            )
            with pymupdf.open(stream=r_in_after.content, filetype="pdf") as d_in2:
                assert sentinel_inline in "\n".join(pg.get_text() for pg in d_in2)
                assert d_in2[0].rect.height > d_in2[0].rect.width

            # Simulate older completed Track A job missing original_pdf -> requesting side_by_side
            # acquires original_pdf on demand and composes side_by_side cleanly!
            wb = app.state.workbench
            m_loc = wb.workspace.load_manifest(loc_id)
            assert m_loc is not None and m_loc.original_pdf_path
            Path(m_loc.original_pdf_path).unlink()
            m_loc.original_pdf_path = None
            wb.workspace.save_manifest(m_loc)

            r_back_sbs = await client.post(
                f"/api/jobs/{loc_id}/artifacts/build",
                json={"artifact_kind": "bilingual_pdf", "bilingual_layout": "side_by_side"},
                headers=AUTH_HEADERS,
            )
            assert r_back_sbs.status_code == 200, r_back_sbs.text
            assert r_back_sbs.json()["job"]["bilingual_layout"] == "side_by_side"
            assert r_back_sbs.json()["job"]["artifacts"]["original_pdf"]["available"] is True

            # Block edit writeback while active layout is side_by_side -> refreshes side_by_side!
            sentinel_sbs = "左右拼版精修验证七八九"
            r_ed2 = await client.patch(
                f"/api/jobs/{loc_id}/blocks/{intro_blk['block_id']}",
                json={
                    "translated_text": sentinel_sbs,
                    "is_tagged": False,
                    "user_locked": True,
                    "note": "sbs writeback check",
                    "rerender": True,
                },
                headers=AUTH_HEADERS,
            )
            assert r_ed2.status_code == 200, r_ed2.text
            r_sbs_after = await client.get(
                f"/api/jobs/{loc_id}/files/bilingual_pdf", headers=AUTH_HEADERS
            )
            with pymupdf.open(stream=r_sbs_after.content, filetype="pdf") as d_sbs2:
                assert d_sbs2[0].rect.width > d_sbs2[0].rect.height
                assert sentinel_sbs in "\n".join(pg.get_text() for pg in d_sbs2)

            # 4. Complete original_pdf unavailability -> gracefully falls back to latex_inline!
            #    Verify ZERO redundant download/compile storm (2 HTTP pdf reqs + 1 compile attempt)!
            fail_orig_calls = {"count": 0}

            async def _fail_orig(*_args, **_kwargs):
                fail_orig_calls["count"] += 1
                return latex_compiler.LatexCompileResult(
                    success=False,
                    mode="original",
                    engine_used="pdflatex",
                    errors=[latex_compiler.LatexDiagnostic(message="simulated original failure")],
                )

            monkeypatch.setattr(wb_mod, "compile_original_latex_project", _fail_orig)
            r_ax3 = await client.post(
                "/api/jobs/arxiv",
                json={"arxiv_ref": "2305.33333", "source_lang": "en", "target_lang": "zh"},
                headers=AUTH_HEADERS,
            )
            assert r_ax3.status_code == 201
            ax3_id = r_ax3.json()["job"]["job_id"]
            done_ax3 = await _wait_for_job_status(client, ax3_id, {"completed"}, timeout=90.0)
            assert done_ax3["artifacts"]["original_pdf"]["available"] is False
            assert done_ax3["bilingual_layout"] == "latex_inline"
            assert done_ax3["artifacts"]["bilingual_pdf"]["available"] is True
            assert pdf_reqs_by_id.get("2305.33333") == 2
            assert fail_orig_calls["count"] == 1

            # 5. Track B PDF strictly rejects latex_inline layout on BOTH upload AND build (400)
            pdf_sample = _make_three_page_academic_pdf(tmp_path / "track_b_guard.pdf")
            r_tb_bad_up = await client.post(
                "/api/jobs/upload",
                files={"file": ("track_b_bad.pdf", pdf_sample.read_bytes(), "application/pdf")},
                data={
                    "source_lang": "en",
                    "target_lang": "zh",
                    "bilingual_layout": "latex_inline",
                },
                headers=AUTH_HEADERS,
            )
            assert r_tb_bad_up.status_code == 400
            r_tb_up = await client.post(
                "/api/jobs/upload",
                files={"file": ("track_b_guard.pdf", pdf_sample.read_bytes(), "application/pdf")},
                data={
                    "source_lang": "en",
                    "target_lang": "zh",
                    "enable_yolo": "false",
                    "enable_ocr": "false",
                },
                headers=AUTH_HEADERS,
            )
            assert r_tb_up.status_code == 201
            tb_jid = r_tb_up.json()["job"]["job_id"]
            await _wait_for_job_status(client, tb_jid, {"completed"})
            r_bad_layout = await client.post(
                f"/api/jobs/{tb_jid}/artifacts/build",
                json={"artifact_kind": "bilingual_pdf", "bilingual_layout": "latex_inline"},
                headers=AUTH_HEADERS,
            )
            assert r_bad_layout.status_code == 400
    finally:
        await mock_http.aclose()


async def test_job_queue_full_identifier_preservation_and_legacy_manifest_healing(
    tmp_path: Path,
) -> None:
    """Bug 1 regression: arXiv IDs like 2612.47188 & dotted filenames NEVER truncate to year."""
    from app.api.schemas import serialize_job_bundle
    from app.services.workspace import JobArtifactManifest

    data_dir = tmp_path / "data"

    def _factory(cfg, db) -> MockLLMClient:
        return MockLLMClient(
            model="mock-zh",
            target_lang=cfg.target_lang,
            ledger=TokenLedgerStore(db),
        )

    app = create_app(
        data_dir=data_dir,
        frontend_dist_dir=None,
        auth_token=TEST_TOKEN,
        port=TEST_PORT,
        llm_client_factory=_factory,
        start_worker=False,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        # 1. Bare modern arXiv ID, versioned URL, arXiv:-prefixed, and legacy category ID
        for raw_ref, expected_id in (
            ("2612.47188", "2612.47188"),
            ("https://arxiv.org/abs/2612.47188v1", "2612.47188v1"),
            ("arXiv:2612.47188", "2612.47188"),
            ("hep-th/9901001", "hep-th/9901001"),
        ):
            r_sub = await client.post(
                "/api/jobs/arxiv",
                json={"arxiv_ref": raw_ref, "source_lang": "en", "target_lang": "zh"},
                headers=AUTH_HEADERS,
            )
            assert r_sub.status_code == 201, r_sub.text
            job_json = r_sub.json()["job"]
            assert job_json["arxiv_ref"] == expected_id
            assert job_json["arxiv_id"] == expected_id
            assert job_json["display_identifier"] == f"arXiv:{expected_id}"
            assert job_json["title"] == f"arXiv:{expected_id}"
            assert job_json["title"] != "2612"

        # 2. Dotted PDF and compound .tar.gz uploads keep full meaningful stems & identifiers
        pdf_bytes = _make_three_page_academic_pdf(tmp_path / "2612.47188.pdf").read_bytes()
        r_pdf = await client.post(
            "/api/jobs/upload",
            files={"file": ("2612.47188.pdf", pdf_bytes, "application/pdf")},
            data={"source_lang": "en", "target_lang": "zh"},
            headers=AUTH_HEADERS,
        )
        assert r_pdf.status_code == 201
        pdf_job = r_pdf.json()["job"]
        assert pdf_job["title"] == "2612.47188"
        assert pdf_job["source_name"] == "2612.47188.pdf"
        assert pdf_job["display_identifier"] == "2612.47188.pdf"

        r_tgz = await client.post(
            "/api/jobs/upload",
            files={"file": ("paper.v2.tar.gz", b"dummy", "application/gzip")},
            data={"source_lang": "en", "target_lang": "zh"},
            headers=AUTH_HEADERS,
        )
        assert r_tgz.status_code == 201
        tgz_job = r_tgz.json()["job"]
        assert tgz_job["title"] == "paper.v2"
        assert tgz_job["display_identifier"] == "paper.v2.tar.gz"

        # 3. _finalize_doc_metadata upgrades auto placeholder to real extracted paper title,
        #    while rejecting bare-year broken titles AND preserving full arXiv display_identifier
        svc = app.state.workbench
        r_ax = await client.post(
            "/api/jobs/arxiv",
            json={"arxiv_ref": "2612.47188", "source_lang": "en", "target_lang": "zh"},
            headers=AUTH_HEADERS,
        )
        ax_jid = r_ax.json()["job"]["job_id"]
        man = svc.workspace.load_manifest(ax_jid)
        assert man is not None

        from app.ir.enums import TrackType
        from app.ir.models import DocumentIR, DocumentMetadata

        # Broken year-only title must NOT overwrite arXiv:2612.47188
        bad_doc = DocumentIR(
            doc_id="latex_bad",
            metadata=DocumentMetadata(
                title="2612", source_lang="en", target_lang="zh", track=TrackType.LATEX
            ),
        )
        svc._finalize_doc_metadata(ax_jid, bad_doc, man)
        assert man.title == "arXiv:2612.47188"

        # Real extracted title updates title while display_identifier stays arXiv:2612.47188
        good_doc = DocumentIR(
            doc_id="latex_good",
            metadata=DocumentMetadata(
                title="Imagine a World with an Evolving Panoramic Memory",
                source_lang="en",
                target_lang="zh",
                track=TrackType.LATEX,
            ),
        )
        svc._finalize_doc_metadata(ax_jid, good_doc, man)
        svc.workspace.save_manifest(man)

        r_get = await client.get(f"/api/jobs/{ax_jid}", headers=AUTH_HEADERS)
        assert r_get.status_code == 200
        fetched = r_get.json()["job"]
        assert fetched["title"] == "Imagine a World with an Evolving Panoramic Memory"
        assert fetched["arxiv_id"] == "2612.47188"
        assert fetched["display_identifier"] == "arXiv:2612.47188"

        # 4. Legacy manifest already persisted with truncated "title": "2612" heals cleanly on read
        rec = svc.job_store.get_job(ax_jid)
        legacy_man = JobArtifactManifest(
            job_id=ax_jid,
            doc_id="latex_legacy",
            track=TrackType.LATEX,
            title="2612",
            source_name="2612.47188",
            source_path="2612.47188",
            arxiv_ref="2612.47188",
        )
        healed = serialize_job_bundle(rec, legacy_man)
        assert healed["title"] == "arXiv:2612.47188"
        assert healed["arxiv_id"] == "2612.47188"
        assert healed["display_identifier"] == "arXiv:2612.47188"
