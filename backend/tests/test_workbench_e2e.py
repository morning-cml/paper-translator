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
        # 1. Upload 3-page PDF with pause_for_glossary_review=true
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
