"""Regression tests for Track A content-anchor alignment and CJK density compensation."""

from __future__ import annotations

from pathlib import Path

import httpx
import pymupdf
import pytest

from app.brain.client import MockLLMClient
from app.db.ledger import TokenLedgerStore
from app.db.models import JobStage, JobStatus
from app.ir.enums import AnchorKind, BlockType, TrackType
from app.ir.models import BBox, BlockNode, DocumentIR, DocumentMetadata, InlineSpan, SourceAnchor
from app.main import create_app
from app.services.workspace import JobArtifactManifest
from app.tracks.latex.alignment import (
    align_pages_dp,
    build_alignment_from_similarity,
    build_document_alignment,
)
from app.tracks.latex.preamble import inject_multilang_preamble
from app.tracks.latex.synctex import SyncTexIndex, SyncTexLocation
from app.tracks.pdf.fonts import get_default_font_engine
from app.tracks.pdf.renderer import build_bilingual_pdf


def _write_text_pdf(
    path: Path,
    pages_content: list[list[tuple[float, str]]],
    *,
    cjk: bool = False,
    toc: list[list] | None = None,
    add_internal_link_p0_to_last: bool = True,
) -> Path:
    """Create a real multi-page PDF (ASCII or CJK via bundled static font) for alignment tests."""
    doc = pymupdf.open()
    engine = get_default_font_engine() if cjk else None
    for lines in pages_content:
        page = doc.new_page(width=595.0, height=842.0)
        reg: set[str] = set()
        for y, txt in lines:
            if engine is not None and any(ord(ch) > 127 for ch in txt):
                runs = engine.itemize_and_shape(txt, font_size=10.5, target_lang="zh")
                cx = 54.0
                for r in runs:
                    alias = r.face.register_on_page(page, reg)
                    page.insert_text(pymupdf.Point(cx, y), r.text, fontsize=10.5, fontname=alias)
                    cx += r.width
            else:
                page.insert_text(pymupdf.Point(54.0, y), txt, fontsize=10.5, fontname="helv")
    if add_internal_link_p0_to_last and len(doc) >= 2:
        doc[0].insert_link(
            {
                "kind": pymupdf.LINK_GOTO,
                "from": pymupdf.Rect(54.0, 60.0, 220.0, 80.0),
                "page": len(doc) - 1,
                "to": pymupdf.Point(54.0, 80.0),
            }
        )
    if toc:
        doc.set_toc(toc)
    if cjk:
        doc.subset_fonts()
    doc.save(str(path), garbage=3, deflate=True)
    doc.close()
    return path


def test_align_pages_dp_zero_zigzag_and_density_drift() -> None:
    # 1. Clean 6x6 identity similarity -> strictly 1:1 identity diagonal, zero repeats
    sim_id = [[0.95 if i == j else 0.05 for j in range(6)] for i in range(6)]
    res_id = build_alignment_from_similarity(sim_id)
    assert res_id["pairs"] == [(i, i) for i in range(6)]
    assert res_id["orig_to_tr"] == list(range(6))
    assert res_id["tr_to_orig"] == list(range(6))

    # 2. Compressed 6 original pages -> 4 translated pages (orig 1&2 -> tr 1, orig 3&4 -> tr 2)
    sim_comp = [
        [0.95, 0.05, 0.05, 0.05],
        [0.05, 0.90, 0.05, 0.05],
        [0.05, 0.88, 0.05, 0.05],
        [0.05, 0.05, 0.92, 0.05],
        [0.05, 0.05, 0.89, 0.05],
        [0.05, 0.05, 0.05, 0.96],
    ]
    res_comp = build_alignment_from_similarity(sim_comp)
    assert res_comp["pairs"] == [(0, 0), (1, 1), (2, 1), (3, 2), (4, 2), (5, 3)]
    assert res_comp["orig_to_tr"] == [0, 1, 1, 2, 2, 3]
    # Covers every page on both sides monotonically
    orig_seen = {i for i, _ in res_comp["pairs"]}
    tr_seen = {j for _, j in res_comp["pairs"]}
    assert orig_seen == set(range(6))
    assert tr_seen == set(range(4))

    # 3. Same-length 8x8 drifted paper (orig 3&4 compressed to tr 3, then orig 5->tr 4,
    #    orig 6->tr 5, orig 7->tr 6&7 — just like real 2612.47188!)
    sim_drift = [[0.04] * 8 for _ in range(8)]
    true_matches = [
        (0, 0),
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 3),
        (5, 4),
        (6, 5),
        (7, 6),
        (7, 7),
    ]
    for i, j in true_matches:
        sim_drift[i][j] = 0.94
    pairs_drift = align_pages_dp(sim_drift)
    assert (5, 4) in pairs_drift
    assert (6, 5) in pairs_drift
    assert pairs_drift[0] == (0, 0)
    assert pairs_drift[-1] == (7, 7)


def test_preamble_cjk_density_compensation_rules() -> None:
    tex = "\\documentclass{article}\n\\begin{document}\nHello.\n\\end{document}\n"

    # en -> zh translated: injects gentle guarded \linespread{1.14}
    r_zh = inject_multilang_preamble(tex, target_lang="zh", source_lang="en", bilingual=False)
    assert "pt-cjk-density-spread" in r_zh.packages_injected
    assert r"\linespread{1.14}\selectfont" in r_zh.content
    assert r"\ifx\baselinestretch\@empty" in r_zh.content

    # en -> zh inline bilingual: must NOT inflate already-tall inline bilingual layout
    r_bi = inject_multilang_preamble(tex, target_lang="zh", source_lang="en", bilingual=True)
    assert "pt-cjk-density-spread" not in r_bi.packages_injected
    assert r"\linespread{1.14}" not in r_bi.content

    # zh -> en (non-CJK target): no CJK density spread
    r_en = inject_multilang_preamble(tex, target_lang="en", source_lang="zh", bilingual=False)
    assert "pt-cjk-density-spread" not in r_en.packages_injected

    # zh -> ja (CJK -> CJK): no CJK density spread
    r_ja = inject_multilang_preamble(tex, target_lang="ja", source_lang="zh", bilingual=False)
    assert "pt-cjk-density-spread" not in r_ja.packages_injected

    # Opt-out flag respected
    r_off = inject_multilang_preamble(
        tex,
        target_lang="zh",
        source_lang="en",
        bilingual=False,
        cjk_density_compensation=False,
    )
    assert "pt-cjk-density-spread" not in r_off.packages_injected


def test_document_alignment_and_anchor_paired_bilingual_pdfs(tmp_path: Path) -> None:
    """End-to-end alignment + bilingual composition on compressed translated PDF."""
    orig_pages = [
        [
            (90.0, "Evolving Panoramic Memory for 3D Scenes"),
            (150.0, "Figure 1. Panoramic scene generation overview with GenFusion360."),
            (240.0, "1. Introduction"),
            (280.0, "Feed-forward reconstruction models recover geometry from sparse views [12]."),
        ],
        [
            (100.0, "2. Related Work"),
            (
                160.0,
                "Prior video diffusion methods like ViewCrafter [99] and GEN3C [55] expand views.",
            ),
            (260.0, "Figure 2. Global Gaussian head architecture on ScanNet++."),
        ],
        [
            (100.0, "3. Method"),
            (
                160.0,
                "Table 1. Sparse-view scene generation benchmark across ScanNet++ and Replica.",
            ),
            (220.0, "PanoVGGT [19] achieves 18.53 PSNR and 0.6646 SSIM on HABI-12K."),
        ],
        [
            (100.0, "4. Experiments"),
            (160.0, "Figure 3. Memory evolution across three updates with Difix3D+ [81]."),
            (260.0, "We evaluate 50 scenes on ScanNet++ and 8 scenes on Replica [62]."),
        ],
        [
            (100.0, "Table 2. Evaluation of the panoramic reconstruction model."),
            (180.0, "Wid3R [30] and Argus [39] yield 0.070 AbsRel and 93.4 AUC."),
            (300.0, "5. Conclusion"),
            (350.0, "Supported by National Natural Science Foundation Grant 62606405."),
        ],
    ]
    # Chinese compresses orig pages 1 & 2 into tr page 1, and orig pages 3 & 4 into tr page 2!
    tr_pages = [
        [
            (90.0, "设想一个拥有演化全景记忆的三维世界"),
            (150.0, "Figure 1. 通过 GenFusion360 实现全景场景生成。"),
            (240.0, "1. 引言"),
            (280.0, "前馈重建模型从稀疏视角恢复几何结构 [12]。"),
        ],
        [
            (90.0, "2. 相关工作"),
            (130.0, "现有视频扩散方法如 ViewCrafter [99] 与 GEN3C [55] 扩展视角。"),
            (180.0, "Figure 2. ScanNet++ 上的全局高斯预测头架构。"),
            (240.0, "3. 方法"),
            (290.0, "Table 1. ScanNet++ 与 Replica 稀疏视角场景生成基准。"),
            (340.0, "PanoVGGT [19] 在 HABI-12K 上达到 18.53 PSNR 与 0.6646 SSIM。"),
        ],
        [
            (90.0, "4. 实验"),
            (140.0, "Figure 3. 使用 Difix3D+ [81] 在三次更新中的记忆演化。"),
            (200.0, "我们在 ScanNet++ 与 Replica [62] 基准上进行评估。"),
            (260.0, "Table 2. 全景重建模型的评估结果。"),
            (310.0, "Wid3R [30] 与 Argus [39] 取得 0.070 AbsRel 和 93.4 AUC。"),
            (370.0, "5. 结论"),
            (420.0, "本研究受国家自然科学基金 62606405 资助。"),
        ],
    ]
    orig_pdf = _write_text_pdf(
        tmp_path / "orig.pdf",
        orig_pages,
        cjk=False,
        toc=[[1, "1. Introduction", 1], [1, "3. Method", 3], [1, "5. Conclusion", 5]],
    )
    tr_pdf = _write_text_pdf(
        tmp_path / "tr.pdf",
        tr_pages,
        cjk=True,
        toc=[[1, "1. 引言", 1], [1, "3. 方法", 2], [1, "5. 结论", 3]],
    )

    # Build matching IR + SyncTeX for blocks on drifted pages
    blocks = [
        BlockNode(
            block_id="b_intro",
            block_type=BlockType.PARAGRAPH,
            reading_order=0,
            spans=[
                InlineSpan(
                    span_id="s0",
                    text=(
                        "Feed-forward reconstruction models recover geometry "
                        "from sparse views [12]."
                    ),
                )
            ],
            translated_spans=[
                InlineSpan(
                    span_id="t0",
                    text="前馈重建模型从稀疏视角恢复几何结构 [12]。",
                )
            ],
        ),
        BlockNode(
            block_id="b_tab1",
            block_type=BlockType.CAPTION,
            reading_order=1,
            spans=[
                InlineSpan(
                    span_id="s1",
                    text=(
                        "Table 1. Sparse-view scene generation benchmark "
                        "across ScanNet++ and Replica."
                    ),
                )
            ],
            translated_spans=[
                InlineSpan(
                    span_id="t1",
                    text="Table 1. ScanNet++ 与 Replica 稀疏视角场景生成基准。",
                )
            ],
        ),
        BlockNode(
            block_id="b_concl",
            block_type=BlockType.HEADING,
            reading_order=2,
            spans=[InlineSpan(span_id="s2", text="5. Conclusion")],
            translated_spans=[InlineSpan(span_id="t2", text="5. 结论")],
        ),
    ]
    doc_ir = DocumentIR(
        doc_id="align_test_doc",
        metadata=DocumentMetadata(
            title="Test", source_lang="en", target_lang="zh", track=TrackType.LATEX
        ),
        blocks=blocks,
    )
    st_idx = SyncTexIndex(
        pdf_path=str(tr_pdf),
        num_pages=3,
        block_locations={
            "b_intro": [
                SyncTexLocation(
                    page_index=0, bbox=BBox(x0=54, y0=270, x1=420, y1=290), file_path="main.tex"
                )
            ],
            "b_tab1": [
                SyncTexLocation(
                    page_index=1, bbox=BBox(x0=54, y0=280, x1=420, y1=300), file_path="main.tex"
                )
            ],
            "b_concl": [
                SyncTexLocation(
                    page_index=2, bbox=BBox(x0=54, y0=360, x1=200, y1=380), file_path="main.tex"
                )
            ],
        },
    )

    alignment = build_document_alignment(orig_pdf, tr_pdf, doc_ir=doc_ir, synctex_index=st_idx)
    assert alignment.orig_num_pages == 5
    assert alignment.tr_num_pages == 3
    assert alignment.orig_to_tr_page == [0, 1, 1, 2, 2]
    assert alignment.tr_to_orig_page[0] == 0
    assert alignment.tr_to_orig_page[1] in {1, 2}
    assert alignment.tr_to_orig_page[2] in {3, 4}

    # Block-level alignment locates drifted blocks precisely on BOTH sides!
    assert "b_intro" in alignment.block_alignments
    assert alignment.block_alignments["b_intro"].orig_page == 0
    assert alignment.block_alignments["b_intro"].tr_page == 0
    assert "b_tab1" in alignment.block_alignments
    assert alignment.block_alignments["b_tab1"].orig_page == 2
    assert alignment.block_alignments["b_tab1"].tr_page == 1
    assert "b_concl" in alignment.block_alignments
    assert alignment.block_alignments["b_concl"].orig_page == 4
    assert alignment.block_alignments["b_concl"].tr_page == 2

    # Atomic save + load round-trip
    saved = alignment.save_json_atomic(tmp_path / "alignment.json")
    loaded = alignment.load_json(saved)
    assert loaded.orig_to_tr_page == alignment.orig_to_tr_page
    assert loaded.block_alignments["b_concl"].orig_page == 4

    # Scheme 2: Anchor-paired side_by_side, top_bottom, and interleaved PDFs
    pairs = [(p.orig_page, p.tr_page) for p in alignment.bilingual_pairs]
    sbs_path = tmp_path / "aligned_sbs.pdf"
    sbs_rep = build_bilingual_pdf(
        orig_pdf, tr_pdf, sbs_path, layout="side_by_side", page_pairs=pairs
    )
    assert sbs_rep.pages_rendered == 5
    assert sbs_rep.toc_entries_written == 3
    with pymupdf.open(str(sbs_path)) as d_sbs:
        assert len(d_sbs) == 5
        # Spread 3 (0-idx 2): Orig P.3 (Table 1) sits directly beside Tr P.2 (Table 1)!
        t_sp2 = d_sbs[2].get_text()
        assert "Table 1. Sparse-view" in t_sp2
        assert "稀疏视角场景生成基准" in t_sp2
        assert "续对照" in t_sp2
        # Spread 5 (0-idx 4): Orig P.5 (5. Conclusion) sits directly beside Tr P.3 (5. 结论)!
        t_sp4 = d_sbs[4].get_text().replace("\xa0", " ")
        assert "5. Conclusion" in t_sp4
        assert "5. 结论" in t_sp4
        assert "译文 P.3（续对照）" in t_sp4
        # Zero broken GOTO links
        for pg in d_sbs:
            for lk in pg.get_links():
                if lk.get("kind") == pymupdf.LINK_GOTO:
                    assert 0 <= lk["page"] < len(d_sbs)

    tb_path = tmp_path / "aligned_tb.pdf"
    tb_rep = build_bilingual_pdf(orig_pdf, tr_pdf, tb_path, layout="top_bottom", page_pairs=pairs)
    assert tb_rep.pages_rendered == 5

    il_path = tmp_path / "aligned_il.pdf"
    il_rep = build_bilingual_pdf(orig_pdf, tr_pdf, il_path, layout="interleaved", page_pairs=pairs)
    # Interleaved emits every original page ONCE (5) + every translated page ONCE (3) = 8 pages!
    assert il_rep.pages_rendered == 8
    with pymupdf.open(str(il_path)) as d_il:
        assert len(d_il) == 8
        for pg in d_il:
            for lk in pg.get_links():
                if lk.get("kind") == pymupdf.LINK_GOTO:
                    assert 0 <= lk["page"] < len(d_il)


@pytest.mark.asyncio
async def test_workbench_api_serves_track_a_alignment_and_aligned_bilingual_build(
    tmp_path: Path,
) -> None:
    """API E2E: legacy/completed Track A job lazily builds & serves alignment + aligned SBS PDF."""
    data_dir = tmp_path / "data"
    token = "align-e2e-token"
    headers = {"X-Workbench-Token": token, "Origin": "http://127.0.0.1:8765"}

    def _factory(cfg, db) -> MockLLMClient:
        return MockLLMClient(
            model="mock-zh", target_lang=cfg.target_lang, ledger=TokenLedgerStore(db)
        )

    app = create_app(
        data_dir=data_dir,
        frontend_dist_dir=None,
        auth_token=token,
        port=8765,
        llm_client_factory=_factory,
        start_worker=False,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8765"
        ) as client,
    ):
        wb = app.state.workbench
        jid = "job_align_demo"
        out_dir = wb.workspace.output_dir_for_job(jid)

        orig_pdf = _write_text_pdf(
            out_dir / "2612.99999_original.pdf",
            [
                [
                    (90.0, "1. Introduction"),
                    (140.0, "Figure 1. Teaser overview with GenFusion360."),
                ],
                [(90.0, "2. Method"), (140.0, "PanoVGGT achieves 18.53 PSNR on HABI-12K [39].")],
                [(90.0, "3. Conclusion"), (140.0, "Table 1. Final results with 0.070 AbsRel.")],
            ],
            cjk=False,
        )
        tr_pdf = _write_text_pdf(
            out_dir / "2612.99999_zh.pdf",
            [
                [(90.0, "1. 引言"), (140.0, "Figure 1. GenFusion360 整体概览。")],
                [
                    (90.0, "2. 方法"),
                    (130.0, "PanoVGGT 在 HABI-12K [39] 上取得 18.53 PSNR。"),
                    (200.0, "3. 结论"),
                    (250.0, "Table 1. 最终结果 0.070 AbsRel。"),
                ],
            ],
            cjk=True,
        )

        doc_ir = DocumentIR(
            doc_id="latex_align_demo",
            metadata=DocumentMetadata(
                title="Demo Paper", source_lang="en", target_lang="zh", track=TrackType.LATEX
            ),
            blocks=[
                BlockNode(
                    block_id="b0001",
                    block_type=BlockType.HEADING,
                    reading_order=0,
                    spans=[InlineSpan(span_id="s1", text="3. Conclusion")],
                    translated_spans=[InlineSpan(span_id="t1", text="3. 结论")],
                    anchors=[
                        SourceAnchor(
                            kind=AnchorKind.LATEX_SPAN,
                            file_path="main.tex",
                            start_line=40,
                            end_line=40,
                        )
                    ],
                )
            ],
        )
        ir_path = doc_ir.save_json_atomic(out_dir / "2612.99999_ir.json")
        st_idx = SyncTexIndex(
            pdf_path=str(tr_pdf),
            num_pages=2,
            block_locations={
                "b0001": [
                    SyncTexLocation(
                        page_index=1,
                        bbox=BBox(x0=54, y0=190, x1=160, y1=210),
                        file_path="main.tex",
                        orig_line=40,
                        build_line=55,
                    )
                ]
            },
        )
        st_path = st_idx.save_json_atomic(out_dir / "2612.99999_zh.synctex.json")

        wb.job_store.create_job(
            job_id=jid,
            doc_id="latex_align_demo",
            source_path="2612.99999",
            source_lang="en",
            target_lang="zh",
        )
        wb.job_store.update_job(
            jid,
            status=JobStatus.COMPLETED,
            current_stage=JobStage.DONE,
        )
        man = JobArtifactManifest(
            job_id=jid,
            doc_id="latex_align_demo",
            track=TrackType.LATEX,
            title="Demo Paper",
            source_name="2612.99999",
            source_path="2612.99999",
            arxiv_ref="2612.99999",
            original_pdf_path=str(orig_pdf),
            translated_pdf_path=str(tr_pdf),
            ir_json_path=str(ir_path),
            synctex_json_path=str(st_path),
            bilingual_layout="side_by_side",
        )
        wb.workspace.save_manifest(man)

        # 1. GET /blocks lazily computes & returns alignment payload
        r_blk = await client.get(f"/api/jobs/{jid}/blocks", headers=headers)
        assert r_blk.status_code == 200
        payload = r_blk.json()
        align = payload["alignment"]
        assert align is not None
        assert align["available"] is True
        assert align["orig_num_pages"] == 3
        assert align["tr_num_pages"] == 2
        assert align["orig_to_tr_page"] == [0, 1, 1]
        assert align["block_alignments"]["b0001"]["orig_page"] == 2
        assert align["block_alignments"]["b0001"]["tr_page"] == 1

        # 2. On-demand side_by_side build uses anchor alignment (3 spreads, P.3 <-> P.2)
        r_build = await client.post(
            f"/api/jobs/{jid}/artifacts/build",
            json={"artifact_kind": "bilingual_pdf", "bilingual_layout": "side_by_side"},
            headers=headers,
        )
        assert r_build.status_code == 200, r_build.text
        r_pdf = await client.get(f"/api/jobs/{jid}/files/bilingual_pdf", headers=headers)
        assert r_pdf.status_code == 200
        with pymupdf.open(stream=r_pdf.content, filetype="pdf") as d_bi:
            assert len(d_bi) == 3
            sp3_text = d_bi[2].get_text().replace("\xa0", " ")
            assert "3. Conclusion" in sp3_text
            assert "3. 结论" in sp3_text
            assert "续对照" in sp3_text
