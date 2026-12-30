"""Integration & unit tests for Track A compiler, self-healing, SyncTeX, and TrackALatexPipeline."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
import pytest

from app.brain.client import MockLLMClient
from app.brain.pipeline import TranslationBrain
from app.config import AppConfig
from app.db.database import WorkbenchDB
from app.db.models import JobStatus
from app.ir.enums import BlockType, SpanKind
from app.ir.models import InlineSpan
from app.tracks.latex import (
    LatexPipelineOptions,
    SyncTexIndex,
    TrackALatexPipeline,
    compile_latex_with_self_healing,
    compile_original_latex_project,
    discover_texlive_toolchain,
    filter_windows_console_banners,
    load_latex_project,
    parse_latex_log_errors,
    parse_latex_project,
    reconstruct_latex_project,
)
from eval.metrics import evaluate_links_and_toc, evaluate_text_layer_cleanliness

_TOOLCHAIN = discover_texlive_toolchain()
_REQUIRES_TEXLIVE = pytest.mark.skipif(
    not _TOOLCHAIN.available,
    reason="Local TeX Live toolchain (latexmk + xelatex/lualatex) is not available.",
)


def _create_compilable_multifile_project(tmp_path: Path) -> Path:
    root = tmp_path / "mini_paper"
    (root / "sections").mkdir(parents=True)

    (root / "main.tex").write_text(
        r"""\pdfoutput=1
\documentclass{article}
\usepackage{amsmath}
\usepackage{booktabs}
\usepackage{hyperref}

\title{Structured Evaluation of Neural Translation Models}
\author{Alice Researcher}

\begin{document}
\maketitle

\begin{abstract}
We propose a reliable neural architecture achieving 95\% accuracy with $E = mc^2$.
\end{abstract}

\input{sections/body}

\begin{thebibliography}{1}
\bibitem{vaswani2017} A. Vaswani et al. Attention Is All You Need. 2017.
\end{thebibliography}
\end{document}
""",
        encoding="utf-8",
    )

    (root / "sections" / "body.tex").write_text(
        r"""\section{Introduction}\label{sec:intro}
This section introduces \textbf{structured decoding} and cites prior work
\cite{vaswani2017}\footnote{Details are available in the appendix.}.

\begin{equation}
\label{eq:attn}
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
\end{equation}

\section{Experimental Results}\label{sec:exp}
Table~\ref{tab:main} summarizes our benchmark measurements across datasets.

\begin{table}[h]
\centering
\caption{Comparison of translation quality across models.}
\label{tab:main}
\begin{tabular}{lcc}
\toprule
Method & BLEU Score & Latency \\
\midrule
Baseline System & 28.4 & 15ms \\
\textbf{Proposed Model} & \textbf{31.8} & \textbf{12ms} \\
\bottomrule
\end{tabular}
\end{table}
""",
        encoding="utf-8",
    )
    return root


def test_filter_windows_console_banners_and_log_parser(tmp_path: Path) -> None:
    noisy = (
        "Initial Win CP for (console input, console output, system): (CP936, CP936, CP936)\n"
        "I changed them all to CP936\n"
        "./sections/body.tex:12: Undefined control sequence.\n"
        "l.12 \\badMacro\n"
        "LaTeX Warning: Reference `sec:missing' on page 1 undefined.\n"
    )
    cleaned = filter_windows_console_banners(noisy)
    assert "Initial Win CP" not in cleaned
    assert "I changed them" not in cleaned
    assert "./sections/body.tex:12:" in cleaned

    proj = load_latex_project(_create_compilable_multifile_project(tmp_path))
    parsed = parse_latex_project(proj)
    recon = reconstruct_latex_project(parsed, mode="translated")

    # Locate the line of the Introduction paragraph in reconstructed sections/body.tex
    intro_blk = next(
        b
        for b in parsed.doc.iter_all_blocks()
        if b.block_type == BlockType.PARAGRAPH and "structured decoding" in b.plain_text()
    )
    span = recon.block_spans[intro_blk.block_id]

    fake_log = f"./sections/body.tex:{span.start_line}: Undefined control sequence.\n"
    diags, warn_cnt = parse_latex_log_errors(
        fake_log,
        build_dir=tmp_path,
        known_files=set(recon.files.keys()),
        main_tex=recon.main_tex,
        reconstructed=recon,
    )
    assert len(diags) == 1
    assert diags[0].file_path == "sections/body.tex"
    assert diags[0].line == span.start_line
    assert diags[0].block_id == intro_blk.block_id
    assert warn_cnt == 0

    # Also test classic `! Error` + `l.N` fallback format
    classic_log = (
        f"(./main.tex (./sections/body.tex\n"
        f"! Missing $ inserted.\n"
        f"l.{span.start_line} bad_underscore\n"
    )
    diags_classic, _ = parse_latex_log_errors(
        classic_log,
        build_dir=tmp_path,
        known_files=set(recon.files.keys()),
        main_tex=recon.main_tex,
        reconstructed=recon,
    )
    assert len(diags_classic) == 1
    assert diags_classic[0].block_id == intro_blk.block_id


@_REQUIRES_TEXLIVE
async def test_compile_pure_bilingual_and_synctex_bidirectional(tmp_path: Path) -> None:
    proj_dir = _create_compilable_multifile_project(tmp_path)
    project = load_latex_project(proj_dir)
    parsed = parse_latex_project(project, source_lang="en", target_lang="zh")

    # Apply realistic Chinese + technical ASCII translations across all structural block types
    for blk in parsed.doc.iter_all_blocks():
        if not blk.translatable:
            continue
        payload = blk.to_tagged_text()
        if blk.block_type == BlockType.TITLE:
            blk.apply_tagged_translation("神经翻译模型的结构化评测")
        elif blk.block_type == BlockType.HEADING and "Introduction" in blk.plain_text():
            blk.apply_tagged_translation("引言")
        elif blk.block_type == BlockType.HEADING and "Experimental" in blk.plain_text():
            blk.apply_tagged_translation("实验结果")
        elif blk.block_type == BlockType.CAPTION:
            blk.apply_tagged_translation("不同模型的翻译质量对比结果。")
        elif blk.block_type == BlockType.FOOTNOTE:
            blk.apply_tagged_translation("详细推导过程见附录。")
        elif "95%" in blk.plain_text():
            blk.apply_tagged_translation(
                '我们提出了一种可靠的神经架构，在公式 <m id="1"/> 下达到 95% 准确率。'
            )
        elif "structured decoding" in blk.plain_text():
            tr = payload.tagged_text.replace(
                "This section introduces ", "本节介绍"
            ).replace("structured decoding", "结构化解码").replace(
                " and cites prior work ", "并引用先前工作"
            )
            blk.apply_tagged_translation(tr)
        elif "summarizes our benchmark" in blk.plain_text():
            tr = payload.tagged_text.replace("Table", "表").replace(
                "summarizes our benchmark measurements across datasets.",
                "总结了跨数据集的基准评测指标。",
            )
            blk.apply_tagged_translation(tr)
        elif "Baseline System" in blk.plain_text():
            blk.apply_tagged_translation("基线系统")
        elif "Proposed Model" in blk.plain_text():
            blk.apply_tagged_translation('<b id="1">所提出模型</b>')
        elif "Method" in blk.plain_text():
            blk.apply_tagged_translation("方法")
        elif "BLEU Score" in blk.plain_text():
            blk.apply_tagged_translation("BLEU 分数")
        elif "Latency" in blk.plain_text():
            blk.apply_tagged_translation("延迟")

    # 1. Pure translated Chinese PDF
    out_pure = tmp_path / "out" / "paper_zh.pdf"
    st_pure = tmp_path / "out" / "paper_zh.synctex.gz"
    res_pure = await compile_latex_with_self_healing(
        parsed,
        out_pure,
        mode="translated",
        output_synctex=st_pure,
        target_lang="zh",
    )
    assert res_pure.success is True, res_pure.log_excerpt
    assert res_pure.page_count >= 1
    assert out_pure.is_file()
    assert st_pure.is_file()
    assert res_pure.fallback_block_ids == []

    # Verify extracted PDF text contains Chinese prose, escaped 95%, and untouched math
    doc_pdf = pymupdf.open(str(out_pure))
    full_text = "\n".join(page.get_text() for page in doc_pdf)
    doc_pdf.close()
    assert "神经翻译模型的结构化评测" in full_text
    assert "结构化解码" in full_text
    assert "95%" in full_text
    assert "基线系统" in full_text
    assert "Attention" in full_text

    # Verify eval/ metrics: clean text layer, valid TOC & links
    clean = evaluate_text_layer_cleanliness(out_pure)
    lt = evaluate_links_and_toc(out_pure)
    assert clean["is_clean"] is True
    assert lt["toc_invalid"] == 0
    assert lt["links_internal_broken"] == 0

    # Verify SyncTeX bidirectional search (block <-> PDF and (file, line) <-> (page, x, y))
    idx = res_pure.synctex_index
    assert idx is not None
    assert len(idx.line_records) > 0
    assert len(idx.block_locations) >= 3

    intro_blk = next(
        b for b in parsed.doc.iter_all_blocks() if "structured decoding" in b.plain_text()
    )
    locs = idx.block_to_pdf(intro_blk.block_id)
    assert locs, "Expected SyncTeX mapping for Introduction paragraph block"
    loc0 = locs[0]
    cx = (loc0.bbox.x0 + loc0.bbox.x1) / 2.0
    cy = (loc0.bbox.y0 + loc0.bbox.y1) / 2.0
    inv_bid = idx.pdf_to_block(loc0.page_index, cx, cy)
    assert inv_bid == intro_blk.block_id

    inv_src = idx.inverse_search(loc0.page_index, cx, cy)
    assert inv_src is not None
    assert inv_src.file_path == "sections/body.tex"
    fwd = idx.forward_search(inv_src.file_path, inv_src.build_line)
    assert any(f.page_index == loc0.page_index for f in fwd)

    # Atomic JSON round-trip of SyncTexIndex
    st_json_path = idx.save_json_atomic(tmp_path / "out" / "paper_zh.synctex.json")
    reloaded = SyncTexIndex.load_json(st_json_path)
    assert reloaded.block_to_pdf(intro_blk.block_id) == locs

    # 2. Bilingual source-compiled Chinese PDF
    out_bi = tmp_path / "out" / "paper_bilingual_zh.pdf"
    res_bi = await compile_latex_with_self_healing(
        parsed,
        out_bi,
        mode="bilingual",
        target_lang="zh",
    )
    assert res_bi.success is True, res_bi.log_excerpt
    assert res_bi.page_count >= 1
    doc_bi = pymupdf.open(str(out_bi))
    bi_text = "\n".join(page.get_text() for page in doc_bi)
    doc_bi.close()
    # Both original English AND Chinese translation appear cleanly in bilingual output
    assert "structured decoding" in bi_text
    assert "结构化解码" in bi_text
    assert evaluate_text_layer_cleanliness(out_bi)["is_clean"] is True


@_REQUIRES_TEXLIVE
async def test_compiler_per_block_self_healing_repair_and_fallback(tmp_path: Path) -> None:
    root = tmp_path / "heal_paper"
    root.mkdir()
    (root / "main.tex").write_text(
        r"""\documentclass{article}
\begin{document}
\section{First Section}
This healthy paragraph should remain translated in the final PDF.

\section{Second Section}
This second paragraph will receive a deliberate LaTeX syntax error.
\end{document}
""",
        encoding="utf-8",
    )

    project = load_latex_project(root)
    parsed = parse_latex_project(project, source_lang="en", target_lang="zh")
    paras = [b for b in parsed.doc.blocks if b.block_type == BlockType.PARAGRAPH]
    assert len(paras) == 2

    # Paragraph 1: clean Chinese translation
    paras[0].apply_tagged_translation("这个健康的段落应在最终 PDF 中保持中文译文。")
    # Paragraph 2: inject an illegal undefined macro inside a LATEX_COMMAND span so TeX fails!
    paras[1].translated_spans = [
        InlineSpan(
            span_id="broken_0",
            kind=SpanKind.TEXT,
            text="破损段落测试",
            translatable=True,
        ),
        InlineSpan(
            span_id="broken_1",
            kind=SpanKind.LATEX_COMMAND,
            text="",
            raw_source=r"\nonExistentFatalMacro{boom}",
            translatable=False,
        ),
    ]

    # Case A: Repair callback returns None AND deterministic repair still triggers fallback ->
    # verify single-block source fallback heals the PDF while keeping paragraph 1 translated!
    called_bids: list[str] = []

    def _stubborn_repair(blk, bad_latex: str, err_msg: str) -> str | None:
        called_bids.append(blk.block_id)
        # Return another broken command so Phase 1 fails and Phase 2 falls back to original source
        return r"仍然失败 \anotherNonExistentMacro{x}"

    out_fb = tmp_path / "healed_fallback.pdf"
    res_fb = await compile_latex_with_self_healing(
        parsed,
        out_fb,
        mode="translated",
        target_lang="zh",
        enable_engine_fallback=False,
        max_heal_rounds=3,
        repair_fn=_stubborn_repair,
    )
    assert res_fb.success is True, res_fb.log_excerpt
    assert paras[1].block_id in called_bids
    assert paras[1].block_id in res_fb.fallback_block_ids
    assert paras[0].block_id not in res_fb.fallback_block_ids

    doc_fb = pymupdf.open(str(out_fb))
    txt_fb = doc_fb[0].get_text()
    doc_fb.close()
    assert "这个健康的段落应在最终" in txt_fb
    assert "deliberate LaTeX syntax error" in txt_fb  # single-block fallback preserved original

    # Case B: Repair callback succeeds -> block stays translated with zero fallbacks!
    def _working_repair(blk, bad_latex: str, err_msg: str) -> str | None:
        return "经过语法修复后的第二段中文译文。"

    out_rep = tmp_path / "healed_repaired.pdf"
    res_rep = await compile_latex_with_self_healing(
        parsed,
        out_rep,
        mode="translated",
        target_lang="zh",
        enable_engine_fallback=False,
        max_heal_rounds=3,
        repair_fn=_working_repair,
    )
    assert res_rep.success is True, res_rep.log_excerpt
    assert paras[1].block_id in res_rep.repaired_block_ids
    assert res_rep.fallback_block_ids == []
    doc_rep = pymupdf.open(str(out_rep))
    txt_rep = doc_rep[0].get_text()
    doc_rep.close()
    assert "经过语法修复后的第二段中文译文" in txt_rep


@_REQUIRES_TEXLIVE
@pytest.mark.parametrize(
    ("target_lang", "sample_text", "expected_substr"),
    [
        ("ja", "本論文では、新しいニューラル翻訳手法を提案する。", "ニューラル"),
        ("ko", "본 논문에서는 새로운 신경망 번역 기법을 제안한다.", "신경망"),
        ("ru", "В данной статье представлен новый метод нейронного перевода.", "нейронного"),
    ],
)
async def test_multilang_real_compile_ja_ko_ru(
    tmp_path: Path,
    target_lang: str,
    sample_text: str,
    expected_substr: str,
) -> None:
    root = tmp_path / f"paper_{target_lang}"
    root.mkdir()
    (root / "main.tex").write_text(
        r"""\documentclass{article}
\begin{document}
\section{Introduction}
We introduce a new neural translation approach.
\end{document}
""",
        encoding="utf-8",
    )
    project = load_latex_project(root)
    parsed = parse_latex_project(project, source_lang="en", target_lang=target_lang)
    para = next(b for b in parsed.doc.blocks if b.block_type == BlockType.PARAGRAPH)
    para.apply_tagged_translation(sample_text)

    out_pdf = tmp_path / f"out_{target_lang}.pdf"
    res = await compile_latex_with_self_healing(
        parsed,
        out_pdf,
        mode="translated",
        target_lang=target_lang,
    )
    assert res.success is True, f"{target_lang} compile failed:\n{res.log_excerpt}"
    doc = pymupdf.open(str(out_pdf))
    txt = doc[0].get_text()
    doc.close()
    assert expected_substr in txt


@_REQUIRES_TEXLIVE
async def test_track_a_pipeline_end_to_end_with_translation_brain(tmp_path: Path) -> None:
    proj_dir = _create_compilable_multifile_project(tmp_path)
    out_dir = tmp_path / "pipeline_out"
    db_path = tmp_path / "workbench.db"

    tag_re = re.compile(r"(<(?:/?[a-z]+(?:\s+id=\"\d+\")?\s*/?)>)")
    batch_re = re.compile(
        r"(?:^|\n)\[\[(\d+)\]\]\s*(.*?)"
        r"(?=\n(?:\[Section:|\[Prev context:|\[Next context:|\[\[\d+\]\])|\Z)",
        re.DOTALL,
    )

    def _tr_tagged(s: str) -> str:
        parts = tag_re.split(s)
        res = []
        for p in parts:
            if not p:
                continue
            if p.startswith("<") and p.endswith(">"):
                res.append(p)
            elif p.strip():
                # Keep digits/percents intact and emit natural Chinese text
                nums = re.findall(r"\d+(?:\.\d+)?%?", p)
                suffix = f" {' '.join(nums)}" if nums else ""
                res.append(f"学术中文译文段落{suffix}")
            else:
                res.append(p)
        return "".join(res)

    def _mock_handler(messages, stage: str):
        msg = messages[-1]["content"]
        if "Segments to translate:\n\n" in msg:
            body = msg.split("Segments to translate:\n\n", 1)[1]
            matches = batch_re.findall(body)
            return "\n".join(f"[[{i}]] {_tr_tagged(t.strip())}" for i, t in matches)
        if "with all inline tags preserved:\n\n" in msg:
            return _tr_tagged(msg.split("with all inline tags preserved:\n\n", 1)[1].strip())
        if "Output ONLY the corrected translation:\n\n" in msg:
            return _tr_tagged(msg.split("Output ONLY the corrected translation:\n\n", 1)[1].strip())
        return "学术中文译文段落"

    db = WorkbenchDB(db_path)
    try:
        cfg = AppConfig(
            provider="custom",
            api_key="mock-key",
            base_url="http://mock.local",
            model="mock-zh",
            source_lang="en",
            target_lang="zh",
            auto_glossary=False,
            batch_size=8,
            max_concurrency=2,
            db_path=str(db_path),
        )
        brain = TranslationBrain(db=db, config=cfg, llm_client=MockLLMClient(handler=_mock_handler))
        pipeline = TrackALatexPipeline(brain)

        result = await pipeline.run(
            proj_dir,
            out_dir,
            options=LatexPipelineOptions(
                source_lang="en",
                target_lang="zh",
                build_translated=True,
                build_bilingual=True,
            ),
            output_stem="e2e_mini",
        )
    finally:
        db.close()

    assert result.status == JobStatus.COMPLETED
    assert result.translation_result is not None
    assert result.translation_result.stage3_stats is not None
    assert result.translation_result.stage3_stats.translated_blocks >= 8
    assert result.translated_compile is not None and result.translated_compile.success
    assert result.bilingual_compile is not None and result.bilingual_compile.success
    assert result.ir_json_path is not None and Path(result.ir_json_path).is_file()
    assert result.translated_synctex_json_path is not None and Path(
        result.translated_synctex_json_path
    ).is_file()
    assert result.bilingual_synctex_json_path is not None and Path(
        result.bilingual_synctex_json_path
    ).is_file()


def test_synctex_lazy_input_in_content_and_spatial_clustering(tmp_path: Path) -> None:
    """Guard against lazy Input: lines inside Content: and body+footnote box merging."""
    from app.tracks.latex.synctex import parse_synctex_file

    st_file = tmp_path / "sample.synctex"
    main_tex = (tmp_path / "main.tex").resolve()
    sec_tex = (tmp_path / "sections" / "intro.tex").resolve()
    # Input:2 appears lazily INSIDE Content:, and line 5 appears both at top & bottom of page
    st_file.write_text(
        "\n".join(
            [
                "SyncTeX Version:1",
                f"Input:1:{main_tex.as_posix()}",
                "Output:pdf",
                "Magnification:1000",
                "Unit:1",
                "X Offset:4736287",
                "Y Offset:4736287",
                "Content:",
                "{1",
                f"Input:2:{sec_tex.as_posix()}",
                "(2,5:0,6553600:13107200,655360,131072",
                "x2,5:3276800,6553600",
                ")",
                "(2,5:0,39321600:13107200,655360,131072",
                "x2,5:3276800,39321600",
                ")",
                "}1",
                "Postamble:",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    idx = parse_synctex_file(st_file, build_dir=tmp_path)
    assert "sections/intro.tex" in idx.source_files
    hits = idx.forward_search("sections/intro.tex", 5)
    # Must produce 2 spatially distinct clusters (top body & bottom footnote), NOT 1 giant box!
    assert len(hits) == 2
    assert hits[0].bbox.height < 30.0
    assert hits[1].bbox.height < 30.0
    assert abs(hits[1].bbox.y0 - hits[0].bbox.y0) > 300.0


async def test_track_a_pipeline_pauses_for_glossary_review(tmp_path: Path) -> None:
    proj_dir = _create_compilable_multifile_project(tmp_path)
    out_dir = tmp_path / "pause_out"
    db_path = tmp_path / "pause.db"
    db = WorkbenchDB(db_path)
    try:
        cfg = AppConfig(
            provider="custom",
            api_key="mock-key",
            base_url="http://mock.local",
            model="mock-zh",
            source_lang="en",
            target_lang="zh",
            auto_glossary=True,
            auto_glossary_limit=5,
            pause_for_glossary_review=True,
            db_path=str(db_path),
        )
        brain = TranslationBrain(db=db, config=cfg, llm_client=MockLLMClient())
        pipeline = TrackALatexPipeline(brain)
        res = await pipeline.run(
            proj_dir,
            out_dir,
            options=LatexPipelineOptions(
                source_lang="en",
                target_lang="zh",
                build_translated=True,
                build_bilingual=True,
            ),
        )
    finally:
        db.close()

    assert res.status == JobStatus.AWAITING_GLOSSARY_REVIEW
    assert res.translated_compile is None
    assert res.bilingual_compile is None
    assert res.ir_json_path is not None and Path(res.ir_json_path).is_file()


def test_log_parser_unwraps_79_column_wrapped_paths() -> None:
    """TeX hard-wraps .log lines at 79 columns; parser must unwrap long paths accurately."""
    wrapped_log = (
        "./sections/very_long_directory_name/experiment_ablation_tables_supplementary.te\n"
        "x:42: Undefined control sequence.\n"
        "l.42 \\badCmd\n"
    )
    known = {"sections/very_long_directory_name/experiment_ablation_tables_supplementary.tex"}
    diags, _ = parse_latex_log_errors(
        wrapped_log,
        build_dir=Path("."),
        known_files=known,
        main_tex="main.tex",
    )
    assert len(diags) == 1
    assert diags[0].file_path == (
        "sections/very_long_directory_name/experiment_ablation_tables_supplementary.tex"
    )
    assert diags[0].line == 42
    assert "Undefined control sequence" in diags[0].message


@_REQUIRES_TEXLIVE
async def test_bilingual_multiscript_zero_tofu_and_trailing_comment_safety(
    tmp_path: Path,
) -> None:
    """Real TeX Live compile of zh->ko, zh->ru bilingual (0 tofu) & trailing % comments."""
    # 1. Bilingual zh -> ko and zh -> ru render BOTH scripts with zero \uffff tofu
    proj_dir = tmp_path / "multiscript"
    proj_dir.mkdir()
    (proj_dir / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\section{引言 % todo\n}\n"
        "本文提出了一种高效的神经机器翻译架构。\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    pr_ko = parse_latex_project(load_latex_project(proj_dir), source_lang="zh", target_lang="ko")
    for b in pr_ko.doc.blocks:
        if b.block_type == BlockType.HEADING:
            b.apply_tagged_translation("서론")
        elif b.block_type == BlockType.PARAGRAPH:
            b.apply_tagged_translation(
                "본 논문은 효율적인 신경망 기계 번역 아키텍처를 제안한다."
            )
    out_ko = tmp_path / "zh_ko_bi.pdf"
    res_ko = await compile_latex_with_self_healing(
        pr_ko, out_ko, mode="bilingual", source_lang="zh", target_lang="ko"
    )
    assert res_ko.success is True and not res_ko.forced_pass, res_ko.log_excerpt
    doc_ko = pymupdf.open(str(out_ko))
    txt_ko = "\n".join(pg.get_text() for pg in doc_ko)
    doc_ko.close()
    assert "\uffff" not in txt_ko
    assert "高效" in txt_ko
    assert "신경망" in txt_ko

    pr_ru = parse_latex_project(load_latex_project(proj_dir), source_lang="zh", target_lang="ru")
    for b in pr_ru.doc.blocks:
        if b.block_type == BlockType.HEADING:
            b.apply_tagged_translation("Введение")
        elif b.block_type == BlockType.PARAGRAPH:
            b.apply_tagged_translation(
                "В данной статье представлен новый метод нейронного перевода."
            )
    out_ru = tmp_path / "zh_ru_bi.pdf"
    res_ru = await compile_latex_with_self_healing(
        pr_ru, out_ru, mode="bilingual", source_lang="zh", target_lang="ru"
    )
    assert res_ru.success is True and not res_ru.forced_pass, res_ru.log_excerpt
    doc_ru = pymupdf.open(str(out_ru))
    txt_ru = "\n".join(pg.get_text() for pg in doc_ru)
    doc_ru.close()
    assert "\uffff" not in txt_ru
    assert "高效" in txt_ru
    assert "нейронного" in txt_ru


@_REQUIRES_TEXLIVE
async def test_targeted_footnote_self_healing_and_no_silent_macro_deletion(
    tmp_path: Path,
) -> None:
    """Footnote error repairs ONLY the footnote (preserving parent paragraph) & never deletes."""
    root = tmp_path / "fn_heal_proj"
    root.mkdir()
    (root / "main.tex").write_text(
        r"""\documentclass{article}
\begin{document}
This healthy paragraph has a footnote\footnote{Original footnote detail.}.

Another paragraph with preserved original text.
\end{document}
""",
        encoding="utf-8",
    )
    parsed = parse_latex_project(load_latex_project(root), source_lang="en", target_lang="zh")
    paras = [b for b in parsed.doc.blocks if b.block_type == BlockType.PARAGRAPH]
    fn = next(b for b in parsed.doc.blocks if b.block_type == BlockType.FOOTNOTE)

    paras[0].apply_tagged_translation(
        paras[0]
        .to_tagged_text()
        .tagged_text.replace("This healthy paragraph has a footnote", "这个健康的段落有一个脚注")
    )
    fn.translated_spans = [
        InlineSpan(span_id="fn_bad_0", kind=SpanKind.TEXT, text="坏脚注", translatable=True),
        InlineSpan(
            span_id="fn_bad_1",
            kind=SpanKind.LATEX_COMMAND,
            text="",
            raw_source=r"\brokenFootnoteMacro{x}",
            translatable=False,
        ),
    ]
    # Also inject a broken command on paras[1] with NO repair_fn to verify deterministic repair
    # never deletes LATEX_COMMAND silently and instead falls back to original source text!
    paras[1].translated_spans = [
        InlineSpan(span_id="p2_bad_0", kind=SpanKind.TEXT, text="译文二", translatable=True),
        InlineSpan(
            span_id="p2_bad_1",
            kind=SpanKind.LATEX_COMMAND,
            text="",
            raw_source=r"\unknownFatalCommand{keep}",
            translatable=False,
        ),
    ]

    repaired_targets: list[str] = []

    def _repair_fn(blk, bad_latex: str, err_msg: str) -> str | None:
        repaired_targets.append(blk.block_id)
        if blk.block_id == fn.block_id:
            return "修复后的脚注内容。"
        return None

    out_pdf = tmp_path / "targeted_fn_heal.pdf"
    res = await compile_latex_with_self_healing(
        parsed,
        out_pdf,
        mode="translated",
        target_lang="zh",
        enable_engine_fallback=False,
        max_heal_rounds=3,
        repair_fn=_repair_fn,
    )
    assert res.success is True, res.log_excerpt
    assert fn.block_id in repaired_targets
    assert fn.block_id in res.repaired_block_ids
    assert paras[0].block_id not in res.fallback_block_ids
    assert paras[1].block_id in res.fallback_block_ids

    doc = pymupdf.open(str(out_pdf))
    txt = "\n".join(pg.get_text() for pg in doc)
    doc.close()
    assert "这个健康的段落有一个脚注" in txt
    assert "修复后的脚注内容" in txt
    assert "preserved original text" in txt


@_REQUIRES_TEXLIVE
async def test_biblatex_biber_compilation_without_prebuilt_bbl(tmp_path: Path) -> None:
    """Verify latexmk -xelatex compiles biblatex + biber projects with no .bbl bundled."""
    root = tmp_path / "biblatex_proj"
    root.mkdir()
    (root / "refs.bib").write_text(
        "@article{vaswani2017, author={Ashish Vaswani}, "
        "title={Attention Is All You Need}, journal={NeurIPS}, year={2017}}\n",
        encoding="utf-8",
    )
    (root / "main.tex").write_text(
        r"""\documentclass{article}
\usepackage[backend=biber]{biblatex}
\addbibresource{refs.bib}
\begin{document}
We follow prior work~\cite{vaswani2017}.
\printbibliography
\end{document}
""",
        encoding="utf-8",
    )
    parsed = parse_latex_project(load_latex_project(root), source_lang="en", target_lang="zh")
    para = next(b for b in parsed.doc.blocks if b.block_type == BlockType.PARAGRAPH)
    para.apply_tagged_translation(
        para.to_tagged_text().tagged_text.replace("We follow prior work", "我们沿用先前工作")
    )
    out_pdf = tmp_path / "biblatex_zh.pdf"
    res = await compile_latex_with_self_healing(
        parsed, out_pdf, mode="translated", target_lang="zh"
    )
    assert res.success is True, res.log_excerpt
    doc = pymupdf.open(str(out_pdf))
    txt = "\n".join(pg.get_text() for pg in doc)
    doc.close()
    assert "我们沿用先前工作" in txt
    assert "Vaswani" in txt
    assert "[1]" in txt


@_REQUIRES_TEXLIVE
async def test_compile_original_latex_project_and_graceful_failure(tmp_path: Path) -> None:
    """compile_original_latex_project builds unmodified TeX safely & fails gracefully on errors."""
    proj_dir = _create_compilable_multifile_project(tmp_path)
    orig_main_before = (proj_dir / "main.tex").read_text(encoding="utf-8")
    project = load_latex_project(proj_dir)

    out_orig = tmp_path / "out" / "mini_original.pdf"
    res = await compile_original_latex_project(project, out_orig)
    assert res.success is True, res.log_excerpt
    assert res.mode == "original"
    assert res.page_count >= 1
    assert out_orig.is_file()
    # Original project files must remain 100% untouched
    assert (proj_dir / "main.tex").read_text(encoding="utf-8") == orig_main_before
    with pymupdf.open(str(out_orig)) as d:
        orig_txt = " ".join(" ".join(pg.get_text() for pg in d).split())
        assert "Structured Evaluation of Neural Translation Models" in orig_txt
        assert "structured decoding" in orig_txt

    # Broken original project fails gracefully (returns success=False + non-empty error_summary)
    # AND must NOT return a stale pre-existing main.pdf nor waste 6 attempts on missing .cls!
    broken_dir = tmp_path / "broken_orig"
    broken_dir.mkdir()
    (broken_dir / "main.tex").write_text(
        r"\documentclass{nonexistent_class_xyz_999}\begin{document}Broken\end{document}" + "\n",
        encoding="utf-8",
    )
    stale_doc = pymupdf.open()
    stale_pg = stale_doc.new_page()
    stale_pg.insert_text((72, 72), "STALE_PREEXISTING_MAIN_PDF")
    stale_doc.save(str(broken_dir / "main.pdf"))
    stale_doc.close()

    broken_proj = load_latex_project(broken_dir)
    broken_out = tmp_path / "out" / "broken_original.pdf"
    res_bad = await compile_original_latex_project(broken_proj, broken_out)
    assert res_bad.success is False
    assert res_bad.pdf_path is None
    assert not broken_out.exists()
    assert bool(res_bad.error_summary)
    assert res_bad.compile_attempts == 1


@_REQUIRES_TEXLIVE
async def test_original_engine_selection_acmart_pdfoutput_and_archive_with_bbl(
    tmp_path: Path,
) -> None:
    """_select_original_engines picks pdflatex first for acmart+\\pdfoutput=1; archive+bbl works."""
    import tarfile

    from app.tracks.latex.compiler import _select_original_engines, discover_texlive_toolchain

    # 1. acmart + \pdfoutput=1 MUST choose pdflatex first (not xelatex via synthetic has_fontspec)
    ac_dir = tmp_path / "acmart_probe"
    ac_dir.mkdir()
    (ac_dir / "main.tex").write_text(
        "\\pdfoutput=1\n\\documentclass[sigconf]{acmart}\n\\begin{document}Test\\end{document}\n",
        encoding="utf-8",
    )
    ac_proj = load_latex_project(ac_dir)
    tc = discover_texlive_toolchain()
    assert _select_original_engines(ac_proj, tc)[0] == "pdflatex"

    # 2. Local .tar.gz bundle with \pdfoutput=1 + .bbl + figure PDF compiles cleanly via pdflatex
    bundle_src = tmp_path / "bundle_src"
    bundle_src.mkdir()
    (bundle_src / "figs").mkdir()
    fig_doc = pymupdf.open()
    fig_pg = fig_doc.new_page(width=180, height=90)
    fig_pg.draw_rect(pymupdf.Rect(10, 10, 170, 80), color=(0.1, 0.2, 0.8), width=2)
    fig_doc.save(str(bundle_src / "figs" / "arch.pdf"))
    fig_doc.close()
    (bundle_src / "paper.bbl").write_text(
        "\\begin{thebibliography}{1}\n"
        "\\bibitem{vaswani2017} A. Vaswani et al. Attention Is All You Need. NeurIPS 2017.\n"
        "\\end{thebibliography}\n",
        encoding="utf-8",
    )
    (bundle_src / "paper.tex").write_text(
        "\\pdfoutput=1\n"
        "\\documentclass{article}\n"
        "\\usepackage{graphicx}\n"
        "\\usepackage{hyperref}\n"
        "\\begin{document}\n"
        "\\section{Overview}\\label{sec:ov}\n"
        "We cite~\\cite{vaswani2017} and show Figure~\\ref{fig:a}.\n"
        "\\begin{figure}[h]\\centering\\includegraphics[width=0.5\\linewidth]{figs/arch.pdf}\n"
        "\\caption{Architecture diagram.}\\label{fig:a}\\end{figure}\n"
        "\\input{paper.bbl}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    archive_path = tmp_path / "bundle.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        for p in sorted(bundle_src.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(bundle_src).as_posix())

    loaded = load_latex_project(archive_path, work_dir=tmp_path / "unpacked_bundle")
    out_orig = tmp_path / "bundle_original.pdf"
    res = await compile_original_latex_project(loaded, out_orig)
    assert res.success is True, res.log_excerpt
    assert res.engine_used == "pdflatex"
    assert res.page_count >= 1
    with pymupdf.open(str(out_orig)) as d:
        txt = "\n".join(pg.get_text() for pg in d)
        assert "Vaswani" in txt
        assert "Architecture diagram" in txt


@_REQUIRES_TEXLIVE
async def test_twocolumn_overwide_table_fitbox_and_vspace_px_single_attempt(
    tmp_path: Path,
) -> None:
    """Two-column single-column tabular expanding in translation NEVER collides with col 2,
    and \\vspace{-2px} immediately picks LuaLaTeX on attempt 1 with zero wasted XeLaTeX retries.
    """
    proj_dir = tmp_path / "twocol_table_overflow"
    proj_dir.mkdir()
    (proj_dir / "main.tex").write_text(
        r"""\documentclass[10pt,twocolumn,letterpaper]{article}
\usepackage{booktabs}
\usepackage{graphicx}
\title{Two-Column Table Overflow Guard Test}
\begin{document}
\maketitle
\begin{table}[t]
\centering
\caption{Panoramic reconstruction evaluation.}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
Method & AUC & AbsRel & Accuracy & Completeness & NormalConsistency \\
\midrule
Baseline & 78.3 & 0.125 & 0.364 & 0.483 & 0.865 \\
Ours & 93.4 & 0.101 & 0.167 & 0.208 & 0.907 \\
\bottomrule
\end{tabular}
\end{table}
\section{Introduction}
We evaluate scene reconstruction with compact panoramic memory representations across indoor scenes.
\vspace{-2px}
\newpage
\section{Conclusion}
RightColumnSentinelOne demonstrates that right-column prose stays strictly
separated from left-column tables without any horizontal collision or overlap.

RightColumnSentinelTwo confirms that acknowledgments and final sections
remain crisp and legible across both translated and inline bilingual PDF builds.
\end{document}
""",
        encoding="utf-8",
    )

    parsed = parse_latex_project(load_latex_project(proj_dir), source_lang="en", target_lang="zh")
    for blk in parsed.doc.iter_all_blocks():
        if not blk.translatable:
            continue
        plain = blk.plain_text().strip()
        if plain == "Accuracy":
            blk.apply_tagged_translation("点云几何准确率指标")
        elif plain == "Completeness":
            blk.apply_tagged_translation("三维场景重建完整度指标")
        elif plain == "NormalConsistency":
            blk.apply_tagged_translation("表面法向一致性评价指标")
        elif plain == "Method":
            blk.apply_tagged_translation("对比方法名称")
        elif plain == "Baseline":
            blk.apply_tagged_translation("基线重建方法")
        elif plain == "Ours":
            blk.apply_tagged_translation("本文全景记忆方法")
        elif "RightColumnSentinelOne" in plain:
            blk.apply_tagged_translation(
                "右栏标记一表明右侧结论正文与左侧超宽表格之间保持清晰栏间距且无任何文字重叠。"
            )
        elif "RightColumnSentinelTwo" in plain:
            blk.apply_tagged_translation(
                "右栏标记二确认致谢与最终章节在纯译文和段下双语模式下都清晰可读。"
            )
        else:
            blk.apply_tagged_translation(f"中文译文：{plain[:24]}")

    for mode in ("translated", "bilingual"):
        out_pdf = tmp_path / f"twocol_{mode}.pdf"
        res = await compile_latex_with_self_healing(
            parsed,
            out_pdf,
            mode=mode,
            source_lang="en",
            target_lang="zh",
        )
        assert res.success is True and not res.forced_pass, res.log_excerpt
        assert res.engine_used == "lualatex"
        assert res.engines_tried == ["lualatex"]
        assert res.compile_attempts == 1

        with pymupdf.open(str(out_pdf)) as doc:
            for pg in doc:
                mid_x = pg.rect.width * 0.5
                lines = []
                for blk in pg.get_text("dict").get("blocks", []):
                    if blk.get("type") != 0:
                        continue
                    for ln in blk.get("lines", []):
                        txt = "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
                        if txt:
                            lines.append((pymupdf.Rect(ln["bbox"]), txt))
                # No left-column table line may overlap any right-column prose line!
                left_lines = [
                    (r, t)
                    for r, t in lines
                    if r.x0 < mid_x - 10.0 and r.width < pg.rect.width * 0.52
                ]
                right_lines = [(r, t) for r, t in lines if r.x0 > mid_x - 5.0]
                for r1, t1 in left_lines:
                    for r2, t2 in right_lines:
                        inter = r1 & r2
                        assert inter.is_empty or inter.width <= 1.0 or inter.height <= 1.0, (
                            f"Column collision in {mode}: {t1!r} {r1} overlaps {t2!r} {r2}"
                        )
