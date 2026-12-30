"""Tests for Track A AST parser, Canonical IR mapping, preamble injection, and reconstructor."""

from __future__ import annotations

from pathlib import Path

from app.ir.enums import AnchorKind, BlockType, SpanKind, TrackType
from app.tracks.latex.loader import load_latex_project, strip_latex_comments
from app.tracks.latex.parser import parse_latex_project
from app.tracks.latex.preamble import (
    analyze_preamble,
    choose_preferred_engine,
    inject_multilang_preamble,
)
from app.tracks.latex.reconstructor import (
    escape_latex_text,
    has_balanced_braces,
    reconstruct_latex_project,
    sanitize_latex_fragment,
)


def _create_rich_project(tmp_path: Path) -> Path:
    root = tmp_path / "rich_paper"
    (root / "sections").mkdir(parents=True)

    (root / "main.tex").write_text(
        r"""\pdfoutput=1
% Leading preamble comment that shifts byte offsets if comments aren't space-padded
\documentclass[sigconf]{acmart}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{listings}
\usepackage{tikz}
\newcommand{\myMethod}{\textsc{ProtoNet}}
\DeclareMathOperator*{\argmax}{arg\,max}

\title{Neural Translation with \emph{Structured} Tables}

\begin{document}
\author{Alice Smith}
\affiliation{\institution{Example University}\country{USA}}
\email{alice@example.edu}

\begin{CCSXML}
<ccs2012><concept><concept_desc>Computing methodologies</concept_desc></concept></ccs2012>
\end{CCSXML}
\ccsdesc[500]{Computing methodologies~Machine translation}
\keywords{machine translation, latex}

\begin{abstract}
We present \textbf{accurate} translation with $E = mc^2$ and 95\% precision
\citep[see][p.~4]{smith2020}.
\end{abstract}

\maketitle

\input{sections/body}

\begin{thebibliography}{1}
\bibitem{smith2020} Alice Smith. 2020. Title.
\end{thebibliography}
\end{document}
""",
        encoding="utf-8",
    )

    (root / "sections" / "body.tex").write_text(
        r"""\section{Introduction}\label{sec:intro}
This paragraph tests \textbf{Theorem \ref{thm:1}: $x > 0$}, a
\href{https://example.org}{project page}, custom macro \myMethod{},
accented name Schr\"odinger, and a
footnote\footnote{See Appendix for proof details with $\alpha = 0.5$.}.

\begin{equation}
\label{eq:loss}
\mathcal{L} = \sum_{i=1}^{N} \log p(y_i \mid x_i)
\end{equation}

\begin{lstlisting}[language=Python]
def leak_guard(x):
    return x + $1 # % not latex \section{Fake}
\end{lstlisting}

\begin{tikzpicture}
\draw (0,0) -- (1,1) node {Untouched TikZ};
\end{tikzpicture}

\subsection{Structured Evaluation}
\begin{itemize}
  \item First experimental finding on \texttt{WMT14}.
  \item Second observation with \emph{italic emphasis}.
\end{itemize}

\begin{table}[t]
\centering
\caption{Performance comparison across benchmarks.}
\resizebox{\textwidth}{!}{
\begin{tabular}{lccc}
\toprule
Method & \multicolumn{2}{c}{Accuracy Metrics} & Latency \\
\midrule
Baseline Model & 81.2 & 79.5 & 12ms \\
\textbf{Our Approach} & \textbf{88.4} & \textbf{87.1} & \textbf{10ms} \\
\bottomrule
\end{tabular}
}
\end{table}
""",
        encoding="utf-8",
    )
    return root


def test_strip_latex_comments_preserves_exact_char_offsets() -> None:
    sample = (
        "% comment line\n"
        "\\documentclass{article} % inline\n"
        "Value 50\\% ok % tail\n"
        "\\begin{document}\n"
    )
    stripped = strip_latex_comments(sample)
    assert len(stripped) == len(sample)
    assert stripped.count("\n") == sample.count("\n")
    idx = stripped.index("\\begin{document}")
    assert sample[idx : idx + len("\\begin{document}")] == "\\begin{document}"
    assert "50\\%" in stripped


def test_parser_protects_ast_structures_and_maps_canonical_ir(tmp_path: Path) -> None:
    root = _create_rich_project(tmp_path)
    project = load_latex_project(root)
    parsed = parse_latex_project(project, source_lang="en", target_lang="zh")
    doc = parsed.doc

    assert doc.metadata.track == TrackType.LATEX
    assert doc.metadata.title == "Neural Translation with Structured Tables"
    assert parsed.file_order == ["main.tex", "sections/body.tex"]

    # Every block has LATEX_SPAN anchor
    all_blocks = doc.iter_all_blocks()
    for blk in all_blocks:
        assert blk.anchors
        assert blk.anchors[0].kind == AnchorKind.LATEX_SPAN

    # Section tree includes Abstract, Introduction, and nested Structured Evaluation
    sec_titles = [s.title for s in doc.sections]
    assert "Abstract" in sec_titles
    assert "Introduction" in sec_titles
    assert "Structured Evaluation" in sec_titles
    sub_sec = next(s for s in doc.sections if s.title == "Structured Evaluation")
    intro_sec = next(s for s in doc.sections if s.title == "Introduction")
    assert sub_sec.parent_id == intro_sec.section_id
    assert sub_sec.section_id in intro_sec.child_ids

    # acmart metadata & CCSXML MUST NOT leak into translatable body paragraphs
    translatable_texts = [b.plain_text() for b in all_blocks if b.translatable]
    joined_tr = "\n".join(translatable_texts)
    assert "Example University" not in joined_tr
    assert "alice@example.edu" not in joined_tr
    assert "ccs2012" not in joined_tr
    assert "leak_guard" not in joined_tr
    assert "Untouched TikZ" not in joined_tr
    assert "Fake" not in joined_tr

    # Protected blocks exist and are marked non-translatable
    eq_blocks = [b for b in all_blocks if b.block_type == BlockType.EQUATION_DISPLAY]
    code_blocks = [b for b in all_blocks if b.block_type == BlockType.CODE]
    fig_blocks = [b for b in all_blocks if b.block_type == BlockType.FIGURE]
    ref_blocks = [b for b in all_blocks if b.block_type == BlockType.REFERENCE]
    assert len(eq_blocks) == 1 and not eq_blocks[0].translatable
    # Both CCSXML and lstlisting are protected as non-translatable CODE blocks
    assert len(code_blocks) == 2 and all(not b.translatable for b in code_blocks)
    assert len(fig_blocks) == 1 and not fig_blocks[0].translatable
    assert len(ref_blocks) == 1 and not ref_blocks[0].translatable

    # Inline math, citation, link, custom macro, accent decoding, and footnote extraction
    intro_para = next(
        b
        for b in all_blocks
        if b.block_type == BlockType.PARAGRAPH and "Schrödinger" in b.plain_text()
    )
    span_kinds = {sp.kind for sp in intro_para.spans}
    assert SpanKind.INLINE_MATH in span_kinds
    assert SpanKind.LINK in span_kinds
    assert SpanKind.FOOTNOTE_REF in span_kinds
    assert SpanKind.LATEX_COMMAND in span_kinds

    # Tagged payload round-trips with zero nested-tag violations
    payload = intro_para.to_tagged_text()
    assert "<link " in payload.tagged_text
    assert "<m " in payload.tagged_text
    assert "<fn " in payload.tagged_text
    reconstructed = intro_para.apply_tagged_translation(payload.tagged_text)
    assert len(reconstructed) >= len(intro_para.spans) - 1

    # Linked footnote extracted as BlockType.FOOTNOTE
    footnotes = [b for b in all_blocks if b.block_type == BlockType.FOOTNOTE]
    assert len(footnotes) == 1
    assert "Appendix" in footnotes[0].plain_text()
    assert parsed.bindings[footnotes[0].block_id].parent_block_id == intro_para.block_id

    # Booktabs three-line table parsed even inside \resizebox{...}{!}{...}
    tables = [b for b in all_blocks if b.block_type == BlockType.TABLE]
    assert len(tables) == 1
    grid = tables[0].table
    assert grid is not None
    assert grid.is_three_line is True
    assert grid.caption_block_id is not None
    # \multicolumn{2}{c}{Accuracy Metrics} has col_span=2
    assert any(c.col_span == 2 for c in grid.cells)
    # Numeric cells like "81.2" and "12ms" are not marked translatable, while prose cells are
    cell_blocks = [cb for c in grid.cells for cb in c.blocks]
    tr_cell_texts = [cb.plain_text() for cb in cell_blocks if cb.translatable]
    assert any("Accuracy Metrics" in t for t in tr_cell_texts)
    assert any("Baseline Model" in t for t in tr_cell_texts)
    assert not any(t.strip() == "81.2" for t in tr_cell_texts)
    assert not any(t.strip() == "12ms" for t in tr_cell_texts)


def test_escape_latex_text_and_sanitize_safety() -> None:
    # Escapes bare specials without double-escaping already-escaped sequences
    escaped = escape_latex_text(r"Gain 50% (already 25\%) on A&B #1_v2 $100 {x} ~ ^ C:\path")
    assert r"50\%" in escaped
    assert r"25\%" in escaped
    assert r"\textbackslash{}%" not in escaped
    assert r"A\&B" in escaped
    assert r"\#1\_v2" in escaped
    assert r"\$100" in escaped
    assert r"\{x\}" in escaped
    assert r"\textasciitilde{}" in escaped
    assert r"\textasciicircum{}" in escaped
    assert r"\textbackslash{}path" in escaped

    # Table cell collapses newlines
    assert "\n" not in escape_latex_text("Line 1\nLine 2", in_table_cell=True)

    # Macro arg sanitization collapses blank lines and strips trailing bare comments
    san = sanitize_latex_fragment("Title\n\nSecond % stray comment", slot_kind="macro_arg")
    assert "\n\n" not in san
    assert "stray comment" not in san

    assert has_balanced_braces(r"\textbf{你好} $a_{1}$ \{ok\}") is True
    assert has_balanced_braces(r"\textbf{unclosed") is False
    assert has_balanced_braces(r"extra closing}") is False


def test_preamble_injection_all_languages_and_sanitization() -> None:
    src_acmart = (
        "\\pdfoutput=1\n"
        "\\documentclass[sigconf]{acmart}\n"
        "\\usepackage{cmap}\n"
        "\\begin{document}\nHello\n\\end{document}\n"
    )
    info = analyze_preamble(src_acmart)
    assert info.document_class == "acmart"
    assert info.has_pdfoutput is True
    assert info.has_xcolor is True
    assert info.has_hyperref is True

    # Chinese XeLaTeX + bilingual: guards \pdfoutput=1, fontenc & cmap, avoids xcolor clash
    src_fontenc = (
        "\\pdfoutput=1\n"
        "\\documentclass[sigconf]{acmart}\n"
        "\\usepackage[T1]{fontenc}\n"
        "\\usepackage{cmap}\n"
        "\\begin{document}\nHello\n\\end{document}\n"
    )
    res_zh = inject_multilang_preamble(
        src_fontenc, target_lang="zh", engine="xelatex", bilingual=True
    )
    assert r"\ifdefined\pdfoutput" in res_zh.content
    assert r"\usepackage{xeCJK}" in res_zh.content
    assert r"\@ifpackageloaded{xcolor}" in res_zh.content
    assert r"\newcommand{\ptBilingualBlock}" in res_zh.content
    assert r"\newcommand{\ptBilingualCell}" in res_zh.content
    assert r"\ifhmode\par\fi" in res_zh.content
    assert res_zh.line_delta_before_body > 0
    san_joined = " ".join(res_zh.sanitized_directives)
    assert "cmap" in san_joined
    assert "fontenc" in san_joined

    # Chinese LuaLaTeX fallback injects luatexja-fontspec
    res_lua = inject_multilang_preamble(src_acmart, target_lang="zh", engine="lualatex")
    assert r"\usepackage{luatexja-fontspec}" in res_lua.content

    # Japanese prefers lualatex when luatexja is available
    plain_art = "\\documentclass{article}\n\\begin{document}\nHi\n\\end{document}\n"
    assert choose_preferred_engine(analyze_preamble(plain_art), target_lang="ja") in {
        "lualatex",
        "xelatex",
    }
    res_ja = inject_multilang_preamble(plain_art, target_lang="ja", engine="lualatex")
    assert r"\usepackage{luatexja-fontspec}" in res_ja.content

    # Korean injects kotex or xeCJK
    res_ko = inject_multilang_preamble(plain_art, target_lang="ko", engine="xelatex")
    assert (r"\usepackage{kotex}" in res_ko.content) or (r"\usepackage{xeCJK}" in res_ko.content)

    # Russian injects fontspec + polyglossia, EXCEPT skips polyglossia when babel is already present
    res_ru = inject_multilang_preamble(plain_art, target_lang="ru", engine="xelatex")
    assert r"\usepackage{fontspec}" in res_ru.content
    assert r"\setotherlanguage{russian}" in res_ru.content

    babel_art = (
        "\\documentclass{article}\n"
        "\\usepackage[english]{babel}\n"
        "\\begin{document}\nHi\n\\end{document}\n"
    )
    res_ru_babel = inject_multilang_preamble(babel_art, target_lang="ru", engine="xelatex")
    assert "polyglossia" not in res_ru_babel.content


def test_reconstructor_pure_bilingual_and_unbalanced_fallback(tmp_path: Path) -> None:
    root = _create_rich_project(tmp_path)
    project = load_latex_project(root)
    parsed = parse_latex_project(project, source_lang="en", target_lang="zh")

    # Apply realistic Chinese translations preserving inline tags + bare %&#_$ chars
    for blk in parsed.doc.iter_all_blocks():
        if not blk.translatable:
            continue
        payload = blk.to_tagged_text()
        if blk.block_type == BlockType.TITLE:
            blk.apply_tagged_translation('基于<i id="1">结构化</i>表格的神经翻译 100% & #1')
        elif blk.block_type == BlockType.HEADING and "Introduction" in blk.plain_text():
            blk.apply_tagged_translation("引言")
        elif blk.block_type == BlockType.FOOTNOTE:
            blk.apply_tagged_translation('详见附录中的证明细节，其中 <m id="1"/>。')
        elif "Schrödinger" in blk.plain_text():
            # Preserve exact tag IDs while reordering text around them
            tr = payload.tagged_text.replace("This paragraph tests", "本段测试").replace(
                "project page", "项目主页"
            )
            blk.apply_tagged_translation(tr)

    # Test pure translated reconstruction
    pure = reconstruct_latex_project(parsed, mode="translated", engine="xelatex")
    assert r"100\% \& \#1" in pure.files["main.tex"]
    assert r"\begin{lstlisting}" in pure.files["sections/body.tex"]
    assert r"\begin{tikzpicture}" in pure.files["sections/body.tex"]
    expected_fn = r"\footnote{详见附录中的证明细节，其中 $\alpha = 0.5$。}"
    assert expected_fn in pure.files["sections/body.tex"]
    assert r"\href{https://example.org}{项目主页}" in pure.files["sections/body.tex"]
    # Original \newcommand and \begin{thebibliography} untouched
    assert r"\newcommand{\myMethod}" in pure.files["main.tex"]
    assert r"\begin{thebibliography}" in pure.files["main.tex"]

    # Test bilingual reconstruction: no duplicate footnotes, soft bilingual block below prose
    bilingual = reconstruct_latex_project(parsed, mode="bilingual", engine="xelatex")
    body_bi = bilingual.files["sections/body.tex"]
    assert r"\ptBilingualBlock{" in body_bi
    # Original footnote carries bilingual text, no duplicate footnote number!
    assert body_bi.count(r"\footnote{") == 1
    expected_sec = r"\texorpdfstring{Introduction \ptBilingualInline{引言}}{Introduction / 引言}"
    assert expected_sec in body_bi

    # Test unbalanced brace override auto-fallback
    heading_blk = next(
        b
        for b in parsed.doc.iter_all_blocks()
        if b.block_type == BlockType.HEADING and "Introduction" in b.plain_text()
    )
    guarded = reconstruct_latex_project(
        parsed,
        mode="translated",
        repaired_latex_overrides={heading_blk.block_id: r"\textbf{broken unclosed brace"},
    )
    assert heading_blk.block_id in guarded.fallback_block_ids
    assert r"\section{Introduction}" in guarded.files["sections/body.tex"]


def test_specialrule_bare_url_acronyms_and_compact_bilingual_cell(tmp_path: Path) -> None:
    """Regression guard for real-world arXiv table rules, bare URLs, acronyms, and cell stack."""
    root = tmp_path / "edge_table"
    root.mkdir()
    (root / "main.tex").write_text(
        r"""\documentclass{article}
\usepackage{booktabs}
\begin{document}
https://github.com/example/repo

\begin{tabular}{lcc}
\toprule
Method & BLEU & EN-DE \\
\specialrule{1pt}{-1pt}{0pt}
\rule{0pt}{2.2ex}Baseline Model & 28.4 & 39.1 \\
\bottomrule
\end{tabular}
\end{document}
""",
        encoding="utf-8",
    )
    proj = load_latex_project(root)
    parsed = parse_latex_project(proj, source_lang="en", target_lang="zh")
    all_blocks = parsed.doc.iter_all_blocks()

    # Bare URL and short all-caps table acronym codes (BLEU, EN-DE) must stay non-translatable
    tr_texts = [b.plain_text().strip() for b in all_blocks if b.translatable]
    assert not any("https://github.com" in t for t in tr_texts)
    assert "BLEU" not in tr_texts
    assert "EN-DE" not in tr_texts
    assert "Baseline Model" in tr_texts

    # Translate Baseline Model and verify \specialrule stayed outside cell + compact vertical stack
    bm_blk = next(b for b in all_blocks if b.plain_text().strip() == "Baseline Model")
    bm_blk.apply_tagged_translation("基线模型")
    bi = reconstruct_latex_project(parsed, mode="bilingual", engine="xelatex")
    main_bi = bi.files["main.tex"]
    assert r"\specialrule{1pt}{-1pt}{0pt}" in main_bi
    assert r"\ptBilingualCell{Baseline Model}{基线模型}" in main_bi
    assert r"\ptBilingualInline{\specialrule" not in main_bi


def test_styled_macros_custom_text_macros_and_control_word_gluing(tmp_path: Path) -> None:
    """Verify \\textsc/\\textcolor/\\hl, safe custom text macros, and \\cmd{} CJK gluing guard."""
    root = tmp_path / "custom_macros"
    root.mkdir()
    (root / "main.tex").write_text(
        r"""\documentclass{article}
\usepackage{xcolor}
\newcommand{\final}[1]{{\color{black}{#1}}}
\newcommand{\para}[1]{\noindent\textbf{#1}}
\newcommand{\quot}[1]{\emph{``#1''}}
\newcommand{\eat}[1]{\ignorespaces}
\newcommand{\mc}[1]{\mathcal{#1}}
\newcommand{\bert}{BERT}
\begin{document}
We propose \textsc{ProtoNet}, \textcolor{blue}{important}, \hl{key}, and \bert: fast.

\para{Physical check.} \final{Users verified suggestions with $\alpha = 0.5$.}
Participants said \quot{I trusted the glasses} and \eat{hidden note} with $\mc{L}$.
\end{document}
""",
        encoding="utf-8",
    )
    parsed = parse_latex_project(load_latex_project(root), source_lang="en", target_lang="zh")
    paras = [b for b in parsed.doc.blocks if b.block_type == BlockType.PARAGRAPH]
    assert len(paras) == 2

    # Paragraph 1: \textsc, \textcolor, \hl emitted as <s id="..."> tags; \bert glued safely
    p1_tag = paras[0].to_tagged_text().tagged_text
    assert "<s " in p1_tag
    paras[0].apply_tagged_translation(
        p1_tag.replace("We propose", "我们提出")
        .replace("important", "重要")
        .replace("key", "关键")
        .replace(": fast.", "模型快速。")
    )

    # Paragraph 2: \para, \final, \quot translated while \eat and \mc stay protected
    p2_tag = paras[1].to_tagged_text().tagged_text
    assert "Physical check." in p2_tag
    assert "Users verified suggestions" in p2_tag
    assert "I trusted the glasses" in p2_tag
    assert "hidden note" not in p2_tag
    paras[1].apply_tagged_translation(
        p2_tag.replace("Physical check.", "物理核验。")
        .replace("Users verified suggestions with", "用户验证了建议，其中")
        .replace("Participants said", "参与者表示")
        .replace("I trusted the glasses", "我信任这副眼镜")
    )

    recon = reconstruct_latex_project(parsed, mode="translated", engine="xelatex")
    out_tex = recon.files["main.tex"]
    assert r"\textsc{ProtoNet}" in out_tex
    assert r"\textcolor{blue}{重要}" in out_tex
    assert r"\hl{关键}" in out_tex
    # Control-word gluing guard inserts {} between \bert and CJK letter
    assert r"\bert{}模型快速。" in out_tex
    assert r"\bert模型" not in out_tex
    assert r"\para{物理核验。}" in out_tex
    assert r"\final{用户验证了建议，其中 }" in out_tex or r"\final{用户验证了建议，其中}" in out_tex
    assert r"\quot{我信任这副眼镜}" in out_tex
    assert r"\eat{hidden note}" in out_tex


def test_wrapped_footnote_longtable_caption_siunitx_and_preamble_title_span(
    tmp_path: Path,
) -> None:
    """Guard against footnote wrapper corruption, longtable offset bug, siunitx & title drift."""
    root = tmp_path / "edge_fixes"
    root.mkdir()
    (root / "main.tex").write_text(
        "\\pdfoutput=1\n"
        "\\documentclass{article}\n"
        "\\usepackage{amsmath,inputenc}\n"
        "\\RequirePackage[T1]{fontenc}\n"
        "\\usepackage{longtable,siunitx}\n"
        "\\title{Original Paper Title}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "We study \\emph{attention\\footnote{See appendix.}} carefully.\n\n"
        "\\begin{longtable}{lS}\n"
        "\\caption{Results with $\\alpha = 0.5$ and \\textbf{bold}.} \\\\\n"
        "{Method} & {Top-1 Accuracy} \\\\\n"
        "Baseline & 95.2 \\\\\n"
        "\\end{longtable}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    parsed = parse_latex_project(load_latex_project(root), source_lang="en", target_lang="zh")

    # 1. longtable \caption math & formatting must NOT slice from file offset 0
    cap = next(b for b in parsed.doc.blocks if b.block_type == BlockType.CAPTION)
    assert any(sp.kind == SpanKind.INLINE_MATH and sp.text == r"$\alpha = 0.5$" for sp in cap.spans)
    assert any(
        sp.kind == SpanKind.TEXT and sp.text == "bold" and sp.raw_source == r"\textbf{__CONTENT__}"
        for sp in cap.spans
    )

    # 2. Translate title, paragraph, wrapped footnote, and siunitx table headers
    title_blk = next(b for b in parsed.doc.blocks if b.block_type == BlockType.TITLE)
    title_blk.apply_tagged_translation("原始论文标题")
    para_blk = next(
        b
        for b in parsed.doc.blocks
        if b.block_type == BlockType.PARAGRAPH and "attention" in b.plain_text()
    )
    para_blk.apply_tagged_translation(
        para_blk.to_tagged_text().tagged_text.replace("We study", "我们研究")
    )
    fn_blk = next(b for b in parsed.doc.blocks if b.block_type == BlockType.FOOTNOTE)
    fn_blk.apply_tagged_translation("见附录。")
    for b in parsed.doc.iter_all_blocks():
        if b.translatable and b.plain_text().strip() == "Method":
            b.apply_tagged_translation("方法")
        elif b.translatable and b.plain_text().strip() == "Top-1 Accuracy":
            b.apply_tagged_translation("Top-1 准确率")

    recon = reconstruct_latex_project(parsed, mode="translated", engine="xelatex")
    out_tex = recon.files["main.tex"]

    # Multi-package \usepackage{amsmath,inputenc} & \RequirePackage[T1]{fontenc} sanitized cleanly
    assert r"\usepackage{amsmath}" in out_tex
    assert any("inputenc" in s for s in recon.preamble_result.sanitized_directives)
    assert any("fontenc" in s for s in recon.preamble_result.sanitized_directives)

    # Wrapped footnote inside \emph preserves \footnote{...} command
    assert r"\emph{\footnote{见附录。}}" in out_tex

    # siunitx S-column outer braces preserved on translated headers
    assert r"{方法} & {Top-1 准确率}" in out_tex

    # Preamble \title span points to exact line 6 & slice after preamble sanitization
    t_span = recon.block_spans[title_blk.block_id]
    assert t_span.start_line == 6
    assert out_tex[t_span.char_start : t_span.char_end] == "原始论文标题"

    # Footnote span points inside parent paragraph to its own body & honors overrides
    overridden = reconstruct_latex_project(
        parsed,
        mode="translated",
        engine="xelatex",
        repaired_latex_overrides={fn_blk.block_id: "覆盖修复后的脚注。"},
    )
    assert r"\emph{\footnote{覆盖修复后的脚注。}}" in overridden.files["main.tex"]

    # Bilingual mode preserves wrapped footnote and strips trailing comments safely
    bi = reconstruct_latex_project(parsed, mode="bilingual", engine="xelatex")
    assert r"\emph{attention\footnote{See appendix. \ptBilingualInline{见附录。}}}" in bi.files[
        "main.tex"
    ]


def test_bilingual_multiscript_preamble_and_px_engine_detection() -> None:
    """Verify multi-script zh+ko / zh+ru preamble injection and LuaLaTeX px-unit detection."""
    src = "\\documentclass{article}\n\\begin{document}\n中文\n\\end{document}\n"
    res_zh_ko = inject_multilang_preamble(
        src, source_lang="zh", target_lang="ko", bilingual=True
    )
    assert res_zh_ko.engine == "xelatex"
    assert r"AutoFallBack=true" in res_zh_ko.content
    assert r"\setCJKfallbackfamilyfont" in res_zh_ko.content

    res_zh_ru = inject_multilang_preamble(
        src, source_lang="zh", target_lang="ru", bilingual=True
    )
    assert r"\usepackage{xeCJK}" in res_zh_ru.content
    assert r"\setmainfont{" in res_zh_ru.content

    # px unit in included project file triggers automatic LuaLaTeX selection
    px_engine = choose_preferred_engine(
        analyze_preamble(src),
        target_lang="zh",
        project_texts=[r"\includegraphics[width=360px]{fig.pdf}"],
    )
    assert px_engine == "lualatex"

    # Negative/positive px units in \vspace / \hspace / \setlength also select LuaLaTeX
    assert (
        choose_preferred_engine(
            analyze_preamble(src),
            target_lang="zh",
            project_texts=[r"\vspace{-2px}"],
        )
        == "lualatex"
    )
    assert (
        choose_preferred_engine(
            analyze_preamble(src),
            target_lang="zh",
            project_texts=[r"\setlength{\tabcolsep}{4px}"],
        )
        == "lualatex"
    )
    # Ordinary prose mentioning "512px" must NOT force LuaLaTeX
    assert (
        choose_preferred_engine(
            analyze_preamble(src),
            target_lang="zh",
            project_texts=["Each rendered panorama has resolution 512px by 1024px."],
        )
        == "xelatex"
    )


def test_preamble_maketitle_teaser_hook_and_table_identifier_filter(tmp_path: Path) -> None:
    """Preamble \\@maketitle teaser includes are parsed; model/metric table IDs stay verbatim."""
    proj_dir = tmp_path / "teaser_and_tbl"
    (proj_dir / "fig").mkdir(parents=True)
    (proj_dir / "fig" / "teaser.tex").write_text(
        r"""\begin{minipage}{\textwidth}
  \centering
  \includegraphics[width=\linewidth]{teaser.png}
  \captionof{figure}{\textbf{Panoramic memory teaser.} Unposed photos initialize a compact scene.}
  \label{fig:teaser}
\end{minipage}
""",
        encoding="utf-8",
    )
    (proj_dir / "main.tex").write_text(
        r"""\documentclass[10pt,twocolumn]{article}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{caption}
\title{Imagine a World with an Evolving Panoramic Memory}
\makeatletter
\g@addto@macro\@maketitle{\vspace{-12pt}\input{fig/teaser}}
\makeatother
\begin{document}
\maketitle
\begin{table}[t]
\centering
\caption{Evaluation of reconstruction.}
\begin{tabular}{@{}lcccc@{}}
\toprule
Method & AbsRel$\downarrow$ & Acc.$\downarrow$ & 360Loc & HABI-12K benchmark \\
\midrule
Argus~\cite{li2026argus} & 0.125 & 0.364 & 76.2 & 15.5 \\
PanoVGGT~\cite{guo2026panovggt} & 0.107 & 0.214 & 95.2 & 16.2 \\
WorldMirror 2.0~\cite{hyworld2026} & 0.110 & 0.220 & 88.0 & 17.1 \\
Difix3D+~\cite{wu2025difix3d} & 0.095 & 0.180 & 90.1 & 18.0 \\
Baseline~\cite{base2025} & 0.200 & 0.400 & 60.0 & 12.0 \\
Before update & 0.150 & 0.300 & 70.0 & 14.3 \\
Ours + Repair & 0.090 & 0.140 & 98.4 & 19.0 \\
\bottomrule
\end{tabular}
\end{table}
\begin{table*}[t]
\resizebox{\textwidth}{!}{\begin{tabular}{ll}
Setting & Realsee3D (real) \\
w/o text condition & 16.67 \\
\end{tabular}}
\end{table*}
\end{document}
""",
        encoding="utf-8",
    )

    project = load_latex_project(proj_dir)
    parsed = parse_latex_project(project, source_lang="en", target_lang="zh")

    # 1. Teaser caption attached via \g@addto@macro\@maketitle MUST be extracted & translatable
    teaser_caps = [
        b
        for b in parsed.doc.iter_all_blocks()
        if b.block_type == BlockType.CAPTION
        and b.anchors
        and b.anchors[0].file_path == "fig/teaser.tex"
    ]
    assert len(teaser_caps) == 1
    assert teaser_caps[0].translatable is True
    assert "Panoramic memory teaser" in teaser_caps[0].plain_text()

    # 2. Proper-noun model/benchmark/metric identifiers in table cells stay non-translatable,
    #    while genuine prose/headers stay translatable
    tbl_cells = [
        b
        for b in parsed.doc.iter_all_blocks()
        if parsed.bindings.get(b.block_id) and parsed.bindings[b.block_id].slot_kind == "table_cell"
    ]
    by_plain = {b.plain_text().strip(): b.translatable for b in tbl_cells}
    for non_tr in (
        "AbsRel",
        "360Loc",
        "Argus",
        "PanoVGGT",
        "WorldMirror 2.0",
        "Difix3D+",
    ):
        matches = [v for k, v in by_plain.items() if k.startswith(non_tr)]
        assert matches and all(m is False for m in matches), (non_tr, by_plain)

    for must_tr in (
        "Method",
        "HABI-12K benchmark",
        "Baseline",
        "Before update",
        "Ours + Repair",
        "Setting",
        "Realsee3D (real)",
        "w/o text condition",
    ):
        matches = [v for k, v in by_plain.items() if k.startswith(must_tr)]
        assert matches and all(m is True for m in matches), (must_tr, by_plain)

    # 3. Reconstructor wraps ONLY unwrapped top-level tabular in \ptFitBox{...}, NOT \resizebox
    recon = reconstruct_latex_project(parsed, mode="translated", engine="lualatex")
    rebuilt_main = recon.files["main.tex"]
    assert r"\providecommand{\ptFitBox}[1]" in rebuilt_main
    assert rebuilt_main.count(r"\ptFitBox{\begin{tabular}") == 1
    assert r"\resizebox{\textwidth}{!}{\begin{tabular}" in rebuilt_main
    assert r"\resizebox{\textwidth}{!}{\ptFitBox{" not in rebuilt_main

    # 4. Putting the table block in fallback_block_ids cleanly skips \ptFitBox wrapping
    tables = [b for b in parsed.doc.blocks if b.block_type == BlockType.TABLE]
    recon_fb = reconstruct_latex_project(
        parsed,
        mode="translated",
        engine="lualatex",
        fallback_block_ids={t.block_id for t in tables},
    )
    assert r"\ptFitBox{\begin{tabular}" not in recon_fb.files["main.tex"]
