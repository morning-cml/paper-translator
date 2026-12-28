"""Comprehensive Track C (DOCX / PPTX / EPUB / Markdown / HTML / SRT) regression tests.

Guards EVERY v1 multi-format lesson (#25, #26, #27, #33) across all 6 formats:
- DOCX (#25, #26): element-object dedup (never `id()`), `is_linked_to_previous` header/footer
  safety (never creates empty header XML parts), stripping `w:numPr` on bilingual list clones,
  preserving `w:drawing` images & `w:br[@w:type='page']` page breaks inside runs, nested tables.
- PPTX: slides, text frames, grouped shapes (recursive), tables, speaker notes, rich runs.
- EPUB: OCF uncompressed `mimetype` first entry, OPF/NCX/nav/XHTML chapters, CSS preserved.
- Markdown (#27): protect BOTH sides of links & images, 4-backtick nested code fences,
  4-space indented nested list items & continuations NOT misclassified as code blocks,
  GFM pipe table cell `<br>` bilingual + newline/`|` sanitization, exact CRLF vs LF.
- HTML: DOCTYPE, `<script>`/`<style>`/`<pre>`, inline tags preserved, pure & bilingual modes.
- SRT (#27): UTF-8 BOM, UTF-16-LE BOM, UTF-16-BE BOM, CRLF vs LF, cue timing & inline tags.
- Unified `TrackCFormatPipeline` wired end-to-end with M1 `TranslationBrain`.
"""

from __future__ import annotations

import asyncio
import io
import zipfile
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.util import Inches as PptxInches

from app.brain.client import MockLLMClient
from app.brain.pipeline import TranslationBrain
from app.config import AppConfig
from app.db.database import WorkbenchDB
from app.ir.enums import TrackType
from app.tracks.formats import (
    FormatPipelineOptions,
    TrackCFormatPipeline,
    detect_track_for_path,
    parse_docx_to_ir,
    parse_epub_to_ir,
    parse_html_to_ir,
    parse_markdown_to_ir,
    parse_pptx_to_ir,
    parse_srt_to_ir,
    write_docx_from_ir,
    write_epub_from_ir,
    write_html_from_ir,
    write_markdown_from_ir,
    write_pptx_from_ir,
    write_srt_from_ir,
)
from eval.benchmark_latex import realistic_zh_mock_handler


def _make_brain(tmp_path: Path) -> tuple[WorkbenchDB, TranslationBrain]:
    db = WorkbenchDB(tmp_path / "fmt_test.db")
    cfg = AppConfig(
        provider="custom",
        api_key="mock",
        base_url="http://mock.local",
        model="mock-zh",
        source_lang="en",
        target_lang="zh",
        auto_glossary=False,
        batch_size=12,
        max_concurrency=4,
        use_tm_cache=False,
        db_path=str(tmp_path / "fmt_test.db"),
    )
    brain = TranslationBrain(
        db=db,
        config=cfg,
        llm_client=MockLLMClient(handler=realistic_zh_mock_handler),
    )
    return db, brain


# ---------------------------------------------------------------------------
# DOCX Tests (#25, #26)
# ---------------------------------------------------------------------------


def test_docx_element_dedup_linked_headers_numpr_drawings_pagebreak_and_nested_tables(
    tmp_path: Path,
) -> None:
    """V1 #25 & #26: Complete DOCX regression gauntlet."""
    src_docx = tmp_path / "rich.docx"
    doc = DocxDocument()

    # Create 40 empty paragraphs first to churn lxml proxy memory addresses (#25!)
    for _ in range(40):
        doc.add_paragraph("")

    doc.add_heading("Experimental Design", level=1)
    p_rich = doc.add_paragraph()
    r1 = p_rich.add_run("We evaluate ")
    r2 = p_rich.add_run("neural networks")
    r2.bold = True
    r3 = p_rich.add_run(" on benchmarks.")
    r3.italic = True
    assert r1 is not None

    # Ordered list paragraphs: BOTH style-based List Number AND explicit XML w:numPr (#26b)
    p_num1 = doc.add_paragraph("First ordered methodology step.", style="List Number")
    p_num2 = doc.add_paragraph("Second ordered evaluation step.", style="List Number")
    for p_item in (p_num1, p_num2):
        pPr = p_item._p.get_or_add_pPr()
        numPr = OxmlElement("w:numPr")
        ilvl = OxmlElement("w:ilvl")
        ilvl.set(qn("w:val"), "0")
        numId = OxmlElement("w:numId")
        numId.set(qn("w:val"), "1")
        numPr.append(ilvl)
        numPr.append(numId)
        pPr.append(numPr)

    # Run with BOTH text, inline image (`w:drawing`), AND page break (`w:br type=page`) (#26c)
    img_buf = io.BytesIO()
    Image.new("RGB", (40, 20), color=(30, 120, 200)).save(img_buf, format="PNG")
    img_buf.seek(0)
    p_media = doc.add_paragraph()
    run_media = p_media.add_run("Figure paragraph with inline image and page break.")
    run_media.add_picture(img_buf, width=Inches(0.5))
    br = OxmlElement("w:br")
    br.set(qn("w:type"), "page")
    run_media._r.append(br)

    # Outer table containing a NESTED table inside cell (1, 1) (#26d)
    outer_tbl = doc.add_table(rows=2, cols=2)
    outer_tbl.cell(0, 0).text = "Metric Header"
    outer_tbl.cell(0, 1).text = "Details Column"
    outer_tbl.cell(1, 0).text = "Outer Cell Value"
    nested_cell = outer_tbl.cell(1, 1)
    nested_cell.paragraphs[0].text = "Outer intro before nested table."
    inner_tbl = nested_cell.add_table(rows=2, cols=2)
    inner_tbl.cell(0, 0).text = "Inner Method"
    inner_tbl.cell(0, 1).text = "Inner Result"
    inner_tbl.cell(1, 0).text = "Transformer Model"
    inner_tbl.cell(1, 1).text = "High Accuracy"

    # Section 0 has an explicit header; Section 1 leaves header LINKED to previous (#26a)
    sec0 = doc.sections[0]
    sec0.header.is_linked_to_previous = False
    sec0.header.paragraphs[0].text = "Running Document Header"
    sec1 = doc.add_section()
    assert sec1.header.is_linked_to_previous is True
    # Leave footer completely untouched/undefined on both sections!
    doc.save(str(src_docx))

    db, brain = _make_brain(tmp_path)
    try:
        pipe = TrackCFormatPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_docx,
                tmp_path / "docx_out",
                options=FormatPipelineOptions(
                    source_lang="en", target_lang="zh", build_translated=True, build_bilingual=True
                ),
            )
        )
    finally:
        db.close()

    assert res.track == TrackType.DOCX
    assert res.translated_output_path and res.bilingual_output_path

    # Check #25 & #26d: every nested table cell was captured & translated!
    all_texts = [b.plain_text().strip() for b in res.doc.iter_all_blocks()]
    assert "Transformer Model" in all_texts
    assert "High Accuracy" in all_texts
    assert "Outer Cell Value" in all_texts

    # Inspect translated DOCX
    tr_doc = DocxDocument(res.translated_output_path)
    # #26a: Section 1 header must remain linked, and undefined footers must NOT have parts created!
    assert tr_doc.sections[1].header.is_linked_to_previous is True
    assert not getattr(tr_doc.sections[0].footer, "_has_definition", False)

    # #26c: Verify `w:drawing` AND `w:br[@w:type='page']` survived translation intact!
    body_xml = tr_doc.element.body
    drawings = body_xml.findall(f".//{qn('w:drawing')}")
    page_breaks = [
        el for el in body_xml.findall(f".//{qn('w:br')}") if el.get(qn("w:type")) == "page"
    ]
    assert len(drawings) >= 1, "Inline w:drawing image was lost!"
    assert len(page_breaks) >= 1, "Page break w:br[@w:type='page'] was lost!"

    # #26d: Verify nested table content was translated inside the output DOCX!
    nested_out_texts = [p.text for p in tr_doc.tables[0].cell(1, 1).tables[0].cell(1, 0).paragraphs]
    assert any(any("\u4e00" <= c <= "\u9fff" for c in t) for t in nested_out_texts)

    # #26b: Inspect bilingual DOCX — ordered lists must NOT double `w:numPr` or ListNumber style!
    bi_doc = DocxDocument(res.bilingual_output_path)
    num_pr_paragraphs = [
        p
        for p in bi_doc.paragraphs
        if p._p.find(qn("w:pPr")) is not None
        and p._p.find(qn("w:pPr")).find(qn("w:numPr")) is not None
    ]
    list_style_paragraphs = [
        p for p in bi_doc.paragraphs if p.style is not None and "list" in p.style.name.lower()
    ]
    # Only the 2 original list items retain w:numPr / List Number — bilingual siblings must NOT!
    assert len(num_pr_paragraphs) == 2
    assert len(list_style_paragraphs) == 2


# ---------------------------------------------------------------------------
# PPTX Tests
# ---------------------------------------------------------------------------


def test_pptx_slides_grouped_shapes_tables_and_speaker_notes(tmp_path: Path) -> None:
    """Verify PPTX translates titles, grouped shapes (recursive), tables, and speaker notes."""
    src_pptx = tmp_path / "deck.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Neural Architecture Overview"
    tf = slide.placeholders[1].text_frame
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "Transformers achieve strong performance."
    r0.font.bold = True

    # Grouped shape containing a nested text box!
    grp = slide.shapes.add_group_shape()
    tb = grp.shapes.add_textbox(PptxInches(1), PptxInches(3), PptxInches(4), PptxInches(1))
    tb.text_frame.text = "Grouped shape experimental summary."

    # Slide table
    tbl_shape = slide.shapes.add_table(
        2, 2, PptxInches(1), PptxInches(4.2), PptxInches(5), PptxInches(1.5)
    )
    tbl_shape.table.cell(0, 0).text = "Model"
    tbl_shape.table.cell(0, 1).text = "Performance"
    tbl_shape.table.cell(1, 0).text = "Proposed System"
    tbl_shape.table.cell(1, 1).text = "95.4%"

    # Speaker notes
    notes = slide.notes_slide.notes_text_frame
    notes.text = "Remember to emphasize the ablation study results."
    prs.save(str(src_pptx))

    db, brain = _make_brain(tmp_path)
    try:
        pipe = TrackCFormatPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_pptx,
                tmp_path / "pptx_out",
                options=FormatPipelineOptions(
                    source_lang="en", target_lang="zh", build_translated=True, build_bilingual=True
                ),
            )
        )
    finally:
        db.close()

    assert res.track == TrackType.PPTX
    assert res.translated_output_path and res.bilingual_output_path

    tr_prs = Presentation(res.translated_output_path)
    s0 = tr_prs.slides[0]
    assert any("\u4e00" <= c <= "\u9fff" for c in s0.shapes.title.text)
    assert any("\u4e00" <= c <= "\u9fff" for c in s0.notes_slide.notes_text_frame.text)

    # Check grouped shape & table translated
    all_tr_txt: list[str] = []
    for sh in s0.shapes:
        if sh.shape_type == 6:  # GROUP
            for sub in sh.shapes:
                if sub.has_text_frame:
                    all_tr_txt.append(sub.text_frame.text)
        elif sh.has_table:
            all_tr_txt.append(sh.table.cell(1, 0).text)
            assert sh.table.cell(1, 1).text.strip() == "95.4%"
    assert len(all_tr_txt) >= 2
    assert all(any("\u4e00" <= c <= "\u9fff" for c in t) for t in all_tr_txt)

    # Bilingual PPTX keeps BOTH original English AND Chinese translation
    bi_prs = Presentation(res.bilingual_output_path)
    bi_notes = bi_prs.slides[0].notes_slide.notes_text_frame.text
    assert "ablation" in bi_notes and any("\u4e00" <= c <= "\u9fff" for c in bi_notes)


# ---------------------------------------------------------------------------
# EPUB Tests
# ---------------------------------------------------------------------------


def _create_sample_epub(path: Path) -> None:
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        "<rootfiles>"
        '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>"
    )
    opf_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:title>Deep Learning Book</dc:title><dc:language>en</dc:language></metadata>"
        "<manifest>"
        '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
        '<item id="css" href="style.css" media-type="text/css"/>'
        '<item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
        "</manifest>"
        '<spine toc="ncx"><itemref idref="ch1"/></spine></package>'
    )
    ncx_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
        '<navMap><navPoint id="np1" playOrder="1">'
        "<navLabel><text>Chapter 1 Introduction</text></navLabel>"
        '<content src="ch1.xhtml"/></navPoint></navMap></ncx>'
    )
    ch1_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head>'
        '<title>Chapter 1</title><link rel="stylesheet" href="style.css"/></head>'
        "<body><h1>Introduction to Attention</h1>"
        '<p>We evaluate <strong>self-attention</strong> and <a href="https://example.org">benchmarks</a>.</p>'
        "</body></html>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            zipfile.ZipInfo("mimetype"), b"application/epub+zip", compress_type=zipfile.ZIP_STORED
        )
        zf.writestr("META-INF/container.xml", container_xml.encode("utf-8"))
        zf.writestr("OEBPS/content.opf", opf_xml.encode("utf-8"))
        zf.writestr("OEBPS/toc.ncx", ncx_xml.encode("utf-8"))
        zf.writestr("OEBPS/style.css", b"body { font-family: serif; }")
        zf.writestr("OEBPS/ch1.xhtml", ch1_xhtml.encode("utf-8"))


def test_epub_lossless_ocf_archive_xhtml_and_ncx(tmp_path: Path) -> None:
    """Verify EPUB preserves uncompressed mimetype, CSS, inline tags, and translates NCX & XHTML."""
    src_epub = tmp_path / "book.epub"
    _create_sample_epub(src_epub)

    db, brain = _make_brain(tmp_path)
    try:
        pipe = TrackCFormatPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_epub,
                tmp_path / "epub_out",
                options=FormatPipelineOptions(
                    source_lang="en", target_lang="zh", build_translated=True, build_bilingual=True
                ),
            )
        )
    finally:
        db.close()

    assert res.track == TrackType.EPUB
    assert res.translated_output_path and res.bilingual_output_path

    for out_p, is_bi in [(res.translated_output_path, False), (res.bilingual_output_path, True)]:
        with zipfile.ZipFile(out_p, "r") as zf:
            infos = zf.infolist()
            # OCF spec: mimetype MUST be first & uncompressed
            assert infos[0].filename == "mimetype"
            assert infos[0].compress_type == zipfile.ZIP_STORED
            assert zf.read("OEBPS/style.css") == b"body { font-family: serif; }"
            ch_xml = zf.read("OEBPS/ch1.xhtml").decode("utf-8")
            ncx_xml = zf.read("OEBPS/toc.ncx").decode("utf-8")
            # Must parse cleanly as strict XML!
            etree.fromstring(ch_xml.encode("utf-8"))
            etree.fromstring(ncx_xml.encode("utf-8"))
            assert "https://example.org" in ch_xml
            assert "<strong>" in ch_xml
            assert any("\u4e00" <= c <= "\u9fff" for c in ch_xml)
            assert any("\u4e00" <= c <= "\u9fff" for c in ncx_xml)
            if is_bi:
                assert "Introduction to Attention" in ch_xml
                assert "pt-bilingual-tr" in ch_xml


# ---------------------------------------------------------------------------
# Markdown Tests (#27)
# ---------------------------------------------------------------------------


def test_markdown_v1_lesson_27_full_gauntlet(tmp_path: Path) -> None:
    """V1 #27: Links/images both sides, 4-backtick nested fences, 4-space nested list NOT code,
    GFM table `<br>` bilingual + newline/pipe sanitization, exact CRLF preservation."""
    md_content = (
        "---\n"
        "title: Do Not Translate Frontmatter\n"
        "---\n"
        "\n"
        "# Neural Architecture\n"
        "\n"
        "Read the [official paper](https://arxiv.org/abs/1706.03762) and "
        "see ![diagram](fig1.png) with $E = mc^2$.\n"
        "\n"
        "- Top-level list item introducing the system.\n"
        "    - Four-space indented nested list item must be translated.\n"
        "    Four-space indented continuation paragraph must also be translated.\n"
        "\n"
        "````markdown\n"
        "```python\n"
        "def do_not_translate_code():\n"
        "    return 'keep raw fence'\n"
        "```\n"
        "````\n"
        "\n"
        "| Method | Description |\n"
        "| --- | --- |\n"
        "| Proposed Model | Evaluates attention across tasks |\n"
    )
    # Persist with strict Windows CRLF line endings!
    src_md = tmp_path / "paper_crlf.md"
    src_md.write_bytes(md_content.replace("\n", "\r\n").encode("utf-8"))

    # Custom handler injecting a raw newline + unescaped pipe inside a table cell translation
    # to test table cell sanitization (#27)!
    def _dirty_table_handler(messages: list[dict[str, str]], stage: str) -> str:
        out = realistic_zh_mock_handler(messages, stage)
        if "Evaluates attention" in messages[-1]["content"]:
            # Simulate a sloppy LLM returning a newline and an unescaped `|` in a table cell
            out = out.replace("注意力", "注意力\n模型 | 能力")
        return out

    db = WorkbenchDB(tmp_path / "md.db")
    cfg = AppConfig(
        provider="custom",
        api_key="mock",
        base_url="http://mock.local",
        model="mock-zh",
        source_lang="en",
        target_lang="zh",
        auto_glossary=False,
        batch_size=12,
        max_concurrency=4,
        use_tm_cache=False,
        db_path=str(tmp_path / "md.db"),
    )
    brain = TranslationBrain(
        db=db, config=cfg, llm_client=MockLLMClient(handler=_dirty_table_handler)
    )
    try:
        pipe = TrackCFormatPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_md,
                tmp_path / "md_out",
                options=FormatPipelineOptions(
                    source_lang="en", target_lang="zh", build_translated=True, build_bilingual=True
                ),
            )
        )
    finally:
        db.close()

    assert res.translated_output_path and res.bilingual_output_path
    tr_bytes = Path(res.translated_output_path).read_bytes()
    bi_bytes = Path(res.bilingual_output_path).read_bytes()

    # Exact CRLF preservation (zero bare LF!) (#27)
    assert b"\r\n" in tr_bytes and b"\n" not in tr_bytes.replace(b"\r\n", b"")
    assert b"\r\n" in bi_bytes and b"\n" not in bi_bytes.replace(b"\r\n", b"")

    tr_txt = tr_bytes.decode("utf-8").replace("\r\n", "\n")
    bi_txt = bi_bytes.decode("utf-8").replace("\r\n", "\n")

    # Frontmatter untouched
    assert "title: Do Not Translate Frontmatter" in tr_txt
    # Both sides of link, image `![diagram](fig1.png)`, and inline math `$E = mc^2$` preserved!
    assert "](https://arxiv.org/abs/1706.03762)" in tr_txt
    assert "[" in tr_txt.split("](https://arxiv.org/abs/1706.03762)")[0].splitlines()[-1]
    assert "![diagram](fig1.png)" in tr_txt
    assert "$E = mc^2$" in tr_txt
    # 4-backtick nested code fence untouched!
    assert "def do_not_translate_code():" in tr_txt
    assert "````markdown\n```python" in tr_txt
    # 4-space indented nested list item & continuation MUST be translated (NOT treated as code!)
    assert "Four-space indented nested list item" not in tr_txt
    assert "Four-space indented continuation paragraph" not in tr_txt
    # Table cell sanitized: no raw newline breaking the table row, unescaped `|` escaped as `\|`,
    # and bilingual table row uses `<br>`!
    tr_table_rows = [ln for ln in tr_txt.splitlines() if ln.startswith("|")]
    bi_table_rows = [ln for ln in bi_txt.splitlines() if ln.startswith("|")]
    assert len(tr_table_rows) == 3
    assert len(bi_table_rows) == 3
    assert r"\|" in tr_table_rows[2]
    assert "<br>" in bi_table_rows[2]


# ---------------------------------------------------------------------------
# HTML Tests
# ---------------------------------------------------------------------------


def test_html_dom_inline_tags_script_preservation_and_bilingual(tmp_path: Path) -> None:
    """Verify HTML preserves DOCTYPE, script/style/pre, inline tags, and unique id in bilingual."""
    raw_html = (
        "<!DOCTYPE html>\n"
        "<html><head><title>Research Paper</title>"
        "<style>.x { color: red; }</style>"
        "<script>const keepMe = 'English script text';</script></head>\n"
        "<body>\n"
        '<h1 id="sec1">Introduction</h1>\n'
        '<p id="p1">We study <strong>deep learning</strong> and <a href="https://example.org">models</a>.</p>\n'
        "<pre><code>for x in range(10): print(x)</code></pre>\n"
        "</body></html>\n"
    )
    src_html = tmp_path / "article.html"
    src_html.write_bytes(raw_html.encode("utf-8"))

    db, brain = _make_brain(tmp_path)
    try:
        pipe = TrackCFormatPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_html,
                tmp_path / "html_out",
                options=FormatPipelineOptions(
                    source_lang="en", target_lang="zh", build_translated=True, build_bilingual=True
                ),
            )
        )
    finally:
        db.close()

    assert res.translated_output_path and res.bilingual_output_path
    tr_html = Path(res.translated_output_path).read_text(encoding="utf-8")
    bi_html = Path(res.bilingual_output_path).read_text(encoding="utf-8")

    assert "<!DOCTYPE html>" in tr_html
    assert "const keepMe = 'English script text';" in tr_html
    assert "for x in range(10): print(x)" in tr_html
    assert "<strong>" in tr_html and 'href="https://example.org"' in tr_html
    assert any("\u4e00" <= c <= "\u9fff" for c in tr_html)

    # Bilingual DOM must NOT duplicate id="p1"
    soup_bi = BeautifulSoup(bi_html, "lxml")
    assert len(soup_bi.find_all(id="p1")) == 1
    assert len(soup_bi.find_all(class_="pt-bilingual-tr")) >= 2


# ---------------------------------------------------------------------------
# SRT Tests (#27)
# ---------------------------------------------------------------------------


def test_srt_utf16_bom_utf8_bom_crlf_lf_and_cue_integrity(tmp_path: Path) -> None:
    """V1 #27: Preserves UTF-16-LE BOM, UTF-8 BOM, CRLF vs LF, cue timestamps, and subtitle tags."""
    srt_body = (
        "1\n"
        "00:00:01,000 --> 00:00:04,500\n"
        "{\\an8}<i>Welcome to our neural architecture presentation.</i>\n"
        "\n"
        "2\n"
        "00:00:05,000 --> 00:00:08,250\n"
        "This paper evaluates sequence transduction models.\n"
    )

    cases = [
        ("utf16le_crlf.srt", b"\xff\xfe", "utf-16-le", "\r\n"),
        ("utf16be_lf.srt", b"\xfe\xff", "utf-16-be", "\n"),
        ("utf8bom_crlf.srt", b"\xef\xbb\xbf", "utf-8", "\r\n"),
    ]

    db, brain = _make_brain(tmp_path)
    try:
        pipe = TrackCFormatPipeline(brain)
        for fname, bom, enc, eol in cases:
            src_p = tmp_path / fname
            payload = bom + srt_body.replace("\n", eol).encode(enc)
            src_p.write_bytes(payload)

            res = asyncio.run(
                pipe.run(
                    src_p,
                    tmp_path / f"out_{fname}",
                    options=FormatPipelineOptions(
                        source_lang="en",
                        target_lang="zh",
                        build_translated=True,
                        build_bilingual=True,
                    ),
                )
            )
            assert res.track == TrackType.SRT
            assert res.translated_output_path and res.bilingual_output_path

            for out_path, is_bi in [
                (Path(res.translated_output_path), False),
                (Path(res.bilingual_output_path), True),
            ]:
                out_raw = out_path.read_bytes()
                assert out_raw.startswith(bom), f"BOM lost for {fname}"
                decoded = out_raw[len(bom) :].decode(enc)
                if eol == "\r\n":
                    assert "\r\n" in decoded
                    assert "\n" not in decoded.replace("\r\n", "")
                else:
                    assert "\r\n" not in decoded
                assert "00:00:01,000 --> 00:00:04,500" in decoded
                assert "00:00:05,000 --> 00:00:08,250" in decoded
                assert "{\\an8}" in decoded and "<i>" in decoded and "</i>" in decoded
                assert any("\u4e00" <= c <= "\u9fff" for c in decoded)
                if is_bi:
                    assert "sequence transduction" in decoded
    finally:
        db.close()


def test_format_extension_dispatcher_and_direct_helpers() -> None:
    """Verify extension dispatcher maps all 6 Track C formats and direct helpers import cleanly."""
    assert detect_track_for_path("a.docx") == TrackType.DOCX
    assert detect_track_for_path("b.PPTX") == TrackType.PPTX
    assert detect_track_for_path("c.epub") == TrackType.EPUB
    assert detect_track_for_path("d.md") == TrackType.MARKDOWN
    assert detect_track_for_path("e.html") == TrackType.HTML
    assert detect_track_for_path("f.srt") == TrackType.SRT
    # Direct symbols imported cleanly
    assert all(
        callable(fn)
        for fn in (
            parse_docx_to_ir,
            write_docx_from_ir,
            parse_pptx_to_ir,
            write_pptx_from_ir,
            parse_epub_to_ir,
            write_epub_from_ir,
            parse_markdown_to_ir,
            write_markdown_from_ir,
            parse_html_to_ir,
            write_html_from_ir,
            parse_srt_to_ir,
            write_srt_from_ir,
        )
    )


def test_docx_hyperlinks_rpr_dedup_and_leading_page_break_preserved(tmp_path: Path) -> None:
    """DOCX preserves external & anchor w:hyperlink, avoids duplicate rPr tags, keeps leading br."""
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.shared import Pt as DocxPt
    from docx.shared import RGBColor as DocxRGB

    src = tmp_path / "docx_edge.docx"
    doc = DocxDocument()

    # 1. Paragraph with BOTH external hyperlink and internal bookmark anchor hyperlink
    p_hl = doc.add_paragraph()
    p_hl.add_run("Visit ")
    r_id = p_hl.part.relate_to("https://example.org/code", RT.HYPERLINK, is_external=True)
    hl_ext = OxmlElement("w:hyperlink")
    hl_ext.set(qn("r:id"), r_id)
    r_ext = OxmlElement("w:r")
    t_ext = OxmlElement("w:t")
    t_ext.text = "our repository"
    r_ext.append(t_ext)
    hl_ext.append(r_ext)
    p_hl._p.append(hl_ext)
    p_hl.add_run(" or ")
    hl_anc = OxmlElement("w:hyperlink")
    hl_anc.set(qn("w:anchor"), "sec_methods")
    r_anc = OxmlElement("w:r")
    t_anc = OxmlElement("w:t")
    t_anc.text = "Section 2"
    r_anc.append(t_anc)
    hl_anc.append(r_anc)
    p_hl._p.append(hl_anc)

    # 2. Styled paragraph with explicit font, size, color (must NOT duplicate rPr children!)
    p_col = doc.add_paragraph()
    rc = p_col.add_run("Styled heading sentence.")
    rc.font.name = "Arial"
    rc.font.size = DocxPt(14)
    rc.font.color.rgb = DocxRGB(0xCC, 0x00, 0x00)

    # 3. Paragraph with LEADING page break BEFORE text
    p_br = doc.add_paragraph()
    r_br = p_br.add_run()
    br = OxmlElement("w:br")
    br.set(qn("w:type"), "page")
    r_br._r.append(br)
    p_br.add_run("Chapter Two Heading")
    doc.save(str(src))

    parsed = parse_docx_to_ir(src, source_lang="en", target_lang="zh")
    for b in parsed.doc.blocks:
        b.translated_spans = [s.model_copy(update={"text": "译_" + s.text}) for s in b.spans]

    out_tr = write_docx_from_ir(parsed, tmp_path / "docx_edge_tr.docx", mode="translated")
    out_bi = write_docx_from_ir(parsed, tmp_path / "docx_edge_bi.docx", mode="bilingual")

    d_tr = DocxDocument(str(out_tr))
    hls = d_tr.paragraphs[0]._p.findall(qn("w:hyperlink"))
    assert len(hls) == 2
    ext_rid = hls[0].get(qn("r:id"))
    assert ext_rid and d_tr.part.rels[ext_rid].target_ref == "https://example.org/code"
    assert hls[1].get(qn("w:anchor")) == "sec_methods"

    # Zero duplicate child tags inside w:rPr
    rpr = d_tr.paragraphs[1]._p.find(f".//{qn('w:rPr')}")
    assert rpr is not None
    tag_names = [c.tag.rsplit("}", 1)[-1] for c in rpr]
    assert len(tag_names) == len(set(tag_names)), f"Duplicate rPr children: {tag_names}"

    # Leading page break stays BEFORE translated text
    run_order = [
        "br" if c.find(qn("w:br")) is not None else "text"
        for c in d_tr.paragraphs[2]._p
        if c.tag == qn("w:r")
    ]
    assert run_order == ["br", "text"]

    # Bilingual sibling paragraph ALSO keeps reconstructed w:hyperlink
    d_bi = DocxDocument(str(out_bi))
    assert len(d_bi.paragraphs[1]._p.findall(qn("w:hyperlink"))) == 2


def test_pptx_no_bold_bleed_and_valid_bunone_schema_order(tmp_path: Path) -> None:
    """PPTX prevents bold/italic bleed from run 0 and places a:buNone before a:defRPr."""
    from pptx.oxml import parse_xml

    src = tmp_path / "pptx_edge.pptx"
    prs = Presentation()
    sl = prs.slides.add_slide(prs.slide_layouts[1])
    p0 = sl.placeholders[1].text_frame.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "BoldHead "
    r0.font.bold = True
    r1 = p0.add_run()
    r1.text = "RegularTail."
    r1.font.bold = False
    pPr = p0._p.get_or_add_pPr()
    pPr.append(
        parse_xml('<a:defRPr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>')
    )
    prs.save(str(src))

    parsed = parse_pptx_to_ir(src, source_lang="en", target_lang="zh")
    for b in parsed.doc.blocks:
        b.translated_spans = [s.model_copy(update={"text": "译" + s.text}) for s in b.spans]

    out_tr = write_pptx_from_ir(parsed, tmp_path / "pptx_edge_tr.pptx", mode="translated")
    out_bi = write_pptx_from_ir(parsed, tmp_path / "pptx_edge_bi.pptx", mode="bilingual")

    tr_p0 = Presentation(str(out_tr)).slides[0].placeholders[1].text_frame.paragraphs[0]
    tr_runs = list(tr_p0.runs)
    assert [(r.font.bold) for r in tr_runs] == [True, False]

    bi_p = Presentation(str(out_bi)).slides[0].placeholders[1].text_frame.paragraphs[1]
    ppr_tags = [c.tag.rsplit("}", 1)[-1] for c in bi_p._p.find(qn("a:pPr"))]
    assert ppr_tags.index("buNone") < ppr_tags.index("defRPr")


def test_epub_percent_encoded_href_inline_img_nested_list_and_nav_bilingual(
    tmp_path: Path,
) -> None:
    """EPUB handles percent-encoded paths, inline img/br, nested lists, and EPUB3 nav bilingual."""
    src = tmp_path / "epub_edge.epub"
    with zipfile.ZipFile(src, "w") as zf:
        zf.writestr(
            zipfile.ZipInfo("mimetype"), b"application/epub+zip", compress_type=zipfile.ZIP_STORED
        )
        zf.writestr(
            "META-INF/container.xml",
            b'<?xml version="1.0"?><container version="1.0" '
            b'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            b'<rootfiles><rootfile full-path="OEBPS/content.opf" '
            b'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            b'<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            b'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            b"<dc:title>Edge Book</dc:title></metadata>"
            b"<manifest>"
            b'<item id="nav" href="nav.xhtml" properties="nav" media-type="application/xhtml+xml"/>'
            b'<item id="c1" href="Text/Chapter%201.xhtml" media-type="application/xhtml+xml"/>'
            b"</manifest>"
            b'<spine><itemref idref="c1"/></spine></package>',
        )
        zf.writestr(
            "OEBPS/nav.xhtml",
            b'<?xml version="1.0"?><!DOCTYPE html>'
            b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            b'<nav epub:type="toc" xmlns:epub="http://www.idpf.org/2007/ops">'
            b'<ol><li><a href="Text/Chapter%201.xhtml">Chapter One</a></li></ol>'
            b"</nav></body></html>",
        )
        zf.writestr(
            "OEBPS/Text/Chapter 1.xhtml",
            b'<?xml version="1.0"?><!DOCTYPE html>'
            b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            b'<p>Line one<br/>Line two with <img src="fig.png" alt="f"/> inline image.</p>'
            b"<ul><li>Parent item text<ul><li>Child item text</li></ul></li></ul>"
            b"</body></html>",
        )

    parsed = parse_epub_to_ir(src, source_lang="en", target_lang="zh")
    texts = [b.plain_text().strip() for b in parsed.doc.blocks]
    assert any("Parent item text" in t for t in texts)
    assert any("Child item text" in t for t in texts)
    assert any("Chapter One" in t for t in texts)

    for b in parsed.doc.blocks:
        b.translated_spans = [
            s.model_copy(update={"text": "译:" + s.text}) if s.translatable else s for s in b.spans
        ]

    out_tr = write_epub_from_ir(parsed, tmp_path / "epub_edge_tr.epub", mode="translated")
    out_bi = write_epub_from_ir(parsed, tmp_path / "epub_edge_bi.epub", mode="bilingual")

    with zipfile.ZipFile(out_tr, "r") as zf:
        ch_xml = zf.read("OEBPS/Text/Chapter 1.xhtml").decode("utf-8")
        assert "<!DOCTYPE html>" in ch_xml
        assert "<img" in ch_xml and "<br" in ch_xml
        assert "译:Parent item text" in ch_xml and "译:Child item text" in ch_xml
        etree.fromstring(ch_xml.encode("utf-8"))

    with zipfile.ZipFile(out_bi, "r") as zf:
        nav_xml = zf.read("OEBPS/nav.xhtml").decode("utf-8")
        nav_root = etree.fromstring(nav_xml.encode("utf-8"))
        # EPUB3 spec: <nav><li> MUST NOT contain <div>!
        assert nav_root.findall(".//{*}nav//{*}li/{*}div") == []
        assert "Chapter One / 译:Chapter One" in nav_xml


def test_html_leaf_div_nested_li_inline_img_and_br_preservation(tmp_path: Path) -> None:
    """HTML translates leaf <div> & nested <li> parents while preserving <img> and <br/>."""
    from app.tracks.formats.html_track import (
        parse_html_string_to_ir,
        render_html_string_from_ir,
    )

    raw = (
        "<!DOCTYPE html><html><body>"
        "<div>Standalone div text block.</div>"
        '<p>First line<br/>Second line with <img src="chart.png" alt="c"/> graphic.</p>'
        "<ul><li>Parent bullet<ul><li>Child bullet</li></ul></li></ul>"
        "</body></html>"
    )
    parsed = parse_html_string_to_ir(raw, source_lang="en", target_lang="zh")
    extracted = [b.plain_text().strip() for b in parsed.doc.blocks]
    assert "Standalone div text block." in extracted
    assert "Parent bullet" in extracted
    assert "Child bullet" in extracted

    for b in parsed.doc.blocks:
        b.translated_spans = [
            s.model_copy(update={"text": "译:" + s.text}) if s.translatable else s for s in b.spans
        ]
    tr_html = render_html_string_from_ir(parsed, mode="translated")
    bi_html = render_html_string_from_ir(parsed, mode="bilingual")
    assert '<img alt="c" src="chart.png"/>' in tr_html or 'src="chart.png"' in tr_html
    assert "<br/>" in tr_html
    assert "译:Parent bullet" in tr_html and "译:Child bullet" in tr_html
    assert "Parent bullet" in bi_html and "译:Parent bullet" in bi_html


def test_markdown_reference_links_balanced_paren_urls_and_blockquote_list_bilingual() -> None:
    """Markdown protects [text][ref], balanced-paren URLs, and blockquote list bilingual `>`."""
    from app.tracks.formats.markdown_track import (
        parse_markdown_string_to_ir,
        render_markdown_string_from_ir,
    )

    md = (
        "See [official paper][ref1] and [Wiki](https://en.wikipedia.org/wiki/Transformer_(ML)).\n\n"
        "[ref1]: https://arxiv.org/abs/1706.03762\n\n"
        "> - Quoted list item one.\n"
    )
    parsed = parse_markdown_string_to_ir(md, source_lang="en", target_lang="zh")
    for b in parsed.doc.blocks:
        b.translated_spans = [
            s.model_copy(update={"text": "译:" + s.text}) if s.translatable else s for s in b.spans
        ]

    tr = render_markdown_string_from_ir(parsed, mode="translated")
    bi = render_markdown_string_from_ir(parsed, mode="bilingual")

    assert "[译:official paper][ref1]" in tr
    assert "[译:Wiki](https://en.wikipedia.org/wiki/Transformer_(ML))" in tr
    assert "[ref1]: https://arxiv.org/abs/1706.03762" in tr
    # Blockquote bilingual list continuation MUST stay inside the blockquote with `>`!
    assert "> - Quoted list item one.\n>   译:Quoted list item one." in bi


def test_srt_whitespace_separator_lines_preserve_all_cues() -> None:
    """SRT cues separated by whitespace-only blank lines must NOT merge into one cue."""
    from app.tracks.formats.srt_track import (
        parse_srt_string_to_ir,
        render_srt_string_from_ir,
    )

    raw = (
        "1\n00:00:01,000 --> 00:00:02,500\nFirst subtitle cue.\n"
        "   \t  \n"
        "2\n00:00:03,000 --> 00:00:04,500\nSecond subtitle cue.\n"
    )
    parsed = parse_srt_string_to_ir(raw, source_lang="en", target_lang="zh")
    assert len(parsed.cues) == 2
    assert parsed.cues[0].text_lines == ["First subtitle cue."]
    assert parsed.cues[1].text_lines == ["Second subtitle cue."]
    for b in parsed.doc.blocks:
        b.translated_spans = [s.model_copy(update={"text": "译:" + s.text}) for s in b.spans]
    rendered = render_srt_string_from_ir(parsed, mode="translated")
    assert "00:00:01,000 --> 00:00:02,500\n译:First subtitle cue." in rendered
    assert "00:00:03,000 --> 00:00:04,500\n译:Second subtitle cue." in rendered


def test_pptx_run0_hyperlink_no_bleed_and_bilingual_suppresses_inherited_bullets(
    tmp_path: Path,
) -> None:
    """PPTX run-0 hyperlink never bleeds; bilingual adds a:pPr/a:buNone even if pPr absent."""
    src = tmp_path / "pptx_hlink_bullet.pptx"
    prs = Presentation()
    sl = prs.slides.add_slide(prs.slide_layouts[1])
    p0 = sl.placeholders[1].text_frame.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "PaperLink"
    r0.hyperlink.address = "https://example.org/paper"
    r1 = p0.add_run()
    r1.text = " plain description text."
    # Ensure source paragraph has NO explicit `<a:pPr>` (inherits bullet from slide layout)
    old_pPr = p0._p.find(qn("a:pPr"))
    if old_pPr is not None:
        p0._p.remove(old_pPr)
    prs.save(str(src))

    parsed = parse_pptx_to_ir(src, source_lang="en", target_lang="zh")
    for b in parsed.doc.blocks:
        b.translated_spans = [s.model_copy(update={"text": "译:" + s.text}) for s in b.spans]

    out_tr = write_pptx_from_ir(parsed, tmp_path / "pptx_hlink_tr.pptx", mode="translated")
    out_bi = write_pptx_from_ir(parsed, tmp_path / "pptx_hlink_bi.pptx", mode="bilingual")

    tr_p0 = Presentation(str(out_tr)).slides[0].placeholders[1].text_frame.paragraphs[0]
    tr_runs = list(tr_p0.runs)
    assert len(tr_runs) == 2
    assert tr_runs[0].hyperlink.address == "https://example.org/paper"
    assert tr_runs[1].hyperlink.address is None

    bi_p1 = Presentation(str(out_bi)).slides[0].placeholders[1].text_frame.paragraphs[1]
    pPr_bi = bi_p1._p.find(qn("a:pPr"))
    assert pPr_bi is not None
    assert pPr_bi.find(qn("a:buNone")) is not None
    assert bi_p1._p[0] is pPr_bi


def test_epub_leaf_div_chapter_blocks_translated(tmp_path: Path) -> None:
    """EPUB chapters using standalone leaf <div> blocks translate cleanly alongside <p> blocks."""
    src = tmp_path / "epub_div.epub"
    with zipfile.ZipFile(src, "w") as zf:
        zf.writestr(
            zipfile.ZipInfo("mimetype"), b"application/epub+zip", compress_type=zipfile.ZIP_STORED
        )
        zf.writestr(
            "META-INF/container.xml",
            b'<?xml version="1.0"?><container version="1.0" '
            b'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            b'<rootfiles><rootfile full-path="OEBPS/content.opf" '
            b'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            b'<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            b'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            b"<dc:title>Div Book</dc:title></metadata>"
            b"<manifest>"
            b'<item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            b"</manifest>"
            b'<spine><itemref idref="c1"/></spine></package>',
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            b'<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body>'
            b'<div class="wrapper"><p>Paragraph inside wrapper.</p></div>'
            b"<div>Standalone leaf div paragraph.</div>"
            b"</body></html>",
        )

    parsed = parse_epub_to_ir(src, source_lang="en", target_lang="zh")
    texts = [b.plain_text().strip() for b in parsed.doc.blocks]
    assert "Paragraph inside wrapper." in texts
    assert "Standalone leaf div paragraph." in texts
    for b in parsed.doc.blocks:
        b.translated_spans = [s.model_copy(update={"text": "译:" + s.text}) for s in b.spans]
    out_tr = write_epub_from_ir(parsed, tmp_path / "epub_div_tr.epub", mode="translated")
    with zipfile.ZipFile(out_tr, "r") as zf:
        ch = zf.read("OEBPS/ch1.xhtml").decode("utf-8")
        assert "译:Standalone leaf div paragraph." in ch
        assert "译:Paragraph inside wrapper." in ch


def test_markdown_currency_dollars_not_swallowed_as_math_and_nested_backticks() -> None:
    """Currency `$50 ... $100` stays translatable prose while `$E = mc^2$` & backticks stay safe."""
    from app.tracks.formats.markdown_track import (
        parse_markdown_string_to_ir,
        render_markdown_string_from_ir,
    )

    md = (
        "The cost is $50 for training and $100 for inference, "
        "while $E = mc^2$ and ``foo ``` bar`` stay intact.\n"
    )
    parsed = parse_markdown_string_to_ir(md, source_lang="en", target_lang="zh")
    blk = parsed.doc.blocks[0]
    math_raws = [s.raw_source for s in blk.spans if s.kind.value == "inline_math"]
    code_raws = [s.raw_source for s in blk.spans if s.kind.value == "latex_command"]
    assert math_raws == ["$E = mc^2$"]
    assert code_raws == ["``foo ``` bar``"]

    blk.translated_spans = [
        s.model_copy(update={"text": s.text.replace("for training and", "用于训练与")})
        if s.translatable
        else s
        for s in blk.spans
    ]
    out = render_markdown_string_from_ir(parsed, mode="translated")
    assert "$50 用于训练与 $100" in out
    assert "$E = mc^2$" in out
    assert "``foo ``` bar``" in out


def test_srt_blank_line_in_llm_translation_collapsed_cleanly() -> None:
    """Accidental blank lines emitted by an LLM inside an SRT cue collapse to valid cues."""
    from app.tracks.formats.srt_track import (
        parse_srt_string_to_ir,
        render_srt_string_from_ir,
    )

    raw = "1\n00:00:01,000 --> 00:00:03,000\nLine one.\nLine two.\n"
    parsed = parse_srt_string_to_ir(raw, source_lang="en", target_lang="zh")
    parsed.doc.blocks[0].translated_spans = [
        parsed.doc.blocks[0].spans[0].model_copy(update={"text": "第一行。\n\n  \n第二行。"})
    ]
    rendered = render_srt_string_from_ir(parsed, mode="translated")
    reparsed = parse_srt_string_to_ir(rendered, source_lang="zh", target_lang="en")
    assert len(reparsed.cues) == 1
    assert reparsed.cues[0].text_lines == ["第一行。", "第二行。"]


def test_docx_soft_line_break_inline_and_valid_rpr_xsd_order(tmp_path: Path) -> None:
    """DOCX keeps soft <w:br/> inline (not appended at end) and sorts <w:rPr> in XSD order."""
    src = tmp_path / "soft_br_rpr.docx"
    doc = DocxDocument()
    p = doc.add_paragraph()
    r = p.add_run("First line")
    r.add_break()  # soft line break <w:br/> without w:type='page'
    r.add_text("Second line")
    doc.save(str(src))

    parsed = parse_docx_to_ir(src, source_lang="en", target_lang="zh")
    assert parsed.doc.blocks[0].plain_text() == "First line\nSecond line"
    b0 = parsed.doc.blocks[0]
    b0.translated_spans = [
        b0.spans[0].model_copy(
            update={
                "text": "第一行\n第二行",
                "style": b0.spans[0].style.model_copy(
                    update={
                        "bold": True,
                        "underline": True,
                        "color": "#112233",
                        "font_name": "SimSun",
                        "font_size": 11.0,
                    }
                ),
            }
        )
    ]
    out_p = write_docx_from_ir(parsed, tmp_path / "soft_br_rpr_zh.docx", mode="translated")
    d2 = DocxDocument(str(out_p))
    p0_el = d2.paragraphs[0]._p
    # Inline <w:br/> sits BETWEEN <w:t>第一行</w:t> and <w:t>第二行</w:t> inside the SAME run!
    runs = p0_el.findall(qn("w:r"))
    assert len(runs) == 1
    children_local = [etree.QName(c).localname for c in runs[0]]
    assert children_local == ["rPr", "t", "br", "t"]
    # <w:rPr> children follow valid ECMA-376 CT_RPr sequence order: rFonts < b < color < sz < u
    rpr = runs[0].find(qn("w:rPr"))
    assert rpr is not None
    rpr_order = [etree.QName(c).localname for c in rpr]
    assert rpr_order == ["rFonts", "b", "color", "sz", "u"]


def test_pptx_master_bold_inheritance_and_soft_line_break_preserved(tmp_path: Path) -> None:
    """PPTX keeps master-inherited bold=None (never forces b='0') and preserves <a:br/> inline."""
    src = tmp_path / "pptx_master_br.pptx"
    prs = Presentation()
    sl = prs.slides.add_slide(prs.slide_layouts[0])
    sl.shapes.title.text = "Inherited Master Title"
    sub = sl.placeholders[1]
    sub.text = "Line one"
    p_el = sub.text_frame.paragraphs[0]._p
    p_el.append(etree.Element(qn("a:br")))
    r2 = etree.Element(qn("a:r"))
    t2 = etree.SubElement(r2, qn("a:t"))
    t2.text = "AfterSoftBreak"
    p_el.append(r2)
    prs.save(str(src))

    parsed = parse_pptx_to_ir(src, source_lang="en", target_lang="zh")
    assert parsed.doc.blocks[1].plain_text() == "Line one\nAfterSoftBreak"
    for b in parsed.doc.blocks:
        b.translated_spans = [
            s.model_copy(
                update={
                    "text": s.text.replace("Line one", "第一行")
                    .replace("AfterSoftBreak", "换行后")
                    .replace("Inherited Master Title", "母版标题")
                }
            )
            for s in b.spans
        ]

    out_p = write_pptx_from_ir(parsed, tmp_path / "pptx_master_br_zh.pptx", mode="translated")
    prs2 = Presentation(str(out_p))
    # Title inherits master formatting (bold stays None, NOT overwritten to False!)
    assert prs2.slides[0].shapes.title.text_frame.paragraphs[0].runs[0].font.bold is None
    # Soft line break <a:br/> preserved inline between the two runs!
    sub_p = prs2.slides[0].placeholders[1].text_frame.paragraphs[0]._p
    child_tags = [
        etree.QName(c).localname for c in sub_p if etree.QName(c).localname in {"r", "br"}
    ]
    assert child_tags == ["r", "br", "r"]


def test_markdown_quoted_heading_bold_italic_and_inline_double_dollar_math() -> None:
    """Markdown preserves `> ## Heading`, `***bold italic***`, and prose after inline `$$x$$`."""
    from app.tracks.formats.markdown_track import (
        parse_markdown_string_to_ir,
        render_markdown_string_from_ir,
    )

    md = (
        "> ## Quoted Heading\n\n"
        "Here is ***bold italic*** text.\n\n"
        "$$E = mc^2$$ is a famous equation.\n\n"
        "Normal paragraph that must stay translatable.\n\n"
        "$$\na^2 + b^2 = c^2\n$$\n"
    )
    parsed = parse_markdown_string_to_ir(md, source_lang="en", target_lang="zh")
    texts = [b.plain_text().strip() for b in parsed.doc.blocks]
    assert "Quoted Heading" in texts
    assert any("Normal paragraph that must stay translatable." in t for t in texts)
    bi_spans = [
        s for b in parsed.doc.blocks for s in b.spans if s.style.bold and s.style.italic
    ]
    assert [s.text for s in bi_spans] == ["bold italic"]

    for b in parsed.doc.blocks:
        if b.translatable:
            b.translated_spans = [
                s.model_copy(update={"text": "译:" + s.text}) if s.translatable else s
                for s in b.spans
            ]
    rendered = render_markdown_string_from_ir(parsed, mode="translated")
    assert "> ## 译:Quoted Heading" in rendered
    assert "***译:bold italic***" in rendered
    assert "$$E = mc^2$$" in rendered
    assert "译:Normal paragraph that must stay translatable." in rendered
    assert "a^2 + b^2 = c^2" in rendered


def test_html_and_epub_preserve_empty_anchors_and_strip_duplicate_media_ids_in_bilingual(
    tmp_path: Path,
) -> None:
    """Empty `<a id="sec1">` anchors survive translation; bilingual strips duplicate media IDs."""
    from app.tracks.formats.html_track import (
        parse_html_string_to_ir,
        render_html_string_from_ir,
    )

    raw_html = (
        '<html><body><p><a id="sec1"></a>Hello <b>world</b> '
        'with <img id="fig1" src="a.png"/> inline.</p></body></html>'
    )
    ph = parse_html_string_to_ir(raw_html, source_lang="en", target_lang="zh")
    ph.doc.blocks[0].translated_spans = [
        s.model_copy(update={"text": "你好"}) if s.translatable else s
        for s in ph.doc.blocks[0].spans
    ]
    tr_html = render_html_string_from_ir(ph, mode="translated")
    bi_html = render_html_string_from_ir(ph, mode="bilingual")
    assert 'id="sec1"' in tr_html
    assert 'id="fig1"' in tr_html
    soup_bi = BeautifulSoup(bi_html, "lxml")
    assert len(soup_bi.find_all(id="sec1")) == 1
    assert len(soup_bi.find_all(id="fig1")) == 1

    # Same guarantee for EPUB XHTML
    src_epub = tmp_path / "anchors.epub"
    with zipfile.ZipFile(src_epub, "w") as zf:
        zf.writestr(
            zipfile.ZipInfo("mimetype"), b"application/epub+zip", compress_type=zipfile.ZIP_STORED
        )
        zf.writestr(
            "META-INF/container.xml",
            b'<?xml version="1.0"?><container version="1.0" '
            b'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            b'<rootfiles><rootfile full-path="OEBPS/content.opf" '
            b'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            b'<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            b'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            b"<dc:title>Anchor Book</dc:title></metadata>"
            b"<manifest>"
            b'<item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            b"</manifest>"
            b'<spine><itemref idref="c1"/></spine></package>',
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            b'<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body>'
            b'<p><a id="sec1"/>Hello <b>world</b> with <img id="fig1" src="a.png"/> inline.</p>'
            b"</body></html>",
        )
    pe = parse_epub_to_ir(src_epub, source_lang="en", target_lang="zh")
    pe.doc.blocks[0].translated_spans = [
        s.model_copy(update={"text": "你好"}) if s.translatable else s
        for s in pe.doc.blocks[0].spans
    ]
    out_tr = write_epub_from_ir(pe, tmp_path / "anchors_tr.epub", mode="translated")
    out_bi = write_epub_from_ir(pe, tmp_path / "anchors_bi.epub", mode="bilingual")
    with zipfile.ZipFile(out_tr, "r") as zf:
        tr_root = etree.fromstring(zf.read("OEBPS/ch1.xhtml"))
        assert len(tr_root.xpath("//*[@id='sec1']")) == 1
        assert len(tr_root.xpath("//*[@id='fig1']")) == 1
    with zipfile.ZipFile(out_bi, "r") as zf:
        bi_root = etree.fromstring(zf.read("OEBPS/ch1.xhtml"))
        assert len(bi_root.xpath("//*[@id='sec1']")) == 1
        assert len(bi_root.xpath("//*[@id='fig1']")) == 1
