"""Unit and synthetic-PDF regression tests for the eval/ golden evaluation harness."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pymupdf
import pytest

from eval.benchmark import (
    BenchmarkNotFoundError,
    format_baseline_report,
    format_comparison_report,
    run_baseline,
)
from eval.benchmark import main as benchmark_main
from eval.console import encode_for_stream, safe_print
from eval.metrics import (
    MATCH_THRESHOLD,
    bbox_iou,
    biou_from_boxes,
    compare_links_and_toc,
    compare_text_layer_cleanliness,
    evaluate_links_and_toc,
    evaluate_translation_pair,
    has_target_script,
    is_bold_span,
    is_italic_span,
    is_monospace_span,
    profile_pdf_baseline,
    untranslated_blocks,
)


def _boxes(*rects: tuple[float, float, float, float]) -> dict[int, list[dict]]:
    return {0: [{"box": r, "text": "x" * 24} for r in rects]}


def test_biou_pure_edge_cases() -> None:
    same = _boxes((0.1, 0.1, 0.5, 0.2), (0.1, 0.3, 0.9, 0.6))
    assert biou_from_boxes(same, same)["biou"] == pytest.approx(1.0)
    assert biou_from_boxes(same, same)["matched"] == pytest.approx(1.0)

    disjoint_a = _boxes((0.0, 0.0, 0.2, 0.2))
    disjoint_b = _boxes((0.7, 0.7, 0.9, 0.9))
    assert biou_from_boxes(disjoint_a, disjoint_b)["biou"] == 0.0

    # Missing output page scores 0
    assert biou_from_boxes(same, {})["biou"] == 0.0
    # Empty source returns 0 cleanly
    assert biou_from_boxes({}, same)["biou"] == 0.0
    assert biou_from_boxes({}, {})["blocks"] == 0
    # Degenerate zero-area boxes never divide by zero
    assert bbox_iou((0.1, 0.1, 0.1, 0.5), (0.1, 0.1, 0.5, 0.5)) == 0.0

    # Partial overlap below MATCH_THRESHOLD
    pa = _boxes((0.0, 0.0, 0.4, 0.4))
    pb = _boxes((0.2, 0.0, 0.6, 0.4))
    res = biou_from_boxes(pa, pb)
    assert 0.0 < res["biou"] < MATCH_THRESHOLD
    assert res["matched"] == 0.0


def test_utb_and_v1_zh_to_ja_regression() -> None:
    # V1 bug #17 guard: pure Chinese MUST NOT pass as Japanese!
    zh_sentence = "本文提出了一种基于深度学习的高精度学术论文翻译框架。"
    ja_sentence = "本論文では、深層学習に基づく高精度な学術論文翻訳フレームワークを提案します。"
    ko_sentence = "본 논문에서는 딥러닝 기반 고정밀 학술 논문 번역 프레임워크를 제안합니다."
    ru_sentence = "В данной статье предлагается система перевода научных публикаций."
    en_sentence = "This paper proposes a high-precision academic paper translation framework."
    zh_mixed_tech = "本文评估了 Transformer 与 BERT 模型在 GLUE 基准上的翻译表现。"

    assert has_target_script(zh_sentence, "zh") is True
    assert has_target_script(zh_mixed_tech, "zh") is True
    assert has_target_script(en_sentence, "zh") is False
    assert has_target_script(ja_sentence, "zh") is False

    # Critical v1 zh->ja regression check
    assert has_target_script(zh_sentence, "ja") is False
    assert has_target_script(ja_sentence, "ja") is True

    assert has_target_script(ko_sentence, "ko") is True
    assert has_target_script(zh_sentence, "ko") is False
    assert has_target_script(ru_sentence, "ru") is True
    assert has_target_script(en_sentence, "en") is True
    # Chinese sentence with one English term must NOT count as English translation
    assert has_target_script(zh_mixed_tech, "en") is False
    assert has_target_script("", "zh") is False

    # Underscore locale codes (zh_CN, zh_TW, ja_JP, en_US) and non-Latin scripts (ar/el/unknown)
    assert has_target_script(en_sentence, "zh_CN") is False
    assert has_target_script(zh_sentence, "zh_CN") is True
    assert has_target_script(zh_sentence, "ja_JP") is False
    assert has_target_script(ja_sentence, "ja_JP") is True
    assert has_target_script(en_sentence, "en_US") is True
    assert has_target_script(en_sentence, "ar") is False
    assert (
        has_target_script(
            "تقترح هذه الورقة إطارًا عالي الدقة لترجمة الأوراق الأكاديمية.", "ar"
        )
        is True
    )
    assert has_target_script(en_sentence, "zz") is False

    # UTB ignores short labels and numeric-only blocks
    out = {
        0: [
            {"box": (0, 0, 1, 1), "text": zh_sentence},
            {"box": (0, 0, 1, 1), "text": en_sentence},
            {"box": (0, 0, 1, 1), "text": "Fig. 1"},
            {"box": (0, 0, 1, 1), "text": "12.34  56.78  90.12  34.56"},
        ]
    }
    res_zh = untranslated_blocks(out, target_lang="zh")
    assert res_zh["blocks"] == 2
    assert res_zh["untranslated"] == 1
    assert res_zh["ratio"] == pytest.approx(0.5)

    # Same Chinese block evaluated against target_lang="ja" MUST flag both blocks as untranslated
    res_ja = untranslated_blocks(out, target_lang="ja")
    assert res_ja["blocks"] == 2
    assert res_ja["untranslated"] == 2


def test_font_style_heuristics_cover_tex_and_acmart() -> None:
    # V1 lesson #9: ACM LinLibertineTB / cmbx / -medi
    assert is_bold_span("ABCDEF+LinLibertineTB", 0) is True
    assert is_bold_span("ABCDEF+LinLibertineTBI", 0) is True
    assert is_bold_span("CMBX10", 0) is True
    assert is_bold_span("NimbusRom-Medi", 0) is True
    assert is_bold_span("ABCDEF+LinLibertineT", 0) is False

    assert is_italic_span("ABCDEF+LinLibertineTI", 0) is True
    assert is_italic_span("ABCDEF+LinLibertineTBI", 0) is True
    assert is_italic_span("ABCDEF+LinLibertineTB", 0) is False
    assert is_italic_span("Times-Roman", 2) is True
    assert is_italic_span("ABCDEF+LinLibertineT", 0) is False

    assert is_monospace_span("Courier", 0) is True
    assert is_monospace_span("CMTT10", 0) is True
    assert is_monospace_span("LMTT10", 0) is True
    assert is_monospace_span("ECTT1000", 0) is True
    assert is_monospace_span("Times-Roman", 8) is True
    assert is_monospace_span("LinBiolinumT", 0) is False


def _create_synthetic_pdf(
    path: Path, *, with_links_and_toc: bool = True, rotate_p2: int = 0
) -> None:
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 80), "1. Introduction to Synthetic Testing", fontsize=16, fontname="hebo")
    p1.insert_text(
        (72, 130),
        "This synthetic academic paragraph evaluates layout metrics, links, and styles cleanly.",
        fontsize=10.5,
        fontname="helv",
    )
    p1.insert_text(
        (72, 160),
        "Emphasized inline concept in italic font for style coverage verification.",
        fontsize=10.5,
        fontname="heit",
    )

    p2 = doc.new_page(width=595, height=842)
    if rotate_p2:
        p2.set_rotation(rotate_p2)
    p2.insert_text((72, 80), "2. References and Conclusion", fontsize=14, fontname="hebo")
    p2.insert_text(
        (72, 130),
        "Second page prose verifying multi-page extraction and internal jump destinations.",
        fontsize=10.5,
        fontname="helv",
    )

    if with_links_and_toc:
        doc.set_toc([[1, "1. Introduction", 1], [1, "2. References", 2]])
        # Re-fetch page handle after doc mutations (PyMuPDF invalidates earlier Page refs)
        page0 = doc[0]
        page0.insert_link(
            {"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(72, 120, 140, 135), "page": 1}
        )
        page0.insert_link(
            {
                "kind": pymupdf.LINK_URI,
                "from": pymupdf.Rect(150, 120, 260, 135),
                "uri": "https://example.org",
            }
        )

    doc.save(str(path))
    doc.close()


def test_synthetic_pdf_baseline_and_paired_comparison(tmp_path: Path) -> None:
    src_pdf = tmp_path / "src.pdf"
    out_pdf = tmp_path / "out_no_links.pdf"
    _create_synthetic_pdf(src_pdf, with_links_and_toc=True, rotate_p2=90)
    _create_synthetic_pdf(out_pdf, with_links_and_toc=False, rotate_p2=0)

    prof = profile_pdf_baseline(src_pdf, target_lang="zh")
    assert prof["pages"] == 2
    assert prof["self_biou"] == pytest.approx(1.0)
    assert prof["self_utb"]["ratio"] == pytest.approx(1.0)
    assert prof["text_layer_cleanliness"]["is_clean"] is True
    assert prof["links_and_toc"]["toc_valid"] == 2
    assert prof["links_and_toc"]["links_internal_valid"] == 1
    assert prof["links_and_toc"]["links_uri"] == 1
    assert prof["links_and_toc"]["integrity_ok"] is True
    assert prof["style_stats"]["bold_spans"] >= 2
    assert prof["style_stats"]["italic_spans"] >= 1
    assert prof["style_stats"]["rotated_pages"] == [{"page": 1, "rotation": 90}]

    # Paired evaluation catches dropped TOC & links (v1 lesson #6)
    cmp_res = evaluate_translation_pair(src_pdf, out_pdf, target_lang="zh")
    lt_cmp = cmp_res["links_and_toc"]["comparison"]
    assert lt_cmp["toc_retention_ratio"] == 0.0
    assert lt_cmp["internal_link_retention_ratio"] == 0.0
    assert lt_cmp["uri_link_retention_ratio"] == 0.0

    # Reports must be strictly GBK-encodable
    summary = format_comparison_report(cmp_res)
    summary.encode("gbk", errors="strict")


def test_text_layer_cleanliness_catches_ghost_text_leak() -> None:
    src_clean = {
        "is_clean": True,
        "per_page": [{"page": 0, "pdfplumber_words": 200}, {"page": 1, "pdfplumber_words": 150}],
    }
    leaked_out = {
        "is_clean": False,
        "per_page": [{"page": 0, "pdfplumber_words": 210}, {"page": 1, "pdfplumber_words": 1800}],
    }
    cmp_clean = compare_text_layer_cleanliness(src_clean, leaked_out)
    assert cmp_clean["out_clean"] is False
    assert len(cmp_clean["leaked_pages"]) == 1
    assert cmp_clean["leaked_pages"][0]["page"] == 1

    # Also test link comparison helper directly
    lt_cmp = compare_links_and_toc(
        {"toc_valid": 10, "links_internal_valid": 20, "links_uri": 5},
        {
            "toc_valid": 10,
            "links_internal_valid": 18,
            "links_uri": 5,
            "toc_invalid": 0,
            "links_internal_broken": 1,
        },
    )
    assert lt_cmp["toc_retention_ratio"] == 1.0
    assert lt_cmp["internal_link_retention_ratio"] == pytest.approx(0.9)
    assert lt_cmp["out_internal_broken"] == 1


def test_xobject_show_pdf_page_clip_ghost_text_leak_is_caught(tmp_path: Path) -> None:
    """Reproduce V1 bug #1 (`show_pdf_page(clip=...)` Form XObject ghost text) end-to-end."""
    src_pdf = tmp_path / "src_clean.pdf"
    leaked_pdf = tmp_path / "out_leaked.pdf"

    # Source page with substantial prose (~80 words)
    src_doc = pymupdf.open()
    page = src_doc.new_page(width=595, height=842)
    y = 72
    for idx in range(12):
        page.insert_text(
            (72, y),
            f"Line {idx}: This academic benchmark paragraph verifies XObject ghost text detection.",
            fontsize=10.5,
            fontname="helv",
        )
        y += 18
    src_doc.save(str(src_pdf))
    src_doc.close()

    # Naive clipped show_pdf_page pasted 6 times reproduces whole-page ghost text in pdfminer
    src_reopen = pymupdf.open(str(src_pdf))
    out_doc = pymupdf.open()
    out_page = out_doc.new_page(width=595, height=842)
    out_page.insert_text((72, 72), "Translated summary block on output page.", fontsize=10.5)
    for k in range(6):
        dest = pymupdf.Rect(72 + k * 70, 120, 130 + k * 70, 140)
        clip = pymupdf.Rect(72, 70, 130, 90)
        out_page.show_pdf_page(dest, src_reopen, 0, clip=clip)
    out_doc.save(str(leaked_pdf))
    out_doc.close()
    src_reopen.close()

    cmp_res = evaluate_translation_pair(src_pdf, leaked_pdf, target_lang="zh")
    clean_info = cmp_res["text_layer_cleanliness"]
    assert clean_info["source_clean"] is True
    assert clean_info["output_clean"] is False
    assert clean_info["comparison"]["out_clean"] is False
    assert len(clean_info["comparison"]["leaked_pages"]) == 1


def test_missing_benchmark_guard_and_cli_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    present_pdf = tmp_path / "present.pdf"
    _create_synthetic_pdf(present_pdf)

    # Case 1: Missing required benchmark -> explicit BenchmarkNotFoundError & exit code 2
    manifest_missing_req = tmp_path / "manifest_missing_req.json"
    manifest_missing_req.write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "id": "missing_req",
                        "title": "Missing Paper",
                        "track": "pdf",
                        "path": str(tmp_path / "does_not_exist.pdf"),
                        "required": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(BenchmarkNotFoundError) as exc_info:
        run_baseline(manifest_missing_req, repo_root=tmp_path)
    assert exc_info.value.missing[0][0] == "missing_req"

    rc = benchmark_main(["baseline", "--manifest", str(manifest_missing_req)])
    assert rc == 2
    err_text = capsys.readouterr().err
    assert "[FAIL]" in err_text
    assert "missing_req" in err_text

    # Case 2: Zero available benchmarks (all optional missing) -> MUST fail, never vacuous 0/0 pass!
    manifest_all_opt_missing = tmp_path / "manifest_opt_only.json"
    manifest_all_opt_missing.write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "id": "opt_missing",
                        "title": "Optional Paper",
                        "track": "pdf",
                        "path": str(tmp_path / "opt_missing.pdf"),
                        "required": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(BenchmarkNotFoundError):
        run_baseline(manifest_all_opt_missing, repo_root=tmp_path)

    # Case 3: One required present + one optional missing -> succeeds and reports skipped optional
    manifest_mixed = tmp_path / "manifest_mixed.json"
    manifest_mixed.write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "id": "present_one",
                        "title": "Present Paper",
                        "track": "pdf",
                        "path": str(present_pdf),
                        "required": True,
                    },
                    {
                        "id": "opt_future",
                        "title": "Future Optional",
                        "track": "pdf",
                        "path": str(tmp_path / "future.pdf"),
                        "required": False,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "out_baseline.json"
    rc_ok = benchmark_main(
        ["baseline", "--manifest", str(manifest_mixed), "--out", str(out_json)]
    )
    assert rc_ok == 0
    assert out_json.is_file()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["evaluated_count"] == 1
    assert report["skipped_optional_count"] == 1
    formatted = format_baseline_report(report)
    formatted.encode("gbk", errors="strict")

    # Case 4: Explicitly requesting missing optional id fails with exit code 2
    assert (
        benchmark_main(
            ["baseline", "--manifest", str(manifest_mixed), "--benchmark", "opt_future"]
        )
        == 2
    )
    # Case 5: Unknown benchmark id fails with exit code 2
    assert (
        benchmark_main(
            ["baseline", "--manifest", str(manifest_mixed), "--benchmark", "nonexistent_id"]
        )
        == 2
    )
    # Case 6: compare with missing source file exits with code 2
    assert benchmark_main(["compare", str(tmp_path / "nope.pdf"), str(present_pdf)]) == 2

    # Case 7: non-positive --pages is rejected cleanly (never negative pages_scanned)
    with pytest.raises(ValueError, match="max_pages"):
        profile_pdf_baseline(present_pdf, max_pages=0)
    with pytest.raises(ValueError, match="max_pages"):
        profile_pdf_baseline(present_pdf, max_pages=-2)
    assert benchmark_main(["baseline", "--manifest", str(manifest_mixed), "--pages", "0"]) == 1

    # Case 8: duplicate benchmark ids in manifest rejected
    manifest_dup = tmp_path / "manifest_dup.json"
    manifest_dup.write_text(
        json.dumps(
            {
                "benchmarks": [
                    {"id": "dup", "title": "A", "track": "pdf", "path": str(present_pdf)},
                    {"id": "dup", "title": "B", "track": "pdf", "path": str(present_pdf)},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert benchmark_main(["baseline", "--manifest", str(manifest_dup)]) == 1

    # Case 9: required non-PDF-only manifest must fail explicitly (no vacuous 0/0 pass!)
    dummy_tex = tmp_path / "paper.tar.gz"
    dummy_tex.write_bytes(b"dummy")
    manifest_non_pdf = tmp_path / "manifest_non_pdf.json"
    manifest_non_pdf.write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "id": "tex_only",
                        "title": "LaTeX Paper",
                        "track": "latex",
                        "path": str(dummy_tex),
                        "required": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert benchmark_main(["baseline", "--manifest", str(manifest_non_pdf)]) != 0


def test_dead_named_link_caught_and_standard_named_action_allowed(tmp_path: Path) -> None:
    pdf_path = tmp_path / "named_links.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.new_page()
    p0 = doc[0]
    p0.insert_link(
        {"kind": pymupdf.LINK_NAMED, "from": pymupdf.Rect(10, 10, 50, 30), "name": "NextPage"}
    )
    p0.insert_link(
        {
            "kind": pymupdf.LINK_NAMED,
            "from": pymupdf.Rect(60, 10, 110, 30),
            "name": "missing_named_dest",
        }
    )
    doc.save(str(pdf_path))
    doc.close()

    lt = evaluate_links_and_toc(pdf_path)
    assert lt["links_named"] == 2
    assert lt["links_named_valid"] == 1
    assert lt["links_named_broken"] == 1
    assert lt["integrity_ok"] is False


def test_clean_zh_to_en_does_not_false_positive_and_3x_leak_is_caught(tmp_path: Path) -> None:
    """Char-ratio check avoids zh->en word-count false positives while catching XObject leaks."""
    from app.tracks.pdf.fonts import WINDOWS_FONT_DIR, discover_legacy_font_dir

    legacy_dir = discover_legacy_font_dir()
    font_candidates = [
        *(
            [legacy_dir / "NotoSerifSC-Regular.ttf"]
            if legacy_dir is not None
            else []
        ),
        WINDOWS_FONT_DIR / "simhei.ttf",
        WINDOWS_FONT_DIR / "simkai.ttf",
    ]
    font_path = next((p for p in font_candidates if p.is_file()), None)
    if font_path is None:
        pytest.skip("No static Chinese TTF font available on this host")

    zh_pdf = tmp_path / "src_zh.pdf"
    en_pdf = tmp_path / "out_en.pdf"
    leaked_zh_pdf = tmp_path / "out_zh_leaked.pdf"

    d_zh = pymupdf.open()
    pz = d_zh.new_page(width=595, height=842)
    pz.insert_font(fontname="zhf", fontfile=str(font_path))
    for i in range(25):
        pz.insert_text(
            (72, 72 + i * 20),
            "本文提出了一种基于深度学习的高精度学术论文翻译框架。",
            fontname="zhf",
            fontsize=10.5,
        )
    d_zh.save(str(zh_pdf))
    d_zh.close()

    d_en = pymupdf.open()
    pe = d_en.new_page(width=595, height=842)
    for i in range(25):
        pe.insert_text(
            (72, 72 + i * 20),
            "This paper proposes a high-precision deep learning paper translation framework.",
            fontname="helv",
            fontsize=10.0,
        )
    d_en.save(str(en_pdf))
    d_en.close()

    # Clean zh -> en translation must pass (despite 10x pdfplumber word-count jump)
    cmp_zh_en = evaluate_translation_pair(zh_pdf, en_pdf, target_lang="en")
    assert cmp_zh_en["text_layer_cleanliness"]["source_clean"] is True
    assert cmp_zh_en["text_layer_cleanliness"]["output_clean"] is True
    assert cmp_zh_en["text_layer_cleanliness"]["comparison"]["out_clean"] is True
    assert cmp_zh_en["text_layer_cleanliness"]["comparison"]["leaked_pages"] == []

    # en -> zh with 3 clipped XObject ghost-text leaks must be caught in leaked_pages
    src_en_open = pymupdf.open(str(en_pdf))
    d_lk = pymupdf.open()
    pl = d_lk.new_page(width=595, height=842)
    pl.insert_font(fontname="zhf", fontfile=str(font_path))
    for i in range(25):
        pl.insert_text(
            (72, 72 + i * 20),
            "本文提出了一种基于深度学习的高精度学术论文翻译框架。",
            fontname="zhf",
            fontsize=10.5,
        )
    for k in range(3):
        pl.show_pdf_page(
            pymupdf.Rect(72 + k * 70, 620, 130 + k * 70, 640),
            src_en_open,
            0,
            clip=pymupdf.Rect(72, 65, 130, 85),
        )
    d_lk.save(str(leaked_zh_pdf))
    d_lk.close()
    src_en_open.close()

    cmp_leaked = evaluate_translation_pair(en_pdf, leaked_zh_pdf, target_lang="zh")
    assert cmp_leaked["text_layer_cleanliness"]["output_clean"] is False
    assert cmp_leaked["text_layer_cleanliness"]["comparison"]["out_clean"] is False
    assert len(cmp_leaked["text_layer_cleanliness"]["comparison"]["leaked_pages"]) == 1


def test_gbk_console_safety_never_crashes_on_non_gbk_symbols() -> None:
    buf = io.BytesIO()
    gbk_stream = io.TextIOWrapper(buf, encoding="gbk", errors="strict")

    # Direct print of non-GBK chars via safe_print must NOT raise UnicodeEncodeError
    safe_print("Status: ✔ ✘ ✓ 🚀 paper—title", stream=gbk_stream)
    gbk_stream.flush()
    decoded = buf.getvalue().decode("gbk")
    assert "Status:" in decoded
    assert "paper" in decoded

    # Pure ASCII/GBK text is preserved verbatim
    assert encode_for_stream("[OK] 黄金评测通过 >= 0.50", gbk_stream) == "[OK] 黄金评测通过 >= 0.50"

    # Unknown/bogus codec on stream falls back safely to ASCII instead of crashing with LookupError
    class _BogusStream:
        encoding = "nonexistent-codec-xyz"

    assert encode_for_stream("[OK] hello ✔", _BogusStream()) == "[OK] hello ?"  # type: ignore[arg-type]
