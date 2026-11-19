"""端到端：两个后端、PDF 输出模式与试译，全部走离线 Mock。"""
import pdfplumber
import pytest

from src.config import load_config
from src.pipeline import translate_pdf


def _cjk_words(page):
    return sum(1 for w in page.extract_words()
               if any("一" <= c <= "鿿" for c in w["text"]))


@pytest.mark.parametrize("backend", ["pymupdf", "reportlab"])
def test_backends_produce_chinese(sample_path, tmp_path, backend):
    out = tmp_path / f"{backend}.pdf"
    res = translate_pdf(sample_path, str(out),
                        load_config(render_backend=backend), mock=True)
    assert res["backend"] == backend
    assert out.exists()
    with pdfplumber.open(str(out)) as d:
        assert len(d.pages) == res["pages"]
        assert _cjk_words(d.pages[0]) > 5, "译文页应含中文"


@pytest.mark.parametrize("mode,dimensions,page_index", [
    ("translated", (200, 300), 0),
    ("bilingual", (200, 300), 1),
    ("sidebyside", (400, 300), 0),
    ("updown", (200, 600), 0),
])
def test_rotated_pdf_uses_display_coordinates(mode, dimensions, page_index, tmp_path, monkeypatch):
    fitz = pytest.importorskip("fitz")
    from src import layout_model

    monkeypatch.setattr(layout_model, "available", lambda: False)
    source = tmp_path / "rotate.pdf"
    output = tmp_path / "translated.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=300, height=200)
        page.insert_text((70, 170), "The robot learns from data.", fontsize=10, rotate=90)
        page.insert_text((87, 170), "The method improves accuracy.", fontsize=10, rotate=90)
        page.set_rotation(90)
        doc.save(str(source))

    result = translate_pdf(str(source), str(output), load_config(output_mode=mode), mock=True)
    assert result["backend"] == "reportlab"
    with fitz.open(output) as doc:
        page = doc[page_index]
        assert (page.rect.width, page.rect.height) == pytest.approx(dimensions)
        lines = [line for block in page.get_text("dict")["blocks"]
                 for line in block.get("lines", [])
                 if any("一" <= char <= "鿿" for span in line["spans"] for char in span["text"])]
        assert lines
        matrix = page.rotation_matrix
        for line in lines:
            dx, dy = line["dir"]
            assert (dx * matrix.a + dy * matrix.c,
                    dx * matrix.b + dy * matrix.d) == pytest.approx((1, 0))
            box = fitz.Rect(line["bbox"]) * matrix
            left, top = (200 if mode == "sidebyside" else 0, 300 if mode == "updown" else 0)
            assert fitz.Rect(left, top, page.rect.width, page.rect.height).contains(box)

def test_bilingual_doubles_pages(sample_path, tmp_path):
    out = tmp_path / "bi.pdf"
    res = translate_pdf(sample_path, str(out),
                        load_config(output_mode="bilingual"), mock=True)
    with pdfplumber.open(str(out)) as d:
        assert len(d.pages) == res["pages"] * 2


def test_sidebyside_makes_wide_pages(sample_path, tmp_path):
    out = tmp_path / "sbs.pdf"
    res = translate_pdf(sample_path, str(out),
                        load_config(output_mode="sidebyside"), mock=True)
    with pdfplumber.open(sample_path) as src, pdfplumber.open(str(out)) as d:
        assert len(d.pages) == res["pages"], "左右对照不增加页数"
        assert d.pages[0].width == pytest.approx(src.pages[0].width * 2, abs=1)
        assert d.pages[0].height == pytest.approx(src.pages[0].height, abs=1)


def test_updown_makes_tall_pages(sample_path, tmp_path):
    """上下对照：W×2H 长页。**页宽必须与原文一致**——它存在的全部理由就是
    在「适合宽度」下不缩水（左右对照的 2W 宽页在同样模式下只有一半大）。"""
    out = tmp_path / "ud.pdf"
    res = translate_pdf(sample_path, str(out),
                        load_config(output_mode="updown"), mock=True)
    with pdfplumber.open(sample_path) as src, pdfplumber.open(str(out)) as d:
        assert len(d.pages) == res["pages"], "上下对照不增加页数"
        assert d.pages[0].width == pytest.approx(src.pages[0].width, abs=1)
        assert d.pages[0].height == pytest.approx(src.pages[0].height * 2, abs=1)
        assert _cjk_words(d.pages[0]) > 5, "译文应在同一页上"


def test_trial_mode_limits_translated_pages(paper_path, tmp_path):
    out = tmp_path / "trial.pdf"
    translate_pdf(paper_path, str(out), load_config(max_pages=2), mock=True)
    with pdfplumber.open(str(out)) as d:
        assert _cjk_words(d.pages[1]) > 5, "前 2 页应已翻译"
        assert _cjk_words(d.pages[6]) == 0, "第 7 页应保持原文"


def test_untranslated_blocks_keep_original_layout(paper_path, tmp_path):
    """参考文献页：不译区必须原样保留英文（曾出现"没翻译却被重排"）。"""
    out = tmp_path / "refs.pdf"
    translate_pdf(paper_path, str(out), load_config(), mock=True)
    with pdfplumber.open(str(out)) as d:
        text = d.pages[12].extract_text() or ""
    assert "Kapur" in text or "Vanlehn" in text, "参考文献原文丢失"


def test_progress_and_result_contract(sample_path, tmp_path):
    msgs = []
    res = translate_pdf(sample_path, str(tmp_path / "o.pdf"), load_config(),
                        mock=True, progress=lambda m, f: msgs.append((m, f)))
    assert set(res) >= {"pages", "blocks", "output", "mode", "backend"}
    assert msgs and msgs[-1][1] == 1.0, "进度应以 100% 收尾"
    assert all(0.0 <= f <= 1.0 for _, f in msgs)


def test_cancel_raises(sample_path, tmp_path):
    from src.pipeline import CancelledError
    with pytest.raises(CancelledError):
        translate_pdf(sample_path, str(tmp_path / "x.pdf"), load_config(),
                      mock=True, should_cancel=lambda: True)
