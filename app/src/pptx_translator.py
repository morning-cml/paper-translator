"""PowerPoint (.pptx) 翻译（方向一 A3）。

与 docx_translator 同一思路：按 run 就地替换文字，字体/颜色/位置/动画天然
保留。覆盖：幻灯片文本框、表格（含分组形状内的）、演讲者备注。

依赖 python-pptx（MIT 许可，可自由商用）。
"""
from __future__ import annotations

from typing import Callable, List, Optional

from .document_translation import TranslationRun, text_context
from .languages import should_translate_text
from .paths import atomic_output


class PptxUnsupported(Exception):
    """缺少 python-pptx 组件。"""


def available() -> bool:
    try:
        import pptx  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


class _Unit:
    """一个待译段落：文字取自 runs，回填也只动这些 runs。"""

    __slots__ = ("runs", "text")

    def __init__(self, runs):
        self.runs = runs
        self.text = "".join(r.text for r in runs)


def _carrier(runs):
    """选字数最多的 run 承载译文（保住主导格式，与 docx 一致）。"""
    return max(runs, key=lambda r: len(r.text))


def _iter_text_frames(shapes):
    """递归遍历形状，产出所有 text_frame（含分组形状与表格单元格）。"""
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    for sh in shapes:
        if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_text_frames(sh.shapes)
            continue
        if sh.has_text_frame:
            yield sh.text_frame
        if sh.has_table:
            for row in sh.table.rows:
                for cell in row.cells:
                    yield cell.text_frame


def _collect(prs, target_code: str, source_code: str = "auto") -> List[_Unit]:
    units: List[_Unit] = []
    frames = []
    for slide in prs.slides:
        frames.extend(_iter_text_frames(slide.shapes))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame
            if notes is not None:
                frames.append(notes)
    for tf in frames:
        for para in tf.paragraphs:
            runs = [r for r in para.runs if r.text]
            if not runs:
                continue
            u = _Unit(runs)
            if should_translate_text(u.text, target_code, source_code):
                units.append(u)
    return units


def _set_text(unit: _Unit, text: str) -> None:
    keep = _carrier(unit.runs)
    keep.text = text
    for r in unit.runs:
        if r is not keep:
            r.text = ""


def translate_pptx(
    input_path: str,
    output_path: str,
    cfg,
    translator=None,
    glossary=None,
    mock: bool = False,
    progress: Optional[Callable[[str, float], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> dict:
    if not available():
        raise PptxUnsupported(
            "缺少 PowerPoint 支持组件。请运行：pip install python-pptx")

    from pptx import Presentation

    run = TranslationRun(cfg, translator=translator, glossary=glossary, mock=mock,
                         progress=progress, should_cancel=should_cancel)
    report = run.report
    run.check_cancel()
    report("正在解析 PowerPoint…", 0.03)
    prs = Presentation(input_path)
    units = _collect(prs, cfg.target_lang or "zh", cfg.source_lang)
    texts = [u.text for u in units]
    n_slides = len(prs.slides)
    report(f"共 {n_slides} 张幻灯片、{len(texts)} 个待译段落", 0.08)
    if cfg.output_mode != "translated":
        report("PowerPoint 不支持双语对照（文本框放不下双倍文字），本文件输出纯译文", 0.08)

    n_done = 0
    if texts:
        results = run.translate(texts, text_context(texts, long_threshold=200))
        report("正在写回 PowerPoint…", 0.93)
        for u, tr in zip(units, results):
            if tr is not None:
                _set_text(u, tr)
                n_done += 1
    else:
        report("演示文稿中未找到可翻译的文字", 0.9)

    run.check_cancel()
    with atomic_output(output_path) as _out:
        prs.save(_out.tmp)        # 原子写出：中途失败不留半截损坏演示文稿
        run.check_cancel()
    report("完成", 1.0)
    return {"pages": n_slides, "blocks": n_done,
            "output": _out.path, "mode": "translated", "backend": "pptx"}
