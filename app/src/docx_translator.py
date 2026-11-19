"""DOCX 翻译（方向一 A1）。

复用 PDF 那套翻译侧能力（术语库 / 全文语境 / 持久缓存 / 失败降级 /
占位符保护 / 中西文加空格），只是"回填"换成在 Word 文档里就地改文字。

为什么 DOCX 比 PDF 简单得多：Word 自带段落与样式结构，不需要坐标重排——
**按 run 就地替换文字，样式、编号、表格、图片位置天然保留**。

覆盖范围：正文段落、表格（含嵌套）、页眉页脚。
已知限制：超链接内的文字保持原文（python-docx 的 paragraph.runs 不含
w:hyperlink 内的 run，读写口径保持一致才不会出现重复文字）。

依赖 python-docx（MIT 许可，可自由商用）。
"""
from __future__ import annotations

import copy
from typing import Callable, List, Optional

from .document_translation import TranslationRun, text_context
from .languages import should_translate_text as _worth_translating
from .paths import atomic_output


class DocxUnsupported(Exception):
    """缺少 python-docx 组件。"""


def available() -> bool:
    try:
        import docx  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# 采集：文档里所有"值得翻译"的段落
# ---------------------------------------------------------------------------

class _Unit:
    """一个待译段落：文字取自它的 runs，回填也只动这些 runs。"""

    __slots__ = ("para", "runs", "text")

    def __init__(self, para, runs):
        self.para = para
        self.runs = runs
        self.text = "".join(r.text for r in runs)


def _iter_paragraphs(container, seen: set):
    """递归遍历容器内的段落（正文 → 表格 → 嵌套表格）。合并单元格会重复
    返回同一段落，需去重。

    ⚠️ 去重必须存**元素本身**，不能存 id()。lxml 元素的 Python 代理对象用完
    即释放、下次访问再新建；不入选的段落（空段、纯数字段）一释放，它的内存
    地址就会被后面新建的代理复用——id 撞上，那个段落被当成"见过"而跳过。
    实测正文有 300 个空段时，其后表格的 90 个单元格**一个都没采到**。存元素
    本身会让代理一直活着，身份稳定，也就不存在复用。
    """
    for p in getattr(container, "paragraphs", []):
        if p._p not in seen:
            seen.add(p._p)
            yield p
    for t in getattr(container, "tables", []):
        for row in t.rows:
            for cell in row.cells:
                yield from _iter_paragraphs(cell, seen)


def _collect(doc, target_code: str = "zh", source_code: str = "auto") -> List[_Unit]:
    seen: set = set()
    containers = [doc]
    for section in doc.sections:          # 页眉页脚
        for part in (section.header, section.footer,
                     getattr(section, "first_page_header", None),
                     getattr(section, "first_page_footer", None),
                     getattr(section, "even_page_header", None),
                     getattr(section, "even_page_footer", None)):
            # 「沿用上一节」的页眉页脚没有自己的定义：内容已随上一节采过。
            # 而且**读它会改文档**——python-docx 访问未定义的页眉时会当场
            # 新建一个空页眉部件（实测一份无页眉的文档译完多出 6 个部件）。
            if part is not None and not part.is_linked_to_previous:
                containers.append(part)

    units: List[_Unit] = []
    for c in containers:
        for p in _iter_paragraphs(c, seen):
            runs = [r for r in p.runs if r.text]
            if not runs:
                continue
            u = _Unit(p, runs)
            if _worth_translating(u.text, target_code, source_code):
                units.append(u)
    return units


# ---------------------------------------------------------------------------
# 回填
# ---------------------------------------------------------------------------

def _carrier(runs):
    """选"字数最多"的 run 承载译文，而不是固定第一个。

    段落若以加粗/斜体为主（图注、强调段、标题），主导格式得以保留；清空其余
    run 不影响文字位置——空 run 不渲染任何内容。
    段内混排格式（正文中间夹一个加粗短语）无法逐词对齐译文，只能取主导格式，
    这与主流文档翻译工具的取舍一致。
    """
    return max(runs, key=lambda r: len(r.text))


def _set_text(unit: _Unit, text: str) -> None:
    """只替换文字节点，保留同一 run 的图形、域标记及分页/分栏符。"""
    from docx.oxml import OxmlElement

    translated_run = OxmlElement("w:r")
    translated_run.text = text
    keep = _carrier(unit.runs)
    for run in unit.runs:
        elements = run._r.xpath(
            "w:t | w:tab | w:cr | w:noBreakHyphen | w:ptab | "
            "w:br[not(@w:type) or @w:type='textWrapping']")
        if run is keep:
            if elements:
                for child in list(translated_run):
                    elements[0].addprevious(child)
            else:
                run._r.extend(list(translated_run))
        for element in elements:
            run._r.remove(element)


def _append_translation(unit: _Unit, text: str) -> None:
    """以原段的样式插入译文，图形、书签与分节结构留在原段。"""
    from docx.oxml import OxmlElement

    original = unit.para._p
    translated = OxmlElement("w:p")
    if original.pPr is not None:
        properties = copy.deepcopy(original.pPr)
        if properties.sectPr is not None:
            properties.remove(properties.sectPr)
        translated.append(properties)
    run = translated.add_r()
    style = _carrier(unit.runs)._r.rPr
    if style is not None:
        run.append(copy.deepcopy(style))
    run.text = text
    original.addnext(translated)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def translate_docx(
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
        raise DocxUnsupported(
            "缺少 Word 文档支持组件。请运行：pip install python-docx")

    from docx import Document

    run = TranslationRun(cfg, translator=translator, glossary=glossary, mock=mock,
                         progress=progress, should_cancel=should_cancel)
    report = run.report
    run.check_cancel()
    report("正在解析 Word 文档…", 0.03)
    doc = Document(input_path)
    units = _collect(doc, cfg.target_lang or "zh", cfg.source_lang)
    texts = [u.text for u in units]
    report(f"共 {len(texts)} 个待译段落", 0.08)

    n_done = 0
    if texts:
        translations = run.translate(texts, text_context(texts))
        report("正在写回 Word 文档…", 0.93)
        write = _set_text if cfg.output_mode == "translated" else _append_translation
        for u, tr in zip(units, translations):
            if tr is not None:
                write(u, tr)
                n_done += 1
    else:
        report("文档中未找到可翻译的文字", 0.9)

    run.check_cancel()
    with atomic_output(output_path) as _out:
        doc.save(_out.tmp)        # 原子写出：中途失败不留半截损坏文档
        run.check_cancel()
    report("完成", 1.0)
    return {
        "pages": 0,               # Word 无固定页数概念
        "blocks": n_done,
        "output": _out.path,      # 目标被占用时可能已自动改名
        "mode": cfg.output_mode,
        "backend": "docx",
    }
