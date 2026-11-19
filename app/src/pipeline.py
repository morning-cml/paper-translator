"""翻译流水线：解析 → 翻译 → 回填。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .config import Config
from .document_translation import (CancelCB, CancelledError, ProgressCB,
                                   TranslationRun, build_doc_glossary,
                                   check_connection, make_translator, service_label)
from .glossary import Glossary
from .paths import atomic_output, free_output_sibling, is_frozen, workspace_root
from .pdf_parser import parse_pdf
from .pdf_writer import build_output
from .translator import BaseTranslator, TranslatorError


def pick_backend(cfg: Config) -> str:
    """选择回填后端：auto 优先 PyMuPDF，未安装则 reportlab；可强制指定。"""
    choice = (getattr(cfg, "render_backend", "auto") or "auto").lower()
    if choice == "reportlab":
        return "reportlab"
    try:
        from . import pdf_writer_fitz
        if pdf_writer_fitz.available():
            return "pymupdf"
    except Exception:  # noqa: BLE001
        pass
    if choice == "pymupdf":
        raise TranslatorError(
            "已指定 PyMuPDF 后端，但当前环境未安装 pymupdf。"
            "请运行：pip install pymupdf fonttools")
    return "reportlab"

def _has_cjk(text: Optional[str]) -> bool:
    return bool(text) and any(
        "㐀" <= c <= "鿿" or "豈" <= c <= "﫿" for c in text)


# ---------------------------------------------------------------------------
# T12 跨栏段落重排：被栏边/页边腰斩的段落配成同一翻译单元
# ---------------------------------------------------------------------------

_TERMINAL = set("。．.!?！？;；:：…")


def _is_body(b) -> bool:
    """正文块才参与跨栏缝合：标题/OCR/表格单元格都不是连续行文。

    **含行内公式的块一律不缝合**：⟦Fn⟧ 的编号是**块内局部**的，两块拼成一个
    翻译单元后编号会撞车（a 的 ⟦F1⟧ 与 b 的 ⟦F1⟧ 同时出现）；而 `_split_translation`
    只按字符比例找句读处切，根本不认占位符归属。结果是译文里的占位符可能落到
    另一块名下——那一块要么按自己的 formulas 贴出**错误的公式图**，要么查不到
    该编号而**静默丢掉公式**（原文已被抹除，公式就此消失）。
    缝合只是让被腰斩的句子翻得更连贯，代价不值得；这类段落各自单独翻译即可。
    """
    return (b.translatable and not getattr(b, "bold", False)
            and not getattr(b, "from_ocr", False)
            and not getattr(b, "cell_rect", None)
            and not getattr(b, "formulas", None)
            and len(b.text or "") > 60)


def _continues(a, b) -> bool:
    """a 尾不带终止标点 且 b 以小写字母开头 → 视为同一段被腰斩。"""
    ta = (a.text or "").rstrip("'\"’”)]） ")
    tb = (b.text or "").lstrip()
    if not ta or not tb:
        return False
    return ta[-1] not in _TERMINAL and tb[0].islower()


def _make_units(layouts, blocks) -> list:
    """把 blocks 组成翻译单元（多数单块；被腰斩的相邻块配成一对）。"""
    in_set = set(map(id, blocks))
    pair_next: dict = {}
    consumed: set = set()

    def cols(L):
        mid = L.width / 2
        body = [b for b in L.blocks if id(b) in in_set and _is_body(b)
                and b.top < 0.93 * L.height]   # 排除页脚（不以句号结尾易误配）
        left = [b for b in body if b.x1 <= mid + 10 and b.x0 < mid - 40]
        right = [b for b in body if b.x0 >= mid - 10]
        return left, right

    for L in layouts:
        left, right = cols(L)
        if left and right:   # 同页：左栏尾 → 右栏首
            a = max(left, key=lambda x: x.bottom)
            b = min(right, key=lambda x: x.top)
            if id(a) not in consumed and id(b) not in consumed and _continues(a, b):
                pair_next[id(a)] = b
                consumed.update((id(a), id(b)))
    for L, Ln in zip(layouts, layouts[1:]):   # 跨页：本页尾 → 次页首
        lcols = cols(L)
        tail_pool = lcols[1] or lcols[0]
        ncols = cols(Ln)
        head_pool = ncols[0] or ncols[1]
        if not tail_pool or not head_pool:
            continue
        a = max(tail_pool, key=lambda x: x.bottom)
        b = min(head_pool, key=lambda x: x.top)
        if id(a) not in consumed and id(b) not in consumed and _continues(a, b):
            pair_next[id(a)] = b
            consumed.update((id(a), id(b)))

    units, skip = [], set()
    for b in blocks:
        if id(b) in skip:
            continue
        nxt = pair_next.get(id(b))
        if nxt is not None:
            units.append([b, nxt])
            skip.add(id(nxt))
        else:
            units.append([b])
    return units


def _unit_text(unit) -> str:
    if len(unit) == 1:
        return unit[0].text
    a, b = unit[0].text, unit[1].text
    if a.endswith("-") and len(a) > 1 and a[-2].isalpha():
        return a[:-1] + b          # 连字符断词：直接拼接
    return a + " " + b


def _split_translation(tr: str, len_a: int, len_b: int):
    """按源长度比例在最近的句读处把译文拆回两块。"""
    if not tr:
        return tr, ""
    idx = max(1, min(len(tr) - 1, round(len(tr) * len_a / max(len_a + len_b, 1))))
    span = max(6, len(tr) // 4)
    lo, hi = max(1, idx - span), min(len(tr) - 1, idx + span)
    best = None
    for prefer in ("。；！？!?;", "，、,"):
        cands = [i + 1 for i in range(lo, hi) if tr[i] in prefer]
        if cands:
            best = min(cands, key=lambda i: abs(i - idx))
            break
    cut = best if best is not None else idx
    return tr[:cut], tr[cut:]


def _doc_context(layouts) -> str:
    """T6：取 p1 最大字号可译块（标题）+ 首个长段（摘要）作全文语境。"""
    if not layouts:
        return ""
    first = [b for b in layouts[0].blocks if b.translatable and b.text]
    if not first:
        return ""
    title = max(first, key=lambda b: b.size).text[:150]
    abstract = next((b.text for b in first if len(b.text) > 300), "")
    ctx = title
    if abstract:
        ctx += "\n摘要节选：" + abstract[:250]
    return ctx


TEXT_EXTS = (".md", ".markdown", ".txt", ".srt")
SUPPORTED_EXTS = (".pdf", ".docx", ".pptx") + TEXT_EXTS


def validate_document_paths(input_path: str, output_path: str) -> str:
    source = Path(input_path)
    ext = source.suffix.lower()
    if ext in (".doc", ".ppt"):
        raise TranslatorError(
            f"旧版 {ext} 格式不支持，请先用 Office 另存为 {ext}x 后再翻译。")
    if ext not in SUPPORTED_EXTS:
        raise TranslatorError(f"不支持的文件格式：{ext or '无扩展名'}。"
                              f"支持 {'、'.join(SUPPORTED_EXTS)}。")
    if source.resolve() == Path(output_path).resolve():
        raise TranslatorError("输出文件与原文件是同一路径，请指定另一个输出文件。")
    return ext


def translate_document(input_path: str, output_path: str, cfg: Config, **kw) -> dict:
    """按扩展名分派到对应格式的翻译器。

    各入口（CLI / 网页版）统一调用本函数，新增格式只需在此登记一处。
    """
    ext = validate_document_paths(input_path, output_path)
    if ext == ".docx":
        from .docx_translator import translate_docx
        return translate_docx(input_path, output_path, cfg, **kw)
    if ext == ".pptx":
        from .pptx_translator import translate_pptx
        return translate_pptx(input_path, output_path, cfg, **kw)
    if ext in TEXT_EXTS:
        from .text_translator import translate_text_file
        return translate_text_file(input_path, output_path, cfg, **kw)
    return translate_pdf(input_path, output_path, cfg, **kw)


def output_suffix(mode: str, ext: str = ".pdf") -> str:
    """统一的输出文件名后缀规则（各入口共用，避免命名不一致）。

    只有 PDF 有"左右对照"的版面概念；其余格式的双语一律是"原文+译文"并排
    成段/成行，统称 bilingual。PowerPoint 没有双语输出（文本框塞进双倍文字
    必然溢出），永远是纯译文——文件名不能谎称 bilingual。
    """
    if ext.lower() == ".pptx":
        return "_translation"
    if ext.lower() != ".pdf":
        return "_translation_bilingual" if mode != "translated" else "_translation"
    return {"bilingual": "_translation_bilingual",
            "sidebyside": "_translation_sidebyside",
            "updown": "_translation_updown"}.get(mode, "_translation")


def default_output_path(input_path: str, mode: str, outdir: str = "", *,
                        reserved: Optional[set[Path]] = None) -> Path:
    """工作区原文映射到译文目录，其余文件默认写到原文同目录。"""
    source = Path(input_path)
    base = Path(outdir) if outdir else source.parent
    if not outdir and (workspace := workspace_root()) is not None:
        documents = workspace / "documents"
        source_root = (documents / "originals").resolve()
        resolved = source.resolve()
        if resolved.is_relative_to(source_root):
            base = documents / "translations" / resolved.relative_to(source_root).parent
    ext = source.suffix.lower()
    output = base / (source.stem + output_suffix(mode, ext) + ext)
    if reserved and output.resolve() in reserved:
        return free_output_sibling(output, reserved)
    return output


class PageRangeError(ValueError):
    """页码范围写法不合法（面向用户的中文提示）。"""


def parse_page_range(spec: str, n_pages: int) -> set:
    """把 "1-3,5,8-" 这类页码范围解析成**0 起**的页号集合（页码本身 1 起）。

    语法与同类工具（BabelDOC 的 `--pages`）对齐，四种写法：
        "5"     单页          "3-7"   闭区间
        "8-"    从第 8 页到末尾   "-4"    从第 1 页到第 4 页
    逗号分隔可任意组合；重叠与乱序都允许（结果取并集）。

    存在的意义：原有的"试译前 N 页"只能从头数，而真实需求常是"只要方法和
    结果那几页""跳过前面的封面"，以及**大文档分批翻译**（先 1-50，再 51-100，
    已译段走缓存不重复计费）——同类工具用 `--max-pages-per-part` 自动分段，
    我们这条流水线本就是逐页流式处理、每批落盘可续跑，把范围交给用户点名
    更直接，也不必引入拆分/合并文档那套额外机器。
    """
    out: set = set()
    if not spec or n_pages <= 0:
        return out
    for raw in spec.replace("，", ",").split(","):
        part = raw.strip()
        if not part:
            continue
        closed_range = False
        try:
            if "-" in part:
                lo_s, hi_s = (bound.strip() for bound in part.split("-", 1))
                closed_range = bool(lo_s and hi_s)
                lo = int(lo_s) if lo_s else 1
                hi = int(hi_s) if hi_s else n_pages
            else:
                lo = hi = int(part)
        except ValueError:
            raise PageRangeError(
                f"页码范围「{part}」看不懂。正确写法如：1-3,5,8- （逗号分隔，"
                "支持单页 / 区间 / 开口区间）") from None
        if lo < 1 or hi < 1:
            raise PageRangeError(f"页码从 1 起，收到「{part}」")
        if closed_range and lo > hi:
            lo, hi = hi, lo
        out.update(range(lo - 1, min(hi, n_pages)))
    if not out:
        raise PageRangeError(
            f"页码范围「{spec}」在这份 {n_pages} 页的文档里一页都选不中")
    return out


def translate_pdf(
    input_path: str,
    output_path: str,
    cfg: Config,
    translator: Optional[BaseTranslator] = None,
    glossary: Optional[Glossary] = None,
    mock: bool = False,
    progress: Optional[ProgressCB] = None,
    should_cancel: Optional[CancelCB] = None,
) -> dict:
    run = TranslationRun(cfg, translator=translator, glossary=glossary, mock=mock,
                         progress=progress, should_cancel=should_cancel)
    report = run.report
    run.check_cancel()
    report("正在解析 PDF…", 0.02)
    layouts = parse_pdf(
        input_path,
        progress=lambda msg, frac: report(msg, 0.02 + 0.06 * frac),
        formula_font_pattern=cfg.formula_font_pattern,
        formula_char_pattern=cfg.formula_char_pattern,
        check_cancel=run.check_cancel)
    blocks = [b for layout in layouts for b in layout.blocks if b.translatable]
    # 选页：page_range（"1-3,5,8-" 任意页码）优先，其次 T3 试译前 N 页。
    # 两者都是"只翻一部分、其余保留原文"，page_range 只是把范围说得更细。
    max_pages = int(getattr(cfg, "max_pages", 0) or 0)
    spec = (getattr(cfg, "page_range", "") or "").strip()
    wanted = parse_page_range(spec, len(layouts)) if spec else None
    if wanted is not None:
        blocks = [b for b in blocks if b.page_index in wanted]
    elif max_pages > 0:
        blocks = [b for b in blocks if b.page_index < max_pages]
    # T12 跨栏段落重排：被腰斩段配成同一翻译单元（整段送译，译后按比例拆回）
    units = _make_units(layouts, blocks)
    n_pairs = sum(1 for u in units if len(u) > 1)
    texts = [_unit_text(u) for u in units]
    n_ocr = sum(1 for L in layouts if any(b.from_ocr for b in L.blocks))
    if wanted is not None:
        trial = f"（只翻第 {spec} 页，共 {len(wanted)} 页）"
    else:
        trial = f"（试译前 {max_pages} 页）" if max_pages > 0 else ""
    pair_note = f"，跨栏/跨页续段配对 {n_pairs} 组" if n_pairs else ""
    if n_ocr:
        report(f"共 {len(layouts)} 页（其中 {n_ocr} 页扫描版经 OCR 识别）、"
               f"{len(texts)} 个待译段落{trial}{pair_note}", 0.08)
    else:
        report(f"共 {len(layouts)} 页、{len(texts)} 个待译段落{trial}{pair_note}", 0.08)

    if texts:
        translations = run.translate(texts, _doc_context(layouts))
        kept = 0
        for unit, tr in zip(units, translations):
            if tr is None:
                kept += len(unit)
            elif len(unit) == 1:
                unit[0].translation = tr
            else:
                a, b = unit
                ca, cb = _split_translation(tr, len(a.text), len(b.text))
                a.translation, b.translation = ca, cb
        if kept:
            report(f"{kept} 段未产生译文（引用/专名等），保留原文原排版", 0.90)
    elif any(L.needs_ocr for L in layouts):
        # 提示必须分场景：打包版用户没有 pip，让他"pip install"是死路一条，
        # 正确出路是换完整版（full）。源码运行才适用装依赖。
        how = ("请换用**完整版（full）**，精简版（lite）不含扫描版识别组件"
               if is_frozen() else
               "请运行：pip install rapidocr-onnxruntime 后重试")
        report(f"未提取到可翻译文字：这是扫描版 PDF，且缺少 OCR 组件。{how}", 0.9)
    else:
        report("未提取到可翻译文字（可能是扫描版 PDF）", 0.9)

    run.check_cancel()
    backend = pick_backend(cfg)
    label = "PyMuPDF 精确抹除" if backend == "pymupdf" else "reportlab 覆盖（兜底）"
    report(f"正在生成译文 PDF…（回填后端：{label}）", 0.93)

    # 原子写出：先写 .part，成功才落位。任何失败/取消都不会在最终路径留下
    # 半截损坏的 PDF（那正是"重译同一篇却生成不出来/打不开"的元凶之一）。
    with atomic_output(output_path) as _out:
        if backend == "pymupdf":
            from . import pdf_writer_fitz
            try:
                pdf_writer_fitz.build_output(
                    input_path, _out.tmp, layouts, cfg.output_mode,
                    font_path=getattr(cfg, "font_path", ""))
            except pdf_writer_fitz.BackendUnsupported as e:
                report(f"PyMuPDF 后端不适用（{e}），回退 reportlab…", 0.94)
                backend = "reportlab"
            except Exception as e:  # noqa: BLE001
                if (getattr(cfg, "render_backend", "auto") or "auto") == "pymupdf":
                    raise  # 用户强制指定时不静默回退
                report(f"PyMuPDF 后端异常（{e}），回退 reportlab…", 0.94)
                backend = "reportlab"
        if backend == "reportlab":
            build_output(input_path, _out.tmp, layouts, cfg.output_mode)
        run.check_cancel()
    output_path = _out.path   # 目标被占用时可能已自动改名
    report("完成", 1.0)

    return {
        "pages": len(layouts),
        "blocks": len(blocks),
        "output": output_path,
        "mode": cfg.output_mode,
        "backend": backend,
    }
