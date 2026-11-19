"""纯文本类文档翻译（方向一 A4）：Markdown / TXT / SRT。

设计要点——**只翻该翻的，结构一字不动**：

| 格式 | 保留原样 | 翻译 |
|---|---|---|
| Markdown | 代码块/行内代码/链接地址/图片路径/数学公式/HTML 标签/front matter | 正文、标题、列表项、引用、表格单元格、链接显示文字 |
| TXT | 空行结构、URL | 段落文字 |
| SRT | 序号、时间轴 | 字幕文字 |

行内不可译片段（代码、URL、公式…）一律替换成 **⟦Fn⟧ 占位符**——直接复用
PDF 那套公式占位符机制，于是翻译端既有的"提示词保护 + 译后校验 + 强化重试"
自动生效，无需新增任何保护逻辑。

段落处理：Markdown/TXT 把连续正文行合并为一个翻译单元（整段翻译质量远好于
逐行），输出时合并为一行——Markdown 的软换行语义不变。
"""
from __future__ import annotations

import codecs
import re
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .document_translation import TranslationRun, text_context
from .languages import should_translate_text
from .paths import atomic_output

PLACEHOLDER_FMT = "⟦F{}⟧"
_PLACEHOLDER = re.compile(r"⟦F(\d+)⟧")

# 链接/图片：**左右两侧的结构符都要保护，中间的显示文字留给翻译**。
# 只保护右半 "](url)" 是不够的——模型会把孤零零的 "[" 当噪声删掉，
# 产出 "数据集](url)" 这种坏链接（实测踩过）。
_LINK_RE = re.compile(
    r"(!?\[)"                                   # 左：[ 或 ![
    r"([^\]\n]*?)"                              # 中：显示文字（可译）
    r"(\](?:\([^)\s]*(?:\s+\"[^\"]*\")?\)|\[[^\]\n]*\]|))")  # 右：](url) / [ref] / 单独 ]

# ---- 其余行内需保护的片段（按优先级从长到短匹配）----
_INLINE_PATTERNS = [
    re.compile(r"\$\$.+?\$\$", re.S),        # 块级数学
    re.compile(r"`[^`\n]+`"),                # 行内代码
    re.compile(r"<[^>\n]{1,120}>"),          # HTML 标签 / 自动链接
    re.compile(r"https?://\S+"),             # 裸 URL
    re.compile(r"\$[^$\n]{1,80}\$"),         # 行内数学
    re.compile(r"\{[#.][^}\n]*\}"),          # 属性块 {#id .class}
    re.compile(r"\\\|"),                     # Markdown 表格里的转义竖线
]

# ---- 结构前缀（保留，其后内容可译）----
_PREFIX_RE = re.compile(
    r"^(\s*(?:"
    r"#{1,6}\s+"                 # 标题
    r"|>[ \t]?"                  # 引用
    r"|[-*+]\s+(?:\[[ xX]\]\s+)?"  # 无序列表（含任务列表）
    r"|\d+[.)]\s+"               # 有序列表
    r"))(.*)$")

_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")
_TABLE_PIPE = re.compile(r"\\.|(\|)")
_REF_DEF_RE = re.compile(r"^\s*\[[^\]]+\]:\s*\S+")
_ATX_TRAIL_RE = re.compile(r"\s+#+\s*$")
_SRT_TIME_RE = re.compile(r"^\s*[\d:,.]+\s*-->\s*[\d:,.]+")


@dataclass
class Seg:
    """一个输出片段：raw 原样输出；text 需翻译。"""
    kind: str                 # "raw" | "text"
    body: str                 # raw: 原样内容；text: 待译内容（已插占位符）
    prefix: str = ""          # 结构前缀（如 "## "、"- "），原样保留
    suffix: str = ""          # 结构后缀（如表格的 " |"）
    holes: Dict[int, str] = field(default_factory=dict)   # 占位符还原表
    translation: Optional[str] = None
    # 行内片段（Markdown 表格单元格）：不许含换行，否则整张表被拆碎
    inline: bool = False

    def render(self) -> str:
        if self.kind == "raw":
            return self.body
        out = self.translation if self.translation else self.body
        tokens = {PLACEHOLDER_FMT.format(idx): value for idx, value in self.holes.items()}
        return self.prefix + _restore(out, tokens) + self.suffix


def _restore(text: str, tokens: Dict[str, str]) -> str:
    return _PLACEHOLDER.sub(lambda match: tokens.get(match[0], match[0]), text) if tokens else text


def _protect(text: str) -> Tuple[str, Dict[int, str]]:
    """把行内不可译片段换成 ⟦Fn⟧，返回 (masked, 还原表)。

    脚注 `[^1]` 因左括号后紧跟 `^`，会被链接规则整体收进左侧占位符，
    结构同样不受损。
    """
    holes: Dict[int, str] = {}
    tokens: Dict[str, str] = {}
    literal = {m[0] for m in _PLACEHOLDER.finditer(text)}
    n = 0

    def take(s: str) -> str:
        nonlocal n
        n += 1
        token = PLACEHOLDER_FMT.format(n)
        while token in literal:
            n += 1
            token = PLACEHOLDER_FMT.format(n)
        # 代码、公式等外层保护可以包住先前保护的链接符号。
        holes[n] = tokens[token] = _restore(s, tokens)
        return token

    # 1) 链接/图片：左右结构符各占一个占位符，中间显示文字保持可译
    def link_repl(m):
        open_, label, close = m.group(1), m.group(2), m.group(3)
        if label.startswith("^"):            # 脚注 [^1]：整体保护
            return take(m.group(0))
        return take(open_) + label + take(close)

    text = _LINK_RE.sub(link_repl, text)

    # 2) 其余片段整体保护
    for pat in _INLINE_PATTERNS:
        text = pat.sub(lambda m: take(m.group(0)), text)
    return text, holes


def _split_lines(text: str) -> Tuple[List[str], bool]:
    """按行切分，并剥掉"末尾换行"产生的伪空行。

    `"a\\n".split("\\n")` == `["a", ""]`，那个空串不是真实的一行——直接当行
    处理会给每个文件平白多出一个换行（往返测试即因此暴露过该 bug）。
    """
    trailing = text.endswith("\n")
    lines = text.split("\n")
    if trailing:
        lines = lines[:-1]
    return lines, trailing


def _finalize(segs: List[Seg], trailing_nl: bool) -> List[Seg]:
    """逐行渲染时每行都带了 \\n；若原文末尾本无换行则去掉最后那个。"""
    if not trailing_nl and segs:
        last = segs[-1]
        if last.kind == "raw" and last.body.endswith("\n"):
            last.body = last.body[:-1]
    return segs


def _mk_text_seg(content: str, prefix: str = "", suffix: str = "",
                 inline: bool = False, *, target_code: str = "zh",
                 source_code: str = "auto") -> Seg:
    masked, holes = _protect(content)
    if not should_translate_text(_PLACEHOLDER.sub("", masked), target_code, source_code):
        return Seg("raw", prefix + content + suffix)
    return Seg("text", masked, prefix=prefix, suffix=suffix, holes=holes,
               inline=inline)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _split_table_row(line: str) -> List[str]:
    cells = []
    start = 0
    for match in _TABLE_PIPE.finditer(line):
        if match[1]:
            cells.append(line[start:match.start()])
            start = match.end()
    return cells + [line[start:]]


def _parse_markdown(text: str, *, target_code: str = "zh",
                    source_code: str = "auto") -> List[Seg]:
    make_segment = partial(_mk_text_seg, target_code=target_code, source_code=source_code)
    lines, trailing_nl = _split_lines(text)
    segs: List[Seg] = []
    buf: List[str] = []          # 待合并的正文行
    i, n = 0, len(lines)
    fence_mark = ""

    def flush():
        if buf:
            segs.append(make_segment(" ".join(s.strip() for s in buf)))
            segs.append(Seg("raw", "\n"))
            buf.clear()

    # YAML front matter
    if lines and lines[0].strip() in ("---", "+++"):
        mark = lines[0].strip()
        for j in range(1, n):
            if lines[j].strip() == mark:
                segs.append(Seg("raw", "\n".join(lines[:j + 1]) + "\n"))
                i = j + 1
                break

    while i < n:
        line = lines[i]
        stripped = line.strip()

        fence = _FENCE_RE.match(line)
        if fence_mark or fence:
            flush()
            if not fence_mark:
                fence_mark = fence[1]
            elif fence and fence[1].startswith(fence_mark) and not fence[2].strip():
                fence_mark = ""
            segs.append(Seg("raw", line + "\n"))
            i += 1
            continue

        # 空行 / 分隔线 / 缩进代码 / 引用定义 / 表格分隔行 → 原样
        if (not stripped or _TABLE_SEP_RE.match(line) or _REF_DEF_RE.match(line)
                or re.match(r"^\s*([-*_])\s*(\1\s*){2,}$", line)
                or (line.startswith(("    ", "\t")) and not buf)):
            flush()
            segs.append(Seg("raw", line + "\n"))
            i += 1
            continue

        # 表格数据行：逐单元格翻译，竖线结构原样
        cells = _split_table_row(line) if stripped.startswith("|") else []
        if len(cells) >= 3:
            flush()
            for k, cell in enumerate(cells):
                if k:
                    segs.append(Seg("raw", "|"))
                if cell.strip():
                    lead = cell[:len(cell) - len(cell.lstrip())]
                    trail = cell[len(cell.rstrip()):]
                    segs.append(make_segment(cell.strip(), prefix=lead,
                                             suffix=trail, inline=True))
                else:
                    segs.append(Seg("raw", cell))
            segs.append(Seg("raw", "\n"))
            i += 1
            continue

        m = _PREFIX_RE.match(line)
        if m:
            flush()
            prefix, content = m.group(1), m.group(2)
            trail = ""
            t = _ATX_TRAIL_RE.search(content)   # 闭合式标题 "## 标题 ##"
            if t and prefix.lstrip().startswith("#"):
                trail, content = t.group(0), content[:t.start()]
            segs.append(make_segment(content, prefix=prefix, suffix=trail))
            segs.append(Seg("raw", "\n"))
            i += 1
            continue

        buf.append(line)          # 普通正文行，累积成段
        i += 1

    flush()
    return _finalize(segs, trailing_nl)


# ---------------------------------------------------------------------------
# 纯文本
# ---------------------------------------------------------------------------

def _parse_txt(text: str, *, target_code: str = "zh", source_code: str = "auto") -> List[Seg]:
    segs: List[Seg] = []
    buf: List[str] = []

    def flush():
        if buf:
            segs.append(_mk_text_seg(" ".join(s.strip() for s in buf),
                                     target_code=target_code, source_code=source_code))
            segs.append(Seg("raw", "\n"))
            buf.clear()

    lines, trailing_nl = _split_lines(text)
    for line in lines:
        if line.strip():
            buf.append(line)
        else:
            flush()
            segs.append(Seg("raw", line + "\n"))
    flush()
    return _finalize(segs, trailing_nl)


# ---------------------------------------------------------------------------
# SRT 字幕
# ---------------------------------------------------------------------------

def _parse_srt(text: str, *, target_code: str = "zh", source_code: str = "auto") -> List[Seg]:
    """只翻字幕文字；序号与时间轴原样保留。"""
    segs: List[Seg] = []
    buf: List[str] = []

    def flush():
        if buf:
            segs.append(_mk_text_seg(" ".join(s.strip() for s in buf),
                                     target_code=target_code, source_code=source_code))
            segs.append(Seg("raw", "\n"))
            buf.clear()

    lines, trailing_nl = _split_lines(text)
    for line in lines:
        stripped = line.strip()
        if not stripped or _SRT_TIME_RE.match(line) or stripped.isdigit():
            flush()
            segs.append(Seg("raw", line + "\n"))
        else:
            buf.append(line)
    flush()
    return _finalize(segs, trailing_nl)


PARSERS = {".md": _parse_markdown, ".markdown": _parse_markdown,
           ".txt": _parse_txt, ".srt": _parse_srt}


def _read(path: str) -> str:
    raw = Path(path).read_bytes()
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16")
    for enc in ("utf-8-sig", "gbk", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def translate_text_file(
    input_path: str,
    output_path: str,
    cfg,
    translator=None,
    glossary=None,
    mock: bool = False,
    progress: Optional[Callable[[str, float], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> dict:
    run = TranslationRun(cfg, translator=translator, glossary=glossary, mock=mock,
                         progress=progress, should_cancel=should_cancel)
    report = run.report
    ext = Path(input_path).suffix.lower()
    parser = PARSERS.get(ext, _parse_txt)

    run.check_cancel()
    report("正在解析文档…", 0.03)
    text = _read(input_path)
    # 行尾风格随源文件：解析器内部一律按 LF 走，写回时再还原成原样。不做这一步
    # 的话，CRLF 源文件（Windows 上的 .srt/.txt/.md 常态）译出来是**混合行尾**
    # ——原样输出的结构行仍是 CRLF，而经解析重组的译文行只剩 LF（那个 CR 在
    # strip() 时被吃掉了）。SRT 播放器与老编辑器对此并不宽容。
    crlf = "\r\n" in text
    if crlf:
        text = text.replace("\r\n", "\n")
    segs = parser(text, target_code=cfg.target_lang or "zh", source_code=cfg.source_lang)
    units = [s for s in segs if s.kind == "text"]
    texts = [s.body for s in units]
    report(f"共 {len(texts)} 个待译片段", 0.08)

    n_done = 0
    if texts:
        results = run.translate(texts, text_context(texts))
        bilingual = cfg.output_mode != "translated"
        for seg, tr in zip(units, results):
            if tr is None:
                continue
            if seg.inline:
                # 表格单元格：模型偶尔输出的换行与裸竖线同样会拆碎整张表
                tr = re.sub(r"(?<!\\)\|", r"\\|", re.sub(r"\s*\n\s*", " ", tr))
            # 双语：原文与译文分两行；表格单元格里换行会拆碎整张表，改用 <br>
            sep = "<br>" if seg.inline else "\n"
            seg.translation = (seg.body + sep + tr) if bilingual else tr
            n_done += 1

    else:
        report("文档中未找到可翻译的文字", 0.9)

    report("正在写回文档…", 0.95)
    out = "".join(s.render() for s in segs)
    if crlf:
        out = out.replace("\n", "\r\n")   # 还原源文件的行尾风格
    run.check_cancel()
    with atomic_output(output_path) as _out:
        Path(_out.tmp).write_text(out, encoding="utf-8", newline="")
        run.check_cancel()
    report("完成", 1.0)
    return {"pages": 0, "blocks": n_done, "output": _out.path,
            "mode": cfg.output_mode,
            "backend": ext.lstrip(".") or "text"}
