"""Track C · Markdown parser & lossless writeback (`markdown-it-py`, CommonMark + GFM tables).

Guards EVERY item of v1 lesson #27:
- Protects BOTH sides of links `[label](url)` and images `![alt](url)` via `InlineSpan`
  so the LLM never sees bare `[` or `](url)` and can never corrupt link/image brackets.
- Supports 3+, 4+, 5+ backtick/tilde nested code fences (e.g. 4-backtick enclosing 3-backtick),
  YAML frontmatter, inline multi-backtick code, and `$...$` / `$$...$$` math untouched.
- Uses CommonMark-compliant `markdown-it-py` so 4-space indented nested list items and
  continuations are NEVER misclassified as indented code blocks.
- GFM pipe table cells: translates per cell, sanitizes newlines -> space and unescaped `|`
  -> `\\|`, and joins source + translation with `<br>` in bilingual mode.
- Preserves exact byte-level BOM and CRLF vs LF line endings (#27) with atomic writes (#33).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from markdown_it import MarkdownIt

from app.ir.enums import AnchorKind, BlockType, SpanKind, TrackType
from app.ir.models import (
    BlockNode,
    DocumentIR,
    DocumentMetadata,
    InlineSpan,
    SectionNode,
    SourceAnchor,
    TableCell,
    TableGrid,
    TextStyle,
)
from app.languages import detect_language, should_translate_text

from .common import (
    FormatMode,
    TextEncodingInfo,
    atomic_write_bytes,
    detect_encoding_and_eol,
    encode_preserving_encoding_and_eol,
    sha256_bytes,
)

_ATX_HEADING_PREFIX_RE = re.compile(
    r"^(?P<prefix>\s{0,3}#{1,6}[ \t]+)(?P<content>.*?)(?P<suffix>[ \t]+#+[ \t]*)?$"
)
_LIST_LINE_PREFIX_RE = re.compile(
    r"^(?P<prefix>[ \t]*(?:>[ \t]*)*(?:[-*+]|\d{1,9}[.)])[ \t]+)(?P<content>.*)$"
)
_BLOCKQUOTE_PREFIX_RE = re.compile(r"^(?P<prefix>(?:[ \t]*>[ \t]?)+)(?P<content>.*)$")
_INDENT_PREFIX_RE = re.compile(r"^(?P<prefix>[ \t]+)(?P<content>.*)$")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")


@dataclass
class _MdLineBlockBinding:
    block_id: str
    kind: str  # "heading" | "paragraph" | "list_item" | "quote" | "table_cell"
    start_line: int  # 0-based inclusive
    end_line: int  # 0-based exclusive
    prefix: str = ""
    continuation_prefix: str = ""
    suffix: str = ""
    # For table_cell:
    table_row_line: int | None = None
    table_col_idx: int | None = None


@dataclass
class _MdTableInfo:
    start_line: int
    end_line: int
    header_line: int
    sep_line: int
    data_lines: list[int]
    cell_block_ids: dict[tuple[int, int], str]  # (line_idx, col_idx) -> block_id


@dataclass
class ParsedMarkdownDocument:
    """Canonical `DocumentIR` plus raw LF-normalized lines, encoding/EOL info, and bindings."""

    source_path: Path | None
    raw_lines: list[str]
    trailing_newline: bool
    encoding_info: TextEncodingInfo
    doc: DocumentIR
    bindings: dict[str, _MdLineBlockBinding] = field(default_factory=dict)
    tables: list[_MdTableInfo] = field(default_factory=list)


def _split_gfm_table_row(line: str) -> tuple[str, list[str], bool, bool]:
    """Split a GFM pipe table row respecting escaped `\\|` and inline code spans."""
    leading_ws_m = re.match(r"^([ \t]*)", line)
    indent = leading_ws_m.group(1) if leading_ws_m else ""
    body = line[len(indent) :].rstrip()
    has_lead_pipe = body.startswith("|")
    has_trail_pipe = body.endswith("|") and not body.endswith("\\|")
    inner = body
    if has_lead_pipe:
        inner = inner[1:]
    if has_trail_pipe and inner:
        inner = inner[:-1]

    cells: list[str] = []
    cur: list[str] = []
    in_code_ticks = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "`":
            j = i
            while j < n and inner[j] == "`":
                j += 1
            run_len = j - i
            if in_code_ticks == 0:
                in_code_ticks = run_len
            elif in_code_ticks == run_len:
                in_code_ticks = 0
            cur.append(inner[i:j])
            i = j
            continue
        if ch == "\\" and i + 1 < n and inner[i + 1] == "|":
            cur.append("\\|")
            i += 2
            continue
        if ch == "|" and in_code_ticks == 0:
            cells.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    cells.append("".join(cur).strip())
    return indent, cells, has_lead_pipe, has_trail_pipe


def _sanitize_md_table_cell(text: str) -> str:
    """Sanitize LLM cell output so newlines & unescaped pipes never corrupt GFM tables (#27)."""
    single_line = re.sub(r"[\r\n]+", " ", text).strip()
    # Escape any unescaped `|` outside backtick code spans
    parts: list[str] = []
    pos = 0
    for m in re.finditer(r"(`+)(?!`).*?(?<!`)\1(?!`)", single_line):
        before = single_line[pos : m.start()]
        parts.append(_UNESCAPED_PIPE_RE.sub(r"\\|", before))
        parts.append(m.group(0))
        pos = m.end()
    parts.append(_UNESCAPED_PIPE_RE.sub(r"\\|", single_line[pos:]))
    return "".join(parts)


def _scan_balanced_parens(text: str, open_idx: int) -> int:
    """Given `text[open_idx] == '('`, return matching `')'` supporting nested parens, or -1."""
    n = len(text)
    if open_idx >= n or text[open_idx] != "(":
        return -1
    depth = 0
    i = open_idx
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "\n":
            return -1
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _scan_bracket_label(text: str, open_idx: int) -> int:
    """Given `text[open_idx] == '['`, return index of matching `']'` on same line, or -1."""
    n = len(text)
    if open_idx >= n or text[open_idx] != "[":
        return -1
    depth = 0
    i = open_idx
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "\n":
            return -1
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _parse_inline_markdown_spans(text: str, *, block_id: str) -> list[InlineSpan]:
    """Parse inline Markdown into rich `InlineSpan`s protecting BOTH sides of links/images (#27).

    Supports:
    - Multi-backtick code spans, `$...$` inline math,
    - Inline links `[label](url)` & images `![alt](url)` with balanced parentheses in URLs,
    - Reference-style links `[label][ref]` / `[label][]` & images `![alt][ref]`,
    - Bold (`**...**`), italic (`*...*`), strikethrough (`~~...~~`).
    """
    spans: list[InlineSpan] = []
    seq = 0
    buf: list[str] = []

    def _next_sid() -> str:
        nonlocal seq
        sid = f"{block_id}_s{seq}"
        seq += 1
        return sid

    def _flush_plain() -> None:
        if buf:
            piece = "".join(buf)
            buf.clear()
            if spans and spans[-1].kind == SpanKind.TEXT and spans[-1].style == TextStyle():
                spans[-1].text += piece
            else:
                spans.append(InlineSpan(span_id=_next_sid(), kind=SpanKind.TEXT, text=piece))

    n = len(text)
    i = 0
    while i < n:
        ch = text[i]

        # Backslash escape: keep verbatim in plain text
        if ch == "\\" and i + 1 < n:
            buf.append(text[i : i + 2])
            i += 2
            continue

        # 1. Backtick code span (1+ backticks matched symmetrically, skipping unequal runs)
        if ch == "`":
            j = i
            while j < n and text[j] == "`":
                j += 1
            ticks = text[i:j]
            tlen = len(ticks)
            close = -1
            search_pos = j
            while search_pos < n:
                cand = text.find(ticks, search_pos)
                if cand == -1:
                    break
                before_ok = cand == j or text[cand - 1] != "`"
                after_ok = (cand + tlen == n) or text[cand + tlen] != "`"
                if before_ok and after_ok:
                    close = cand
                    break
                # Skip past the whole mismatched backtick run
                k = cand
                while k < n and text[k] == "`":
                    k += 1
                search_pos = k
            if close != -1:
                _flush_plain()
                raw_code = text[i : close + tlen]
                spans.append(
                    InlineSpan(
                        span_id=_next_sid(),
                        kind=SpanKind.LATEX_COMMAND,
                        text="",
                        raw_source=raw_code,
                        style=TextStyle(monospace=True),
                        translatable=False,
                    )
                )
                i = close + tlen
                continue

        # 2a. Inline double-dollar math `$$...$$` on a prose line (e.g. `$$E = mc^2$$ is ...`)
        if ch == "$" and i + 1 < n and text[i + 1] == "$":
            close_dd = text.find("$$", i + 2)
            if close_dd != -1 and "\n" not in text[i + 2 : close_dd] and close_dd > i + 2:
                _flush_plain()
                spans.append(
                    InlineSpan(
                        span_id=_next_sid(),
                        kind=SpanKind.INLINE_MATH,
                        text="",
                        raw_source=text[i : close_dd + 2],
                        translatable=False,
                    )
                )
                i = close_dd + 2
                continue

        # 2b. Inline math `$...$` (Pandoc/GFM rules: never match currency like `$50 ... $100`)
        if ch == "$" and (i + 1 < n and text[i + 1] not in {"$", " ", "\t", "\n"}):
            j = i + 1
            close = -1
            while j < n and text[j] != "\n":
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "$":
                    if (
                        j > i + 1
                        and text[j - 1] not in {" ", "\t"}
                        and (j + 1 >= n or not text[j + 1].isdigit())
                    ):
                        close = j
                    # Always stop at the first unescaped `$` so currency (`$50 ... $100`)
                    # can NEVER scan across another `$` and swallow prose into math!
                    break
                j += 1
            if close != -1:
                _flush_plain()
                raw_math = text[i : close + 1]
                spans.append(
                    InlineSpan(
                        span_id=_next_sid(),
                        kind=SpanKind.INLINE_MATH,
                        text="",
                        raw_source=raw_math,
                        translatable=False,
                    )
                )
                i = close + 1
                continue

        # 3. Image `![alt](dest)` or `![alt][ref]` (protect BOTH sides atomically!)
        if ch == "!" and i + 1 < n and text[i + 1] == "[":
            rb = _scan_bracket_label(text, i + 1)
            if rb != -1 and rb + 1 < n:
                if text[rb + 1] == "(":
                    rp = _scan_balanced_parens(text, rb + 1)
                    if rp != -1:
                        _flush_plain()
                        spans.append(
                            InlineSpan(
                                span_id=_next_sid(),
                                kind=SpanKind.LATEX_COMMAND,
                                text="",
                                raw_source=text[i : rp + 1],
                                translatable=False,
                            )
                        )
                        i = rp + 1
                        continue
                elif text[rb + 1] == "[":
                    rb2 = _scan_bracket_label(text, rb + 1)
                    if rb2 != -1:
                        _flush_plain()
                        spans.append(
                            InlineSpan(
                                span_id=_next_sid(),
                                kind=SpanKind.LATEX_COMMAND,
                                text="",
                                raw_source=text[i : rb2 + 1],
                                translatable=False,
                            )
                        )
                        i = rb2 + 1
                        continue

        # 4. Link `[label](dest)` or reference-style `[label][ref]` (#27)
        if ch == "[":
            rb = _scan_bracket_label(text, i)
            if rb != -1 and rb > i + 1 and rb + 1 < n:
                label = text[i + 1 : rb]
                if text[rb + 1] == "(":
                    rp = _scan_balanced_parens(text, rb + 1)
                    if rp != -1:
                        dest = text[rb + 2 : rp]
                        _flush_plain()
                        spans.append(
                            InlineSpan(
                                span_id=_next_sid(),
                                kind=SpanKind.LINK,
                                text=label,
                                href=dest,
                                raw_source=text[i : rp + 1],
                            )
                        )
                        i = rp + 1
                        continue
                elif text[rb + 1] == "[":
                    rb2 = _scan_bracket_label(text, rb + 1)
                    if rb2 != -1:
                        ref_id = text[rb + 2 : rb2]
                        _flush_plain()
                        spans.append(
                            InlineSpan(
                                span_id=_next_sid(),
                                kind=SpanKind.LINK,
                                text=label,
                                target_dest=ref_id,
                                raw_source=text[i : rb2 + 1],
                            )
                        )
                        i = rb2 + 1
                        continue

        # 5a. Bold + Italic `***...***`
        if ch == "*" and i + 2 < n and text[i + 1] == "*" and text[i + 2] == "*":
            end_bi = text.find("***", i + 3)
            if end_bi != -1 and "\n" not in text[i + 3 : end_bi] and end_bi > i + 3:
                body = text[i + 3 : end_bi]
                if not body.startswith(" ") and not body.endswith(" "):
                    _flush_plain()
                    spans.append(
                        InlineSpan(
                            span_id=_next_sid(),
                            kind=SpanKind.TEXT,
                            text=body,
                            style=TextStyle(bold=True, italic=True),
                        )
                    )
                    i = end_bi + 3
                    continue

        # 5b. Bold `**...**`
        if ch == "*" and i + 1 < n and text[i + 1] == "*":
            end_b = text.find("**", i + 2)
            if end_b != -1 and "\n" not in text[i + 2 : end_b] and end_b > i + 2:
                body = text[i + 2 : end_b]
                if not body.startswith(" ") and not body.endswith(" "):
                    _flush_plain()
                    spans.append(
                        InlineSpan(
                            span_id=_next_sid(),
                            kind=SpanKind.TEXT,
                            text=body,
                            style=TextStyle(bold=True),
                        )
                    )
                    i = end_b + 2
                    continue

        # 6. Strikethrough `~~...~~`
        if ch == "~" and i + 1 < n and text[i + 1] == "~":
            end_s = text.find("~~", i + 2)
            if end_s != -1 and "\n" not in text[i + 2 : end_s] and end_s > i + 2:
                body = text[i + 2 : end_s]
                _flush_plain()
                spans.append(
                    InlineSpan(
                        span_id=_next_sid(),
                        kind=SpanKind.TEXT,
                        text=body,
                        style=TextStyle(strikethrough=True),
                    )
                )
                i = end_s + 2
                continue

        # 7. Italic `*...*`
        if ch == "*" and (i + 1 < n and text[i + 1] not in {"*", " "}):
            end_i = text.find("*", i + 1)
            if end_i != -1 and "\n" not in text[i + 1 : end_i] and end_i > i + 1:
                body = text[i + 1 : end_i]
                if not body.endswith(" "):
                    _flush_plain()
                    spans.append(
                        InlineSpan(
                            span_id=_next_sid(),
                            kind=SpanKind.TEXT,
                            text=body,
                            style=TextStyle(italic=True),
                        )
                    )
                    i = end_i + 1
                    continue

        buf.append(ch)
        i += 1

    _flush_plain()
    return spans


def _spans_to_markdown(spans: list[InlineSpan]) -> str:
    """Reconstruct valid Markdown inline syntax from translated `InlineSpan`s (#27)."""
    parts: list[str] = []
    for sp in spans:
        if sp.kind in {SpanKind.INLINE_MATH, SpanKind.LATEX_COMMAND}:
            parts.append(sp.raw_source if sp.raw_source is not None else sp.text)
        elif sp.kind == SpanKind.LINK:
            label = sp.text or ""
            # Both `[` and `](dest)` or `][ref]` are always emitted symmetrically (#27)!
            if sp.target_dest is not None and not sp.href:
                link_md = f"[{label}][{sp.target_dest}]"
            else:
                dest = sp.href or ""
                link_md = f"[{label}]({dest})"
            if sp.style.bold and sp.style.italic:
                link_md = f"***{link_md}***"
            elif sp.style.bold:
                link_md = f"**{link_md}**"
            elif sp.style.italic:
                link_md = f"*{link_md}*"
            parts.append(link_md)
        else:
            txt = sp.text or ""
            if not txt:
                continue
            if sp.style.bold and sp.style.italic:
                parts.append(f"***{txt}***")
            elif sp.style.bold:
                parts.append(f"**{txt}**")
            elif sp.style.italic:
                parts.append(f"*{txt}*")
            elif sp.style.strikethrough:
                parts.append(f"~~{txt}~~")
            elif sp.style.monospace:
                parts.append(f"`{txt}`")
            else:
                parts.append(txt)
    return "".join(parts)


def _detect_yaml_frontmatter_end(lines: list[str]) -> int:
    """Return 0-based exclusive end line of YAML frontmatter if present at line 0, else 0."""
    if len(lines) < 3 or lines[0].strip() != "---":
        return 0
    for idx in range(1, min(len(lines), 200)):
        if lines[idx].strip() in {"---", "..."}:
            return idx + 1
    return 0


def _detect_display_math_ranges(lines: list[str], start_at: int) -> list[tuple[int, int]]:
    """Find `$$ ... $$` display math blocks outside fenced code blocks."""
    ranges: list[tuple[int, int]] = []
    i = start_at
    n = len(lines)
    in_fence_char: str | None = None
    in_fence_len = 0

    while i < n:
        # Strip optional leading blockquote markers (`> `) before fence / display-math checks;
        # CommonMark only opens fences with <= 3 leading spaces (never inside 4-space code blocks!)
        bm_strip = _BLOCKQUOTE_PREFIX_RE.match(lines[i])
        after_bq = bm_strip.group("content") if bm_strip else lines[i]
        lead_spaces = len(after_bq) - len(after_bq.lstrip(" "))
        stripped = after_bq.lstrip()
        # Track arbitrary-length code fences (3+, 4+, 5+ backticks/tildes, #27)
        fm = re.match(r"^(`{3,}|~{3,})", stripped) if lead_spaces <= 3 else None
        if fm:
            ch = fm.group(1)[0]
            flen = len(fm.group(1))
            if in_fence_char is None:
                in_fence_char = ch
                in_fence_len = flen
                i += 1
                continue
            if ch == in_fence_char and flen >= in_fence_len and stripped[flen:].strip() == "":
                in_fence_char = None
                in_fence_len = 0
                i += 1
                continue
        if in_fence_char is not None:
            i += 1
            continue

        if stripped.startswith("$$"):
            if len(stripped) >= 4 and stripped.endswith("$$") and stripped.count("$$") >= 2:
                ranges.append((i, i + 1))
                i += 1
                continue
            # If a closing `$$` appears later on the SAME line (e.g. `$$E = mc^2$$ is ...`),
            # it is inline math inside a prose line — NEVER swallow subsequent paragraphs!
            if stripped.find("$$", 2) != -1:
                i += 1
                continue
            j = i + 1
            while j < n:
                bm_j = _BLOCKQUOTE_PREFIX_RE.match(lines[j])
                s_j = (bm_j.group("content") if bm_j else lines[j]).lstrip()
                if s_j.startswith("$$"):
                    break
                j += 1
            if j < n:
                ranges.append((i, j + 1))
                i = j + 1
                continue
        i += 1
    return ranges


def _extract_block_prefix_and_body(
    lines: list[str],
    start: int,
    end: int,
    *,
    in_heading: bool,
    in_list_item: bool,
    in_blockquote: bool,
) -> tuple[str, str, str, str]:
    """Return `(first_prefix, cont_prefix, suffix, logical_body_text)` for `lines[start:end]`."""
    slice_lines = lines[start:end]
    if not slice_lines:
        return "", "", "", ""

    first = slice_lines[0]
    if in_heading:
        bq_pre = ""
        inner_first = first
        if in_blockquote:
            bm_h = _BLOCKQUOTE_PREFIX_RE.match(first)
            if bm_h:
                bq_pre = bm_h.group("prefix")
                inner_first = bm_h.group("content")
        hm = _ATX_HEADING_PREFIX_RE.match(inner_first)
        if hm:
            return (
                bq_pre + hm.group("prefix"),
                bq_pre,
                hm.group("suffix") or "",
                hm.group("content").strip(),
            )
        # Setext heading (line + `===`/`---` underline)
        last_inner = slice_lines[-1]
        if in_blockquote:
            bm_last = _BLOCKQUOTE_PREFIX_RE.match(last_inner)
            if bm_last:
                last_inner = bm_last.group("content")
        if len(slice_lines) >= 2 and re.match(r"^\s{0,3}(?:=+|-+)\s*$", last_inner):
            body_parts: list[str] = []
            for ln in slice_lines[:-1]:
                if in_blockquote:
                    bm_s = _BLOCKQUOTE_PREFIX_RE.match(ln)
                    body_parts.append(bm_s.group("content").strip() if bm_s else ln.strip())
                else:
                    body_parts.append(ln.strip())
            body = " ".join(p for p in body_parts if p)
            return bq_pre, bq_pre, "\n" + slice_lines[-1], body
        return bq_pre, bq_pre, "", inner_first.strip()

    first_prefix = ""
    cont_prefix = ""
    cleaned_lines: list[str] = []

    if in_list_item:
        lm = _LIST_LINE_PREFIX_RE.match(first)
        if lm:
            first_prefix = lm.group("prefix")
            # Preserve any leading blockquote `> ` prefix on list items inside blockquotes!
            bq_m = _BLOCKQUOTE_PREFIX_RE.match(first_prefix)
            if bq_m:
                bq_part = bq_m.group("prefix")
                rem_len = len(first_prefix) - len(bq_part)
                cont_prefix = bq_part + (" " * rem_len)
            else:
                cont_prefix = " " * len(first_prefix)
            cleaned_lines.append(lm.group("content").strip())
        else:
            # Continuation paragraph inside a list item (e.g. 4-space indented paragraph, #27!)
            im = _INDENT_PREFIX_RE.match(first)
            first_prefix = im.group("prefix") if im else ""
            cont_prefix = first_prefix
            cleaned_lines.append(im.group("content").strip() if im else first.strip())
        for ln in slice_lines[1:]:
            if in_blockquote:
                bm = _BLOCKQUOTE_PREFIX_RE.match(ln)
                cleaned_lines.append(bm.group("content").strip() if bm else ln.strip())
            else:
                cleaned_lines.append(ln.strip())
    elif in_blockquote:
        bm0 = _BLOCKQUOTE_PREFIX_RE.match(first)
        first_prefix = bm0.group("prefix") if bm0 else "> "
        cont_prefix = first_prefix
        for ln in slice_lines:
            bm = _BLOCKQUOTE_PREFIX_RE.match(ln)
            cleaned_lines.append(bm.group("content").strip() if bm else ln.strip())
    else:
        im0 = _INDENT_PREFIX_RE.match(first)
        first_prefix = im0.group("prefix") if im0 else ""
        cont_prefix = first_prefix
        for ln in slice_lines:
            cleaned_lines.append(ln.strip())

    body_text = " ".join(c for c in cleaned_lines if c)
    return first_prefix, cont_prefix, "", body_text


def parse_markdown_string_to_ir(
    raw_text: str,
    *,
    encoding_info: TextEncodingInfo | None = None,
    source_path: Path | None = None,
    source_lang: str = "auto",
    target_lang: str = "zh",
) -> ParsedMarkdownDocument:
    """Parse Markdown into Canonical `DocumentIR` using CommonMark `markdown-it-py` + GFM tables."""
    enc_info = encoding_info or TextEncodingInfo(encoding="utf-8", bom=b"", eol="\n")
    trailing_nl = raw_text.endswith("\n")
    lines = raw_text.splitlines()

    fm_end = _detect_yaml_frontmatter_end(lines)
    math_ranges = _detect_display_math_ranges(lines, fm_end)

    def _in_protected_range(s: int, e: int) -> bool:
        if s < fm_end:
            return True
        return any(s < me and e > ms for ms, me in math_ranges)

    # Parse body after YAML frontmatter with CommonMark + GFM table extension (#27)
    # Blank out frontmatter lines so token line numbers still match 0-based `lines` indices exactly!
    parse_lines = [""] * fm_end + lines[fm_end:]
    md_parser = MarkdownIt("commonmark").enable("table")
    tokens = md_parser.parse("\n".join(parse_lines))

    blocks: list[BlockNode] = []
    bindings: dict[str, _MdLineBlockBinding] = {}
    tables_info: list[_MdTableInfo] = []
    sections: list[SectionNode] = []
    sec_stack: list[SectionNode] = []
    seq = 0
    sec_seq = 0
    doc_title: str | None = None

    def _next_bid(prefix: str) -> str:
        nonlocal seq
        bid = f"md_{prefix}{seq}"
        seq += 1
        return bid

    # Walk markdown-it token stream tracking container nesting (blockquote, list_item, table)
    list_depth = 0
    quote_depth = 0
    i = 0
    n_toks = len(tokens)

    while i < n_toks:
        tok = tokens[i]
        ttype = tok.type

        if ttype == "blockquote_open":
            quote_depth += 1
            i += 1
            continue
        if ttype == "blockquote_close":
            quote_depth = max(0, quote_depth - 1)
            i += 1
            continue
        if ttype == "list_item_open":
            list_depth += 1
            i += 1
            continue
        if ttype == "list_item_close":
            list_depth = max(0, list_depth - 1)
            i += 1
            continue

        # Fenced code blocks (any fence length >= 3) & indented code blocks: skip untouched!
        if ttype in {"fence", "code_block", "html_block", "hr"}:
            i += 1
            continue

        # GFM Table (#27)
        if ttype == "table_open" and tok.map is not None:
            t_start, t_end = tok.map
            # Advance to matching table_close
            j = i + 1
            while j < n_toks and tokens[j].type != "table_close":
                j += 1
            if _in_protected_range(t_start, t_end) or (t_end - t_start) < 2:
                i = j + 1
                continue

            header_ln = t_start
            sep_ln = t_start + 1
            data_lns = [ln_i for ln_i in range(t_start + 2, t_end) if lines[ln_i].strip()]
            row_lns = [header_ln, *data_lns]

            parsed_rows = [_split_gfm_table_row(lines[ln_i])[1] for ln_i in row_lns]
            n_cols = max((len(r) for r in parsed_rows), default=0)
            if n_cols >= 1:
                cells: list[TableCell] = []
                cell_bid_map: dict[tuple[int, int], str] = {}
                for r_i, (ln_idx, row_cells) in enumerate(zip(row_lns, parsed_rows, strict=True)):
                    for c_i in range(n_cols):
                        cell_txt = row_cells[c_i] if c_i < len(row_cells) else ""
                        if not cell_txt:
                            continue
                        cbid = _next_bid("tc")
                        cspans = _parse_inline_markdown_spans(cell_txt, block_id=cbid)
                        cplain = "".join(s.text for s in cspans).strip()
                        c_tr = bool(cplain) and should_translate_text(
                            cplain, source_lang=source_lang, target_lang=target_lang
                        )
                        cblk = BlockNode(
                            block_id=cbid,
                            block_type=BlockType.PARAGRAPH,
                            spans=cspans,
                            translatable=c_tr,
                            non_translatable_reason=None if c_tr else "non_translatable",
                            anchors=[
                                SourceAnchor(
                                    kind=AnchorKind.DOM_PATH,
                                    order=0,
                                    xpath_or_selector=f"md/table[{t_start}]/r{r_i}/c{c_i}",
                                )
                            ],
                            metadata={"in_table": True, "is_table_header": r_i == 0},
                        )
                        bindings[cbid] = _MdLineBlockBinding(
                            block_id=cbid,
                            kind="table_cell",
                            start_line=ln_idx,
                            end_line=ln_idx + 1,
                            table_row_line=ln_idx,
                            table_col_idx=c_i,
                        )
                        cell_bid_map[(ln_idx, c_i)] = cbid
                        cells.append(
                            TableCell(
                                row=r_i,
                                col=c_i,
                                is_header=(r_i == 0),
                                blocks=[cblk],
                            )
                        )
                tbid = _next_bid("tbl")
                tbl_blk = BlockNode(
                    block_id=tbid,
                    block_type=BlockType.TABLE,
                    reading_order=len(blocks),
                    table=TableGrid(num_rows=len(row_lns), num_cols=n_cols, cells=cells),
                    translatable=False,
                    non_translatable_reason="table_container_cells_translated",
                    anchors=[
                        SourceAnchor(
                            kind=AnchorKind.DOM_PATH,
                            order=0,
                            xpath_or_selector=f"md/table[{t_start}:{t_end}]",
                        )
                    ],
                )
                blocks.append(tbl_blk)
                tables_info.append(
                    _MdTableInfo(
                        start_line=t_start,
                        end_line=t_end,
                        header_line=header_ln,
                        sep_line=sep_ln,
                        data_lines=data_lns,
                        cell_block_ids=cell_bid_map,
                    )
                )
            i = j + 1
            continue

        # Headings & Paragraphs (including 4-space nested lists & blockquotes!)
        if ttype in {"heading_open", "paragraph_open"} and tok.map is not None:
            s_ln, e_ln = tok.map
            # Find the inline child token
            inline_tok = (
                tokens[i + 1] if (i + 1 < n_toks and tokens[i + 1].type == "inline") else None
            )
            if inline_tok is None or _in_protected_range(s_ln, e_ln):
                i += 1
                continue

            is_heading = ttype == "heading_open"
            is_list = list_depth > 0 and not is_heading
            is_quote = quote_depth > 0 and not is_heading

            # Clamp e_ln so a tight list paragraph doesn't swallow a following nested list line!
            actual_e_ln = e_ln
            if is_list and (e_ln - s_ln) > 1:
                for k_ln in range(s_ln + 1, e_ln):
                    if _LIST_LINE_PREFIX_RE.match(lines[k_ln]):
                        actual_e_ln = k_ln
                        break

            first_pre, cont_pre, suf, body = _extract_block_prefix_and_body(
                lines,
                s_ln,
                actual_e_ln,
                in_heading=is_heading,
                in_list_item=is_list,
                in_blockquote=(quote_depth > 0),
            )
            if not body.strip():
                i += 2
                continue

            bid = _next_bid("h" if is_heading else "p")
            spans = _parse_inline_markdown_spans(body, block_id=bid)
            plain = "".join(s.text for s in spans).strip()
            if not plain:
                i += 2
                continue

            if is_heading:
                lvl = (
                    int(tok.tag[1])
                    if (tok.tag and len(tok.tag) == 2 and tok.tag[1].isdigit())
                    else 1
                )
                btype = BlockType.TITLE if (lvl == 1 and doc_title is None) else BlockType.HEADING
                h_lvl: int | None = lvl
                if btype == BlockType.TITLE:
                    doc_title = plain
                bkind = "heading"
            elif is_list:
                btype, h_lvl, bkind = BlockType.LIST_ITEM, None, "list_item"
            elif is_quote:
                btype, h_lvl, bkind = BlockType.QUOTE, None, "quote"
            else:
                btype, h_lvl, bkind = BlockType.PARAGRAPH, None, "paragraph"

            translatable = should_translate_text(
                plain, source_lang=source_lang, target_lang=target_lang
            )
            blk = BlockNode(
                block_id=bid,
                block_type=btype,
                reading_order=len(blocks),
                heading_level=h_lvl,
                spans=spans,
                translatable=translatable,
                non_translatable_reason=None if translatable else "non_translatable",
                anchors=[
                    SourceAnchor(
                        kind=AnchorKind.DOM_PATH,
                        order=0,
                        xpath_or_selector=f"md/{bkind}[{s_ln}:{actual_e_ln}]",
                    )
                ],
            )
            blocks.append(blk)
            bindings[bid] = _MdLineBlockBinding(
                block_id=bid,
                kind=bkind,
                start_line=s_ln,
                end_line=actual_e_ln,
                prefix=first_pre,
                continuation_prefix=cont_pre,
                suffix=suf,
            )

            if btype in {BlockType.HEADING, BlockType.TITLE}:
                lvl_s = h_lvl or 1
                while sec_stack and sec_stack[-1].level >= lvl_s:
                    sec_stack.pop()
                parent = sec_stack[-1] if sec_stack else None
                sid = f"sec_{sec_seq}"
                sec_seq += 1
                sec = SectionNode(
                    section_id=sid,
                    title=plain,
                    level=lvl_s,
                    parent_id=parent.section_id if parent else None,
                )
                if parent is not None:
                    parent.child_ids.append(sid)
                sections.append(sec)
                sec_stack.append(sec)
            if sec_stack:
                blk.section_id = sec_stack[-1].section_id
                sec_stack[-1].block_ids.append(bid)

            i += 2
            continue

        i += 1

    eff_src = source_lang
    if eff_src == "auto":
        sample = "\n".join(b.plain_text() for b in blocks[:20] if b.translatable)
        eff_src = detect_language(sample)

    sha = sha256_bytes(raw_text.encode("utf-8"))
    doc_ir = DocumentIR(
        doc_id=f"md_{sha[:16]}",
        metadata=DocumentMetadata(
            title=doc_title or (source_path.stem if source_path else "document"),
            source_lang=eff_src,
            target_lang=target_lang,
            track=TrackType.MARKDOWN,
            source_path=str(source_path) if source_path else None,
            source_sha256=sha,
        ),
        sections=sections,
        blocks=blocks,
    )
    return ParsedMarkdownDocument(
        source_path=source_path,
        raw_lines=lines,
        trailing_newline=trailing_nl,
        encoding_info=enc_info,
        doc=doc_ir,
        bindings=bindings,
        tables=tables_info,
    )


def parse_markdown_to_ir(
    md_path: str | Path,
    *,
    source_lang: str = "auto",
    target_lang: str = "zh",
) -> ParsedMarkdownDocument:
    """Load and parse a Markdown file preserving exact BOM & CRLF/LF (#27)."""
    path = Path(md_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {path}")
    text, enc_info = detect_encoding_and_eol(path.read_bytes())
    return parse_markdown_string_to_ir(
        text,
        encoding_info=enc_info,
        source_path=path,
        source_lang=source_lang,
        target_lang=target_lang,
    )


def render_markdown_string_from_ir(
    parsed: ParsedMarkdownDocument,
    *,
    mode: FormatMode = "translated",
) -> str:
    """Reconstruct Markdown string in `translated` or `bilingual` mode (#27)."""
    block_by_id = {b.block_id: b for b in parsed.doc.iter_all_blocks()}

    # Build replacement map keyed by start_line -> (end_line, replacement_lines)
    replacements: dict[int, tuple[int, list[str]]] = {}

    # 1. Non-table line blocks
    for bid, bnd in parsed.bindings.items():
        if bnd.kind == "table_cell":
            continue
        blk = block_by_id.get(bid)
        if blk is None or not blk.translatable or blk.translated_spans is None:
            continue
        tr_md = _spans_to_markdown(blk.translated_spans).strip()
        if not tr_md:
            continue
        orig_slice = parsed.raw_lines[bnd.start_line : bnd.end_line]

        if bnd.kind == "heading":
            if bnd.suffix.startswith("\n"):
                # Setext heading
                tr_lines = [tr_md, bnd.suffix.lstrip("\n")]
            else:
                tr_lines = [f"{bnd.prefix}{tr_md}{bnd.suffix}"]
            if mode == "bilingual":
                # Keep original heading + translated sub-line or joined cleanly
                if bnd.suffix.startswith("\n"):
                    repl = [*orig_slice, "", tr_md]
                else:
                    repl = [*orig_slice, f"{bnd.prefix}{tr_md}{bnd.suffix}"]
            else:
                repl = tr_lines
            replacements[bnd.start_line] = (bnd.end_line, repl)

        elif bnd.kind == "list_item":
            tr_line = f"{bnd.prefix}{tr_md}"
            if mode == "bilingual":
                # Keep original list item line(s), append indented continuation (no dup bullet)
                repl = [*orig_slice, f"{bnd.continuation_prefix}{tr_md}"]
            else:
                repl = [tr_line]
            replacements[bnd.start_line] = (bnd.end_line, repl)

        elif bnd.kind == "quote":
            tr_line = f"{bnd.prefix}{tr_md}"
            repl = [*orig_slice, f"{bnd.prefix}", tr_line] if mode == "bilingual" else [tr_line]
            replacements[bnd.start_line] = (bnd.end_line, repl)

        else:
            tr_line = f"{bnd.prefix}{tr_md}"
            repl = [*orig_slice, "", tr_line] if mode == "bilingual" else [tr_line]
            replacements[bnd.start_line] = (bnd.end_line, repl)

    # 2. GFM tables (cell-by-cell sanitization & `<br>` bilingual join, #27!)
    for tbl in parsed.tables:
        for ln_idx in [tbl.header_line, *tbl.data_lines]:
            indent, orig_cells, lead_p, trail_p = _split_gfm_table_row(parsed.raw_lines[ln_idx])
            new_cells: list[str] = []
            for c_i, orig_cell in enumerate(orig_cells):
                cbid = tbl.cell_block_ids.get((ln_idx, c_i))
                blk = block_by_id.get(cbid) if cbid else None
                if blk is not None and blk.translatable and blk.translated_spans is not None:
                    tr_cell = _sanitize_md_table_cell(_spans_to_markdown(blk.translated_spans))
                    if tr_cell:
                        if mode == "bilingual":
                            src_clean = _sanitize_md_table_cell(orig_cell)
                            new_cells.append(f"{src_clean}<br>{tr_cell}")
                        else:
                            new_cells.append(tr_cell)
                        continue
                new_cells.append(orig_cell)
            body = " | ".join(new_cells)
            rebuilt = f"{indent}{'| ' if lead_p else ''}{body}{' |' if trail_p else ''}"
            replacements[ln_idx] = (ln_idx + 1, [rebuilt])

    # Assemble output lines in order
    out_lines: list[str] = []
    idx = 0
    total = len(parsed.raw_lines)
    while idx < total:
        if idx in replacements:
            end_ln, repl = replacements[idx]
            out_lines.extend(repl)
            idx = max(idx + 1, end_ln)
        else:
            out_lines.append(parsed.raw_lines[idx])
            idx += 1

    joined = "\n".join(out_lines)
    if parsed.trailing_newline:
        joined += "\n"
    return joined


def write_markdown_from_ir(
    parsed: ParsedMarkdownDocument,
    output_path: str | Path,
    *,
    mode: FormatMode = "translated",
) -> Path:
    """Persist Markdown atomically preserving exact BOM & CRLF/LF (#27, #33)."""
    rendered = render_markdown_string_from_ir(parsed, mode=mode)
    payload = encode_preserving_encoding_and_eol(rendered, parsed.encoding_info)
    return atomic_write_bytes(output_path, payload)
