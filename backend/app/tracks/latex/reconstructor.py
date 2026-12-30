"""Surgical LaTeX reconstructor: special-char escaping, pure/bilingual rendering & line mapping.

Applies span-level replacements strictly onto the extracted ``LatexBlockBinding`` character
ranges so all protected structures (preamble definitions, math environments, code listings,
TikZ diagrams, BibTeX/``.bbl``) stay byte-for-byte intact, while producing exact
reconstructed ``(file_path, start_line, end_line) -> block_id`` maps for compiler error
self-healing and SyncTeX bidirectional search.
"""

from __future__ import annotations

import re
from bisect import bisect_right

from pydantic import BaseModel, Field

from app.ir.enums import BlockType, SpanKind
from app.ir.models import BlockNode, InlineSpan

from .loader import strip_latex_comments
from .parser import (
    CONTENT_PLACEHOLDER,
    LatexBlockBinding,
    ParsedLatexDocument,
    _scan_balanced_braces,
    _scan_balanced_brackets,
)
from .preamble import (
    PreambleInjectionResult,
    inject_multilang_preamble,
    sanitize_preamble_directives,
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\ufeff]")
_BLANK_LINES_RE = re.compile(r"\n[ \t]*\n+")
_LABEL_CMD_RE = re.compile(r"\\label\s*\{[^}]*\}")
_TABLE_NOALIGN_CMD_RE = re.compile(
    r"\\(?:toprule|midrule|bottomrule|hline|addlinespace)(?:\[[^\]]*\])?"
    r"|\\specialrule(?:\[[^\]]*\])?\{[^}]*\}\{[^}]*\}\{[^}]*\}"
    r"|\\cmidrule(?:\([^)]*\))?(?:\[[^\]]*\])?\{[^}]*\}"
    r"|\\cline\{[^}]*\}"
    r"|\\rowcolor(?:\[[^\]]*\])?\{[^}]*\}"
)
_BEGIN_DOC_RE = re.compile(r"\\begin\s*\{\s*document\s*\}")
_TRAILING_CTRL_WORD_RE = re.compile(r"(?<!\\)(?:\\\\)*\\[A-Za-z]+$")
_FOOTNOTE_CMD_RE = re.compile(r"\\(?:footnote|footnotetext)\b")
_FITBOX_ELIGIBLE_TABULAR_RE = re.compile(
    r"^\\begin\s*\{\s*(tabular\*?|tabularx|tabulary)\s*\}"
)
_ALREADY_BOX_WRAPPED_RE = re.compile(
    r"(?:\\(?:resizebox\*?|scalebox|adjustbox|ptFitBox|makebox|sbox|savebox|parbox)"
    r"(?:\s*\[[^\]]*\])?(?:\s*\{[^{}]*\})*\s*\{|"
    r"\\begin\s*\{\s*adjustbox\s*\}(?:\s*\{[^{}]*\})?)\s*$"
)
_UNSAFE_SBOX_CONTENT_RE = re.compile(r"\\(?:verb\*?|footnote|footnotetext)\b")

_ALREADY_ESCAPED_SPECIALS: frozenset[str] = frozenset({"%", "&", "_", "#", "$", "{", "}"})

_SINGLE_CHAR_ESCAPES: dict[str, str] = {
    "%": r"\%",
    "&": r"\&",
    "_": r"\_",
    "#": r"\#",
    "$": r"\$",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


class ReconstructedBlockSpan(BaseModel):
    """Exact location of a ``BlockNode`` inside the reconstructed ``.tex`` build file."""

    block_id: str
    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    orig_start_line: int = Field(ge=1)
    orig_end_line: int = Field(ge=1)
    slot_kind: str
    used_fallback: bool = False
    is_nested_child: bool = False


class ReconstructedLatexProject(BaseModel):
    """In-memory reconstructed LaTeX files ready to write to a sandbox build directory."""

    main_tex: str
    mode: str  # "translated" | "bilingual"
    engine: str
    files: dict[str, str] = Field(default_factory=dict)
    block_spans: dict[str, ReconstructedBlockSpan] = Field(default_factory=dict)
    preamble_result: PreambleInjectionResult
    fallback_block_ids: list[str] = Field(default_factory=list)

    def find_blocks_at_line(self, rel_file: str, line: int) -> list[ReconstructedBlockSpan]:
        """Return all blocks in ``rel_file`` whose reconstructed line span contains ``line``."""
        norm = rel_file.replace("\\", "/").lstrip("./")
        exact = [
            sp
            for sp in self.block_spans.values()
            if sp.file_path == norm and sp.start_line <= line <= sp.end_line
        ]
        if exact:
            # Prefer editable outer blocks over protected containers & nested footnotes by default;
            # compiler log context disambiguation can still select a nested footnote precisely.
            exact.sort(
                key=lambda sp: (
                    1 if sp.slot_kind == "protected_block" else 0,
                    1 if sp.is_nested_child else 0,
                    sp.end_line - sp.start_line,
                    sp.char_end - sp.char_start,
                    sp.start_line,
                )
            )
            return exact
        # Allow a +/- 2 line tolerance for TeX reporting errors at paragraph end
        nearby = [
            sp
            for sp in self.block_spans.values()
            if sp.file_path == norm
            and (sp.start_line - 2) <= line <= (sp.end_line + 2)
            and sp.slot_kind != "protected_block"
        ]
        nearby.sort(
            key=lambda sp: (
                min(abs(line - sp.start_line), abs(line - sp.end_line)),
                sp.end_line - sp.start_line,
            )
        )
        return nearby[:2]


def escape_latex_text(text: str, *, in_table_cell: bool = False) -> str:
    """Escape bare LaTeX special characters in plain prose without double-escaping ``\\%`` etc.

    Safely handles: ``%``, ``#``, ``&``, ``_``, ``$``, ``{``, ``}``, ``~``, ``^``, ``\\``.
    """
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    if in_table_cell:
        cleaned = re.sub(r"\s*\n+\s*", " ", cleaned)

    out: list[str] = []
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if ch == "\\":
            if i + 1 < n and cleaned[i + 1] in _ALREADY_ESCAPED_SPECIALS:
                # Preserve already-escaped \% \& \_ \# \$ \{ \} cleanly
                out.append("\\" + cleaned[i + 1])
                i += 2
                continue
            out.append(r"\textbackslash{}")
            i += 1
            continue
        esc = _SINGLE_CHAR_ESCAPES.get(ch)
        if esc is not None:
            out.append(esc)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def has_balanced_braces(latex: str) -> bool:
    """Return True if unescaped ``{`` and ``}`` are balanced (ignoring comments)."""
    depth = 0
    i = 0
    n = len(latex)
    while i < n:
        ch = latex[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "%":
            nl = latex.find("\n", i)
            if nl == -1:
                break
            i = nl + 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


def _strip_unescaped_comments(text: str) -> str:
    """Remove unescaped ``%...`` comments per line using backslash-parity tracking."""
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        eol = ""
        body = line
        if line.endswith("\r\n"):
            body, eol = line[:-2], "\r\n"
        elif line.endswith("\n"):
            body, eol = line[:-1], "\n"
        elif line.endswith("\r"):
            body, eol = line[:-1], "\r"

        bs_count = 0
        cut_idx: int | None = None
        for idx, ch in enumerate(body):
            if ch == "\\":
                bs_count += 1
            elif ch == "%" and (bs_count % 2 == 0):
                cut_idx = idx
                break
            else:
                bs_count = 0
        if cut_idx is not None:
            out_lines.append(body[:cut_idx].rstrip(" \t") + eol)
        else:
            out_lines.append(line)
    return "".join(out_lines)


def join_latex_parts(parts: list[str]) -> str:
    """Concatenate LaTeX fragments while preventing control-sequence token gluing.

    In XeTeX / LuaTeX, CJK/Kana/Hangul/Cyrillic characters have letter catcode (11),
    so ``\\bert`` immediately followed by ``的`` or ``\\eg`` followed by ``，`` would
    glue into an undefined control sequence ``\\bert的``. Inserting ``{}`` cleanly
    terminates the control word without introducing unwanted whitespace.
    """
    out: list[str] = []
    for piece in parts:
        if not piece:
            continue
        if out:
            prev = out[-1]
            first_ch = piece[0]
            if (first_ch.isalpha() or ord(first_ch) >= 0x2E80) and _TRAILING_CTRL_WORD_RE.search(
                prev
            ):
                out.append("{}")
        out.append(piece)
    return "".join(out)


def sanitize_latex_fragment(latex: str, *, slot_kind: str) -> str:
    """Normalize reconstructed LaTeX according to its structural slot constraints."""
    out = _CONTROL_CHARS_RE.sub("", latex)
    # Strip unescaped % comments BEFORE collapsing newlines so a comment never swallows
    # following text or closing braces in macro_arg/table_cell/bilingual wrappers.
    out = _strip_unescaped_comments(out)
    if slot_kind in {"macro_arg", "table_cell"}:
        # Prevent 'Runaway argument? Paragraph ended before ...' and broken tabular rows
        out = _BLANK_LINES_RE.sub(" ", out)
        out = re.sub(r"\s*\n\s*", " ", out)
    else:
        # Inside body paragraphs/list items, prevent accidental stray paragraph breaks inside
        # a single replaced block (especially when wrapped in \ptBilingualBlock{...})
        out = _BLANK_LINES_RE.sub(" ", out)
    return out.strip()


def _render_styled_text_span(span: InlineSpan, *, in_table_cell: bool) -> str:
    escaped = escape_latex_text(span.text, in_table_cell=in_table_cell)
    if not escaped:
        return ""
    if span.raw_source and CONTENT_PLACEHOLDER in span.raw_source:
        return span.raw_source.replace(CONTENT_PLACEHOLDER, escaped, 1)
    # Fallback style synthesis when span has style flags without raw_source template
    res = escaped
    st = span.style
    if st.monospace:
        res = rf"\texttt{{{res}}}"
    if st.bold:
        res = rf"\textbf{{{res}}}"
    if st.italic:
        res = rf"\emph{{{res}}}"
    if st.underline:
        res = rf"\underline{{{res}}}"
    if st.superscript:
        res = rf"\textsuperscript{{{res}}}"
    elif st.subscript:
        res = rf"\textsubscript{{{res}}}"
    return res


def _render_link_span(span: InlineSpan, *, in_table_cell: bool) -> str:
    escaped = escape_latex_text(span.text, in_table_cell=in_table_cell)
    if span.raw_source and CONTENT_PLACEHOLDER in span.raw_source:
        return span.raw_source.replace(CONTENT_PLACEHOLDER, escaped, 1)
    if span.href:
        return rf"\href{{{span.href}}}{{{escaped}}}"
    if span.target_dest:
        return rf"\hyperref[{span.target_dest}]{{{escaped}}}"
    return escaped


def _find_footnote_body_bounds(raw_fn_cmd: str) -> tuple[int, int] | None:
    """Return ``(open_brace, close_brace)`` of the mandatory ``{...}`` of ``\\footnote``."""
    m = _FOOTNOTE_CMD_RE.search(raw_fn_cmd)
    if not m:
        return None
    pos = m.end()
    n = len(raw_fn_cmd)
    while pos < n and raw_fn_cmd[pos].isspace():
        pos += 1
    # Skip optional [...] argument (even if it contains nested braces like [\textsuperscript{1}])
    if pos < n and raw_fn_cmd[pos] == "[":
        close_opt = _scan_balanced_brackets(raw_fn_cmd, pos)
        if close_opt is None:
            return None
        pos = close_opt + 1
        while pos < n and raw_fn_cmd[pos].isspace():
            pos += 1
    if pos >= n or raw_fn_cmd[pos] != "{":
        return None
    close_brace = _scan_balanced_braces(raw_fn_cmd, pos)
    if close_brace is None or close_brace <= pos:
        return None
    return (pos, close_brace)


def _replace_footnote_body(raw_fn_cmd: str, new_body: str) -> str:
    """Replace only the mandatory ``{...}`` body of ``\\footnote[...]{...}``, keeping wrappers."""
    bounds = _find_footnote_body_bounds(raw_fn_cmd)
    if bounds is None:
        return raw_fn_cmd
    open_brace, close_brace = bounds
    return f"{raw_fn_cmd[: open_brace + 1]}{new_body}{raw_fn_cmd[close_brace:]}"


def _render_footnote_span(
    span: InlineSpan,
    *,
    footnote_blocks_by_span: dict[str, tuple[BlockNode, LatexBlockBinding]],
    fallback_ids: set[str],
    overrides: dict[str, str] | None = None,
    bilingual: bool,
    for_bilingual_translated_copy: bool,
) -> str:
    if for_bilingual_translated_copy:
        # Original paragraph already carries the bilingual footnote; avoid duplicate numbers
        return ""
    pair = footnote_blocks_by_span.get(span.span_id)
    if pair is None:
        return span.raw_source or ""
    fn_block, fn_binding = pair
    override_map = overrides or {}
    if fn_block.block_id in fallback_ids or (
        fn_block.translated_spans is None and fn_block.block_id not in override_map
    ):
        return span.raw_source or ""
    if fn_block.block_id in override_map:
        rendered_fn = sanitize_latex_fragment(
            override_map[fn_block.block_id],
            slot_kind="macro_arg",
        )
    else:
        rendered_fn = render_spans_to_latex(
            fn_block.translated_spans or [],
            slot_kind="macro_arg",
            footnote_blocks_by_span={},
            fallback_ids=fallback_ids,
            overrides=override_map,
            bilingual=False,
            for_bilingual_translated_copy=bilingual,
        )
        rendered_fn = sanitize_latex_fragment(rendered_fn, slot_kind="macro_arg")
    if not rendered_fn or not has_balanced_braces(rendered_fn):
        return span.raw_source or ""
    if bilingual:
        orig_fn = sanitize_latex_fragment(fn_binding.raw_source, slot_kind="macro_arg")
        combined = rf"{orig_fn} \ptBilingualInline{{{rendered_fn}}}"
        return _replace_footnote_body(span.raw_source or "", combined)
    return _replace_footnote_body(span.raw_source or "", rendered_fn)


def render_spans_to_latex(
    spans: list[InlineSpan],
    *,
    slot_kind: str,
    footnote_blocks_by_span: dict[str, tuple[BlockNode, LatexBlockBinding]],
    fallback_ids: set[str],
    overrides: dict[str, str] | None = None,
    bilingual: bool = False,
    for_bilingual_translated_copy: bool = False,
) -> str:
    """Render a list of ``InlineSpan`` objects back to valid LaTeX source."""
    in_table_cell = slot_kind == "table_cell"
    parts: list[str] = []
    for span in spans:
        if span.kind == SpanKind.TEXT:
            parts.append(_render_styled_text_span(span, in_table_cell=in_table_cell))
        elif span.kind == SpanKind.LINK:
            parts.append(_render_link_span(span, in_table_cell=in_table_cell))
        elif span.kind == SpanKind.FOOTNOTE_REF:
            parts.append(
                _render_footnote_span(
                    span,
                    footnote_blocks_by_span=footnote_blocks_by_span,
                    fallback_ids=fallback_ids,
                    overrides=overrides,
                    bilingual=bilingual,
                    for_bilingual_translated_copy=for_bilingual_translated_copy,
                )
            )
        elif span.kind in {SpanKind.INLINE_MATH, SpanKind.CITE_ANCHOR, SpanKind.LATEX_COMMAND}:
            raw = span.raw_source if span.raw_source is not None else span.text
            if for_bilingual_translated_copy:
                if "\\label" in raw:
                    raw = _LABEL_CMD_RE.sub("", raw)
                if in_table_cell:
                    raw = _TABLE_NOALIGN_CMD_RE.sub("", raw)
            parts.append(raw)
        else:
            parts.append(escape_latex_text(span.text, in_table_cell=in_table_cell))
    return join_latex_parts(parts)


def _plain_bookmark_text(text: str) -> str:
    """Make clean plain text safe for ``\\texorpdfstring`` PDF bookmark fallback."""
    cleaned = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", text)
    cleaned = re.sub(r"[{}\\$%&#_^~]", " ", cleaned)
    return " ".join(cleaned.split())


def _format_bilingual_replacement(
    block: BlockNode,
    binding: LatexBlockBinding,
    translated_latex: str,
    *,
    footnote_blocks_by_span: dict[str, tuple[BlockNode, LatexBlockBinding]],
    fallback_ids: set[str],
    overrides: dict[str, str] | None = None,
) -> str:
    """Format original + translated LaTeX safely for each structural slot kind."""
    orig = binding.raw_source

    # If the original paragraph has translated footnotes, upgrade them inline on the original copy
    # using exact relative char offsets inside `orig` (works even when wrapped in \emph{...}).
    if footnote_blocks_by_span and block.spans:
        fn_replacements: list[tuple[int, int, str]] = []
        for sp in block.spans:
            if sp.kind != SpanKind.FOOTNOTE_REF or sp.span_id not in footnote_blocks_by_span:
                continue
            fn_block, fn_binding = footnote_blocks_by_span[sp.span_id]
            override_map = overrides or {}
            if fn_block.block_id in fallback_ids or (
                fn_block.translated_spans is None and fn_block.block_id not in override_map
            ):
                continue
            if fn_block.block_id in override_map:
                rendered_fn = sanitize_latex_fragment(
                    override_map[fn_block.block_id],
                    slot_kind="macro_arg",
                )
            else:
                rendered_fn = render_spans_to_latex(
                    fn_block.translated_spans or [],
                    slot_kind="macro_arg",
                    footnote_blocks_by_span={},
                    fallback_ids=fallback_ids,
                    overrides=override_map,
                    bilingual=False,
                    for_bilingual_translated_copy=True,
                )
                rendered_fn = sanitize_latex_fragment(rendered_fn, slot_kind="macro_arg")
            if not rendered_fn or not has_balanced_braces(rendered_fn):
                continue
            orig_fn = sanitize_latex_fragment(fn_binding.raw_source, slot_kind="macro_arg")
            combined_body = rf"{orig_fn} \ptBilingualInline{{{rendered_fn}}}"
            rel_s = fn_binding.char_start - binding.char_start
            rel_e = fn_binding.char_end - binding.char_start
            if 0 <= rel_s <= rel_e <= len(orig):
                fn_replacements.append((rel_s, rel_e, combined_body))
        for rel_s, rel_e, combined_body in sorted(
            fn_replacements, key=lambda x: x[0], reverse=True
        ):
            orig = orig[:rel_s] + combined_body + orig[rel_e:]

    if binding.slot_kind in {"body_paragraph", "list_item"}:
        # Ensure original doesn't end on an open comment line before \ptBilingualBlock
        sep = "\n" if not orig.endswith("\n") else ""
        return f"{orig}{sep}\\ptBilingualBlock{{{translated_latex}}}"

    if binding.slot_kind == "macro_arg":
        # Strip unescaped % comments from `orig` so appending \ptBilingualInline on the same line
        # can NEVER comment out the translation or closing brace!
        safe_orig = sanitize_latex_fragment(orig, slot_kind="macro_arg")
        cmd = (binding.command_name or "").lower()
        if cmd in {
            "section",
            "subsection",
            "subsubsection",
            "chapter",
            "part",
            "title",
            "subtitle",
            "icmltitle",
        }:
            orig_bm = _plain_bookmark_text(block.plain_text())
            tr_bm = _plain_bookmark_text(block.translated_plain_text() or "")
            bm = f"{orig_bm} / {tr_bm}".strip(" /")
            bi_inline = rf"{safe_orig} \ptBilingualInline{{{translated_latex}}}"
            return rf"\texorpdfstring{{{bi_inline}}}{{{bm}}}"
        # Captions, \paragraph, \item[label], footnotes
        return rf"{safe_orig} \ptBilingualInline{{{translated_latex}}}"

    if binding.slot_kind == "table_cell":
        safe_orig = sanitize_latex_fragment(orig, slot_kind="table_cell")
        # Stack compact l/c/r table cells vertically so bilingual tables never overflow margins;
        # keep inline flow for long wrapping p{}/X paragraph cells.
        plain_orig = block.plain_text().strip()
        if (
            len(plain_orig) <= 40
            and "\\\\" not in safe_orig
            and "\\par" not in safe_orig
            and "\\multicolumn" not in safe_orig
            and "\\multirow" not in safe_orig
        ):
            return rf"\ptBilingualCell{{{safe_orig}}}{{{translated_latex}}}"
        return rf"{safe_orig} \ptBilingualInline{{{translated_latex}}}"

    return orig


def _build_line_starts(text: str) -> list[int]:
    starts = [0]
    idx = 0
    while True:
        nl = text.find("\n", idx)
        if nl == -1:
            break
        starts.append(nl + 1)
        idx = nl + 1
    return starts


def _offset_to_line(line_starts: list[int], offset: int) -> int:
    pos = max(0, offset)
    return max(1, bisect_right(line_starts, pos))


def _map_orig_offset_in_segments(
    orig_pos: int,
    offset_segments: list[tuple[int, int, int, int]],
    fallback_len: int,
) -> int:
    for os_s, os_e, ns_s, ns_e in offset_segments:
        if os_s <= orig_pos <= os_e:
            if os_e == os_s:
                return ns_s
            if (os_e - os_s) == (ns_e - ns_s):
                return ns_s + (orig_pos - os_s)
            return ns_s if orig_pos == os_s else ns_e
    return fallback_len


def _should_wrap_table_with_fitbox(
    pb: LatexBlockBinding,
    *,
    orig_text: str,
    table_text: str,
    all_table_pbs: list[LatexBlockBinding],
    min_char_start: int = 0,
    fallback_set: set[str],
) -> bool:
    """Return True if a top-level body tabular should be guarded with ``\\ptFitBox{...}``."""
    if pb.is_in_preamble or pb.char_start < min_char_start or pb.block_id in fallback_set:
        return False
    if not _FITBOX_ELIGIBLE_TABULAR_RE.match(table_text.lstrip()):
        return False
    # Never wrap nested tabulars inside another tabular container
    for other in all_table_pbs:
        if other is not pb and other.char_start <= pb.char_start and pb.char_end <= other.char_end:
            return False
    # Skip if author already wrapped this tabular in \resizebox / \scalebox / \adjustbox / etc.
    prefix_slice = orig_text[max(0, pb.char_start - 180) : pb.char_start]
    prefix_ctx = strip_latex_comments(prefix_slice).rstrip()
    if _ALREADY_BOX_WRAPPED_RE.search(prefix_ctx):
        return False
    if prefix_ctx.endswith(("&", r"\\")):
        return False
    # \sbox forbids \verb and traps \footnote inside the savebox
    if _UNSAFE_SBOX_CONTENT_RE.search(strip_latex_comments(table_text)):
        return False
    return has_balanced_braces(table_text)


def _apply_fitbox_wrappers(
    rebuilt_text: str,
    placed_offsets: list[tuple[LatexBlockBinding, int, int, bool]],
    wrapper_ranges: list[tuple[int, int]],
) -> tuple[str, list[tuple[LatexBlockBinding, int, int, bool]]]:
    """Insert ``\\ptFitBox{...}`` around disjoint ranges while preserving exact offsets."""
    if not wrapper_ranges:
        return rebuilt_text, placed_offsets
    ordered = sorted(wrapper_ranges, key=lambda r: r[0])
    disjoint: list[tuple[int, int]] = []
    last_end = -1
    for ws, we in ordered:
        if ws >= last_end and we > ws:
            disjoint.append((ws, we))
            last_end = we
    if not disjoint:
        return rebuilt_text, placed_offsets

    open_tok = r"\ptFitBox{"
    close_tok = "}"
    out_parts: list[str] = []
    pos = 0
    for ws, we in disjoint:
        out_parts.append(rebuilt_text[pos:ws])
        out_parts.append(open_tok)
        out_parts.append(rebuilt_text[ws:we])
        out_parts.append(close_tok)
        pos = we
    out_parts.append(rebuilt_text[pos:])
    new_text = "".join(out_parts)

    def _shift(off: int) -> int:
        delta = 0
        for ws, we in disjoint:
            if off > ws:
                delta += len(open_tok)
            if off >= we:
                delta += len(close_tok)
        return off + delta

    updated_offsets = [
        (b, _shift(ns), _shift(ne), uf)
        for b, ns, ne, uf in placed_offsets
    ]
    return new_text, updated_offsets


def reconstruct_latex_project(
    parsed: ParsedLatexDocument,
    *,
    mode: str = "translated",
    engine: str | None = None,
    target_lang: str | None = None,
    source_lang: str | None = None,
    fallback_block_ids: set[str] | None = None,
    repaired_latex_overrides: dict[str, str] | None = None,
    prefer_ctex: bool = False,
) -> ReconstructedLatexProject:
    """Reconstruct all ``.tex`` files in ``parsed`` for pure-translated or bilingual build.

    Args:
        parsed: ``ParsedLatexDocument`` from ``parse_latex_project``.
        mode: ``"translated"`` (pure translated PDF) or ``"bilingual"`` (styled dual-language).
        engine: ``"xelatex"`` or ``"lualatex"`` (auto-selected if None).
        fallback_block_ids: Blocks forced back to original source LaTeX (self-healing).
        repaired_latex_overrides: Per-block repaired LaTeX fragments attempted before fallback.
    """
    if mode not in {"translated", "bilingual"}:
        raise ValueError(
            f"Unsupported reconstruction mode: {mode!r}. Expected 'translated' or 'bilingual'."
        )

    bilingual = mode == "bilingual"
    fallback_set = set(fallback_block_ids or ())
    overrides = repaired_latex_overrides or {}

    eff_target = target_lang or parsed.doc.metadata.target_lang
    eff_source = source_lang or parsed.doc.metadata.source_lang

    block_map: dict[str, BlockNode] = {b.block_id: b for b in parsed.doc.iter_all_blocks()}

    # Index child FOOTNOTE blocks by their parent FOOTNOTE_REF span_id
    footnote_blocks_by_span: dict[str, tuple[BlockNode, LatexBlockBinding]] = {}
    nested_footnote_block_ids: set[str] = set()
    for bid, binding in parsed.bindings.items():
        if binding.parent_block_id and binding.parent_span_id:
            blk = block_map.get(bid)
            if blk is not None:
                footnote_blocks_by_span[binding.parent_span_id] = (blk, binding)
                nested_footnote_block_ids.add(bid)

    # Group candidate replacement bindings per file
    per_file_bindings: dict[str, list[LatexBlockBinding]] = {
        rel: [] for rel in parsed.project.source_files
    }
    for bid, binding in parsed.bindings.items():
        if bid in nested_footnote_block_ids:
            continue
        if binding.file_path in per_file_bindings:
            per_file_bindings[binding.file_path].append(binding)

    reconstructed_files: dict[str, str] = {}
    new_block_spans: dict[str, ReconstructedBlockSpan] = {}
    actual_fallbacks: set[str] = set(fallback_set)
    main_placed_offsets: list[tuple[LatexBlockBinding, int, int, bool]] = []

    for rel_path, src_file in parsed.project.source_files.items():
        if rel_path.lower().endswith(".bbl"):
            reconstructed_files[rel_path] = src_file.content
            continue

        orig_text = src_file.content
        raw_file_bindings = per_file_bindings.get(rel_path, [])
        # Exclude protected_block containers (e.g. TABLE) from surgical replacement so nested
        # table_cell blocks inside them are never shadowed by the outer container range.
        editable_bindings = sorted(
            (b for b in raw_file_bindings if b.slot_kind != "protected_block"),
            key=lambda b: (b.char_start, -(b.char_end - b.char_start)),
        )
        protected_bindings = [b for b in raw_file_bindings if b.slot_kind == "protected_block"]

        # Build non-overlapping edit list (defensive against any exotic nested range)
        out_chunks: list[str] = []
        out_len = 0
        cursor = 0
        # Track (orig_start, orig_end, new_start, new_end) piecewise map for protected blocks too
        offset_segments: list[tuple[int, int, int, int]] = []
        # Track final (char_start, char_end) of each block in this file before preamble injection
        placed_offsets: list[tuple[LatexBlockBinding, int, int, bool]] = []

        for binding in editable_bindings:
            if binding.char_start < cursor:
                # Overlapping nested span; skip surgical edit safely
                continue
            prefix_slice = orig_text[cursor : binding.char_start]
            if prefix_slice:
                offset_segments.append(
                    (cursor, binding.char_start, out_len, out_len + len(prefix_slice))
                )
            out_chunks.append(prefix_slice)
            out_len += len(prefix_slice)
            new_start = out_len

            block = block_map.get(binding.block_id)
            used_fallback = False

            if (
                block is None
                or not block.translatable
                or binding.block_id in fallback_set
                or (block.translated_spans is None and binding.block_id not in overrides)
            ):
                replacement = binding.raw_source
                used_fallback = binding.block_id in fallback_set
            else:
                if binding.block_id in overrides:
                    tr_latex = sanitize_latex_fragment(
                        overrides[binding.block_id],
                        slot_kind=binding.slot_kind,
                    )
                else:
                    tr_latex = render_spans_to_latex(
                        block.translated_spans or [],
                        slot_kind=binding.slot_kind,
                        footnote_blocks_by_span=footnote_blocks_by_span,
                        fallback_ids=fallback_set,
                        overrides=overrides,
                        bilingual=bilingual,
                        for_bilingual_translated_copy=bilingual,
                    )
                    tr_latex = sanitize_latex_fragment(tr_latex, slot_kind=binding.slot_kind)

                if not tr_latex or not has_balanced_braces(tr_latex):
                    # Auto-fallback unbalanced or empty fragment rather than corrupting build
                    replacement = binding.raw_source
                    used_fallback = True
                    actual_fallbacks.add(binding.block_id)
                elif bilingual:
                    replacement = _format_bilingual_replacement(
                        block,
                        binding,
                        tr_latex,
                        footnote_blocks_by_span=footnote_blocks_by_span,
                        fallback_ids=fallback_set,
                        overrides=overrides,
                    )
                else:
                    replacement = tr_latex

            out_chunks.append(replacement)
            out_len += len(replacement)
            new_end = out_len
            offset_segments.append((binding.char_start, binding.char_end, new_start, new_end))
            placed_offsets.append((binding, new_start, new_end, used_fallback))
            cursor = binding.char_end

        tail_slice = orig_text[cursor:]
        if tail_slice:
            offset_segments.append((cursor, len(orig_text), out_len, out_len + len(tail_slice)))
        out_chunks.append(tail_slice)
        rebuilt_text = "".join(out_chunks)
        reconstructed_files[rel_path] = rebuilt_text

        # Map protected container blocks (equations, tables, code) to their new char ranges too
        rebuilt_len = len(rebuilt_text)
        table_pbs = [
            pb
            for pb in protected_bindings
            if (
                block_map.get(pb.block_id) is not None
                and block_map[pb.block_id].block_type == BlockType.TABLE
            )
        ]
        min_body_start = 0
        if rel_path == parsed.project.main_tex:
            m_bdoc = _BEGIN_DOC_RE.search(strip_latex_comments(orig_text))
            if m_bdoc is not None:
                min_body_start = m_bdoc.end()

        fitbox_ranges: list[tuple[int, int]] = []
        for pb in protected_bindings:
            p_start = _map_orig_offset_in_segments(pb.char_start, offset_segments, rebuilt_len)
            p_end = max(
                p_start,
                _map_orig_offset_in_segments(pb.char_end, offset_segments, rebuilt_len),
            )
            placed_offsets.append((pb, p_start, p_end, False))
            if pb in table_pbs and _should_wrap_table_with_fitbox(
                pb,
                orig_text=orig_text,
                table_text=rebuilt_text[p_start:p_end],
                all_table_pbs=table_pbs,
                min_char_start=min_body_start,
                fallback_set=fallback_set,
            ):
                fitbox_ranges.append((p_start, p_end))

        if fitbox_ranges:
            rebuilt_text, placed_offsets = _apply_fitbox_wrappers(
                rebuilt_text, placed_offsets, fitbox_ranges
            )
            reconstructed_files[rel_path] = rebuilt_text

        # Record pre-preamble spans for non-main files right away
        if rel_path != parsed.project.main_tex:
            line_starts = _build_line_starts(rebuilt_text)
            for binding, n_start, n_end, used_fb in placed_offsets:
                s_ln = _offset_to_line(line_starts, n_start)
                e_ln = _offset_to_line(line_starts, max(n_start, n_end - 1))
                new_block_spans[binding.block_id] = ReconstructedBlockSpan(
                    block_id=binding.block_id,
                    file_path=rel_path,
                    start_line=s_ln,
                    end_line=e_ln,
                    char_start=n_start,
                    char_end=n_end,
                    orig_start_line=binding.start_line,
                    orig_end_line=binding.end_line,
                    slot_kind=binding.slot_kind,
                    used_fallback=used_fb,
                )
        else:
            main_placed_offsets = placed_offsets

    # Identify included preamble files (\input before \begin{document}) and sanitize pdfTeX-only
    # directives inside them as well (preserving exact line counts).
    main_rel = parsed.project.main_tex
    main_orig_cleaned = strip_latex_comments(parsed.project.source_files[main_rel].content)
    m_main_begin_orig = _BEGIN_DOC_RE.search(main_orig_cleaned)
    main_begin_orig_line = (
        main_orig_cleaned.count("\n", 0, m_main_begin_orig.start()) + 1
        if m_main_begin_orig
        else 10**9
    )
    preamble_included_files: set[str] = {
        edge.child_file
        for edge in parsed.project.include_edges
        if edge.parent_file == main_rel and edge.line < main_begin_orig_line
    }
    for inc_rel in preamble_included_files:
        if inc_rel in reconstructed_files and not inc_rel.lower().endswith(".bbl"):
            san_inc, _ = sanitize_preamble_directives(reconstructed_files[inc_rel])
            reconstructed_files[inc_rel] = san_inc

    # Inject multi-language + bilingual preamble into main_tex
    main_before_inj = reconstructed_files[main_rel]
    pre_inj_line_starts = _build_line_starts(main_before_inj)
    cleaned_before = strip_latex_comments(main_before_inj)
    m_begin_before = _BEGIN_DOC_RE.search(cleaned_before)
    begin_char_before = m_begin_before.start() if m_begin_before else len(main_before_inj)

    project_tex_texts = [
        sf.content
        for rel, sf in parsed.project.source_files.items()
        if not rel.lower().endswith(".bbl")
    ]
    preamble_result = inject_multilang_preamble(
        main_before_inj,
        target_lang=eff_target,
        source_lang=eff_source,
        engine=engine,
        bilingual=bilingual,
        prefer_ctex=prefer_ctex,
        project_texts=project_tex_texts,
    )
    final_main = preamble_result.content
    reconstructed_files[main_rel] = final_main

    # Compute exact line spans for main_tex accounting for BOTH preamble line sanitization
    # (which is line-preserving before \begin{document}) AND injected lines right before body.
    cleaned_after = strip_latex_comments(final_main)
    m_begin_after = _BEGIN_DOC_RE.search(cleaned_after)
    begin_char_after = m_begin_after.start() if m_begin_after else len(final_main)
    char_delta = begin_char_after - begin_char_before

    main_line_starts = _build_line_starts(final_main)
    for binding, n_start, n_end, used_fb in main_placed_offsets:
        if n_start >= begin_char_before:
            adj_start = n_start + char_delta
            adj_end = n_end + char_delta
            s_ln = _offset_to_line(main_line_starts, adj_start)
            e_ln = _offset_to_line(main_line_starts, max(adj_start, adj_end - 1))
        else:
            # Preamble block (e.g. \title): line numbers are 1:1 preserved by _sanitize_preamble
            s_ln = _offset_to_line(pre_inj_line_starts, n_start)
            e_ln = _offset_to_line(pre_inj_line_starts, max(n_start, n_end - 1))
            s_col = n_start - pre_inj_line_starts[s_ln - 1]
            e_col = n_end - pre_inj_line_starts[e_ln - 1]
            adj_start = (
                main_line_starts[s_ln - 1] + s_col
                if s_ln - 1 < len(main_line_starts)
                else n_start
            )
            adj_end = (
                main_line_starts[e_ln - 1] + e_col
                if e_ln - 1 < len(main_line_starts)
                else n_end
            )
            # Re-verify exact substring on sanitized preamble line in case line itself expanded
            orig_pre_slice = main_before_inj[n_start:n_end]
            if orig_pre_slice and final_main[adj_start:adj_end] != orig_pre_slice:
                ln_lo = main_line_starts[s_ln - 1] if s_ln - 1 < len(main_line_starts) else 0
                found_at = final_main.find(orig_pre_slice, ln_lo, begin_char_after)
                if found_at != -1:
                    adj_start = found_at
                    adj_end = found_at + len(orig_pre_slice)
        new_block_spans[binding.block_id] = ReconstructedBlockSpan(
            block_id=binding.block_id,
            file_path=main_rel,
            start_line=s_ln,
            end_line=e_ln,
            char_start=adj_start,
            char_end=adj_end,
            orig_start_line=binding.start_line,
            orig_end_line=binding.end_line,
            slot_kind=binding.slot_kind,
            used_fallback=used_fb,
        )

    # Also register linked FOOTNOTE blocks with exact reconstructed char/line spans inside parent
    fn_by_parent: dict[str, list[str]] = {}
    for fn_bid in nested_footnote_block_ids:
        pid = parsed.bindings[fn_bid].parent_block_id or ""
        fn_by_parent.setdefault(pid, []).append(fn_bid)

    for pid, fn_bids in fn_by_parent.items():
        parent_span = new_block_spans.get(pid)
        if parent_span is None:
            continue
        parent_text = reconstructed_files.get(parent_span.file_path, "")
        parent_slice = parent_text[parent_span.char_start : parent_span.char_end]
        p_lines = _build_line_starts(parent_text)
        search_from = 0
        for fn_bid in sorted(fn_bids, key=lambda bid: parsed.bindings[bid].char_start):
            fn_binding = parsed.bindings[fn_bid]
            fn_char_s = parent_span.char_start
            fn_char_e = parent_span.char_end
            fn_start_ln = parent_span.start_line
            fn_end_ln = parent_span.end_line
            fn_bounds = _find_footnote_body_bounds(parent_slice[search_from:])
            if fn_bounds is not None:
                ob, cb = fn_bounds
                fn_char_s = parent_span.char_start + search_from + ob + 1
                fn_char_e = parent_span.char_start + search_from + cb
                fn_start_ln = _offset_to_line(p_lines, fn_char_s)
                fn_end_ln = _offset_to_line(p_lines, max(fn_char_s, fn_char_e - 1))
                search_from += cb + 1
            new_block_spans[fn_bid] = ReconstructedBlockSpan(
                block_id=fn_bid,
                file_path=parent_span.file_path,
                start_line=fn_start_ln,
                end_line=fn_end_ln,
                char_start=fn_char_s,
                char_end=fn_char_e,
                orig_start_line=fn_binding.start_line,
                orig_end_line=fn_binding.end_line,
                slot_kind=fn_binding.slot_kind,
                used_fallback=fn_bid in actual_fallbacks,
                is_nested_child=True,
            )

    return ReconstructedLatexProject(
        main_tex=main_rel,
        mode=mode,
        engine=preamble_result.engine,
        files=reconstructed_files,
        block_spans=new_block_spans,
        preamble_result=preamble_result,
        fallback_block_ids=sorted(actual_fallbacks),
    )
