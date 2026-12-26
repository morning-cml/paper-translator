"""Compact inline semantic tag serialization, parsing, validation, and reconstruction.

Maps rich `InlineSpan` sequences to tamper-evident compact tags for LLM translation, e.g.:
    We evaluate <i id="1">productive failure</i> <cite id="2">[12]</cite> with <m id="3"/>.

Preserves bold/italic/code/sup/sub/custom styles, links, citations, footnote refs,
inline math, and LaTeX commands without regex guessing after translation.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from .enums import InlineTagKind, SpanKind
from .models import InlineSpan, TextStyle

_KNOWN_TAG_NAMES = frozenset(tag.value for tag in InlineTagKind)
_KNOWN_TAG_ALT = "|".join(sorted(_KNOWN_TAG_NAMES, key=len, reverse=True))

# Matches:
# 1. Well-formed closing protocol tag: </i >
# 2. Malformed closing known tag: </ i>, </i id="1">, or unterminated </i
# 3. Opening/self-closing known tag (0+ quoted key="val" attrs), or unknown tag with id=
# 4. Malformed/truncated protocol tag carrying id= (unquoted id=99, smart quotes, mid-string
#    missing '>', stray attrs, or space inside '/ >') while never matching prose like 'p < 0.05'
#    or 'a<b and c>d' or 'x < y, id=1'.
_TAG_TOKEN_RE = re.compile(
    rf"(?P<closing></(?P<close_name>{_KNOWN_TAG_ALT})\s*>)"
    rf"|(?P<bad_closing></\s*(?P<bad_close_name>{_KNOWN_TAG_ALT})"
    rf"(?:\s+[^<>]*(?:>|(?=<)|$)|\s*>|(?=$|<)))"
    rf"|(?P<opening><(?:(?P<known_name>{_KNOWN_TAG_ALT})(?=\s|>|/)"
    rf"|(?P<unknown_name>[A-Za-z][A-Za-z0-9_-]*)(?=\s+id\s*=))"
    rf"(?P<attrs>(?:\s+[A-Za-z_][A-Za-z0-9_-]*\s*=\s*(?:\"[^\"]*\"|'[^']*'))*)"
    rf"\s*(?P<self_close>/?)>)"
    rf"|(?P<broken><[A-Za-z][A-Za-z0-9_-]*"
    rf"(?:\s+[A-Za-z_][A-Za-z0-9_-]*\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s<>]+))*"
    rf"\s+id\s*=[^<>]*(?:>|(?=<)|$))"
)

_ATTR_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')')

_ENTITY_ESCAPE_MAP = {
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
}
_ENTITY_UNESCAPE_RE = re.compile(r"&(amp|lt|gt|quot|apos);")
_ENTITY_UNESCAPE_MAP = {
    "amp": "&",
    "lt": "<",
    "gt": ">",
    "quot": '"',
    "apos": "'",
}


def _escape_text(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _unescape_text(text: str) -> str:
    return _ENTITY_UNESCAPE_RE.sub(lambda m: _ENTITY_UNESCAPE_MAP[m.group(1)], text)


class InlineTagEntry(BaseModel):
    """Metadata needed to validate and losslessly restore a single tagged inline span."""

    tag_id: str
    tag_kind: InlineTagKind
    span_index: int
    self_closing: bool
    protected: bool = False
    protected_text: str | None = None
    allow_empty: bool = False
    original_span: InlineSpan


class InlineTagMap(BaseModel):
    """Lookup table linking sequential compact tag IDs back to rich source InlineSpans."""

    base_style: TextStyle = Field(default_factory=TextStyle)
    entries: dict[str, InlineTagEntry] = Field(default_factory=dict)
    ordered_ids: list[str] = Field(default_factory=list)


class TaggedTextPayload(BaseModel):
    """Serialized inline-tagged text plus its reconstruction map."""

    tagged_text: str
    tag_map: InlineTagMap


class TagValidationIssue(BaseModel):
    """Structured validation error reported when LLM output violates inline tag contracts."""

    code: str
    message: str
    tag_id: str | None = None
    position: int | None = None


class TagValidationResult(BaseModel):
    """Result of validating and reconstructing an LLM-translated tagged string."""

    valid: bool
    issues: list[TagValidationIssue] = Field(default_factory=list)
    reconstructed_spans: list[InlineSpan] | None = None
    order_changed: bool = False


class InlineTagValidationError(ValueError):
    """Raised when tagged translation output fails inline tag contract validation."""

    def __init__(self, issues: list[TagValidationIssue]) -> None:
        self.issues = issues
        summary = "; ".join(f"[{issue.code}] {issue.message}" for issue in issues)
        super().__init__(f"Inline tag validation failed: {summary}")


def _choose_text_tag_kind(style: TextStyle, base_style: TextStyle) -> InlineTagKind:
    """Pick the most readable semantic tag for a styled text span relative to base_style."""
    diff_flags = {
        "bold": style.bold != base_style.bold,
        "italic": style.italic != base_style.italic,
        "monospace": style.monospace != base_style.monospace,
        "superscript": style.superscript != base_style.superscript,
        "subscript": style.subscript != base_style.subscript,
        "underline": style.underline != base_style.underline,
        "strikethrough": style.strikethrough != base_style.strikethrough,
        "color": style.color != base_style.color,
        "font_name": style.font_name != base_style.font_name,
        "font_size": style.font_size != base_style.font_size,
    }
    changed = {k for k, v in diff_flags.items() if v}
    if changed == {"bold"} and style.bold:
        return InlineTagKind.BOLD
    if changed == {"italic"} and style.italic:
        return InlineTagKind.ITALIC
    if changed == {"monospace"} and style.monospace:
        return InlineTagKind.CODE
    if changed == {"superscript"} and style.superscript:
        return InlineTagKind.SUP
    if changed == {"subscript"} and style.subscript:
        return InlineTagKind.SUB
    return InlineTagKind.STYLED


def _classify_span(
    span: InlineSpan, base_style: TextStyle
) -> tuple[InlineTagKind | None, bool, bool]:
    """Return (tag_kind_or_None_for_plain, self_closing, protected)."""
    if span.kind == SpanKind.TEXT:
        if span.style == base_style and span.translatable is not False:
            return (None, False, False)
        tag_kind = (
            InlineTagKind.STYLED
            if span.style == base_style
            else _choose_text_tag_kind(span.style, base_style)
        )
        return (tag_kind, False, span.translatable is False)

    if span.kind == SpanKind.LINK:
        return (InlineTagKind.LINK, False, span.translatable is False)

    if span.kind == SpanKind.CITE_ANCHOR:
        is_empty = span.text == ""
        return (InlineTagKind.CITE, is_empty, True if is_empty else (span.translatable is False))

    if span.kind == SpanKind.FOOTNOTE_REF:
        is_empty = span.text == ""
        return (
            InlineTagKind.FOOTNOTE,
            is_empty,
            True if is_empty else (span.translatable is False),
        )

    if span.kind == SpanKind.INLINE_MATH:
        return (InlineTagKind.MATH, True, True)

    if span.kind == SpanKind.LATEX_COMMAND:
        return (InlineTagKind.COMMAND, span.text == "", True)

    raise ValueError(f"Unsupported SpanKind: {span.kind!r}")


def serialize_spans_to_tagged_text(
    spans: Sequence[InlineSpan],
    *,
    base_style: TextStyle | None = None,
) -> TaggedTextPayload:
    """Serialize a sequence of InlineSpans into compact LLM-safe tagged text."""
    effective_base = base_style.model_copy(deep=True) if base_style is not None else TextStyle()
    parts: list[str] = []
    entries: dict[str, InlineTagEntry] = {}
    ordered_ids: list[str] = []
    next_id = 1

    for idx, span in enumerate(spans):
        tag_kind, self_closing, protected = _classify_span(span, effective_base)
        if tag_kind is None:
            parts.append(_escape_text(span.text))
            continue

        tag_id = str(next_id)
        next_id += 1
        entry = InlineTagEntry(
            tag_id=tag_id,
            tag_kind=tag_kind,
            span_index=idx,
            self_closing=self_closing,
            protected=protected,
            protected_text=span.text if protected and not self_closing else None,
            allow_empty=span.text.strip() == "",
            original_span=span.model_copy(deep=True),
        )
        entries[tag_id] = entry
        ordered_ids.append(tag_id)

        if self_closing:
            parts.append(f'<{tag_kind.value} id="{tag_id}"/>')
        else:
            escaped = _escape_text(span.text)
            parts.append(f'<{tag_kind.value} id="{tag_id}">{escaped}</{tag_kind.value}>')

    return TaggedTextPayload(
        tagged_text="".join(parts),
        tag_map=InlineTagMap(
            base_style=effective_base,
            entries=entries,
            ordered_ids=ordered_ids,
        ),
    )


def _parse_attrs(attr_str: str) -> tuple[dict[str, str], bool]:
    attrs: dict[str, str] = {}
    has_duplicate = False
    for match in _ATTR_RE.finditer(attr_str):
        key = match.group(1)
        val = match.group(2) if match.group(2) is not None else match.group(3)
        if key in attrs:
            has_duplicate = True
        attrs[key] = val
    return attrs, has_duplicate


def parse_and_validate_tagged_text(
    tagged_text: str,
    tag_map: InlineTagMap,
    *,
    strict_protected_text: bool = True,
    allow_empty_translatable: bool = False,
) -> TagValidationResult:
    """Parse LLM-returned tagged text, validate all tag invariants, and reconstruct InlineSpans."""
    issues: list[TagValidationIssue] = []
    reconstructed: list[InlineSpan] = []

    used_span_ids: set[str] = {entry.original_span.span_id for entry in tag_map.entries.values()}
    plain_counter = 0

    def _next_plain_id() -> str:
        nonlocal plain_counter
        while True:
            candidate = f"plain_{plain_counter}"
            plain_counter += 1
            if candidate not in used_span_ids:
                used_span_ids.add(candidate)
                return candidate

    def _append_plain(raw_slice: str) -> None:
        if not raw_slice:
            return
        reconstructed.append(
            InlineSpan(
                span_id=_next_plain_id(),
                kind=SpanKind.TEXT,
                text=_unescape_text(raw_slice),
                style=tag_map.base_style.model_copy(deep=True),
                translatable=True,
            )
        )

    seen_ids: list[str] = []
    seen_id_set: set[str] = set()
    open_tag: tuple[str, str, int] | None = None  # (tag_name, tag_id, content_start_pos)
    cursor = 0

    for match in _TAG_TOKEN_RE.finditer(tagged_text):
        start, end = match.span()

        # Case 1: Truncated/unterminated or malformed tag carrying id=
        if match.group("broken") is not None:
            issues.append(
                TagValidationIssue(
                    code="MALFORMED_TAG",
                    message=f"Unterminated or malformed inline tag: {match.group('broken')!r}.",
                    position=start,
                )
            )
            cursor = end
            continue

        # Case 1b: Malformed closing tag (e.g. `</ i>`, `</i id="1">`, unterminated `</i`)
        if match.group("bad_closing") is not None:
            bad_name = match.group("bad_close_name")
            issues.append(
                TagValidationIssue(
                    code="MALFORMED_TAG",
                    message=f"Malformed closing inline tag: {match.group('bad_closing')!r}.",
                    tag_id=open_tag[1] if open_tag is not None else None,
                    position=start,
                )
            )
            if open_tag is not None and open_tag[0] == bad_name:
                open_tag = None
            cursor = end
            continue

        # Case 2: Closing tag </tag>
        if match.group("closing") is not None:
            close_name = match.group("close_name")
            if open_tag is None:
                issues.append(
                    TagValidationIssue(
                        code="UNEXPECTED_CLOSING_TAG",
                        message=f"Closing tag </{close_name}> has no matching opening tag.",
                        position=start,
                    )
                )
                cursor = end
                continue

            open_name, open_id, content_start = open_tag
            if close_name != open_name:
                issues.append(
                    TagValidationIssue(
                        code="MISMATCHED_CLOSING_TAG",
                        message=(
                            f"Expected closing tag </{open_name}> for id={open_id!r}, "
                            f"got </{close_name}>."
                        ),
                        tag_id=open_id,
                        position=start,
                    )
                )
                open_tag = None
                cursor = end
                continue

            inner_text = _unescape_text(tagged_text[content_start:start])
            entry = tag_map.entries.get(open_id)
            if entry is not None:
                if entry.self_closing:
                    if inner_text != "":
                        issues.append(
                            TagValidationIssue(
                                code="NON_EMPTY_SELF_CLOSING_TAG",
                                message=(
                                    f"Atomic self-closing tag "
                                    f'<{entry.tag_kind.value} id="{open_id}"/> '
                                    f"must not contain inner text {inner_text!r}."
                                ),
                                tag_id=open_id,
                                position=content_start,
                            )
                        )
                    else:
                        reconstructed.append(entry.original_span.model_copy(deep=True))
                else:
                    if entry.protected:
                        if strict_protected_text and inner_text != (entry.protected_text or ""):
                            issues.append(
                                TagValidationIssue(
                                    code="PROTECTED_TEXT_MODIFIED",
                                    message=(
                                        f'Protected tag <{entry.tag_kind.value} id="{open_id}"> '
                                        f"altered from {entry.protected_text!r} to {inner_text!r}."
                                    ),
                                    tag_id=open_id,
                                    position=content_start,
                                )
                            )
                        reconstructed.append(entry.original_span.model_copy(deep=True))
                    else:
                        if (
                            inner_text.strip() == ""
                            and not allow_empty_translatable
                            and not entry.allow_empty
                        ):
                            issues.append(
                                TagValidationIssue(
                                    code="EMPTY_TRANSLATABLE_TAG",
                                    message=(
                                        f"Translatable tag "
                                        f'<{entry.tag_kind.value} id="{open_id}"> became empty.'
                                    ),
                                    tag_id=open_id,
                                    position=content_start,
                                )
                            )
                        rebuilt = entry.original_span.model_copy(deep=True)
                        rebuilt.text = inner_text
                        reconstructed.append(rebuilt)
            open_tag = None
            cursor = end
            continue

        # Case 3: Opening or self-closing tag
        if open_tag is None:
            _append_plain(tagged_text[cursor:start])
        else:
            issues.append(
                TagValidationIssue(
                    code="NESTED_TAG_NOT_ALLOWED",
                    message=(
                        f"Nested tag {match.group('opening')!r} is not allowed inside "
                        f"<{open_tag[0]} id=\"{open_tag[1]}\">."
                    ),
                    tag_id=open_tag[1],
                    position=start,
                )
            )
            cursor = end
            continue

        unknown_name = match.group("unknown_name")
        if unknown_name is not None:
            attrs, _dup = _parse_attrs(match.group("attrs") or "")
            issues.append(
                TagValidationIssue(
                    code="UNKNOWN_TAG_NAME",
                    message=f"Unknown inline protocol tag <{unknown_name}>.",
                    tag_id=attrs.get("id"),
                    position=start,
                )
            )
            cursor = end
            continue

        tag_name = match.group("known_name")
        attrs, has_dup_attr = _parse_attrs(match.group("attrs") or "")
        is_self_close = match.group("self_close") == "/"

        tag_id = attrs.get("id")
        if has_dup_attr or not tag_id or set(attrs.keys()) != {"id"}:
            issues.append(
                TagValidationIssue(
                    code="MALFORMED_TAG",
                    message=(
                        f"Protocol tag {match.group('opening')!r} must specify exactly one "
                        f"non-empty 'id' attribute."
                    ),
                    tag_id=tag_id,
                    position=start,
                )
            )
            if not is_self_close:
                open_tag = (tag_name, tag_id or "", end)
            cursor = end
            continue

        entry = tag_map.entries.get(tag_id)
        if entry is None:
            issues.append(
                TagValidationIssue(
                    code="EXTRA_TAG_ID",
                    message=f"Unknown tag id={tag_id!r} on <{tag_name}>.",
                    tag_id=tag_id,
                    position=start,
                )
            )
            if not is_self_close:
                open_tag = (tag_name, tag_id, end)
            cursor = end
            continue

        if tag_id in seen_id_set:
            issues.append(
                TagValidationIssue(
                    code="DUPLICATE_TAG_ID",
                    message=f"Tag id={tag_id!r} appeared more than once.",
                    tag_id=tag_id,
                    position=start,
                )
            )
        else:
            seen_id_set.add(tag_id)
            seen_ids.append(tag_id)

        if entry.tag_kind.value != tag_name:
            issues.append(
                TagValidationIssue(
                    code="TAG_KIND_MISMATCH",
                    message=(
                        f"Tag id={tag_id!r} expected <{entry.tag_kind.value}>, got <{tag_name}>."
                    ),
                    tag_id=tag_id,
                    position=start,
                )
            )

        if is_self_close:
            if not entry.self_closing:
                issues.append(
                    TagValidationIssue(
                        code="UNEXPECTED_SELF_CLOSING_TAG",
                        message=(
                            f"Paired tag <{entry.tag_kind.value} id=\"{tag_id}\"> "
                            f"cannot be self-closed."
                        ),
                        tag_id=tag_id,
                        position=start,
                    )
                )
            else:
                reconstructed.append(entry.original_span.model_copy(deep=True))
            cursor = end
        else:
            open_tag = (tag_name, tag_id, end)
            cursor = end

    # Trailing content / unclosed tag check
    if open_tag is not None:
        issues.append(
            TagValidationIssue(
                code="UNCLOSED_TAG",
                message=f"Opening tag <{open_tag[0]} id=\"{open_tag[1]}\"> was never closed.",
                tag_id=open_tag[1],
                position=open_tag[2],
            )
        )
    elif cursor < len(tagged_text):
        _append_plain(tagged_text[cursor:])

    # Missing expected tag IDs
    for expected_id in tag_map.ordered_ids:
        if expected_id not in seen_id_set:
            expected_kind = tag_map.entries[expected_id].tag_kind.value
            issues.append(
                TagValidationIssue(
                    code="MISSING_TAG_ID",
                    message=f"Missing required tag <{expected_kind} id=\"{expected_id}\">.",
                    tag_id=expected_id,
                )
            )

    order_changed = seen_ids != tag_map.ordered_ids if not issues else False
    if issues:
        return TagValidationResult(
            valid=False,
            issues=issues,
            reconstructed_spans=None,
            order_changed=False,
        )

    return TagValidationResult(
        valid=True,
        issues=[],
        reconstructed_spans=reconstructed,
        order_changed=order_changed,
    )


def reconstruct_spans_from_tagged_text(
    tagged_text: str,
    tag_map: InlineTagMap,
    *,
    strict_protected_text: bool = True,
    allow_empty_translatable: bool = False,
) -> list[InlineSpan]:
    """Validate tagged translation text and return reconstructed rich InlineSpans or raise."""
    result = parse_and_validate_tagged_text(
        tagged_text,
        tag_map,
        strict_protected_text=strict_protected_text,
        allow_empty_translatable=allow_empty_translatable,
    )
    if not result.valid or result.reconstructed_spans is None:
        raise InlineTagValidationError(result.issues)
    return result.reconstructed_spans
