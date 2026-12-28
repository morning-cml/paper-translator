"""Track C · HTML parser & lossless DOM writeback engine (`beautifulsoup4` + `lxml`).

Preserves DOCTYPE, `<head>`, `<script>`, `<style>`, `<pre>`, `<code>`, `<svg>`, `<math>`,
attributes, and rich inline tags (`strong`/`b`, `em`/`i`, `code`, `sup`, `sub`, `a`, `u`, `del`),
supporting pure `translated` and `bilingual` output with exact BOM/EOL preservation (#27, #33).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, NavigableString, Tag

from app.ir.enums import AnchorKind, BlockType, SpanKind, TrackType
from app.ir.models import (
    BlockNode,
    DocumentIR,
    DocumentMetadata,
    InlineSpan,
    SectionNode,
    SourceAnchor,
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

_SKIP_CONTAINER_TAGS = frozenset(
    {"script", "style", "pre", "svg", "math", "noscript", "template", "iframe", "textarea"}
)
_BLOCK_TAGS = frozenset(
    {
        "title",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "p",
        "li",
        "td",
        "th",
        "blockquote",
        "figcaption",
        "caption",
        "dt",
        "dd",
    }
)
_INLINE_STYLE_TAGS = frozenset(
    {"b", "strong", "i", "em", "code", "kbd", "samp", "sup", "sub", "u", "s", "del", "a", "span"}
)
_NESTED_CONTAINER_TAGS = frozenset({"ul", "ol", "dl", "table", "div", "section", "article"})
_INLINE_MEDIA_TAGS = frozenset({"img", "svg", "math", "picture"})
_CANDIDATE_BLOCK_TAGS = _BLOCK_TAGS | frozenset({"div"})


@dataclass
class _HtmlBlockBinding:
    block_id: str
    selector: str
    tag_name: str
    occurrence_index: int  # Index in deterministic traversal order


@dataclass
class ParsedHtmlDocument:
    """Canonical `DocumentIR` plus raw source text, encoding/EOL info, and block bindings."""

    source_path: Path | None
    raw_text: str
    encoding_info: TextEncodingInfo
    doc: DocumentIR
    bindings: dict[str, _HtmlBlockBinding] = field(default_factory=dict)
    parser: str = "lxml"


def _has_skip_ancestor(tag: Tag) -> bool:
    cur = tag.parent
    while isinstance(cur, Tag):
        if cur.name and cur.name.lower() in _SKIP_CONTAINER_TAGS:
            return True
        cur = cur.parent
    return False


def _has_direct_inline_text_html(tag: Tag) -> bool:
    for child in tag.children:
        if isinstance(child, NavigableString):
            if str(child).strip():
                return True
        elif isinstance(child, Tag):
            cname = (child.name or "").lower()
            if (
                cname in _BLOCK_TAGS
                or cname in _NESTED_CONTAINER_TAGS
                or cname in _SKIP_CONTAINER_TAGS
            ):
                continue
            if child.get_text().strip():
                return True
    return False


def _is_leaf_translatable_block(tag: Tag) -> bool:
    name = (tag.name or "").lower()
    if name not in _CANDIDATE_BLOCK_TAGS:
        return False
    if _has_skip_ancestor(tag):
        return False
    if name == "div":
        # Standalone leaf `<div>` with direct non-whitespace text and no nested blocks/divs
        if any(
            desc is not tag and not _has_skip_ancestor(desc)
            for desc in tag.find_all(_CANDIDATE_BLOCK_TAGS | _NESTED_CONTAINER_TAGS)
        ):
            return False
        return _has_direct_inline_text_html(tag)
    has_nested_block = any(
        desc is not tag and not _has_skip_ancestor(desc) for desc in tag.find_all(_BLOCK_TAGS)
    )
    if not has_nested_block:
        return True
    # Support nested `<li>Parent item<ul><li>Child</li></ul></li>`: keep `<li>` if it owns
    # direct leading inline text before its nested sub-list!
    return name == "li" and _has_direct_inline_text_html(tag)


def _extract_inline_spans_from_tag(
    tag: Tag,
    *,
    block_id: str,
) -> list[InlineSpan]:
    spans: list[InlineSpan] = []
    seq = 0

    def _next_sid() -> str:
        nonlocal seq
        sid = f"{block_id}_s{seq}"
        seq += 1
        return sid

    def _walk(node: Any, cur_style: TextStyle, cur_href: str | None, is_root: bool) -> None:
        if isinstance(node, NavigableString):
            txt = str(node)
            if not txt:
                return
            if cur_href:
                spans.append(
                    InlineSpan(
                        span_id=_next_sid(),
                        kind=SpanKind.LINK,
                        text=txt,
                        style=cur_style.model_copy(deep=True),
                        href=cur_href,
                    )
                )
            elif spans and spans[-1].kind == SpanKind.TEXT and spans[-1].style == cur_style:
                spans[-1].text += txt
            else:
                spans.append(
                    InlineSpan(
                        span_id=_next_sid(),
                        kind=SpanKind.TEXT,
                        text=txt,
                        style=cur_style.model_copy(deep=True),
                    )
                )
            return

        if not isinstance(node, Tag):
            return
        tname = (node.name or "").lower()
        if is_root and (tname in _BLOCK_TAGS or tname in _NESTED_CONTAINER_TAGS):
            return
        # Preserve inline media (`<img>`, `<svg>`, `<math>`) and empty internal anchors
        # (`<a id="sec1"></a>`, `<span id="page_42"/>`) atomically so cross-refs never break!
        is_empty_anchor = (
            tname in {"a", "span"}
            and not node.get_text().strip()
            and not node.find(_INLINE_MEDIA_TAGS)
            and bool(node.get("id") or node.get("name"))
        )
        if tname in _INLINE_MEDIA_TAGS or is_empty_anchor:
            spans.append(
                InlineSpan(
                    span_id=_next_sid(),
                    kind=SpanKind.LATEX_COMMAND,
                    text="",
                    raw_source=str(node),
                    translatable=False,
                )
            )
            return
        if tname in _SKIP_CONTAINER_TAGS:
            return
        if tname == "br":
            spans.append(
                InlineSpan(
                    span_id=_next_sid(),
                    kind=SpanKind.TEXT,
                    text="\n",
                    style=cur_style.model_copy(deep=True),
                )
            )
            return

        next_style = cur_style.model_copy(deep=True)
        next_href = cur_href
        if tname in {"b", "strong"}:
            next_style.bold = True
        elif tname in {"i", "em"}:
            next_style.italic = True
        elif tname in {"code", "kbd", "samp"}:
            next_style.monospace = True
        elif tname == "sup" and not next_style.subscript:
            next_style.superscript = True
        elif tname == "sub" and not next_style.superscript:
            next_style.subscript = True
        elif tname == "u":
            next_style.underline = True
        elif tname in {"s", "del"}:
            next_style.strikethrough = True
        elif tname == "a":
            href_val = node.get("href")
            if isinstance(href_val, str) and href_val.strip():
                next_href = href_val.strip()

        for child in node.children:
            _walk(child, next_style, next_href, False)

    for child in tag.children:
        _walk(child, TextStyle(), None, True)

    return spans


def _tag_to_block_type(tag_name: str) -> tuple[BlockType, int | None]:
    low = tag_name.lower()
    if low == "title":
        return BlockType.TITLE, 1
    if low in {"h1", "h2", "h3", "h4", "h5", "h6"}:
        return BlockType.HEADING, int(low[1])
    if low == "li":
        return BlockType.LIST_ITEM, None
    if low == "blockquote":
        return BlockType.QUOTE, None
    if low in {"figcaption", "caption"}:
        return BlockType.CAPTION, None
    return BlockType.PARAGRAPH, None


def _iter_leaf_blocks(soup: BeautifulSoup) -> list[Tag]:
    return [
        tag for tag in soup.find_all(_CANDIDATE_BLOCK_TAGS) if _is_leaf_translatable_block(tag)
    ]


def parse_html_string_to_ir(
    raw_text: str,
    *,
    encoding_info: TextEncodingInfo | None = None,
    source_path: Path | None = None,
    source_lang: str = "auto",
    target_lang: str = "zh",
    parser: str = "lxml",
) -> ParsedHtmlDocument:
    """Parse an HTML/XHTML string into Canonical `DocumentIR`."""
    enc_info = encoding_info or TextEncodingInfo(encoding="utf-8", bom=b"", eol="\n")
    soup = BeautifulSoup(raw_text, parser)
    leaf_tags = _iter_leaf_blocks(soup)

    blocks: list[BlockNode] = []
    bindings: dict[str, _HtmlBlockBinding] = {}
    sections: list[SectionNode] = []
    sec_stack: list[SectionNode] = []
    sec_seq = 0
    doc_title: str | None = None

    for occ_idx, tag in enumerate(leaf_tags):
        tname = (tag.name or "p").lower()
        bid = f"html_b{occ_idx}"
        spans = _extract_inline_spans_from_tag(tag, block_id=bid)
        plain = "".join(s.text for s in spans).strip()
        if not plain:
            continue

        btype, h_lvl = _tag_to_block_type(tname)
        if btype == BlockType.TITLE and doc_title is None:
            doc_title = plain

        translatable = should_translate_text(
            plain, source_lang=source_lang, target_lang=target_lang
        )
        sel = f"html/{tname}[{occ_idx}]"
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
                    xpath_or_selector=sel,
                )
            ],
            metadata={"tag_name": tname, "occurrence_index": occ_idx},
        )
        blocks.append(blk)
        bindings[bid] = _HtmlBlockBinding(
            block_id=bid,
            selector=sel,
            tag_name=tname,
            occurrence_index=occ_idx,
        )

        if btype == BlockType.HEADING:
            lvl = h_lvl or 1
            while sec_stack and sec_stack[-1].level >= lvl:
                sec_stack.pop()
            parent = sec_stack[-1] if sec_stack else None
            sid = f"sec_{sec_seq}"
            sec_seq += 1
            sec = SectionNode(
                section_id=sid,
                title=plain,
                level=lvl,
                parent_id=parent.section_id if parent else None,
            )
            if parent is not None:
                parent.child_ids.append(sid)
            sections.append(sec)
            sec_stack.append(sec)
        if sec_stack:
            blk.section_id = sec_stack[-1].section_id
            sec_stack[-1].block_ids.append(bid)

    eff_src = source_lang
    if eff_src == "auto":
        sample = "\n".join(b.plain_text() for b in blocks[:20] if b.translatable)
        eff_src = detect_language(sample)

    sha = sha256_bytes(raw_text.encode("utf-8"))
    doc_ir = DocumentIR(
        doc_id=f"html_{sha[:16]}",
        metadata=DocumentMetadata(
            title=doc_title or (source_path.stem if source_path else "document"),
            source_lang=eff_src,
            target_lang=target_lang,
            track=TrackType.HTML,
            source_path=str(source_path) if source_path else None,
            source_sha256=sha,
        ),
        sections=sections,
        blocks=blocks,
    )
    return ParsedHtmlDocument(
        source_path=source_path,
        raw_text=raw_text,
        encoding_info=enc_info,
        doc=doc_ir,
        bindings=bindings,
        parser=parser,
    )


def parse_html_to_ir(
    html_path: str | Path,
    *,
    source_lang: str = "auto",
    target_lang: str = "zh",
) -> ParsedHtmlDocument:
    """Load and parse an HTML file preserving exact encoding/BOM/EOL (#27)."""
    path = Path(html_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"HTML file not found: {path}")
    raw_bytes = path.read_bytes()
    text, enc_info = detect_encoding_and_eol(raw_bytes)
    return parse_html_string_to_ir(
        text,
        encoding_info=enc_info,
        source_path=path,
        source_lang=source_lang,
        target_lang=target_lang,
    )


def _build_inline_nodes_from_spans(
    soup: BeautifulSoup,
    spans: list[InlineSpan],
    *,
    strip_ids: bool = False,
) -> list[Any]:
    """Build BeautifulSoup inline DOM nodes preserving inline `<img>` media and `<br/>` breaks."""
    nodes: list[Any] = []
    for sp in spans:
        if sp.kind == SpanKind.LATEX_COMMAND and sp.raw_source:
            frag = BeautifulSoup(sp.raw_source, "html.parser")
            for ch in list(frag.contents):
                if strip_ids and isinstance(ch, Tag):
                    cname = (ch.name or "").lower()
                    # Original sibling already owns empty anchor `#id` bookmarks; skip duplicate!
                    if (
                        cname in {"a", "span"}
                        and not ch.get_text().strip()
                        and not ch.find(_INLINE_MEDIA_TAGS)
                    ):
                        continue
                    ch.attrs.pop("id", None)
                    for desc in ch.find_all(True):
                        desc.attrs.pop("id", None)
                nodes.append(ch.extract())
            continue
        if not sp.text:
            continue

        def _text_to_nodes(txt: str) -> list[Any]:
            parts = txt.split("\n")
            res: list[Any] = []
            for idx, part in enumerate(parts):
                if idx > 0:
                    res.append(soup.new_tag("br"))
                if part:
                    res.append(NavigableString(part))
            return res

        inner_nodes = _text_to_nodes(sp.text)
        wrap_specs: list[tuple[str, dict[str, Any]]] = []
        if sp.style.monospace:
            wrap_specs.append(("code", {}))
        if sp.style.bold:
            wrap_specs.append(("strong", {}))
        if sp.style.italic:
            wrap_specs.append(("em", {}))
        if sp.style.underline:
            wrap_specs.append(("u", {}))
        if sp.style.strikethrough:
            wrap_specs.append(("del", {}))
        if sp.style.superscript:
            wrap_specs.append(("sup", {}))
        elif sp.style.subscript:
            wrap_specs.append(("sub", {}))
        if sp.href:
            wrap_specs.append(("a", {"href": sp.href}))

        if not wrap_specs:
            nodes.extend(inner_nodes)
        else:
            cur_children = inner_nodes
            for wname, wattrs in wrap_specs:
                w = soup.new_tag(wname, attrs=wattrs)
                for ch in cur_children:
                    w.append(ch)
                cur_children = [w]
            nodes.extend(cur_children)
    return nodes


def _populate_tag_from_spans(
    soup: BeautifulSoup,
    target_tag: Tag,
    spans: list[InlineSpan],
    *,
    strip_ids: bool = False,
) -> None:
    """Replace direct inline children of `target_tag`, keeping nested `<ul>`/`<ol>` blocks."""
    nested_blocks: list[Tag] = []
    for child in list(target_tag.children):
        if isinstance(child, Tag) and (
            (child.name or "").lower() in _BLOCK_TAGS
            or (child.name or "").lower() in _NESTED_CONTAINER_TAGS
        ):
            nested_blocks.append(child)
        else:
            child.extract()

    new_nodes = _build_inline_nodes_from_spans(soup, spans, strip_ids=strip_ids)
    if nested_blocks:
        anchor = nested_blocks[0]
        for node in new_nodes:
            anchor.insert_before(node)
    else:
        for node in new_nodes:
            target_tag.append(node)


def render_html_string_from_ir(
    parsed: ParsedHtmlDocument,
    *,
    mode: FormatMode = "translated",
) -> str:
    """Reconstruct HTML string from translated `DocumentIR` in `translated` or `bilingual` mode."""
    soup = BeautifulSoup(parsed.raw_text, parsed.parser)
    leaf_tags = _iter_leaf_blocks(soup)

    by_occ: dict[int, BlockNode] = {}
    for blk in parsed.doc.blocks:
        if not blk.translatable or blk.translated_spans is None:
            continue
        if not any((s.text or "").strip() for s in blk.translated_spans):
            continue
        bnd = parsed.bindings.get(blk.block_id)
        if bnd is not None:
            by_occ[bnd.occurrence_index] = blk

    for occ_idx, tag in enumerate(leaf_tags):
        blk = by_occ.get(occ_idx)
        if blk is None or blk.translated_spans is None:
            continue
        tname = (tag.name or "").lower()
        if mode == "translated" or tname == "title":
            if tname == "title" and mode == "bilingual":
                src_t = blk.plain_text().strip()
                tr_t = (blk.translated_plain_text() or "").strip()
                tag.string = f"{src_t} / {tr_t}" if tr_t else src_t
            else:
                _populate_tag_from_spans(soup, tag, blk.translated_spans)
        elif mode == "bilingual":
            if tname in {"td", "th", "li", "dt", "dd"}:
                # Inside cells/list items, insert translated div BEFORE any nested `<ul>`/`<ol>`
                tr_div = soup.new_tag("div", attrs={"class": "pt-bilingual-tr"})
                _populate_tag_from_spans(soup, tr_div, blk.translated_spans, strip_ids=True)
                nested_sub = next(
                    (
                        c
                        for c in tag.children
                        if isinstance(c, Tag)
                        and (
                            (c.name or "").lower() in _BLOCK_TAGS
                            or (c.name or "").lower() in _NESTED_CONTAINER_TAGS
                        )
                    ),
                    None,
                )
                if nested_sub is not None:
                    nested_sub.insert_before(tr_div)
                else:
                    tag.append(tr_div)
            else:
                clone_attrs = dict(tag.attrs)
                clone_attrs.pop("id", None)  # Avoid duplicate HTML id attributes!
                existing_cls = clone_attrs.get("class")
                if isinstance(existing_cls, list):
                    clone_attrs["class"] = [*existing_cls, "pt-bilingual-tr"]
                elif isinstance(existing_cls, str) and existing_cls.strip():
                    clone_attrs["class"] = f"{existing_cls} pt-bilingual-tr"
                else:
                    clone_attrs["class"] = ["pt-bilingual-tr"]
                clone = soup.new_tag(tag.name or "div", attrs=clone_attrs)
                _populate_tag_from_spans(soup, clone, blk.translated_spans, strip_ids=True)
                tag.insert_after(clone)
        else:
            raise ValueError(f"Unsupported HTML mode: {mode!r}")

    return str(soup)


def write_html_from_ir(
    parsed: ParsedHtmlDocument,
    output_path: str | Path,
    *,
    mode: FormatMode = "translated",
) -> Path:
    """Persist translated/bilingual HTML atomically preserving exact BOM & EOL (#27, #33)."""
    rendered = render_html_string_from_ir(parsed, mode=mode)
    payload = encode_preserving_encoding_and_eol(rendered, parsed.encoding_info)
    return atomic_write_bytes(output_path, payload)
