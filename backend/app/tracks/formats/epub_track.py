"""Track C · EPUB parser & lossless archive writeback engine (`zipfile` + `lxml`).

Preserves the complete EPUB OCF archive structure:
- First ZIP entry `mimetype` stored strictly uncompressed (`ZIP_STORED`),
- `META-INF/container.xml`, OPF manifest/spine, CSS, fonts, images, and metadata verbatim,
- Translates spine XHTML documents (with rich inline tags preserved) + NCX (`toc.ncx`)
  and EPUB3 `nav.xhtml` TOC labels in both `translated` and `bilingual` modes atomically (#33).
"""

from __future__ import annotations

import copy
import io
import posixpath
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from lxml import etree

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

from .common import FormatMode, atomic_write_bytes, sha256_file

_XHTML_BLOCK_LOCAL_TAGS = frozenset(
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
_XHTML_SKIP_LOCAL_TAGS = frozenset({"script", "style", "pre", "svg", "math"})
_XHTML_NESTED_LIST_TAGS = frozenset({"ul", "ol", "dl", "table", "div", "section"})
_XHTML_INLINE_MEDIA_TAGS = frozenset({"img", "svg", "math", "image"})
_DOCTYPE_RE = re.compile(rb"<!DOCTYPE\s+[^>]+>", re.IGNORECASE)


def _local_name(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _tag_ns(tag: Any) -> str:
    if isinstance(tag, str) and tag.startswith("{") and "}" in tag:
        return tag.split("}", 1)[0][1:]
    return ""


def _qname(ns: str, local: str) -> str:
    return f"{{{ns}}}{local}" if ns else local


@dataclass
class _EpubItemBinding:
    block_id: str
    archive_path: str
    kind: str  # "xhtml" | "ncx_label"
    occurrence_index: int


@dataclass
class ParsedEpubDocument:
    """Canonical `DocumentIR` plus EPUB archive path & XHTML/NCX element bindings."""

    source_path: Path
    doc: DocumentIR
    opf_path: str
    spine_paths: list[str] = field(default_factory=list)
    ncx_path: str | None = None
    bindings: dict[str, _EpubItemBinding] = field(default_factory=dict)


def _resolve_zip_entry(opf_dir: str, href: str, namelist: set[str]) -> str:
    """Resolve an OPF manifest URI `href` (handling percent-encoding like `%20`) to a ZIP path."""
    raw_full = (
        posixpath.normpath(posixpath.join(opf_dir, href))
        if opf_dir
        else posixpath.normpath(href)
    )
    if raw_full in namelist:
        return raw_full
    decoded_href = unquote(href)
    decoded_full = (
        posixpath.normpath(posixpath.join(opf_dir, decoded_href))
        if opf_dir
        else posixpath.normpath(decoded_href)
    )
    if decoded_full in namelist:
        return decoded_full
    return decoded_full


def _resolve_epub_manifest(
    zf: zipfile.ZipFile,
) -> tuple[str, list[str], str | None, str | None]:
    """Read `META-INF/container.xml` and OPF to locate spine XHTML files, NCX, and title."""
    namelist = set(zf.namelist())
    container_bytes = zf.read("META-INF/container.xml")
    c_root = etree.fromstring(container_bytes)
    rootfile_el = c_root.find(".//{*}rootfile")
    if rootfile_el is None or not rootfile_el.get("full-path"):
        raise ValueError("Invalid EPUB: missing rootfile full-path in META-INF/container.xml.")
    raw_opf = rootfile_el.get("full-path", "").lstrip("/")
    opf_path = raw_opf if raw_opf in namelist else unquote(raw_opf)
    opf_dir = posixpath.dirname(opf_path)

    opf_root = etree.fromstring(zf.read(opf_path))
    title_el = opf_root.find(".//{*}metadata/{*}title")
    doc_title = (title_el.text or "").strip() if title_el is not None else None

    manifest_map: dict[str, tuple[str, str, str]] = {}  # id -> (full_path, media_type, props)
    ncx_path: str | None = None
    nav_paths: list[str] = []

    for item in opf_root.findall(".//{*}manifest/{*}item"):
        iid = item.get("id") or ""
        href = item.get("href") or ""
        mtype = (item.get("media-type") or "").lower()
        props = (item.get("properties") or "").lower()
        if not href:
            continue
        full = _resolve_zip_entry(opf_dir, href, namelist)
        manifest_map[iid] = (full, mtype, props)
        if mtype == "application/x-dtbncx+xml" or full.lower().endswith(".ncx"):
            ncx_path = full
        if "nav" in props.split():
            nav_paths.append(full)

    spine_paths: list[str] = []
    seen_paths: set[str] = set()
    spine_el = opf_root.find(".//{*}spine")
    if spine_el is not None:
        toc_id = spine_el.get("toc")
        if toc_id and toc_id in manifest_map:
            ncx_path = manifest_map[toc_id][0]
        for itemref in spine_el.findall("{*}itemref"):
            idref = itemref.get("idref") or ""
            if idref in manifest_map:
                fpath, mtype, _props = manifest_map[idref]
                if fpath not in seen_paths and (
                    "html" in mtype or fpath.lower().endswith((".xhtml", ".html", ".htm"))
                ):
                    seen_paths.add(fpath)
                    spine_paths.append(fpath)

    # Include EPUB3 nav.xhtml if not already in spine so TOC links are also translated
    for np in nav_paths:
        if np not in seen_paths and np in namelist:
            seen_paths.add(np)
            spine_paths.append(np)

    return opf_path, spine_paths, ncx_path, doc_title


def _has_xhtml_skip_ancestor(el: etree._Element) -> bool:
    cur = el.getparent()
    while cur is not None:
        if _local_name(cur.tag) in _XHTML_SKIP_LOCAL_TAGS:
            return True
        cur = cur.getparent()
    return False


def _has_ancestor_local(el: etree._Element, names: frozenset[str]) -> bool:
    cur = el.getparent()
    while cur is not None:
        if _local_name(cur.tag) in names:
            return True
        cur = cur.getparent()
    return False


def _has_direct_inline_text(el: etree._Element) -> bool:
    """Return True if `el` has non-whitespace text outside nested block/list containers."""
    if el.text and el.text.strip():
        return True
    for child in el:
        cname = _local_name(child.tag)
        if cname in _XHTML_BLOCK_LOCAL_TAGS or cname in _XHTML_NESTED_LIST_TAGS:
            if child.tail and child.tail.strip():
                return True
            continue
        if cname in _XHTML_SKIP_LOCAL_TAGS:
            if child.tail and child.tail.strip():
                return True
            continue
        if "".join(child.itertext()).strip():
            return True
        if child.tail and child.tail.strip():
            return True
    return False


def _is_leaf_xhtml_block(el: etree._Element) -> bool:
    lname = _local_name(el.tag)
    if lname not in _XHTML_BLOCK_LOCAL_TAGS and lname != "div":
        return False
    if _has_xhtml_skip_ancestor(el):
        return False
    if lname == "div":
        # Standalone leaf `<div>` with direct inline text and no nested blocks/containers
        for desc in el.iter():
            if desc is el:
                continue
            dname = _local_name(desc.tag)
            if (
                dname in _XHTML_BLOCK_LOCAL_TAGS or dname in _XHTML_NESTED_LIST_TAGS
            ) and not _has_xhtml_skip_ancestor(desc):
                return False
        return _has_direct_inline_text(el)
    has_nested_block = False
    for desc in el.iter():
        if desc is el:
            continue
        if _local_name(desc.tag) in _XHTML_BLOCK_LOCAL_TAGS and not _has_xhtml_skip_ancestor(desc):
            has_nested_block = True
            break
    if not has_nested_block:
        return True
    # Support nested `<li>Parent text<ul><li>Child</li></ul></li>`: allow `<li>` if it owns
    # direct leading inline text before its nested sub-list!
    return lname == "li" and _has_direct_inline_text(el)


def _iter_leaf_xhtml_blocks(root: etree._Element) -> list[etree._Element]:
    return [el for el in root.iter() if _is_leaf_xhtml_block(el)]


def _extract_xhtml_inline_spans(el: etree._Element, *, block_id: str) -> list[InlineSpan]:
    spans: list[InlineSpan] = []
    seq = 0

    def _next_sid() -> str:
        nonlocal seq
        sid = f"{block_id}_s{seq}"
        seq += 1
        return sid

    def _append_text(txt: str | None, style: TextStyle, href: str | None) -> None:
        if not txt:
            return
        if href:
            spans.append(
                InlineSpan(
                    span_id=_next_sid(),
                    kind=SpanKind.LINK,
                    text=txt,
                    style=style.model_copy(deep=True),
                    href=href,
                )
            )
        elif spans and spans[-1].kind == SpanKind.TEXT and spans[-1].style == style:
            spans[-1].text += txt
        else:
            spans.append(
                InlineSpan(
                    span_id=_next_sid(),
                    kind=SpanKind.TEXT,
                    text=txt,
                    style=style.model_copy(deep=True),
                )
            )

    def _walk(node: etree._Element, style: TextStyle, href: str | None, is_root: bool) -> None:
        _append_text(node.text, style, href)
        for child in node:
            cname = _local_name(child.tag)
            # Stop at nested block/list containers (e.g. `<ul>`/`<ol>` inside `<li>`)
            if is_root and (cname in _XHTML_BLOCK_LOCAL_TAGS or cname in _XHTML_NESTED_LIST_TAGS):
                continue
            # Preserve inline media (`<img>`, `<svg>`, `<math>`) and empty internal anchors
            # (`<a id="sec1"/>`, `<span id="page_42" epub:type="pagebreak"/>`) atomically!
            is_empty_anchor = (
                cname in {"a", "span"}
                and not "".join(child.itertext()).strip()
                and not any(
                    _local_name(d.tag) in _XHTML_INLINE_MEDIA_TAGS
                    for d in child.iter()
                    if d is not child
                )
                and bool(child.get("id") or child.get("name"))
            )
            if cname in _XHTML_INLINE_MEDIA_TAGS or is_empty_anchor:
                clone_m = copy.deepcopy(child)
                clone_m.tail = None
                raw_xml = etree.tostring(clone_m, encoding="unicode")
                spans.append(
                    InlineSpan(
                        span_id=_next_sid(),
                        kind=SpanKind.LATEX_COMMAND,
                        text="",
                        raw_source=raw_xml,
                        translatable=False,
                    )
                )
                _append_text(child.tail, style, href)
                continue
            if cname in _XHTML_SKIP_LOCAL_TAGS:
                _append_text(child.tail, style, href)
                continue
            if cname == "br":
                _append_text("\n", style, href)
                _append_text(child.tail, style, href)
                continue
            child_style = style.model_copy(deep=True)
            child_href = href
            if cname in {"b", "strong"}:
                child_style.bold = True
            elif cname in {"i", "em"}:
                child_style.italic = True
            elif cname in {"code", "kbd", "samp"}:
                child_style.monospace = True
            elif cname == "sup" and not child_style.subscript:
                child_style.superscript = True
            elif cname == "sub" and not child_style.superscript:
                child_style.subscript = True
            elif cname == "u":
                child_style.underline = True
            elif cname in {"s", "del"}:
                child_style.strikethrough = True
            elif cname == "a" and child.get("href"):
                child_href = str(child.get("href"))
            _walk(child, child_style, child_href, False)
            _append_text(child.tail, style, href)

    _walk(el, TextStyle(), None, True)
    return spans


def _parse_xml_strict_or_recover(data: bytes) -> etree._Element:
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    return etree.fromstring(data, parser=parser)


def parse_epub_to_ir(
    epub_path: str | Path,
    *,
    source_lang: str = "auto",
    target_lang: str = "zh",
) -> ParsedEpubDocument:
    """Parse an EPUB archive (spine XHTML + NCX/nav TOC) into Canonical `DocumentIR`."""
    path = Path(epub_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"EPUB file not found: {path}")

    blocks: list[BlockNode] = []
    bindings: dict[str, _EpubItemBinding] = {}
    sections: list[SectionNode] = []
    seq = 0

    def _next_bid(prefix: str) -> str:
        nonlocal seq
        bid = f"epub_{prefix}{seq}"
        seq += 1
        return bid

    with zipfile.ZipFile(path, "r") as zf:
        opf_path, spine_paths, ncx_path, doc_title = _resolve_epub_manifest(zf)
        namelist = set(zf.namelist())

        # 1. Spine XHTML chapters (and EPUB3 nav.xhtml)
        for ch_idx, item_path in enumerate(spine_paths):
            if item_path not in namelist:
                continue
            root = _parse_xml_strict_or_recover(zf.read(item_path))
            leaf_blocks = _iter_leaf_xhtml_blocks(root)
            sec_id = f"epub_ch_{ch_idx}"
            ch_title = Path(item_path).stem
            ch_block_ids: list[str] = []

            for occ_idx, el in enumerate(leaf_blocks):
                lname = _local_name(el.tag)
                bid = _next_bid("x")
                spans = _extract_xhtml_inline_spans(el, block_id=bid)
                plain = "".join(s.text for s in spans).strip()
                if not plain:
                    continue

                if lname == "title":
                    btype, h_lvl = BlockType.TITLE, 1
                    ch_title = plain
                elif lname in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                    btype, h_lvl = BlockType.HEADING, int(lname[1])
                    if ch_title == Path(item_path).stem:
                        ch_title = plain
                elif lname == "li":
                    btype, h_lvl = BlockType.LIST_ITEM, None
                elif lname == "blockquote":
                    btype, h_lvl = BlockType.QUOTE, None
                elif lname in {"figcaption", "caption"}:
                    btype, h_lvl = BlockType.CAPTION, None
                else:
                    btype, h_lvl = BlockType.PARAGRAPH, None

                translatable = should_translate_text(
                    plain, source_lang=source_lang, target_lang=target_lang
                )
                sel = f"{item_path}//{lname}[{occ_idx}]"
                blk = BlockNode(
                    block_id=bid,
                    block_type=btype,
                    section_id=sec_id,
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
                    metadata={"archive_path": item_path, "tag_name": lname},
                )
                blocks.append(blk)
                ch_block_ids.append(bid)
                bindings[bid] = _EpubItemBinding(
                    block_id=bid,
                    archive_path=item_path,
                    kind="xhtml",
                    occurrence_index=occ_idx,
                )

            sections.append(
                SectionNode(
                    section_id=sec_id,
                    title=ch_title,
                    level=1,
                    block_ids=ch_block_ids,
                )
            )

        # 2. NCX navigation labels (`toc.ncx`)
        if ncx_path and ncx_path in namelist:
            ncx_root = _parse_xml_strict_or_recover(zf.read(ncx_path))
            nav_texts = ncx_root.findall(".//{*}navLabel/{*}text")
            for occ_idx, txt_el in enumerate(nav_texts):
                label = (txt_el.text or "").strip()
                if not label:
                    continue
                bid = _next_bid("ncx")
                translatable = should_translate_text(
                    label, source_lang=source_lang, target_lang=target_lang
                )
                blk = BlockNode(
                    block_id=bid,
                    block_type=BlockType.HEADING,
                    heading_level=2,
                    reading_order=len(blocks),
                    spans=[InlineSpan(span_id=f"{bid}_s0", kind=SpanKind.TEXT, text=label)],
                    translatable=translatable,
                    non_translatable_reason=None if translatable else "non_translatable",
                    anchors=[
                        SourceAnchor(
                            kind=AnchorKind.DOM_PATH,
                            order=0,
                            xpath_or_selector=f"{ncx_path}//navLabel/text[{occ_idx}]",
                        )
                    ],
                    metadata={"archive_path": ncx_path, "ncx": True},
                )
                blocks.append(blk)
                bindings[bid] = _EpubItemBinding(
                    block_id=bid,
                    archive_path=ncx_path,
                    kind="ncx_label",
                    occurrence_index=occ_idx,
                )

    eff_src = source_lang
    if eff_src == "auto":
        sample = "\n".join(b.plain_text() for b in blocks[:20] if b.translatable)
        eff_src = detect_language(sample)

    sha = sha256_file(path)
    doc_ir = DocumentIR(
        doc_id=f"epub_{sha[:16]}",
        metadata=DocumentMetadata(
            title=doc_title or path.stem,
            source_lang=eff_src,
            target_lang=target_lang,
            track=TrackType.EPUB,
            source_path=str(path),
            source_sha256=sha,
        ),
        sections=sections,
        blocks=blocks,
    )
    return ParsedEpubDocument(
        source_path=path,
        doc=doc_ir,
        opf_path=opf_path,
        spine_paths=spine_paths,
        ncx_path=ncx_path,
        bindings=bindings,
    )


def _append_spans_to_xhtml_container(
    container: etree._Element,
    spans: list[InlineSpan],
    *,
    ns: str,
    insert_before_index: int | None = None,
    strip_ids: bool = False,
) -> None:
    """Append styled spans, inline `<img/>`/`<svg/>` media, and `<br/>` nodes into `container`."""
    pos = insert_before_index
    last_child: etree._Element | None = None

    def _insert_elem(elem: etree._Element) -> None:
        nonlocal pos, last_child
        if pos is None:
            container.append(elem)
        else:
            container.insert(pos, elem)
            pos += 1
        last_child = elem

    def _append_text_with_br(target_el: etree._Element | None, text: str, is_tail: bool) -> None:
        parts = text.split("\n")
        for idx, part in enumerate(parts):
            if idx > 0:
                br = etree.Element(_qname(ns, "br"))
                if target_el is None:
                    _insert_elem(br)
                else:
                    target_el.append(br)
                    if part:
                        br.tail = (br.tail or "") + part
                    continue
            if part:
                if target_el is None:
                    if last_child is None:
                        container.text = (container.text or "") + part
                    else:
                        last_child.tail = (last_child.tail or "") + part
                elif is_tail:
                    target_el.tail = (target_el.tail or "") + part
                else:
                    target_el.text = (target_el.text or "") + part

    for sp in spans:
        if sp.kind == SpanKind.LATEX_COMMAND and sp.raw_source:
            try:
                media_el = _parse_xml_strict_or_recover(sp.raw_source.encode("utf-8"))
                if strip_ids:
                    m_local = _local_name(media_el.tag)
                    if (
                        m_local in {"a", "span"}
                        and not "".join(media_el.itertext()).strip()
                        and not any(
                            _local_name(d.tag) in _XHTML_INLINE_MEDIA_TAGS
                            for d in media_el.iter()
                            if d is not media_el
                        )
                    ):
                        continue
                    for d_el in media_el.iter():
                        d_el.attrib.pop("id", None)
                _insert_elem(media_el)
            except Exception:
                pass
            continue
        if not sp.text:
            continue
        wrap_tags: list[tuple[str, dict[str, str]]] = []
        if sp.href:
            wrap_tags.append(("a", {"href": sp.href}))
        if sp.style.bold:
            wrap_tags.append(("strong", {}))
        if sp.style.italic:
            wrap_tags.append(("em", {}))
        if sp.style.monospace:
            wrap_tags.append(("code", {}))
        if sp.style.superscript:
            wrap_tags.append(("sup", {}))
        elif sp.style.subscript:
            wrap_tags.append(("sub", {}))
        if sp.style.underline:
            wrap_tags.append(("u", {}))
        if sp.style.strikethrough:
            wrap_tags.append(("del", {}))

        if not wrap_tags:
            _append_text_with_br(None, sp.text, False)
        else:
            root_wrap: etree._Element | None = None
            cur_wrap: etree._Element | None = None
            for wtag, wattrs in wrap_tags:
                created = etree.Element(_qname(ns, wtag), **wattrs)
                if root_wrap is None:
                    root_wrap = created
                else:
                    assert cur_wrap is not None
                    cur_wrap.append(created)
                cur_wrap = created
            assert root_wrap is not None and cur_wrap is not None
            _append_text_with_br(cur_wrap, sp.text, False)
            _insert_elem(root_wrap)


def _populate_xhtml_element_from_spans(
    el: etree._Element,
    spans: list[InlineSpan],
    *,
    strip_ids: bool = False,
) -> None:
    """Replace direct inline content of `el`, preserving any nested sub-lists (`<ul>`/`<ol>`)."""
    ns = _tag_ns(el.tag)
    nested_blocks: list[etree._Element] = []
    for ch in list(el):
        cname = _local_name(ch.tag)
        if cname in _XHTML_BLOCK_LOCAL_TAGS or cname in _XHTML_NESTED_LIST_TAGS:
            nested_blocks.append(ch)
        else:
            el.remove(ch)
    el.text = None
    insert_idx = el.index(nested_blocks[0]) if nested_blocks else None
    _append_spans_to_xhtml_container(
        el, spans, ns=ns, insert_before_index=insert_idx, strip_ids=strip_ids
    )


def write_epub_from_ir(
    parsed: ParsedEpubDocument,
    output_path: str | Path,
    *,
    mode: FormatMode = "translated",
) -> Path:
    """Losslessly rebuild EPUB archive with `mimetype` uncompressed first entry (#33)."""
    # Group translated blocks by (archive_path, kind) -> occurrence_index -> BlockNode
    xhtml_updates: dict[str, dict[int, BlockNode]] = {}
    ncx_updates: dict[str, dict[int, BlockNode]] = {}
    for blk in parsed.doc.blocks:
        if not blk.translatable or blk.translated_spans is None:
            continue
        if not any((s.text or "").strip() for s in blk.translated_spans):
            continue
        bnd = parsed.bindings.get(blk.block_id)
        if bnd is None:
            continue
        if bnd.kind == "xhtml":
            xhtml_updates.setdefault(bnd.archive_path, {})[bnd.occurrence_index] = blk
        elif bnd.kind == "ncx_label":
            ncx_updates.setdefault(bnd.archive_path, {})[bnd.occurrence_index] = blk

    out_buf = io.BytesIO()
    with (
        zipfile.ZipFile(parsed.source_path, "r") as zin,
        zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zout,
    ):
        infos = zin.infolist()
        # OCF Spec: `mimetype` MUST be the very first entry, uncompressed (`ZIP_STORED`)
        mimetype_info = next((i for i in infos if i.filename == "mimetype"), None)
        if mimetype_info is not None:
            zout.writestr(
                zipfile.ZipInfo("mimetype"),
                zin.read("mimetype"),
                compress_type=zipfile.ZIP_STORED,
            )

        for info in infos:
            fname = info.filename
            if fname == "mimetype":
                continue
            raw = zin.read(fname)

            if fname in xhtml_updates:
                doctype_m = _DOCTYPE_RE.search(raw[:512])
                orig_doctype = (
                    doctype_m.group(0).decode("utf-8", errors="ignore") if doctype_m else None
                )
                root = _parse_xml_strict_or_recover(raw)
                leaf_blocks = _iter_leaf_xhtml_blocks(root)
                upd_map = xhtml_updates[fname]
                for occ_idx, el in enumerate(leaf_blocks):
                    blk = upd_map.get(occ_idx)
                    if blk is None or blk.translated_spans is None:
                        continue
                    lname = _local_name(el.tag)
                    in_nav = _has_ancestor_local(el, frozenset({"nav"}))
                    if mode == "translated" or lname == "title":
                        if lname == "title" and mode == "bilingual":
                            src_t = blk.plain_text().strip()
                            tr_t = (blk.translated_plain_text() or "").strip()
                            el.text = f"{src_t} / {tr_t}" if tr_t else src_t
                        else:
                            _populate_xhtml_element_from_spans(el, blk.translated_spans)
                    elif mode == "bilingual":
                        ns = _tag_ns(el.tag)
                        if in_nav and lname == "li":
                            # EPUB3 Navigation Document spec: `nav > ol > li` may only contain
                            # `<a>` or `<span>` (+ optional nested `<ol>`), NEVER `<div>`!
                            anchor_el = next(
                                (c for c in el if _local_name(c.tag) in {"a", "span"}), None
                            )
                            tr_t = (blk.translated_plain_text() or "").strip()
                            if anchor_el is not None and tr_t:
                                src_t = "".join(anchor_el.itertext()).strip()
                                anchor_el.text = f"{src_t} / {tr_t}" if src_t else tr_t
                                for sub_c in list(anchor_el):
                                    anchor_el.remove(sub_c)
                            elif tr_t:
                                el.text = f"{(el.text or '').strip()} / {tr_t}".strip()
                        elif lname in {"td", "th", "li", "dt", "dd"}:
                            tr_div = etree.Element(
                                _qname(ns, "div"), **{"class": "pt-bilingual-tr"}
                            )
                            _populate_xhtml_element_from_spans(
                                tr_div, blk.translated_spans, strip_ids=True
                            )
                            nested_sub = next(
                                (
                                    c
                                    for c in el
                                    if _local_name(c.tag) in _XHTML_BLOCK_LOCAL_TAGS
                                    or _local_name(c.tag) in _XHTML_NESTED_LIST_TAGS
                                ),
                                None,
                            )
                            if nested_sub is not None:
                                el.insert(el.index(nested_sub), tr_div)
                            else:
                                el.append(tr_div)
                        else:
                            clone = copy.deepcopy(el)
                            clone.attrib.pop("id", None)
                            old_cls = clone.get("class", "").strip()
                            clone.set(
                                "class",
                                f"{old_cls} pt-bilingual-tr".strip(),
                            )
                            _populate_xhtml_element_from_spans(
                                clone, blk.translated_spans, strip_ids=True
                            )
                            parent = el.getparent()
                            if parent is not None:
                                parent.insert(parent.index(el) + 1, clone)
                    else:
                        raise ValueError(f"Unsupported EPUB mode: {mode!r}")
                raw = etree.tostring(
                    root,
                    encoding="utf-8",
                    xml_declaration=True,
                    doctype=orig_doctype,
                )

            elif fname in ncx_updates:
                ncx_root = _parse_xml_strict_or_recover(raw)
                nav_texts = ncx_root.findall(".//{*}navLabel/{*}text")
                upd_map = ncx_updates[fname]
                for occ_idx, txt_el in enumerate(nav_texts):
                    blk = upd_map.get(occ_idx)
                    if blk is None or blk.translated_spans is None:
                        continue
                    tr_txt = (blk.translated_plain_text() or "").strip()
                    if not tr_txt:
                        continue
                    if mode == "bilingual":
                        src_txt = (txt_el.text or "").strip()
                        txt_el.text = f"{src_txt} / {tr_txt}"
                    else:
                        txt_el.text = tr_txt
                raw = etree.tostring(
                    ncx_root,
                    encoding="utf-8",
                    xml_declaration=True,
                )

            zout.writestr(fname, raw, compress_type=zipfile.ZIP_DEFLATED)

    return atomic_write_bytes(output_path, out_buf.getvalue())
