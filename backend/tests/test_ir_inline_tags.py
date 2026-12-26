"""Contract and adversarial edge-case tests for inline semantic tag serialization & validation."""

from __future__ import annotations

import pytest

from app.ir import (
    BBox,
    InlineSpan,
    InlineTagValidationError,
    SpanKind,
    TextStyle,
    parse_and_validate_tagged_text,
    reconstruct_spans_from_tagged_text,
    serialize_spans_to_tagged_text,
)


def test_blueprint_example_exact_serialization_and_reordered_translation() -> None:
    spans = [
        InlineSpan(span_id="s0", text="We evaluate "),
        InlineSpan(span_id="s1", text="productive failure", style=TextStyle(italic=True)),
        InlineSpan(span_id="s2", text=" "),
        InlineSpan(span_id="s3", kind=SpanKind.CITE_ANCHOR, text="[12]", target_dest="cite12"),
        InlineSpan(span_id="s4", text=" with "),
        InlineSpan(
            span_id="s5",
            kind=SpanKind.INLINE_MATH,
            raw_source=r"$\alpha = 0.05$",
            bbox=BBox(x0=10, y0=20, x1=40, y1=32),
        ),
        InlineSpan(span_id="s6", text="."),
    ]
    payload = serialize_spans_to_tagged_text(spans)
    assert (
        payload.tagged_text
        == 'We evaluate <i id="1">productive failure</i> <cite id="2">[12]</cite> with <m id="3"/>.'
    )

    # Identity round-trip
    res_same = parse_and_validate_tagged_text(payload.tagged_text, payload.tag_map)
    assert res_same.valid is True
    assert res_same.order_changed is False
    assert res_same.reconstructed_spans is not None
    assert (
        "".join(s.text for s in res_same.reconstructed_spans)
        == "We evaluate productive failure [12] with ."
    )

    # Cross-lingual reordering (Chinese moves math before italic phrase)
    zh_tagged = '我们使用 <m id="3"/> 来评估<i id="1">建设性失败</i><cite id="2">[12]</cite>。'
    res_zh = parse_and_validate_tagged_text(zh_tagged, payload.tag_map)
    assert res_zh.valid is True
    assert res_zh.order_changed is True
    assert res_zh.reconstructed_spans is not None

    kinds = [s.kind for s in res_zh.reconstructed_spans]
    assert kinds == [
        SpanKind.TEXT,
        SpanKind.INLINE_MATH,
        SpanKind.TEXT,
        SpanKind.TEXT,
        SpanKind.CITE_ANCHOR,
        SpanKind.TEXT,
    ]
    italic_span = res_zh.reconstructed_spans[3]
    assert italic_span.text == "建设性失败"
    assert italic_span.style.italic is True
    assert italic_span.span_id == "s1"

    math_span = res_zh.reconstructed_spans[1]
    assert math_span.raw_source == r"$\alpha = 0.05$"
    assert math_span.bbox == BBox(x0=10, y0=20, x1=40, y1=32)


def test_all_tag_kinds_and_base_style_contrast() -> None:
    base = TextStyle(bold=True, font_size=12.0, font_name="LinLibertineTB")
    spans = [
        InlineSpan(span_id="plain_0", text="Heading ", style=base),  # matches base -> untagged
        InlineSpan(
            span_id="s_it",
            text="emphasis",
            style=TextStyle(bold=True, italic=True, font_size=12.0, font_name="LinLibertineTB"),
        ),
        InlineSpan(
            span_id="s_code",
            text="code()",
            style=TextStyle(bold=True, monospace=True, font_size=12.0, font_name="LinLibertineTB"),
        ),
        InlineSpan(
            span_id="s_sup",
            text="2",
            style=TextStyle(
                bold=True, superscript=True, font_size=12.0, font_name="LinLibertineTB"
            ),
        ),
        InlineSpan(
            span_id="s_sub",
            text="i",
            style=TextStyle(bold=True, subscript=True, font_size=12.0, font_name="LinLibertineTB"),
        ),
        InlineSpan(
            span_id="s_combo",
            text="alert",
            style=TextStyle(bold=False, underline=True, color="#FF0000", font_size=10.0),
        ),
        InlineSpan(
            span_id="s_link",
            kind=SpanKind.LINK,
            text="Project Page",
            href="https://example.org",
            style=base,
        ),
        InlineSpan(span_id="s_fn", kind=SpanKind.FOOTNOTE_REF, text="3"),
        InlineSpan(span_id="s_cmd", kind=SpanKind.LATEX_COMMAND, raw_source=r"\label{sec:1}"),
        InlineSpan(
            span_id="s_locked",
            kind=SpanKind.TEXT,
            text="GPT-4o",
            style=base,
            translatable=False,
        ),
    ]

    payload = serialize_spans_to_tagged_text(spans, base_style=base)
    assert payload.tagged_text.startswith("Heading <i id=\"1\">emphasis</i>")
    assert '<code id="2">code()</code>' in payload.tagged_text
    assert '<sup id="3">2</sup>' in payload.tagged_text
    assert '<sub id="4">i</sub>' in payload.tagged_text
    assert '<s id="5">alert</s>' in payload.tagged_text
    assert '<link id="6">Project Page</link>' in payload.tagged_text
    assert '<fn id="7">3</fn>' in payload.tagged_text
    assert '<cmd id="8"/>' in payload.tagged_text
    assert '<s id="9">GPT-4o</s>' in payload.tagged_text

    rebuilt = reconstruct_spans_from_tagged_text(payload.tagged_text, payload.tag_map)
    # Plain reconstructed span inherits base_style and avoids colliding with span_id="plain_0"
    assert rebuilt[0].style == base
    assert rebuilt[0].span_id != "plain_0" or len({s.span_id for s in rebuilt}) == len(rebuilt)
    # Custom combo style restored losslessly
    combo = next(s for s in rebuilt if s.span_id == "s_combo")
    assert combo.style.bold is False
    assert combo.style.underline is True
    assert combo.style.color == "#FF0000"
    assert combo.style.font_size == 10.0
    # Link href restored
    link = next(s for s in rebuilt if s.span_id == "s_link")
    assert link.href == "https://example.org"


def test_literal_xml_math_comparisons_and_adversarial_source_text() -> None:
    spans = [
        InlineSpan(
            span_id="s0",
            text=(
                "When p < 0.05 & a <= b, <CLS> tokens and literal "
                '<b id="1">fake</b> stay safe; see '
            ),
        ),
        InlineSpan(span_id="s1", text="Section 2", style=TextStyle(bold=True)),
        InlineSpan(span_id="s2", text="."),
    ]
    payload = serialize_spans_to_tagged_text(spans)
    # Literal <b id="1"> was escaped and does not collide with real <b id="1">Section 2</b>
    assert '&lt;b id="1"&gt;fake&lt;/b&gt;' in payload.tagged_text
    assert '<b id="1">Section 2</b>' in payload.tagged_text

    rebuilt = reconstruct_spans_from_tagged_text(payload.tagged_text, payload.tag_map)
    assert "".join(s.text for s in rebuilt) == "".join(s.text for s in spans)

    # Unescaped LLM output with math comparisons & non-protocol angle brackets passes cleanly
    llm_out = (
        '当 p < 0.05 且 a<b and c>d 以及 A & B 时，vector<int> 和 <CLS> 保持安全；参见 '
        '<b id="1">第 2 节</b>。'
    )
    rebuilt_llm = reconstruct_spans_from_tagged_text(llm_out, payload.tag_map)
    assert rebuilt_llm[0].text.startswith("当 p < 0.05 且 a<b and c>d")
    assert rebuilt_llm[1].text == "第 2 节"
    assert rebuilt_llm[1].style.bold is True


def test_empty_spans_roundtrip_and_empty_paired_self_closing_tolerance() -> None:
    empty_payload = serialize_spans_to_tagged_text([])
    assert empty_payload.tagged_text == ""
    assert reconstruct_spans_from_tagged_text("", empty_payload.tag_map) == []

    # Self-closing math returned as empty paired `<m id="1"></m>` is tolerated cleanly
    math_payload = serialize_spans_to_tagged_text(
        [InlineSpan(span_id="m1", kind=SpanKind.INLINE_MATH, raw_source="$y$")]
    )
    rebuilt = reconstruct_spans_from_tagged_text('值 <m id="1"></m> 成立', math_payload.tag_map)
    assert any(s.kind == SpanKind.INLINE_MATH and s.raw_source == "$y$" for s in rebuilt)


@pytest.mark.parametrize(
    ("bad_output", "expected_code"),
    [
        ("We evaluate productive failure [12] with .", "MISSING_TAG_ID"),
        (
            'We evaluate <i id="1">a</i> <cite id="2">[12]</cite> <m id="3"/> <b id="99">x</b>.',
            "EXTRA_TAG_ID",
        ),
        (
            'We evaluate <i id="1">a</i> <i id="1">b</i> <cite id="2">[12]</cite> <m id="3"/>.',
            "DUPLICATE_TAG_ID",
        ),
        (
            'We evaluate <b id="1">a</b> <cite id="2">[12]</cite> <m id="3"/>.',
            "TAG_KIND_MISMATCH",
        ),
        (
            'We evaluate <i id="1">unclosed <cite id="2">[12]</cite> <m id="3"/>.',
            "NESTED_TAG_NOT_ALLOWED",
        ),
        (
            'We evaluate <i id="1">unclosed',
            "UNCLOSED_TAG",
        ),
        (
            'We evaluate </i> <i id="1">a</i> <cite id="2">[12]</cite> <m id="3"/>.',
            "UNEXPECTED_CLOSING_TAG",
        ),
        (
            'We evaluate <i id="1">a</b> <cite id="2">[12]</cite> <m id="3"/>.',
            "MISMATCHED_CLOSING_TAG",
        ),
        (
            'We evaluate <i id="1">a</i> <cite id="2">[12]</cite> <m id="3">x+1</m>.',
            "NON_EMPTY_SELF_CLOSING_TAG",
        ),
        (
            'We evaluate <i id="1"/> <cite id="2">[12]</cite> <m id="3"/>.',
            "UNEXPECTED_SELF_CLOSING_TAG",
        ),
        (
            'We evaluate <i id="1"></i> <cite id="2">[12]</cite> <m id="3"/>.',
            "EMPTY_TRANSLATABLE_TAG",
        ),
        (
            'We evaluate <i id="1">a</i> <cite id="2">[99]</cite> <m id="3"/>.',
            "PROTECTED_TEXT_MODIFIED",
        ),
        (
            'We evaluate <i id="1">a</i> <cite id="2">[12]</cite> <math id="3"/>.',
            "UNKNOWN_TAG_NAME",
        ),
        (
            'We evaluate <i>a</i> <i id="1">b</i> <cite id="2">[12]</cite> <m id="3"/>.',
            "MALFORMED_TAG",
        ),
        (
            'We evaluate <i id="1" class="x">a</i> <cite id="2">[12]</cite> <m id="3"/>.',
            "MALFORMED_TAG",
        ),
        (
            'We evaluate <i id="1">a</i> <cite id="2">[12]</cite> <m id="3"',
            "MALFORMED_TAG",
        ),
        (
            '<i id="1">a</i> <b id="99" <cite id="2">[12]</cite> <m id="3"/>',
            "MALFORMED_TAG",
        ),
        (
            '<i id="1">a</i> <cite id="2">[12]</cite> <m id="3"/> <m id=99/>',
            "MALFORMED_TAG",
        ),
        (
            '<i id="1">a</i> <cite id="2">[12]</cite> <m id="3"/> <m id=\u201c99\u201d/>',
            "MALFORMED_TAG",
        ),
        (
            '<i id="99" id="1">a</i> <cite id="2">[12]</cite> <m id="3"/>',
            "MALFORMED_TAG",
        ),
        (
            '<i id="1">a</i> <cite id="2">[12]</cite> <m id="3"/> <b id="99" broken/>',
            "MALFORMED_TAG",
        ),
        (
            '<i id="1">a</i> <cite id="2">[12]</cite> <m id="3"/> <m id="99" / >',
            "MALFORMED_TAG",
        ),
        (
            '<i id="1">a</ i> <cite id="2">[12]</cite> <m id="3"/>',
            "MALFORMED_TAG",
        ),
        (
            '<i id="1">a</i id="1"> <cite id="2">[12]</cite> <m id="3"/>',
            "MALFORMED_TAG",
        ),
        (
            '<i id="1">   </i> <cite id="2">[12]</cite> <m id="3"/>',
            "EMPTY_TRANSLATABLE_TAG",
        ),
    ],
)
def test_validation_catches_all_tag_corruption_modes(bad_output: str, expected_code: str) -> None:
    spans = [
        InlineSpan(span_id="s1", text="productive failure", style=TextStyle(italic=True)),
        InlineSpan(span_id="s2", kind=SpanKind.CITE_ANCHOR, text="[12]"),
        InlineSpan(span_id="s3", kind=SpanKind.INLINE_MATH, raw_source="$x$"),
    ]
    payload = serialize_spans_to_tagged_text(spans)

    res = parse_and_validate_tagged_text(bad_output, payload.tag_map)
    assert res.valid is False
    assert res.reconstructed_spans is None
    assert expected_code in {issue.code for issue in res.issues}

    with pytest.raises(InlineTagValidationError) as exc_info:
        reconstruct_spans_from_tagged_text(bad_output, payload.tag_map)
    assert expected_code in {issue.code for issue in exc_info.value.issues}


def test_non_strict_protected_text_restores_canonical_citation() -> None:
    spans = [InlineSpan(span_id="c1", kind=SpanKind.CITE_ANCHOR, text="[12]")]
    payload = serialize_spans_to_tagged_text(spans)
    rebuilt = reconstruct_spans_from_tagged_text(
        '参见 <cite id="1">【12】</cite>',
        payload.tag_map,
        strict_protected_text=False,
    )
    cite = next(s for s in rebuilt if s.kind == SpanKind.CITE_ANCHOR)
    assert cite.text == "[12]"  # canonical original text restored


def test_empty_and_whitespace_styled_spans_roundtrip_and_prose_id_safety() -> None:
    # Identity round-trip of genuinely empty or whitespace-only styled spans must succeed
    spans = [
        InlineSpan(span_id="e_empty", text="", style=TextStyle(bold=True)),
        InlineSpan(span_id="e_space", text=" ", style=TextStyle(italic=True)),
        InlineSpan(span_id="e_plain", text='When x < y, id=1 and &lt;b id="1"&gt; stay literal.'),
        InlineSpan(
            span_id="e_cite_tr",
            kind=SpanKind.CITE_ANCHOR,
            text="(Smith et al., 2020)",
            translatable=True,
        ),
    ]
    payload = serialize_spans_to_tagged_text(spans)
    rebuilt = reconstruct_spans_from_tagged_text(payload.tagged_text, payload.tag_map)
    assert "".join(s.text for s in rebuilt) == "".join(s.text for s in spans)

    # Translatable CITE_ANCHOR allows updating text; non-tag prose with `id=1` passes cleanly
    translated = (
        '<b id="1"></b><i id="2"> </i>当 x < y 且 a<b and id=1 时，'
        '<cite id="3">（Smith 等，2020）</cite>'
    )
    rebuilt_tr = reconstruct_spans_from_tagged_text(translated, payload.tag_map)
    cite = next(s for s in rebuilt_tr if s.span_id == "e_cite_tr")
    assert cite.text == "（Smith 等，2020）"
