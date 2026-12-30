"""Track A AST parser: pylatexenc-powered structural protection & Canonical Document IR mapping.

Key design principles:
- Surgical source-span binding: every extracted ``BlockNode`` stores exact character offsets
  ``[char_start, char_end)`` and 1-based line ranges in its originating ``.tex`` file. All
  protected structures (preamble macros, math environments, code listings, TikZ diagrams,
  BibTeX/bibliography, comments, layout directives) stay byte-for-byte untouched in the file.
- Self-contained inline spans: formatting macros (``\\textbf``, ``\\emph``, ``\\texttt``,
  ``\\href``, ``\\textcolor``) carry a ``raw_source`` template with ``__CONTENT__``; nested
  math/citations inside formatting are flattened into self-contained spans so LLM word-order
  changes can never produce unbalanced braces.
- Multi-file reading order: ``\\input`` / ``\\include`` / ``\\subfile`` / ``\\import`` files are
  traversed at their exact call site so section hierarchy and translation context windows span
  the true document order while preserving per-file anchors.
"""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from pylatexenc import latexwalker, macrospec

from app.ir.enums import Alignment, AnchorKind, BlockType, SpanKind, TrackType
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

from .loader import LatexProject, _resolve_include_target, strip_latex_comments

CONTENT_PLACEHOLDER = "__CONTENT__"

_SECTION_LEVELS: dict[str, int] = {
    "part": 1,
    "chapter": 1,
    "section": 1,
    "subsection": 2,
    "subsubsection": 3,
    "paragraph": 4,
    "subparagraph": 5,
}

_TITLE_MACROS: frozenset[str] = frozenset({"title", "subtitle", "icmltitle"})
_CAPTION_MACROS: frozenset[str] = frozenset({"caption", "subcaption", "captionof"})
_INCLUDE_MACROS: frozenset[str] = frozenset(
    {"input", "include", "subfile", "import", "subimport", "InputIfFileExists"}
)

_PROTECTED_MATH_ENVS: frozenset[str] = frozenset(
    {
        "equation",
        "equation*",
        "align",
        "align*",
        "alignat",
        "alignat*",
        "gather",
        "gather*",
        "multline",
        "multline*",
        "eqnarray",
        "eqnarray*",
        "flalign",
        "flalign*",
        "subequations",
        "displaymath",
        "math",
        "split",
        "cases",
        "dcases",
        "IEEEeqnarray",
        "IEEEeqnarray*",
    }
)

_PROTECTED_VERBATIM_ENVS: frozenset[str] = frozenset(
    {
        "verbatim",
        "verbatim*",
        "Verbatim",
        "BVerbatim",
        "LVerbatim",
        "lstlisting",
        "minted",
        "alltt",
        "comment",
        "filecontents",
        "filecontents*",
        "pycode",
        "code",
        "CCSXML",
    }
)

_PROTECTED_DIAGRAM_ENVS: frozenset[str] = frozenset(
    {
        "tikzpicture",
        "pgfpicture",
        "pspicture",
        "picture",
        "forest",
        "circuitikz",
        "axis",
        "semilogxaxis",
        "loglogaxis",
    }
)

_PROTECTED_REF_ENVS: frozenset[str] = frozenset({"thebibliography"})
_ALGORITHM_FLOAT_ENVS: frozenset[str] = frozenset({"algorithm", "algorithm*", "algorithm2e"})
_PROTECTED_ALGO_BODY_ENVS: frozenset[str] = frozenset({"algorithmic", "algorithmicx"})

_FLOAT_AND_WRAPPER_ENVS: frozenset[str] = frozenset(
    {
        "figure",
        "figure*",
        "table",
        "table*",
        "subfigure",
        "subtable",
        "wrapfigure",
        "wraptable",
        "sidewaysfigure",
        "sidewaystable",
        "teaserfigure",
        "center",
        "flushleft",
        "flushright",
        "minipage",
        "adjustbox",
        "multicols",
        "appendices",
        "acks",
        "acknowledgments",
        "acknowledgements",
        "threeparttable",
        "tablenotes",
        "sloppypar",
        "small",
        "footnotesize",
        "scriptsize",
        "normalsize",
        "large",
        "Large",
        "spacing",
        "singlespace",
        "onehalfspace",
        "doublespace",
    }
)

_QUOTE_ENVS: frozenset[str] = frozenset({"quote", "quotation", "verse"})
_LIST_ENVS: frozenset[str] = frozenset(
    {
        "itemize",
        "enumerate",
        "description",
        "compactitem",
        "compactenum",
        "inparaenum",
        "tablenotes",
    }
)
_THEOREM_ENVS: frozenset[str] = frozenset(
    {
        "theorem",
        "lemma",
        "proposition",
        "corollary",
        "definition",
        "remark",
        "example",
        "proof",
        "assumption",
        "claim",
        "observation",
        "property",
        "conjecture",
        "hypothesis",
        "fact",
        "problem",
        "note",
        "question",
    }
)
_TABULAR_ENVS: frozenset[str] = frozenset(
    {
        "tabular",
        "tabular*",
        "tabularx",
        "tabulary",
        "longtable",
        "supertabular",
    }
)

_CITE_MACROS: frozenset[str] = frozenset(
    {
        "cite",
        "citep",
        "citet",
        "citealp",
        "citealt",
        "citeauthor",
        "citeyear",
        "citeyearpar",
        "autocite",
        "parencite",
        "textcite",
        "footcite",
        "fullcite",
        "nocite",
        "cites",
        "parencites",
        "textcites",
        "citetitle",
        "shortcite",
        "newcite",
        "citeA",
        "citeNP",
        "citeN",
        "citeyearNP",
        "citeauthorNP",
    }
)

_REF_AND_CMD_MACROS: frozenset[str] = frozenset(
    {
        "ref",
        "eqref",
        "pageref",
        "autoref",
        "cref",
        "Cref",
        "nameref",
        "vref",
        "label",
        "url",
        "nolinkurl",
        "path",
        "verb",
        "lstinline",
        "mintinline",
        "includegraphics",
        "bibentry",
        "index",
        "todo",
        "marginpar",
        "phantom",
        "hphantom",
        "vphantom",
        "smash",
        "hspace",
        "vspace",
        "kern",
        "enspace",
        "quad",
        "qquad",
        "smallskip",
        "medskip",
        "bigskip",
        "hfill",
        "vfill",
        "linebreak",
        "nolinebreak",
        "newline",
        "allowbreak",
        "discretionary",
    }
)

_BLOCK_BOUNDARY_MACROS: frozenset[str] = frozenset(
    {
        "par",
        "maketitle",
        "tableofcontents",
        "listoffigures",
        "listoftables",
        "newpage",
        "clearpage",
        "cleardoublepage",
        "pagebreak",
        "nopagebreak",
        "vspace",
        "medskip",
        "smallskip",
        "bigskip",
        "noindent",
        "indent",
        "centering",
        "raggedright",
        "raggedleft",
        "label",
        "bibliography",
        "bibliographystyle",
        "printbibliography",
        "addbibresource",
        "appendix",
        "newcommand",
        "renewcommand",
        "providecommand",
        "DeclareMathOperator",
        "newenvironment",
        "renewenvironment",
        "def",
        "edef",
        "gdef",
        "xdef",
        "let",
        "setlength",
        "addtolength",
        "setcounter",
        "addtocounter",
        "stepcounter",
        "pagestyle",
        "thispagestyle",
        "includegraphics",
        "balance",
        "flushend",
        "onecolumn",
        "FloatBarrier",
        "hypersetup",
        "lstset",
        "captionsetup",
        "definecolor",
        "colorlet",
        "makeatletter",
        "makeatother",
        "AtBeginDocument",
        "vskip",
        "hskip",
        "rule",
        "hrule",
        "hline",
        "toprule",
        "midrule",
        "bottomrule",
        "cmidrule",
        "cline",
        "addlinespace",
        "endhead",
        "endfirsthead",
        "endfoot",
        "endlastfoot",
        "keywords",
        "begin",
        "end",
        # Author / venue metadata macros (acmart / IEEEtran / ICML / NeurIPS / ACL)
        "author",
        "date",
        "thanks",
        "affiliation",
        "additionalaffiliation",
        "email",
        "orcid",
        "institution",
        "department",
        "city",
        "state",
        "country",
        "postcode",
        "streetaddress",
        "position",
        "ccsdesc",
        "setcopyright",
        "copyrightyear",
        "acmYear",
        "acmDOI",
        "acmISBN",
        "acmConference",
        "acmBooktitle",
        "acmPrice",
        "acmVolume",
        "acmNumber",
        "acmArticle",
        "acmMonth",
        "received",
        "shortauthors",
        "authorsaddresses",
        "settopmatter",
        "icmltitlerunning",
        "icmlsetsymbol",
        "icmlauthor",
        "icmlaffiliation",
        "icmlcorrespondingauthor",
        "icmlkeywords",
        "printAffiliationsAndNotice",
        "IEEEpeerreviewmaketitle",
        "Description",
    }
)

_WRAPPER_CONTENT_MACROS: frozenset[str] = frozenset(
    {"resizebox", "scalebox", "rotatebox", "twocolumn", "fbox", "mbox"}
)

_STYLE_MACROS: dict[str, str] = {
    "textbf": "bold",
    "textit": "italic",
    "emph": "italic",
    "textsl": "italic",
    "texttt": "monospace",
    "textsuperscript": "superscript",
    "textsubscript": "subscript",
    "underline": "underline",
    "uline": "underline",
    "sout": "strikethrough",
    "textsc": "styled",
    "textsf": "styled",
    "textrm": "styled",
    "textup": "styled",
    "textmd": "styled",
    "textnormal": "styled",
    "hl": "styled",
}

_LEGACY_GROUP_SWITCHES: dict[str, tuple[str, str]] = {
    "bf": ("bold", r"{\bf __CONTENT__}"),
    "bfseries": ("bold", r"{\bfseries __CONTENT__}"),
    "it": ("italic", r"{\it __CONTENT__}"),
    "itshape": ("italic", r"{\itshape __CONTENT__}"),
    "em": ("italic", r"{\em __CONTENT__}"),
    "sl": ("italic", r"{\sl __CONTENT__}"),
    "tt": ("monospace", r"{\tt __CONTENT__}"),
    "ttfamily": ("monospace", r"{\ttfamily __CONTENT__}"),
    "sc": ("styled", r"{\sc __CONTENT__}"),
    "scshape": ("styled", r"{\scshape __CONTENT__}"),
}

_ESCAPED_CHAR_MACROS: dict[str, str] = {
    "%": "%",
    "&": "&",
    "_": "_",
    "#": "#",
    "$": "$",
    "{": "{",
    "}": "}",
    " ": " ",
    ",": " ",
    ";": " ",
    ":": " ",
    "!": "",
    "-": "",
    "/": "",
}

_ACCENT_TABLES: dict[str, dict[str, str]] = {
    "'": {
        "a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú",
        "y": "ý", "c": "ć", "n": "ń", "s": "ś", "z": "ź",
        "A": "Á", "E": "É", "I": "Í", "O": "Ó", "U": "Ú",
        "Y": "Ý", "C": "Ć", "N": "Ń", "S": "Ś", "Z": "Ź",
    },
    "`": {
        "a": "à", "e": "è", "i": "ì", "o": "ò", "u": "ù",
        "A": "À", "E": "È", "I": "Ì", "O": "Ò", "U": "Ù",
    },
    '"': {
        "a": "ä", "e": "ë", "i": "ï", "o": "ö", "u": "ü", "y": "ÿ",
        "A": "Ä", "E": "Ë", "I": "Ï", "O": "Ö", "U": "Ü", "Y": "Ÿ",
    },
    "^": {
        "a": "â", "e": "ê", "i": "î", "o": "ô", "u": "û",
        "A": "Â", "E": "Ê", "I": "Î", "O": "Ô", "U": "Û",
    },
    "~": {
        "a": "ã", "n": "ñ", "o": "õ",
        "A": "Ã", "N": "Ñ", "O": "Õ",
    },
    "c": {"c": "ç", "C": "Ç", "s": "ş", "S": "Ş"},
    "v": {"c": "č", "s": "š", "z": "ž", "r": "ř", "C": "Č", "S": "Š", "Z": "Ž", "R": "Ř"},
    "H": {"o": "ő", "u": "ű", "O": "Ő", "U": "Ű"},
    "r": {"a": "å", "A": "Å"},
}

_NAMED_CHAR_MACROS: dict[str, str] = {
    "aa": "å",
    "AA": "Å",
    "ae": "æ",
    "AE": "Æ",
    "oe": "œ",
    "OE": "Œ",
    "o": "ø",
    "O": "Ø",
    "ss": "ß",
    "l": "ł",
    "L": "Ł",
    "textendash": "–",
    "textemdash": "—",
    "textquotedblleft": "“",
    "textquotedblright": "”",
    "textquoteleft": "‘",
    "textquoteright": "’",
    "ldots": "…",
    "dots": "…",
}

_BLANK_LINE_RE = re.compile(r"\n[ \t]*\n")
_BEGIN_DOC_RE = re.compile(r"\\begin\s*\{\s*document\s*\}")
_END_DOC_RE = re.compile(r"\\end\s*\{\s*document\s*\}")
_TABLE_THREE_LINE_RE = re.compile(r"\\(?:toprule|midrule|bottomrule)\b")
_TABLE_DIRECTIVE_PREFIX_RE = re.compile(
    r"^(?:\s|%[^\n]*\n|"
    r"\\(?:toprule|midrule|bottomrule|hline|addlinespace|endhead|endfirsthead|endfoot|endlastfoot|noalign|vspace|smallskip|medskip|bigskip)(?:\[[^\]]*\])?|"
    r"\\specialrule(?:\[[^\]]*\])?\{[^}]*\}\{[^}]*\}\{[^}]*\}|"
    r"\\rule(?:\[[^\]]*\])?\{[^}]*\}\{[^}]*\}|"
    r"\\cmidrule(?:\([^)]*\))?(?:\[[^\]]*\])?\{[^}]*\}|"
    r"\\cline\{[^}]*\}|"
    r"\\(?:rowcolor|cellcolor|arrayrulecolor)(?:\[[^\]]*\])?\{[^}]*\}|"
    r"\\label\{[^}]*\})+"
)
_TABLE_DIRECTIVE_SUFFIX_RE = re.compile(
    r"(?:\s|%[^\n]*\n|"
    r"\\(?:toprule|midrule|bottomrule|hline|addlinespace|endhead|endfirsthead|endfoot|endlastfoot)(?:\[[^\]]*\])?|"
    r"\\specialrule(?:\[[^\]]*\])?\{[^}]*\}\{[^}]*\}\{[^}]*\}|"
    r"\\cmidrule(?:\([^)]*\))?(?:\[[^\]]*\])?\{[^}]*\}|"
    r"\\cline\{[^}]*\})+$"
)
_HAS_LETTER_RE = re.compile(
    r"[A-Za-z\u00c0-\u024f\u0400-\u04ff\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]"
)
_NUMERIC_OR_SYMBOL_ONLY_RE = re.compile(
    r"^[\s0-9.,+\-*/=<>%±×÷()\[\]{}:;|~^_`'\"#@!?\\]+$"
)
_SHORT_METRIC_TOKEN_RE = re.compile(
    r"^(?:N/?A|n/?a|TBD|WIP|±|"
    r"\d+(?:\.\d+)?(?:\s*(?:ms|s|Hz|kHz|MHz|GHz|KB|MB|GB|TB|B|M|K|%|x|×|dB|px|pt|mm|cm))?)$"
)
_BARE_URL_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
_TABLE_ACRONYM_CODE_RE = re.compile(r"^[A-Z0-9][A-Z0-9\-/+._]{0,11}$")
_TABLE_CAMEL_IDENT_RE = re.compile(
    r"^(?:[A-Za-z0-9]*[a-z][A-Z][A-Za-z0-9+\-._/]*|"
    r"[A-Z]{2,}[a-z]+[A-Z0-9][A-Za-z0-9+\-._/]*|"
    r"[A-Z]{2,}-[A-Z][a-z][A-Za-z0-9+\-._/]*)$"
)
_TABLE_ALNUM_CODE_RE = re.compile(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9][A-Za-z0-9+\-._/]*$")
_TABLE_VERSION_TOK_RE = re.compile(r"^(?:v?\d+(?:\.\d+)*|\([A-Z0-9\-/+]{1,8}\))$")
_TABLE_PROPER_CITED_NAME_RE = re.compile(
    r"^[A-Z][A-Za-z0-9+\-._/]*(?:\s+(?:[A-Z][A-Za-z0-9+\-._/]*|v?\d+(?:\.\d+)*|\([A-Z0-9\-/+]{1,8}\))){0,2}$"
)
_TABLE_GENERIC_LABEL_WORDS: frozenset[str] = frozenset(
    {
        "ours",
        "baseline",
        "baselines",
        "method",
        "methods",
        "model",
        "models",
        "human",
        "random",
        "average",
        "mean",
        "total",
        "other",
        "proposed",
        "oracle",
        "target",
        "source",
        "input",
        "output",
        "full",
        "none",
    }
)
_MAKETITLE_HOOK_RE = re.compile(
    r"\\(?:g@addto@macro|appto|gappto|xappto|preto|addto)\s*"
    r"(?:\{\s*\\@maketitle\s*\}|\\@maketitle)\s*\{"
)
_PREAMBLE_INCLUDE_RE = re.compile(
    r"\\(?:input|include|subfile)\s*\{\s*([^}\r\n]+?)\s*\}"
)
_FOOTNOTE_MACROS: frozenset[str] = frozenset({"footnote", "footnotetext"})
_DEF_SKIP_MACROS: frozenset[str] = frozenset(
    {
        "newcommand",
        "renewcommand",
        "providecommand",
        "DeclareMathOperator",
        "newenvironment",
        "renewenvironment",
        "def",
        "edef",
        "gdef",
        "xdef",
        "let",
    }
)

_SAFE_CUSTOM_TEXT_BODY_MACROS: frozenset[str] = frozenset(
    {
        "textbf",
        "textit",
        "emph",
        "textsl",
        "texttt",
        "textsc",
        "textsf",
        "textrm",
        "textup",
        "textmd",
        "textnormal",
        "underline",
        "uline",
        "sout",
        "hl",
        "textcolor",
        "colorbox",
        "color",
        "noindent",
        "indent",
        "bf",
        "bfseries",
        "it",
        "itshape",
        "em",
        "sl",
        "tt",
        "ttfamily",
        "sc",
        "scshape",
        "rm",
        "rmfamily",
        "sf",
        "sffamily",
        "normalfont",
        "small",
        "footnotesize",
        "scriptsize",
        "normalsize",
        "large",
        "Large",
        "xspace",
        "paragraph",
        "subparagraph",
        "smallskip",
        "medskip",
        "bigskip",
        "quad",
        "enspace",
        "textquotedblleft",
        "textquotedblright",
        "textquoteleft",
        "textquoteright",
        "lq",
        "rq",
        "mbox",
        "fbox",
    }
)

_RESERVED_MACRO_NAMES: frozenset[str] = (
    set(_SECTION_LEVELS)
    | _TITLE_MACROS
    | _CAPTION_MACROS
    | _INCLUDE_MACROS
    | _CITE_MACROS
    | _REF_AND_CMD_MACROS
    | _BLOCK_BOUNDARY_MACROS
    | _WRAPPER_CONTENT_MACROS
    | set(_STYLE_MACROS)
    | _FOOTNOTE_MACROS
    | _DEF_SKIP_MACROS
    | {"textcolor", "colorbox", "href", "hyperref", "item", "color"}
)

_NEWCMD_ONE_ARG_RE = re.compile(
    r"\\(?:newcommand|renewcommand|providecommand)\*?\s*"
    r"(?:\{\s*\\([A-Za-z]+)\s*\}|\\([A-Za-z]+))\s*\[\s*1\s*\]\s*"
)
_COLOR_CMD_ARG_RE = re.compile(
    r"\\(?:textcolor|colorbox|color)(?:\s*\[[^\]]*\])?\s*\{[^}]*\}"
)
_CTRL_WORD_RE = re.compile(r"\\([A-Za-z]+)")
_OUTER_BRACE_SWITCH_RE = re.compile(
    r"^\s*\\(?:bf|bfseries|it|itshape|em|sl|tt|ttfamily|sc|scshape|rm|rmfamily|sf|sffamily|"
    r"color|small|footnotesize|scriptsize|tiny|normalsize|large|Large|LARGE|huge|Huge|"
    r"centering|raggedright|raggedleft|bfseries|mdseries)\b"
)


class _NamedVerbatimEnvArgsParser(macrospec.MacroStandardArgsParser):
    """Verbatim env args parser searching for ``\\end{<env_name>}`` (not hardcoded verbatim)."""

    def __init__(self, env_name: str) -> None:
        super().__init__(argspec="")
        self.env_name = env_name
        self._end_re = re.compile(rf"\\end\s*\{{\s*{re.escape(env_name)}\s*\}}")

    def parse_args(self, w: Any, pos: int, parsing_state: Any = None) -> tuple[Any, int, int]:
        m = self._end_re.search(w.s, pos)
        if m is None:
            raise latexwalker.LatexWalkerParseError(
                s=w.s,
                pos=pos,
                msg=f"Cannot find matching \\end{{{self.env_name}}}",
            )
        length = m.start() - pos
        node = w.make_node(
            latexwalker.LatexCharsNode,
            parsing_state=parsing_state,
            chars=w.s[pos : pos + length],
            pos=pos,
            len=length,
        )
        return (macrospec.ParsedVerbatimArgs(verbatim_chars_node=node), pos, length)


_LATEX_CONTEXT_DB: Any | None = None


def build_latex_context_db() -> Any:
    """Build a cached pylatexenc context database tuned for academic conference LaTeX."""
    global _LATEX_CONTEXT_DB
    if _LATEX_CONTEXT_DB is not None:
        return _LATEX_CONTEXT_DB

    db = latexwalker.get_default_latex_context_db()
    macro_specs = [
        # Sectioning & titles
        macrospec.MacroSpec("part", "*[{"),
        macrospec.MacroSpec("chapter", "*[{"),
        macrospec.MacroSpec("section", "*[{"),
        macrospec.MacroSpec("subsection", "*[{"),
        macrospec.MacroSpec("subsubsection", "*[{"),
        macrospec.MacroSpec("paragraph", "*[{"),
        macrospec.MacroSpec("subparagraph", "*[{"),
        macrospec.MacroSpec("title", "[{"),
        macrospec.MacroSpec("subtitle", "[{"),
        macrospec.MacroSpec("icmltitle", "{"),
        macrospec.MacroSpec("author", "[{"),
        # Captions & footnotes
        macrospec.MacroSpec("caption", "*[{"),
        macrospec.MacroSpec("subcaption", "*[{"),
        macrospec.MacroSpec("captionof", "{[{"),
        macrospec.MacroSpec("footnote", "[{"),
        macrospec.MacroSpec("footnotetext", "[{"),
        macrospec.MacroSpec("footnotemark", "["),
        # Formatting & links
        macrospec.MacroSpec("textbf", "{"),
        macrospec.MacroSpec("textit", "{"),
        macrospec.MacroSpec("emph", "{"),
        macrospec.MacroSpec("textsl", "{"),
        macrospec.MacroSpec("texttt", "{"),
        macrospec.MacroSpec("textsc", "{"),
        macrospec.MacroSpec("textsf", "{"),
        macrospec.MacroSpec("textrm", "{"),
        macrospec.MacroSpec("textup", "{"),
        macrospec.MacroSpec("textmd", "{"),
        macrospec.MacroSpec("textnormal", "{"),
        macrospec.MacroSpec("underline", "{"),
        macrospec.MacroSpec("uline", "{"),
        macrospec.MacroSpec("sout", "{"),
        macrospec.MacroSpec("hl", "{"),
        macrospec.MacroSpec("textsuperscript", "{"),
        macrospec.MacroSpec("textsubscript", "{"),
        macrospec.MacroSpec("textcolor", "[{{"),
        macrospec.MacroSpec("colorbox", "[{{"),
        macrospec.MacroSpec("href", "{{"),
        macrospec.MacroSpec("hyperref", "[{"),
        macrospec.MacroSpec("url", "{"),
        macrospec.MacroSpec("nolinkurl", "{"),
        # Citations (natbib supports two optional args)
        *(macrospec.MacroSpec(name, "*[[{") for name in _CITE_MACROS),
        # Cross-references & labels
        macrospec.MacroSpec("ref", "*{"),
        macrospec.MacroSpec("eqref", "{"),
        macrospec.MacroSpec("pageref", "*{"),
        macrospec.MacroSpec("autoref", "*{"),
        macrospec.MacroSpec("cref", "*{"),
        macrospec.MacroSpec("Cref", "*{"),
        macrospec.MacroSpec("nameref", "*{"),
        macrospec.MacroSpec("vref", "*{"),
        macrospec.MacroSpec("label", "{"),
        # Includes
        macrospec.MacroSpec("input", "{"),
        macrospec.MacroSpec("include", "{"),
        macrospec.MacroSpec("subfile", "{"),
        macrospec.MacroSpec("import", "*{{"),
        macrospec.MacroSpec("subimport", "*{{"),
        macrospec.MacroSpec("InputIfFileExists", "{{{"),
        # Items
        macrospec.MacroSpec("item", "["),
        # Verbatim inline
        macrospec.MacroSpec("verb", macrospec.VerbatimArgsParser("verb-macro")),
        macrospec.MacroSpec("lstinline", macrospec.VerbatimArgsParser("verb-macro")),
        # Definitions & layout
        macrospec.MacroSpec("newcommand", "*{[[{"),
        macrospec.MacroSpec("renewcommand", "*{[[{"),
        macrospec.MacroSpec("providecommand", "*{[[{"),
        macrospec.MacroSpec("DeclareMathOperator", "*{{"),
        macrospec.MacroSpec("includegraphics", "[{"),
        macrospec.MacroSpec("bibliography", "{"),
        macrospec.MacroSpec("bibliographystyle", "{"),
        macrospec.MacroSpec("addbibresource", "[{"),
        macrospec.MacroSpec("vspace", "*{"),
        macrospec.MacroSpec("hspace", "*{"),
        macrospec.MacroSpec("color", "[{"),
        # Box / scaling wrappers (often wrap tabular or figures)
        macrospec.MacroSpec("resizebox", "*{{{"),
        macrospec.MacroSpec("scalebox", "{[{"),
        macrospec.MacroSpec("rotatebox", "[{{"),
        macrospec.MacroSpec("twocolumn", "["),
        macrospec.MacroSpec("fbox", "{"),
        # Conference metadata macros (prevent body text leakage)
        macrospec.MacroSpec("date", "{"),
        macrospec.MacroSpec("thanks", "{"),
        macrospec.MacroSpec("keywords", "{"),
        macrospec.MacroSpec("affiliation", "[{"),
        macrospec.MacroSpec("additionalaffiliation", "{"),
        macrospec.MacroSpec("email", "{"),
        macrospec.MacroSpec("orcid", "{"),
        macrospec.MacroSpec("ccsdesc", "[{"),
        macrospec.MacroSpec("setcopyright", "{"),
        macrospec.MacroSpec("copyrightyear", "{"),
        macrospec.MacroSpec("acmYear", "{"),
        macrospec.MacroSpec("acmDOI", "{"),
        macrospec.MacroSpec("acmISBN", "{"),
        macrospec.MacroSpec("acmConference", "[{{{"),
        macrospec.MacroSpec("acmBooktitle", "{"),
        macrospec.MacroSpec("acmPrice", "{"),
        macrospec.MacroSpec("acmVolume", "{"),
        macrospec.MacroSpec("acmNumber", "{"),
        macrospec.MacroSpec("acmArticle", "{"),
        macrospec.MacroSpec("acmMonth", "{"),
        macrospec.MacroSpec("received", "[{"),
        macrospec.MacroSpec("settopmatter", "{"),
        macrospec.MacroSpec("authorsaddresses", "{"),
        macrospec.MacroSpec("icmltitlerunning", "{"),
        macrospec.MacroSpec("icmlsetsymbol", "{{"),
        macrospec.MacroSpec("icmlauthor", "{{"),
        macrospec.MacroSpec("icmlaffiliation", "{{"),
        macrospec.MacroSpec("icmlcorrespondingauthor", "{{"),
        macrospec.MacroSpec("icmlkeywords", "{"),
        macrospec.MacroSpec("printAffiliationsAndNotice", "{"),
        macrospec.MacroSpec("setlength", "{{"),
        macrospec.MacroSpec("addtolength", "{{"),
        macrospec.MacroSpec("setcounter", "{{"),
        macrospec.MacroSpec("addtocounter", "{{"),
        macrospec.MacroSpec("hypersetup", "{"),
        macrospec.MacroSpec("captionsetup", "[{"),
        macrospec.MacroSpec("definecolor", "{{{"),
        macrospec.MacroSpec("colorlet", "{{"),
        macrospec.MacroSpec("Description", "{"),
    ]

    env_specs = [
        *(
            macrospec.EnvironmentSpec(env, _NamedVerbatimEnvArgsParser(env))
            for env in _PROTECTED_VERBATIM_ENVS
        ),
        *(
            macrospec.EnvironmentSpec(env, is_math_mode=True)
            for env in _PROTECTED_MATH_ENVS
        ),
        macrospec.EnvironmentSpec("tabular", "[{"),
        macrospec.EnvironmentSpec("tabular*", "{[{"),
        macrospec.EnvironmentSpec("tabularx", "{[{"),
        macrospec.EnvironmentSpec("tabulary", "{[{"),
        macrospec.EnvironmentSpec("longtable", "[{"),
        macrospec.EnvironmentSpec("supertabular", "{"),
        macrospec.EnvironmentSpec("figure", "["),
        macrospec.EnvironmentSpec("figure*", "["),
        macrospec.EnvironmentSpec("table", "["),
        macrospec.EnvironmentSpec("table*", "["),
        macrospec.EnvironmentSpec("subfigure", "[[{"),
        macrospec.EnvironmentSpec("subtable", "[[{"),
        macrospec.EnvironmentSpec("minipage", "[[{"),
        macrospec.EnvironmentSpec("wrapfigure", "[{[{"),
        macrospec.EnvironmentSpec("wraptable", "[{[{"),
        macrospec.EnvironmentSpec("algorithm", "["),
        macrospec.EnvironmentSpec("algorithm*", "["),
        macrospec.EnvironmentSpec("itemize", "["),
        macrospec.EnvironmentSpec("enumerate", "["),
        macrospec.EnvironmentSpec("description", "["),
        macrospec.EnvironmentSpec("thebibliography", "{"),
        *(macrospec.EnvironmentSpec(env, "[") for env in _THEOREM_ENVS),
    ]

    db.add_context_category(
        "paper-translator-academic",
        prepend=True,
        macros=macro_specs,
        environments=env_specs,
    )
    _LATEX_CONTEXT_DB = db
    return db


class LatexBlockBinding(BaseModel):
    """Exact source-file offset & structural slot metadata for a parsed ``BlockNode``."""

    block_id: str
    file_path: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    start_col: int = Field(ge=0)
    end_col: int = Field(ge=0)
    slot_kind: str = "body_paragraph"
    parent_block_id: str | None = None
    parent_span_id: str | None = None
    command_name: str | None = None
    raw_source: str = ""
    is_in_preamble: bool = False


class ParsedLatexDocument(BaseModel):
    """Result of parsing a LaTeX project into Canonical DocumentIR + source bindings."""

    doc: DocumentIR
    project: LatexProject
    bindings: dict[str, LatexBlockBinding] = Field(default_factory=dict)
    file_order: list[str] = Field(default_factory=list)


class _LineIndex:
    """Fast O(log N) char-offset -> (1-based line, 0-based col) lookup."""

    def __init__(self, text: str) -> None:
        self._starts: list[int] = [0]
        idx = 0
        while True:
            nl = text.find("\n", idx)
            if nl == -1:
                break
            self._starts.append(nl + 1)
            idx = nl + 1

    def offset_to_line_col(self, offset: int) -> tuple[int, int]:
        pos = max(0, offset)
        line_idx = bisect_right(self._starts, pos) - 1
        line_idx = max(0, line_idx)
        return (line_idx + 1, pos - self._starts[line_idx])


def _make_anchor(
    file_path: str,
    line_index: _LineIndex,
    char_start: int,
    char_end: int,
) -> tuple[SourceAnchor, int, int, int, int]:
    end_for_lc = max(char_start, char_end - 1) if char_end > char_start else char_start
    s_line, s_col = line_index.offset_to_line_col(char_start)
    e_line, e_col = line_index.offset_to_line_col(end_for_lc)
    if e_line == s_line and e_col < s_col:
        e_col = s_col
    anchor = SourceAnchor(
        kind=AnchorKind.LATEX_SPAN,
        order=0,
        file_path=file_path,
        start_line=s_line,
        end_line=e_line,
        start_col=s_col,
        end_col=e_col,
        char_start=char_start,
        char_end=char_end,
    )
    return anchor, s_line, e_line, s_col, e_col


def _find_document_body_bounds(content: str) -> tuple[int, int] | None:
    cleaned = strip_latex_comments(content)
    m_begin = _BEGIN_DOC_RE.search(cleaned)
    if not m_begin:
        return None
    body_start = m_begin.end()
    m_end = _END_DOC_RE.search(cleaned, body_start)
    body_end = m_end.start() if m_end else len(content)
    return (body_start, body_end)


def _node_end(node: Any) -> int:
    return int(node.pos) + int(node.len)


def _get_mandatory_group_arg(macro_node: Any, index_from_end: int = 1) -> Any | None:
    """Return the N-th mandatory ``LatexGroupNode`` argument (1 = last)."""
    nodeargd = getattr(macro_node, "nodeargd", None)
    if nodeargd is None or not getattr(nodeargd, "argnlist", None):
        return None
    groups = [
        arg
        for arg in nodeargd.argnlist
        if isinstance(arg, latexwalker.LatexGroupNode)
        and getattr(arg, "delimiters", None) == ("{", "}")
    ]
    if len(groups) < index_from_end:
        return None
    return groups[-index_from_end]


def _group_inner_bounds(group_node: Any, source: str) -> tuple[int, int]:
    start = int(group_node.pos)
    end = _node_end(group_node)
    if end - start >= 2 and source[start] == "{" and source[end - 1] == "}":
        return (start + 1, end - 1)
    return (start, end)


def _apply_style(
    style: TextStyle,
    style_key: str,
    *,
    color: str | None = None,
    style_tag: str | None = None,
) -> TextStyle:
    updated = style.model_copy(deep=True)
    if style_key == "bold":
        updated.bold = True
    elif style_key == "italic":
        updated.italic = True
    elif style_key == "monospace":
        updated.monospace = True
    elif style_key == "superscript":
        updated.superscript = True
        updated.subscript = False
    elif style_key == "subscript":
        updated.subscript = True
        updated.superscript = False
    elif style_key == "underline":
        updated.underline = True
    elif style_key == "strikethrough":
        updated.strikethrough = True
    elif style_key == "styled" and color is not None:
        updated.color = color
    elif style_key == "styled":
        # Distinguish custom styled spans (e.g. \textsc, \hl, \textcolor, custom macros)
        # from plain base_style so inline_tags emits <s id="N">...</s> and keeps raw_source.
        updated.font_name = style_tag or "latex:styled"
    return updated


def _wrap_template(outer_template: str | None, inner_template: str) -> str:
    if outer_template is None:
        return inner_template
    return outer_template.replace(CONTENT_PLACEHOLDER, inner_template)


def _render_with_template(template: str | None, content: str) -> str:
    if template is None:
        return content
    return template.replace(CONTENT_PLACEHOLDER, content)


def _clean_plain_latex_chars(chars: str) -> str:
    # Normalize non-breaking tilde and TeX quotes/dashes gently while keeping math untouched
    text = chars.replace("~", " ")
    text = text.replace("``", "“").replace("''", "”")
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)
    return text


def _is_non_translatable_table_identifier(spans: list[InlineSpan], visible: str) -> bool:
    """Detect technical model/method/benchmark/metric identifiers in table cells."""
    if _TABLE_ACRONYM_CODE_RE.match(visible):
        return True
    tokens = [tok.strip(",;:") for tok in visible.split() if tok.strip(",;:")]
    if not tokens:
        return True

    has_tech_ident = False
    all_ident_or_ver = True
    for tok in tokens:
        if (
            _TABLE_CAMEL_IDENT_RE.match(tok)
            or _TABLE_ALNUM_CODE_RE.match(tok)
            or _TABLE_ACRONYM_CODE_RE.match(tok)
        ):
            has_tech_ident = True
        elif _TABLE_VERSION_TOK_RE.match(tok):
            continue
        else:
            all_ident_or_ver = False
            break
    if has_tech_ident and all_ident_or_ver:
        return True

    # A cited proper-noun baseline cell like `Argus~\cite{li2026argus}` or `Lyra 2~\cite{...}`
    has_cite = any(sp.kind == SpanKind.CITE_ANCHOR for sp in spans)
    return bool(
        has_cite
        and _TABLE_PROPER_CITED_NAME_RE.match(visible)
        and all(t.lower() not in _TABLE_GENERIC_LABEL_WORDS for t in tokens)
    )


def _is_meaningful_prose_spans(spans: list[InlineSpan], *, in_table_cell: bool = False) -> bool:
    visible = "".join(
        sp.text for sp in spans if sp.kind in {SpanKind.TEXT, SpanKind.LINK} and sp.translatable
    ).strip()
    if not visible:
        return False
    if _BARE_URL_RE.match(visible):
        return False
    if not _HAS_LETTER_RE.search(visible):
        return False
    if _NUMERIC_OR_SYMBOL_ONLY_RE.match(visible):
        return False
    if _SHORT_METRIC_TOKEN_RE.match(visible):
        return False
    return not (in_table_cell and _is_non_translatable_table_identifier(spans, visible))


def _scan_balanced_braces(text: str, open_pos: int) -> int | None:
    """Given ``text[open_pos] == '{'``, return index of matching ``'}'`` or None."""
    if open_pos >= len(text) or text[open_pos] != "{":
        return None
    depth = 0
    i = open_pos
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "%":
            nl = text.find("\n", i)
            if nl == -1:
                return None
            i = nl + 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _scan_balanced_brackets(text: str, open_pos: int) -> int | None:
    """Given ``text[open_pos] == '['``, return index of matching ``']'`` or None."""
    if open_pos >= len(text) or text[open_pos] != "[":
        return None
    depth = 0
    brace_depth = 0
    i = open_pos
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "%":
            nl = text.find("\n", i)
            if nl == -1:
                return None
            i = nl + 1
            continue
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif brace_depth == 0:
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return None


def _skip_ws_and_comments(text: str, pos: int) -> int:
    n = len(text)
    i = pos
    while i < n:
        if text[i].isspace():
            i += 1
        elif text[i] == "%":
            nl = text.find("\n", i)
            if nl == -1:
                return n
            i = nl + 1
        else:
            break
    return i


def _find_tabular_body_range(env_node: Any, source: str) -> tuple[int, int] | None:
    """Return exact ``(body_start, body_end)`` inside a tabular environment after its colspec."""
    env_name = env_node.environmentname
    start = int(env_node.pos)
    end = _node_end(env_node)

    # Locate end of \begin{env_name}
    m_begin = re.match(rf"\\begin\s*\{{\s*{re.escape(env_name)}\s*\}}", source[start:end])
    if not m_begin:
        return None
    cursor = start + m_begin.end()

    # Locate start of \end{env_name}
    m_end = re.search(rf"\\end\s*\{{\s*{re.escape(env_name)}\s*\}}\s*$", source[start:end])
    if not m_end:
        return None
    body_end = start + m_end.start()

    # Skip environment header args: tabular*{width}[pos]{cols}, tabularx{width}[pos]{cols},
    # tabular[pos]{cols}, longtable[pos]{cols}
    cursor = _skip_ws_and_comments(source, cursor)
    if (
        env_name in {"tabular*", "tabularx", "tabulary"}
        and cursor < body_end
        and source[cursor] == "{"
    ):
        close_w = _scan_balanced_braces(source, cursor)
        if close_w is None or close_w >= body_end:
            return None
        cursor = _skip_ws_and_comments(source, close_w + 1)

    if cursor < body_end and source[cursor] == "[":
        close_opt = _scan_balanced_brackets(source, cursor)
        if close_opt is not None and close_opt < body_end:
            cursor = _skip_ws_and_comments(source, close_opt + 1)

    if cursor < body_end and source[cursor] == "{":
        close_spec = _scan_balanced_braces(source, cursor)
        if close_spec is None or close_spec >= body_end:
            return None
        cursor = close_spec + 1

    if cursor >= body_end:
        return None
    return (cursor, body_end)


def _split_tabular_rows(source: str, body_start: int, body_end: int) -> list[tuple[int, int]]:
    """Split a tabular body into ``(row_start, row_end)`` slices separated by top-level ``\\\\``."""
    rows: list[tuple[int, int]] = []
    cur_start = body_start
    brace_depth = 0
    env_depth = 0
    i = body_start
    while i < body_end:
        ch = source[i]
        if ch == "%":
            nl = source.find("\n", i, body_end)
            i = body_end if nl == -1 else nl + 1
            continue
        if ch == "{":
            brace_depth += 1
            i += 1
            continue
        if ch == "}":
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue
        if ch == "\\":
            # Track nested \begin{...} / \end{...}
            if source.startswith("\\begin{", i):
                env_depth += 1
                i += 7
                continue
            if source.startswith("\\end{", i):
                env_depth = max(0, env_depth - 1)
                i += 5
                continue
            if (
                brace_depth == 0
                and env_depth == 0
                and i + 1 < body_end
                and source[i + 1] == "\\"
            ):
                rows.append((cur_start, i))
                j = i + 2
                # Skip optional '*' and '[length]' right after \\
                j = _skip_ws_and_comments(source, j)
                if j < body_end and source[j] == "*":
                    j = _skip_ws_and_comments(source, j + 1)
                if j < body_end and source[j] == "[":
                    close_b = _scan_balanced_brackets(source, j)
                    if close_b is not None and close_b < body_end:
                        j = close_b + 1
                cur_start = j
                i = j
                continue
            # Also treat \tabularnewline as row separator
            if (
                brace_depth == 0
                and env_depth == 0
                and source.startswith("\\tabularnewline", i)
                and (
                    i + 15 >= body_end
                    or not source[i + 15].isalpha()
                )
            ):
                rows.append((cur_start, i))
                cur_start = i + 15
                i = cur_start
                continue
            i += 2
            continue
        i += 1

    if cur_start < body_end:
        rows.append((cur_start, body_end))
    return rows


def _split_tabular_cells(source: str, row_start: int, row_end: int) -> list[tuple[int, int]]:
    """Split a tabular row into ``(cell_start, cell_end)`` slices separated by top-level ``&``."""
    cells: list[tuple[int, int]] = []
    cur_start = row_start
    brace_depth = 0
    env_depth = 0
    i = row_start
    while i < row_end:
        ch = source[i]
        if ch == "%":
            nl = source.find("\n", i, row_end)
            i = row_end if nl == -1 else nl + 1
            continue
        if ch == "{":
            brace_depth += 1
            i += 1
            continue
        if ch == "}":
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue
        if ch == "\\":
            if source.startswith("\\begin{", i):
                env_depth += 1
                i += 7
                continue
            if source.startswith("\\end{", i):
                env_depth = max(0, env_depth - 1)
                i += 5
                continue
            i += 2
            continue
        if ch == "&" and brace_depth == 0 and env_depth == 0:
            cells.append((cur_start, i))
            cur_start = i + 1
        i += 1
    cells.append((cur_start, row_end))
    return cells


def _unwrap_multicolumn_multirow(
    source: str,
    cell_start: int,
    cell_end: int,
) -> tuple[int, int, int, int]:
    """Unwrap ``\\multicolumn{c}{align}{...}`` and ``\\multirow{r}[b]{w}[v]{...}``.

    Returns ``(inner_start, inner_end, row_span, col_span)``.
    """
    row_span = 1
    col_span = 1
    s = cell_start
    e = cell_end

    # Iteratively unwrap outer \multicolumn / \multirow wrappers (at most 3 layers)
    for _ in range(3):
        # Trim leading/trailing whitespace & comments
        while s < e and source[s].isspace():
            s += 1
        while e > s and source[e - 1].isspace():
            e -= 1
        sub = source[s:e]
        if sub.startswith("\\multicolumn"):
            pos = s + len("\\multicolumn")
            pos = _skip_ws_and_comments(source, pos)
            if pos >= e or source[pos] != "{":
                break
            c1 = _scan_balanced_braces(source, pos)
            if c1 is None or c1 >= e:
                break
            span_txt = source[pos + 1 : c1].strip()
            pos = _skip_ws_and_comments(source, c1 + 1)
            if pos >= e or source[pos] != "{":
                break
            c2 = _scan_balanced_braces(source, pos)
            if c2 is None or c2 >= e:
                break
            pos = _skip_ws_and_comments(source, c2 + 1)
            if pos >= e or source[pos] != "{":
                break
            c3 = _scan_balanced_braces(source, pos)
            if c3 is None or c3 >= e:
                break
            # Only unwrap if nothing substantive trails after closing brace
            if source[c3 + 1 : e].strip():
                break
            try:
                col_span = max(1, int(span_txt))
            except ValueError:
                col_span = 1
            s, e = pos + 1, c3
            continue

        if sub.startswith("\\multirow"):
            pos = s + len("\\multirow")
            pos = _skip_ws_and_comments(source, pos)
            # Optional alignment [t]/[b]/[c]
            if pos < e and source[pos] == "[":
                cb = _scan_balanced_brackets(source, pos)
                if cb is None or cb >= e:
                    break
                pos = _skip_ws_and_comments(source, cb + 1)
            if pos >= e or source[pos] != "{":
                break
            c1 = _scan_balanced_braces(source, pos)
            if c1 is None or c1 >= e:
                break
            span_txt = source[pos + 1 : c1].strip()
            pos = _skip_ws_and_comments(source, c1 + 1)
            # Optional [bigstruts]
            if pos < e and source[pos] == "[":
                cb = _scan_balanced_brackets(source, pos)
                if cb is None or cb >= e:
                    break
                pos = _skip_ws_and_comments(source, cb + 1)
            # Mandatory {width}
            if pos >= e or source[pos] != "{":
                break
            c2 = _scan_balanced_braces(source, pos)
            if c2 is None or c2 >= e:
                break
            pos = _skip_ws_and_comments(source, c2 + 1)
            # Optional [vmove]
            if pos < e and source[pos] == "[":
                cb = _scan_balanced_brackets(source, pos)
                if cb is None or cb >= e:
                    break
                pos = _skip_ws_and_comments(source, cb + 1)
            # Mandatory {text}
            if pos >= e or source[pos] != "{":
                break
            c3 = _scan_balanced_braces(source, pos)
            if c3 is None or c3 >= e:
                break
            if source[c3 + 1 : e].strip():
                break
            try:
                row_span = max(1, int(float(span_txt)))
            except ValueError:
                row_span = 1
            s, e = pos + 1, c3
            continue

        break

    # Preserve outer single grouping braces `{Header}` (critical for siunitx `S`-columns!)
    # unless the group starts with a legacy TeX font/color switch like `{\bf ...}`.
    while s < e and source[s].isspace():
        s += 1
    while e > s and source[e - 1].isspace():
        e -= 1
    if s < e and source[s] == "{":
        close_grp = _scan_balanced_braces(source, s)
        if close_grp == e - 1:
            inner_candidate = source[s + 1 : close_grp]
            if inner_candidate.strip() and not _OUTER_BRACE_SWITCH_RE.match(inner_candidate):
                s, e = s + 1, close_grp

    return (s, e, row_span, col_span)


def _discover_custom_text_macros(project: LatexProject) -> tuple[frozenset[str], frozenset[str]]:
    """Discover safe single-arg author text-formatting macros from project ``.tex`` files.

    Returns ``(pure_style_macros, delimiter_macros)``:
    - ``pure_style_macros``: wrappers adding only formatting commands around ``#1``
      (e.g. ``\\newcommand{\\final}[1]{{\\color{black}{#1}}}``, ``\\para``, ``\\rev``).
    - ``delimiter_macros``: wrappers adding short punctuation/quotes around ``#1``
      (e.g. ``\\newcommand{\\quot}[1]{\\emph{``#1''}}``).
    """
    pure_style: set[str] = set()
    delimiters: set[str] = set()

    for rel_path, sf in project.source_files.items():
        if rel_path.lower().endswith(".bbl"):
            continue
        cleaned = strip_latex_comments(sf.content)
        for m in _NEWCMD_ONE_ARG_RE.finditer(cleaned):
            name = m.group(1) or m.group(2)
            if not name or len(name) < 2 or name in _RESERVED_MACRO_NAMES:
                continue
            pos = m.end()
            # Reject macros with optional default arg `[...]` (e.g. \newcommand{\x}[1][def]{...})
            if pos < len(cleaned) and cleaned[pos] == "[":
                continue
            if pos >= len(cleaned) or cleaned[pos] != "{":
                continue
            close_pos = _scan_balanced_braces(cleaned, pos)
            if close_pos is None:
                continue
            body = cleaned[pos + 1 : close_pos]
            if body.count("#1") != 1 or re.search(r"#[2-9]", body) or "$" in body:
                continue
            # All control words in body must be strictly inside the safe text-formatting allowlist
            cmds = _CTRL_WORD_RE.findall(body)
            if any(cmd not in _SAFE_CUSTOM_TEXT_BODY_MACROS for cmd in cmds):
                continue
            # Also reject backslash escapes that could introduce math/control side effects
            if re.search(r"\\[^A-Za-z\s]", body):
                continue

            # Determine whether body adds visible literal delimiters around #1
            residual = _COLOR_CMD_ARG_RE.sub("", body)
            residual = _CTRL_WORD_RE.sub("", residual)
            residual = residual.replace("#1", "")
            residual = re.sub(r"[{} \t\r\n]+", "", residual)
            if not residual:
                pure_style.add(name)
                delimiters.discard(name)
            elif (
                len(residual) <= 8
                and not re.search(r"[A-Za-z0-9]", residual)
                and name not in pure_style
            ):
                delimiters.add(name)

    return frozenset(pure_style), frozenset(delimiters)


def _build_project_context_db(custom_macros: frozenset[str]) -> Any:
    """Return shared default DB if no custom macros, else a fresh DB extended with them."""
    if not custom_macros:
        return build_latex_context_db()
    # Build fresh copy by invoking default + academic + custom specs so cached global stays clean
    global _LATEX_CONTEXT_DB
    saved = _LATEX_CONTEXT_DB
    _LATEX_CONTEXT_DB = None
    try:
        db = build_latex_context_db()
    finally:
        _LATEX_CONTEXT_DB = saved
    db.add_context_category(
        "paper-translator-project-custom",
        prepend=True,
        macros=[macrospec.MacroSpec(name, "{") for name in sorted(custom_macros)],
    )
    return db


@dataclass
class _PendingFootnote:
    span_id: str
    inner_start: int
    inner_end: int
    inner_nodes: list[Any]
    command_name: str


@dataclass
class _ParserState:
    project: LatexProject
    context_db: Any
    custom_style_macros: frozenset[str] = field(default_factory=frozenset)
    custom_delimiter_macros: frozenset[str] = field(default_factory=frozenset)
    sections: list[SectionNode] = field(default_factory=list)
    section_stack: list[SectionNode] = field(default_factory=list)
    blocks: list[BlockNode] = field(default_factory=list)
    bindings: dict[str, LatexBlockBinding] = field(default_factory=dict)
    file_order: list[str] = field(default_factory=list)
    active_files: set[str] = field(default_factory=set)
    line_indices: dict[str, _LineIndex] = field(default_factory=dict)
    title_text: str | None = None
    authors: list[str] = field(default_factory=list)
    _block_counter: int = 0
    _section_counter: int = 0
    _span_counter: int = 0

    def next_block_id(self) -> str:
        self._block_counter += 1
        return f"b{self._block_counter:04d}"

    def next_section_id(self) -> str:
        self._section_counter += 1
        return f"sec{self._section_counter:03d}"

    def next_span_id(self) -> str:
        self._span_counter += 1
        return f"s{self._span_counter:05d}"

    def current_section_id(self) -> str | None:
        return self.section_stack[-1].section_id if self.section_stack else None

    def get_line_index(self, file_path: str, content: str) -> _LineIndex:
        idx = self.line_indices.get(file_path)
        if idx is None:
            idx = _LineIndex(content)
            self.line_indices[file_path] = idx
        return idx

    def push_section(self, title: str, level: int) -> SectionNode:
        clamped_level = max(1, min(6, level))
        while self.section_stack and self.section_stack[-1].level >= clamped_level:
            self.section_stack.pop()
        parent = self.section_stack[-1] if self.section_stack else None
        sec = SectionNode(
            section_id=self.next_section_id(),
            title=title.strip() or f"Section {self._section_counter}",
            level=clamped_level,
            parent_id=parent.section_id if parent else None,
        )
        if parent is not None:
            parent.child_ids.append(sec.section_id)
        self.sections.append(sec)
        self.section_stack.append(sec)
        return sec

    def register_block(
        self,
        block: BlockNode,
        *,
        file_path: str,
        content: str,
        char_start: int,
        char_end: int,
        slot_kind: str,
        parent_block_id: str | None = None,
        parent_span_id: str | None = None,
        command_name: str | None = None,
        is_in_preamble: bool = False,
        append_top_level: bool = True,
    ) -> BlockNode:
        line_idx = self.get_line_index(file_path, content)
        anchor, s_line, e_line, s_col, e_col = _make_anchor(
            file_path, line_idx, char_start, char_end
        )
        block.anchors = [anchor]
        if block.section_id is None:
            block.section_id = self.current_section_id()
        block.reading_order = len(self.blocks)
        if append_top_level:
            self.blocks.append(block)
            if block.section_id is not None:
                sec = next(
                    (s for s in self.sections if s.section_id == block.section_id),
                    None,
                )
                if sec is not None:
                    sec.block_ids.append(block.block_id)
        self.bindings[block.block_id] = LatexBlockBinding(
            block_id=block.block_id,
            file_path=file_path,
            char_start=char_start,
            char_end=char_end,
            start_line=s_line,
            end_line=e_line,
            start_col=s_col,
            end_col=e_col,
            slot_kind=slot_kind,
            parent_block_id=parent_block_id,
            parent_span_id=parent_span_id,
            command_name=command_name,
            raw_source=content[char_start:char_end],
            is_in_preamble=is_in_preamble,
        )
        return block


def _extract_inline_spans(
    nodes: list[Any],
    source: str,
    state: _ParserState,
    *,
    cur_style: TextStyle | None = None,
    wrapper_template: str | None = None,
    pending_footnotes: list[_PendingFootnote] | None = None,
) -> list[InlineSpan]:
    """Convert a sequence of inline pylatexenc nodes into flat, self-contained ``InlineSpan``s."""
    style = cur_style if cur_style is not None else TextStyle()
    spans: list[InlineSpan] = []

    def _append_text(txt: str, sp_style: TextStyle, sp_template: str | None) -> None:
        if not txt:
            return
        if (
            spans
            and spans[-1].kind == SpanKind.TEXT
            and spans[-1].translatable is not False
            and spans[-1].style == sp_style
            and spans[-1].raw_source == sp_template
        ):
            spans[-1].text += txt
            return
        spans.append(
            InlineSpan(
                span_id=state.next_span_id(),
                kind=SpanKind.TEXT,
                text=txt,
                style=sp_style.model_copy(deep=True),
                raw_source=sp_template,
                translatable=True,
            )
        )

    def _append_atomic(kind: SpanKind, raw_latex: str, *, text: str = "") -> InlineSpan:
        wrapped = _render_with_template(wrapper_template, raw_latex)
        sp = InlineSpan(
            span_id=state.next_span_id(),
            kind=kind,
            text=text,
            style=style.model_copy(deep=True),
            raw_source=wrapped,
            translatable=False,
        )
        spans.append(sp)
        return sp

    idx = 0
    total = len(nodes)
    while idx < total:
        node = nodes[idx]

        if isinstance(node, latexwalker.LatexCommentNode):
            idx += 1
            continue

        if isinstance(node, latexwalker.LatexCharsNode):
            cleaned = _clean_plain_latex_chars(node.chars)
            _append_text(cleaned, style, wrapper_template)
            idx += 1
            continue

        if isinstance(node, latexwalker.LatexSpecialsNode):
            raw_spec = source[node.pos : _node_end(node)]
            if raw_spec == "~":
                _append_text(" ", style, wrapper_template)
            elif raw_spec in {"``", "''", "--", "---"}:
                _append_text(_clean_plain_latex_chars(raw_spec), style, wrapper_template)
            else:
                _append_atomic(SpanKind.LATEX_COMMAND, raw_spec)
            idx += 1
            continue

        if isinstance(node, latexwalker.LatexMathNode):
            raw_math = source[node.pos : _node_end(node)]
            # Keep math unwrapped or wrapped safely
            sp = InlineSpan(
                span_id=state.next_span_id(),
                kind=SpanKind.INLINE_MATH,
                text=raw_math,
                style=style.model_copy(deep=True),
                raw_source=_render_with_template(wrapper_template, raw_math),
                translatable=False,
            )
            spans.append(sp)
            idx += 1
            continue

        if isinstance(node, latexwalker.LatexMacroNode):
            mname = node.macroname
            raw_macro = source[node.pos : _node_end(node)]

            # 1. Escaped single-char special symbols (\% \& \_ \# \$ \{ \})
            if mname in _ESCAPED_CHAR_MACROS:
                _append_text(_ESCAPED_CHAR_MACROS[mname], style, wrapper_template)
                idx += 1
                continue

            # 2. Accent macros (\'e, \"o, \c{c}, etc.) -> clean Unicode for LLM
            if mname in _ACCENT_TABLES:
                arg_char = None
                consumed_extra = 0
                grp = _get_mandatory_group_arg(node, 1)
                nodeargd = getattr(node, "nodeargd", None)
                argnlist = list(nodeargd.argnlist) if nodeargd and nodeargd.argnlist else []
                if grp is not None and len(grp.nodelist) == 1 and isinstance(
                    grp.nodelist[0], latexwalker.LatexCharsNode
                ):
                    arg_char = grp.nodelist[0].chars.strip()
                elif argnlist and isinstance(argnlist[-1], latexwalker.LatexCharsNode):
                    arg_char = argnlist[-1].chars.strip()
                elif idx + 1 < total and isinstance(nodes[idx + 1], latexwalker.LatexGroupNode):
                    nxt = nodes[idx + 1]
                    if nxt.pos == _node_end(node) and len(nxt.nodelist) == 1 and isinstance(
                        nxt.nodelist[0], latexwalker.LatexCharsNode
                    ):
                        arg_char = nxt.nodelist[0].chars.strip()
                        consumed_extra = 1
                elif idx + 1 < total and isinstance(nodes[idx + 1], latexwalker.LatexCharsNode):
                    nxt = nodes[idx + 1]
                    if nxt.pos == _node_end(node) and nxt.chars:
                        cand = nxt.chars[0]
                        if cand in _ACCENT_TABLES[mname]:
                            _append_text(_ACCENT_TABLES[mname][cand], style, wrapper_template)
                            rest = _clean_plain_latex_chars(nxt.chars[1:])
                            _append_text(rest, style, wrapper_template)
                            idx += 2
                            continue
                if arg_char and arg_char in _ACCENT_TABLES[mname]:
                    _append_text(_ACCENT_TABLES[mname][arg_char], style, wrapper_template)
                    idx += 1 + consumed_extra
                    continue
                _append_atomic(SpanKind.LATEX_COMMAND, raw_macro)
                idx += 1
                continue

            # 3. Named accented / typographic characters (\ss, \ae, \ldots, etc.)
            if mname in _NAMED_CHAR_MACROS:
                # Consume empty trailing {} if present (e.g. \ldots{})
                extra = 0
                if (
                    idx + 1 < total
                    and isinstance(nodes[idx + 1], latexwalker.LatexGroupNode)
                    and nodes[idx + 1].pos == _node_end(node)
                    and not nodes[idx + 1].nodelist
                ):
                    extra = 1
                _append_text(_NAMED_CHAR_MACROS[mname], style, wrapper_template)
                idx += 1 + extra
                continue

            # 4. Citations
            if mname in _CITE_MACROS:
                _append_atomic(SpanKind.CITE_ANCHOR, raw_macro)
                idx += 1
                continue

            # 5. Footnotes -> atomic FOOTNOTE_REF in parent + separate FOOTNOTE block
            if mname in _FOOTNOTE_MACROS and pending_footnotes is not None:
                grp = _get_mandatory_group_arg(node, 1)
                if grp is not None and grp.nodelist:
                    inner_s, inner_e = _group_inner_bounds(grp, source)
                    sp = _append_atomic(SpanKind.FOOTNOTE_REF, raw_macro)
                    pending_footnotes.append(
                        _PendingFootnote(
                            span_id=sp.span_id,
                            inner_start=inner_s,
                            inner_end=inner_e,
                            inner_nodes=list(grp.nodelist),
                            command_name=mname,
                        )
                    )
                else:
                    _append_atomic(SpanKind.FOOTNOTE_REF, raw_macro)
                idx += 1
                continue

            # 6. Hyperlinks: \href{url}{label} and \hyperref[target]{label}
            if mname in {"href", "hyperref"}:
                nodeargd = getattr(node, "nodeargd", None)
                args = list(nodeargd.argnlist) if nodeargd and nodeargd.argnlist else []
                label_grp = _get_mandatory_group_arg(node, 1)
                if label_grp is not None and label_grp.nodelist:
                    inner_spans = _extract_inline_spans(
                        list(label_grp.nodelist),
                        source,
                        state,
                        cur_style=style,
                        wrapper_template=None,
                        pending_footnotes=pending_footnotes,
                    )
                    if (
                        len(inner_spans) == 1
                        and inner_spans[0].kind == SpanKind.TEXT
                        and inner_spans[0].translatable
                    ):
                        label_s, label_e = _group_inner_bounds(label_grp, source)
                        prefix = source[node.pos : label_s]
                        suffix = source[label_e : _node_end(node)]
                        link_template = _wrap_template(
                            wrapper_template,
                            f"{prefix}{CONTENT_PLACEHOLDER}{suffix}",
                        )
                        href_val: str | None = None
                        dest_val: str | None = None
                        if mname == "href" and len(args) >= 2 and args[0] is not None:
                            u_s, u_e = _group_inner_bounds(args[0], source)
                            href_val = source[u_s:u_e].strip() or "https://example.invalid"
                        else:
                            opt_raw = (
                                source[args[0].pos : _node_end(args[0])].strip("[]")
                                if args and args[0] is not None
                                else "ref"
                            )
                            dest_val = opt_raw or "ref"
                        if href_val is not None or dest_val is not None:
                            spans.append(
                                InlineSpan(
                                    span_id=state.next_span_id(),
                                    kind=SpanKind.LINK,
                                    text=inner_spans[0].text,
                                    style=style.model_copy(deep=True),
                                    raw_source=link_template,
                                    href=href_val,
                                    target_dest=dest_val,
                                    translatable=True,
                                )
                            )
                            idx += 1
                            continue
                _append_atomic(SpanKind.LATEX_COMMAND, raw_macro)
                idx += 1
                continue

            # 7. Inline formatting macros (\textbf, \emph, \texttt, \textcolor, custom wrappers)
            if (
                mname in _STYLE_MACROS
                or mname == "textcolor"
                or mname in state.custom_style_macros
                or mname in state.custom_delimiter_macros
            ):
                grp = _get_mandatory_group_arg(node, 1)
                if grp is not None and grp.nodelist:
                    inner_s, inner_e = _group_inner_bounds(grp, source)
                    prefix = source[node.pos : inner_s]
                    suffix = source[inner_e : _node_end(node)]
                    style_key = _STYLE_MACROS.get(mname, "styled")
                    style_tag = f"latex:{mname}"
                    if mname == "textcolor":
                        c_grp = _get_mandatory_group_arg(node, 2)
                        if c_grp is not None:
                            cs, ce = _group_inner_bounds(c_grp, source)
                            c_name = source[cs:ce].strip()
                            if c_name:
                                style_tag = f"latex:textcolor:{c_name}"
                    next_style = _apply_style(style, style_key, style_tag=style_tag)
                    next_template = _wrap_template(
                        wrapper_template,
                        f"{prefix}{CONTENT_PLACEHOLDER}{suffix}",
                    )
                    if mname in state.custom_delimiter_macros:
                        # Delimiter macros (e.g. \quot{...} -> ``...'') must NOT duplicate quotes
                        # across multiple spans; unwrap only when inner content is a single span.
                        probe_fn: list[_PendingFootnote] = []
                        sub_spans = _extract_inline_spans(
                            list(grp.nodelist),
                            source,
                            state,
                            cur_style=next_style,
                            wrapper_template=next_template,
                            pending_footnotes=probe_fn,
                        )
                        if (
                            len(sub_spans) == 1
                            and sub_spans[0].kind == SpanKind.TEXT
                            and sub_spans[0].translatable
                            and not probe_fn
                        ):
                            spans.extend(sub_spans)
                            idx += 1
                            continue
                        _append_atomic(SpanKind.LATEX_COMMAND, raw_macro)
                        idx += 1
                        continue
                    # Recurse so nested math/cites/formatting become self-contained flat spans
                    sub_spans = _extract_inline_spans(
                        list(grp.nodelist),
                        source,
                        state,
                        cur_style=next_style,
                        wrapper_template=next_template,
                        pending_footnotes=pending_footnotes,
                    )
                    spans.extend(sub_spans)
                    idx += 1
                    continue
                _append_atomic(SpanKind.LATEX_COMMAND, raw_macro)
                idx += 1
                continue

            # 8. Known protected commands (\ref, \eqref, \label, \url, \verb, etc.)
            if mname in _REF_AND_CMD_MACROS or mname in {"\\", "newline"}:
                _append_atomic(SpanKind.LATEX_COMMAND, raw_macro)
                idx += 1
                continue

            # 9. Unknown / custom macros: greedily absorb immediately adjacent [...], {...} args
            end_pos = _node_end(node)
            j = idx + 1
            while j < total:
                nxt = nodes[j]
                if nxt.pos != end_pos:
                    break
                if isinstance(nxt, latexwalker.LatexGroupNode):
                    end_pos = _node_end(nxt)
                    j += 1
                    continue
                break
            _append_atomic(SpanKind.LATEX_COMMAND, source[node.pos : end_pos])
            idx = j
            continue

        if isinstance(node, latexwalker.LatexGroupNode):
            # Check for legacy style switches {\em ...}, {\bf ...}, {\tt ...}
            inner_list = [
                n for n in node.nodelist if not isinstance(n, latexwalker.LatexCommentNode)
            ]
            if (
                inner_list
                and isinstance(inner_list[0], latexwalker.LatexMacroNode)
                and inner_list[0].macroname in _LEGACY_GROUP_SWITCHES
            ):
                sw = inner_list[0].macroname
                style_key, tmpl = _LEGACY_GROUP_SWITCHES[sw]
                rest_nodes = inner_list[1:]
                # Strip leading single whitespace after \bf / \em
                if rest_nodes and isinstance(rest_nodes[0], latexwalker.LatexCharsNode):
                    rest_nodes = list(rest_nodes)
                next_style = _apply_style(style, style_key, style_tag=f"latex:{sw}")
                next_template = _wrap_template(wrapper_template, tmpl)
                sub_spans = _extract_inline_spans(
                    rest_nodes,
                    source,
                    state,
                    cur_style=next_style,
                    wrapper_template=next_template,
                    pending_footnotes=pending_footnotes,
                )
                spans.extend(sub_spans)
                idx += 1
                continue

            # Plain grouping braces without macros inside (e.g. {Transformer}) -> keep text safe
            if all(isinstance(n, latexwalker.LatexCharsNode) for n in inner_list) and inner_list:
                raw_grp = source[node.pos : _node_end(node)]
                inner_s, inner_e = _group_inner_bounds(node, source)
                inner_txt = _clean_plain_latex_chars(source[inner_s:inner_e])
                if inner_txt:
                    _append_text(inner_txt, style, wrapper_template)
                else:
                    _append_atomic(SpanKind.LATEX_COMMAND, raw_grp)
                idx += 1
                continue

            # Complex group (e.g. {\color{red}...}, {\small...}) -> protect atomically
            _append_atomic(SpanKind.LATEX_COMMAND, source[node.pos : _node_end(node)])
            idx += 1
            continue

        if isinstance(node, latexwalker.LatexEnvironmentNode):
            # Inline environment inside paragraph (rare) -> protect atomically
            _append_atomic(SpanKind.LATEX_COMMAND, source[node.pos : _node_end(node)])
            idx += 1
            continue

        idx += 1

    return spans


def _trim_node_slice(nodes: list[Any], source: str) -> tuple[list[Any], int, int] | None:
    """Trim leading/trailing comments and whitespace from a paragraph's node sequence."""
    # Drop leading/trailing comments and whitespace-only chars nodes
    start_i = 0
    end_i = len(nodes)
    while start_i < end_i:
        n = nodes[start_i]
        if (
            isinstance(n, latexwalker.LatexCommentNode)
            or (isinstance(n, latexwalker.LatexCharsNode) and not n.chars.strip())
            or (
                isinstance(n, latexwalker.LatexMacroNode)
                and n.macroname in {"noindent", "indent", "label", "centering"}
            )
        ):
            start_i += 1
        else:
            break
    while end_i > start_i:
        n = nodes[end_i - 1]
        if (
            isinstance(n, latexwalker.LatexCommentNode)
            or (isinstance(n, latexwalker.LatexCharsNode) and not n.chars.strip())
            or (isinstance(n, latexwalker.LatexMacroNode) and n.macroname in {"label"})
        ):
            end_i -= 1
        else:
            break

    trimmed = nodes[start_i:end_i]
    if not trimmed:
        return None

    char_start = int(trimmed[0].pos)
    char_end = _node_end(trimmed[-1])
    while char_start < char_end and source[char_start].isspace():
        char_start += 1
    while char_end > char_start and source[char_end - 1].isspace():
        char_end -= 1
    if char_end <= char_start:
        return None
    return (trimmed, char_start, char_end)


def _emit_prose_block(
    nodes: list[Any],
    *,
    file_path: str,
    source: str,
    state: _ParserState,
    block_type: BlockType,
    slot_kind: str,
    char_bounds: tuple[int, int] | None = None,
    heading_level: int | None = None,
    command_name: str | None = None,
    is_in_preamble: bool = False,
    append_top_level: bool = True,
) -> BlockNode | None:
    """Build and register a translatable prose ``BlockNode`` plus any nested footnote blocks."""
    if char_bounds is None:
        trimmed_info = _trim_node_slice(nodes, source)
        if trimmed_info is None:
            return None
        active_nodes, char_start, char_end = trimmed_info
    else:
        active_nodes = nodes
        char_start, char_end = char_bounds
        while char_start < char_end and source[char_start].isspace():
            char_start += 1
        while char_end > char_start and source[char_end - 1].isspace():
            char_end -= 1
        if char_end <= char_start:
            return None

    pending_footnotes: list[_PendingFootnote] = []
    spans = _extract_inline_spans(
        active_nodes,
        source,
        state,
        pending_footnotes=pending_footnotes,
    )
    if not spans:
        return None

    # Trim leading/trailing pure whitespace on first/last text spans
    if spans and spans[0].kind == SpanKind.TEXT:
        spans[0].text = spans[0].text.lstrip()
    if spans and spans[-1].kind == SpanKind.TEXT:
        spans[-1].text = spans[-1].text.rstrip()
    spans = [sp for sp in spans if not (sp.kind == SpanKind.TEXT and sp.text == "")]
    if not spans:
        return None

    translatable = _is_meaningful_prose_spans(spans, in_table_cell=(slot_kind == "table_cell"))
    block = BlockNode(
        block_id=state.next_block_id(),
        block_type=block_type,
        heading_level=heading_level,
        spans=spans,
        translatable=translatable,
        non_translatable_reason=None if translatable else "non_prose_or_symbol_only",
    )
    state.register_block(
        block,
        file_path=file_path,
        content=source,
        char_start=char_start,
        char_end=char_end,
        slot_kind=slot_kind,
        command_name=command_name,
        is_in_preamble=is_in_preamble,
        append_top_level=append_top_level,
    )

    # Emit any footnotes encountered inside this block as linked FOOTNOTE blocks
    for fn in pending_footnotes:
        fn_spans = _extract_inline_spans(fn.inner_nodes, source, state)
        if not fn_spans or not _is_meaningful_prose_spans(fn_spans):
            continue
        fn_block = BlockNode(
            block_id=state.next_block_id(),
            block_type=BlockType.FOOTNOTE,
            spans=fn_spans,
            translatable=True,
            metadata={
                "parent_block_id": block.block_id,
                "parent_span_id": fn.span_id,
            },
        )
        state.register_block(
            fn_block,
            file_path=file_path,
            content=source,
            char_start=fn.inner_start,
            char_end=fn.inner_end,
            slot_kind="macro_arg",
            parent_block_id=block.block_id,
            parent_span_id=fn.span_id,
            command_name=fn.command_name,
            is_in_preamble=is_in_preamble,
            append_top_level=True,
        )

    return block


def _emit_protected_block(
    node: Any,
    *,
    file_path: str,
    source: str,
    state: _ParserState,
    block_type: BlockType,
    reason: str,
) -> BlockNode:
    char_start = int(node.pos)
    char_end = _node_end(node)
    raw = source[char_start:char_end]
    block = BlockNode(
        block_id=state.next_block_id(),
        block_type=block_type,
        spans=[
            InlineSpan(
                span_id=state.next_span_id(),
                kind=SpanKind.LATEX_COMMAND,
                text=raw[:200],
                raw_source=raw,
                translatable=False,
            )
        ],
        translatable=False,
        non_translatable_reason=reason,
    )
    return state.register_block(
        block,
        file_path=file_path,
        content=source,
        char_start=char_start,
        char_end=char_end,
        slot_kind="protected_block",
        append_top_level=True,
    )


def _parse_tabular_environment(
    env_node: Any,
    *,
    file_path: str,
    source: str,
    state: _ParserState,
    caption_block_id: str | None = None,
) -> BlockNode | None:
    """Parse a ``tabular``/``tabular*``/``tabularx``/``longtable`` env into ``TableGrid``."""
    bounds = _find_tabular_body_range(env_node, source)
    if bounds is None:
        return None
    body_start, body_end = bounds
    body_text = source[body_start:body_end]
    is_three_line = bool(_TABLE_THREE_LINE_RE.search(body_text))

    raw_rows = _split_tabular_rows(source, body_start, body_end)
    placed_cells: list[TableCell] = []
    occupied: set[tuple[int, int]] = set()
    num_rows = 0
    num_cols = 0
    header_ended = False
    logical_row = 0

    for r_start, r_end in raw_rows:
        row_raw = source[r_start:r_end]
        if ("\\midrule" in row_raw or "\\hline" in row_raw) and logical_row > 0:
            header_ended = True

        # Handle \caption{...} inside longtable rows
        if env_node.environmentname == "longtable" and "\\caption" in row_raw:
            cap_nodes = _walk_subrange(state.context_db, source, r_start, r_end)
            for cn in cap_nodes:
                if isinstance(cn, latexwalker.LatexMacroNode) and cn.macroname in _CAPTION_MACROS:
                    grp = _get_mandatory_group_arg(cn, 1)
                    if grp is not None and grp.nodelist:
                        inner_s, inner_e = _group_inner_bounds(grp, source)
                        cap_blk = _emit_prose_block(
                            list(grp.nodelist),
                            file_path=file_path,
                            source=source,
                            state=state,
                            block_type=BlockType.CAPTION,
                            slot_kind="macro_arg",
                            char_bounds=(inner_s, inner_e),
                            command_name=cn.macroname,
                        )
                        if cap_blk is not None and caption_block_id is None:
                            caption_block_id = cap_blk.block_id
            continue

        # Trim leading/trailing booktabs/rule directives from the row
        m_pre = _TABLE_DIRECTIVE_PREFIX_RE.match(row_raw)
        if m_pre:
            r_start += m_pre.end()
            row_raw = source[r_start:r_end]
        m_suf = _TABLE_DIRECTIVE_SUFFIX_RE.search(row_raw)
        if m_suf:
            r_end -= len(row_raw) - m_suf.start()
            row_raw = source[r_start:r_end]

        if not strip_latex_comments(row_raw).strip():
            continue

        raw_cells = _split_tabular_cells(source, r_start, r_end)
        col_cursor = 0
        row_has_any_cell = False

        for c_start, c_end in raw_cells:
            cell_raw = source[c_start:c_end]
            m_cpre = _TABLE_DIRECTIVE_PREFIX_RE.match(cell_raw)
            if m_cpre:
                c_start += m_cpre.end()
                cell_raw = source[c_start:c_end]
            m_csuf = _TABLE_DIRECTIVE_SUFFIX_RE.search(cell_raw)
            if m_csuf:
                c_end -= len(cell_raw) - m_csuf.start()

            inner_s, inner_e, r_span, c_span = _unwrap_multicolumn_multirow(
                source, c_start, c_end
            )

            # Advance col_cursor past positions already occupied by an earlier \multirow
            while (logical_row, col_cursor) in occupied:
                col_cursor += 1

            # Clamp col_span/row_span if an irregular LaTeX table would otherwise overlap
            safe_c_span = 1
            while safe_c_span < c_span and (logical_row, col_cursor + safe_c_span) not in occupied:
                safe_c_span += 1
            safe_r_span = max(1, r_span)

            cell_blocks: list[BlockNode] = []
            cell_text_raw = source[inner_s:inner_e]
            if strip_latex_comments(cell_text_raw).strip():
                # Parse cell inner LaTeX with offset shifted to full source
                cell_nodes = _walk_subrange(state.context_db, source, inner_s, inner_e)
                blk = _emit_prose_block(
                    cell_nodes,
                    file_path=file_path,
                    source=source,
                    state=state,
                    block_type=BlockType.PARAGRAPH,
                    slot_kind="table_cell",
                    char_bounds=(inner_s, inner_e),
                    append_top_level=False,
                )
                if blk is not None:
                    cell_blocks.append(blk)

            for dr in range(safe_r_span):
                for dc in range(safe_c_span):
                    occupied.add((logical_row + dr, col_cursor + dc))

            placed_cells.append(
                TableCell(
                    row=logical_row,
                    col=col_cursor,
                    row_span=safe_r_span,
                    col_span=safe_c_span,
                    is_header=not header_ended and logical_row == 0,
                    alignment=Alignment.UNKNOWN,
                    blocks=cell_blocks,
                )
            )
            num_rows = max(num_rows, logical_row + safe_r_span)
            num_cols = max(num_cols, col_cursor + safe_c_span)
            col_cursor += safe_c_span
            row_has_any_cell = True

        if row_has_any_cell:
            logical_row += 1

    grid = TableGrid(
        num_rows=num_rows,
        num_cols=num_cols,
        cells=placed_cells,
        is_three_line=is_three_line,
        caption_block_id=caption_block_id,
    )
    table_block = BlockNode(
        block_id=state.next_block_id(),
        block_type=BlockType.TABLE,
        table=grid,
        translatable=False,
        non_translatable_reason="table_container",
    )
    return state.register_block(
        table_block,
        file_path=file_path,
        content=source,
        char_start=int(env_node.pos),
        char_end=_node_end(env_node),
        slot_kind="protected_block",
        append_top_level=True,
    )


def _walk_subrange(
    context_db: Any,
    source: str,
    start: int,
    end: int,
) -> list[Any]:
    """Parse ``source[start:end]`` and return AST nodes with positions shifted by ``start``."""
    sub = source[start:end]
    sub_w = latexwalker.LatexWalker(
        sub,
        latex_context=context_db,
        tolerant_parsing=True,
    )
    nodes, _, _ = sub_w.get_latex_nodes()
    _shift_node_positions(nodes, start)
    return list(nodes)


def _shift_node_positions(nodes: list[Any], delta: int) -> None:
    if delta == 0:
        return
    for n in nodes:
        if n is None:
            continue
        if hasattr(n, "pos") and n.pos is not None:
            n.pos = int(n.pos) + delta
        if hasattr(n, "nodelist") and n.nodelist:
            _shift_node_positions(n.nodelist, delta)
        nodeargd = getattr(n, "nodeargd", None)
        if nodeargd is not None and getattr(nodeargd, "argnlist", None):
            _shift_node_positions(nodeargd.argnlist, delta)


def _extract_preamble_metadata(
    preamble: str,
    file_path: str,
    full_source: str,
    state: _ParserState,
) -> None:
    """Extract ``\\title``/``\\subtitle`` blocks and read-only author metadata from the preamble."""
    w = latexwalker.LatexWalker(
        preamble,
        latex_context=state.context_db,
        tolerant_parsing=True,
    )
    nodes, _, _ = w.get_latex_nodes()
    idx = 0
    while idx < len(nodes):
        node = nodes[idx]
        if isinstance(node, latexwalker.LatexMacroNode):
            mname = node.macroname
            if mname in _DEF_SKIP_MACROS:
                idx += 1
                continue
            if mname in _TITLE_MACROS:
                grp = _get_mandatory_group_arg(node, 1)
                if grp is not None and grp.nodelist:
                    inner_s, inner_e = _group_inner_bounds(grp, full_source)
                    h_lvl = 2 if mname == "subtitle" else 1
                    blk = _emit_prose_block(
                        list(grp.nodelist),
                        file_path=file_path,
                        source=full_source,
                        state=state,
                        block_type=BlockType.TITLE,
                        slot_kind="macro_arg",
                        char_bounds=(inner_s, inner_e),
                        heading_level=h_lvl,
                        command_name=mname,
                        is_in_preamble=True,
                    )
                    if blk is not None and mname in {"title", "icmltitle"} and not state.title_text:
                        state.title_text = blk.plain_text().strip()
            elif mname == "author":
                grp = _get_mandatory_group_arg(node, 1)
                if grp is not None and grp.nodelist:
                    inner_s, inner_e = _group_inner_bounds(grp, full_source)
                    raw_auth = strip_latex_comments(full_source[inner_s:inner_e])
                    cleaned = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", raw_auth)
                    cleaned = re.sub(r"[{}~]", " ", cleaned)
                    for part in re.split(r"(?:\\\\|\\and|,|\band\b)", cleaned):
                        name = " ".join(part.split()).strip()
                        if name and len(name) <= 80 and name not in state.authors:
                            state.authors.append(name)
        idx += 1

    # Extract teaser figures/captions attached to \@maketitle in the preamble
    # (e.g. `\g@addto@macro\@maketitle{\vspace{-13.5pt}\input{fig/teaser}}`).
    cleaned_pre = strip_latex_comments(preamble)
    for m_hook in _MAKETITLE_HOOK_RE.finditer(cleaned_pre):
        open_brace = m_hook.end() - 1
        close_brace = _scan_balanced_braces(cleaned_pre, open_brace)
        if close_brace is None or close_brace <= open_brace:
            continue
        hook_inner_s = open_brace + 1
        hook_inner_e = close_brace
        hook_body = cleaned_pre[hook_inner_s:hook_inner_e]
        for m_inc in _PREAMBLE_INCLUDE_RE.finditer(hook_body):
            raw_target = m_inc.group(1)
            resolved = _resolve_include_target(
                state.project.root_path,
                file_path,
                raw_target,
            )
            if (
                resolved is not None
                and resolved in state.project.source_files
                and not resolved.lower().endswith(".bbl")
                and resolved not in state.active_files
            ):
                _parse_single_file(resolved, state, is_main=False)
        if "\\caption" in hook_body:
            hook_nodes = _walk_subrange(state.context_db, full_source, hook_inner_s, hook_inner_e)
            _scan_captions_only(
                hook_nodes,
                file_path=file_path,
                source=full_source,
                state=state,
                is_in_preamble=True,
            )


def _scan_captions_only(
    nodes: list[Any],
    *,
    file_path: str,
    source: str,
    state: _ParserState,
    is_in_preamble: bool = False,
) -> str | None:
    """Recursively find and extract only ``\\caption`` macros inside protected algorithm floats."""
    found_cap_id: str | None = None
    for node in nodes:
        if isinstance(node, latexwalker.LatexMacroNode) and node.macroname in _CAPTION_MACROS:
            grp = _get_mandatory_group_arg(node, 1)
            if grp is not None and grp.nodelist:
                inner_s, inner_e = _group_inner_bounds(grp, source)
                blk = _emit_prose_block(
                    list(grp.nodelist),
                    file_path=file_path,
                    source=source,
                    state=state,
                    block_type=BlockType.CAPTION,
                    slot_kind="macro_arg",
                    char_bounds=(inner_s, inner_e),
                    command_name=node.macroname,
                    is_in_preamble=is_in_preamble,
                )
                if blk is not None and found_cap_id is None:
                    found_cap_id = blk.block_id
        elif (
            isinstance(node, latexwalker.LatexEnvironmentNode)
            and node.environmentname not in _PROTECTED_ALGO_BODY_ENVS
            and node.nodelist
        ):
            sub_id = _scan_captions_only(
                list(node.nodelist),
                file_path=file_path,
                source=source,
                state=state,
                is_in_preamble=is_in_preamble,
            )
            if found_cap_id is None:
                found_cap_id = sub_id
    return found_cap_id


def _walk_list_environment(
    env_node: Any,
    *,
    file_path: str,
    source: str,
    state: _ParserState,
) -> None:
    """Split a list environment by top-level ``\\item`` and extract ``LIST_ITEM`` blocks."""
    nodelist = list(env_node.nodelist or [])
    current_item_nodes: list[Any] = []
    in_item = False

    def _flush_item() -> None:
        nonlocal current_item_nodes
        if current_item_nodes:
            _walk_body_nodes(
                current_item_nodes,
                file_path=file_path,
                source=source,
                state=state,
                default_block_type=BlockType.LIST_ITEM,
                default_slot_kind="list_item",
            )
            current_item_nodes = []

    for node in nodelist:
        if isinstance(node, latexwalker.LatexMacroNode) and node.macroname == "item":
            _flush_item()
            in_item = True
            # If description list has prose inside \item[Label], extract it safely
            if env_node.environmentname == "description":
                nodeargd = getattr(node, "nodeargd", None)
                args = list(nodeargd.argnlist) if nodeargd and nodeargd.argnlist else []
                if args and args[0] is not None and isinstance(args[0], latexwalker.LatexGroupNode):
                    opt_grp = args[0]
                    opt_s = int(opt_grp.pos) + 1
                    opt_e = _node_end(opt_grp) - 1
                    if opt_e > opt_s and opt_grp.nodelist:
                        _emit_prose_block(
                            list(opt_grp.nodelist),
                            file_path=file_path,
                            source=source,
                            state=state,
                            block_type=BlockType.LIST_ITEM,
                            slot_kind="macro_arg",
                            char_bounds=(opt_s, opt_e),
                            command_name="item",
                        )
            continue
        if in_item:
            current_item_nodes.append(node)

    _flush_item()


def _walk_body_nodes(
    nodes: list[Any],
    *,
    file_path: str,
    source: str,
    state: _ParserState,
    default_block_type: BlockType = BlockType.PARAGRAPH,
    default_slot_kind: str = "body_paragraph",
    float_caption_ref: list[str | None] | None = None,
) -> None:
    """Walk AST nodes in document reading order, extracting blocks & respecting boundaries."""
    para_buf: list[Any] = []

    def _flush_para() -> None:
        nonlocal para_buf
        if not para_buf:
            return
        _emit_prose_block(
            para_buf,
            file_path=file_path,
            source=source,
            state=state,
            block_type=default_block_type,
            slot_kind=default_slot_kind,
        )
        para_buf = []

    idx = 0
    total = len(nodes)
    while idx < total:
        node = nodes[idx]

        # 1. Paragraph break on blank lines inside LatexCharsNode
        if isinstance(node, latexwalker.LatexCharsNode):
            if _BLANK_LINE_RE.search(node.chars):
                seg_start = 0
                for m in _BLANK_LINE_RE.finditer(node.chars):
                    before = node.chars[seg_start : m.start()]
                    if before.strip():
                        para_buf.append(
                            latexwalker.LatexCharsNode(
                                chars=before,
                                pos=int(node.pos) + seg_start,
                                len=len(before),
                                parsing_state=node.parsing_state,
                            )
                        )
                    _flush_para()
                    seg_start = m.end()
                tail = node.chars[seg_start:]
                if tail.strip():
                    para_buf.append(
                        latexwalker.LatexCharsNode(
                            chars=tail,
                            pos=int(node.pos) + seg_start,
                            len=len(tail),
                            parsing_state=node.parsing_state,
                        )
                    )
                idx += 1
                continue
            para_buf.append(node)
            idx += 1
            continue

        # 2. Comments stay out of paragraph boundaries if buffer is empty
        if isinstance(node, latexwalker.LatexCommentNode):
            if para_buf:
                para_buf.append(node)
            idx += 1
            continue

        # 3. Display math ($$...$$, \[...\]) breaks paragraph and is strictly protected
        if isinstance(node, latexwalker.LatexMathNode):
            if getattr(node, "displaytype", "inline") == "display":
                _flush_para()
                _emit_protected_block(
                    node,
                    file_path=file_path,
                    source=source,
                    state=state,
                    block_type=BlockType.EQUATION_DISPLAY,
                    reason="display_math",
                )
            else:
                para_buf.append(node)
            idx += 1
            continue

        # 4. Environments
        if isinstance(node, latexwalker.LatexEnvironmentNode):
            env = node.environmentname
            _flush_para()

            if env in _PROTECTED_MATH_ENVS:
                _emit_protected_block(
                    node,
                    file_path=file_path,
                    source=source,
                    state=state,
                    block_type=BlockType.EQUATION_DISPLAY,
                    reason=f"math_environment:{env}",
                )
            elif env in _PROTECTED_VERBATIM_ENVS:
                _emit_protected_block(
                    node,
                    file_path=file_path,
                    source=source,
                    state=state,
                    block_type=BlockType.CODE,
                    reason=f"code_environment:{env}",
                )
            elif env in _PROTECTED_DIAGRAM_ENVS:
                _emit_protected_block(
                    node,
                    file_path=file_path,
                    source=source,
                    state=state,
                    block_type=BlockType.FIGURE,
                    reason=f"diagram_environment:{env}",
                )
            elif env in _PROTECTED_REF_ENVS:
                _emit_protected_block(
                    node,
                    file_path=file_path,
                    source=source,
                    state=state,
                    block_type=BlockType.REFERENCE,
                    reason="bibliography_environment",
                )
            elif env in _ALGORITHM_FLOAT_ENVS:
                _scan_captions_only(
                    list(node.nodelist or []),
                    file_path=file_path,
                    source=source,
                    state=state,
                )
            elif env in _PROTECTED_ALGO_BODY_ENVS:
                _emit_protected_block(
                    node,
                    file_path=file_path,
                    source=source,
                    state=state,
                    block_type=BlockType.CODE,
                    reason=f"algorithm_body:{env}",
                )
            elif env == "abstract":
                state.push_section("Abstract", level=1)
                _walk_body_nodes(
                    list(node.nodelist or []),
                    file_path=file_path,
                    source=source,
                    state=state,
                    default_block_type=BlockType.PARAGRAPH,
                    default_slot_kind="body_paragraph",
                )
            elif env in _LIST_ENVS:
                _walk_list_environment(node, file_path=file_path, source=source, state=state)
            elif env in _QUOTE_ENVS:
                _walk_body_nodes(
                    list(node.nodelist or []),
                    file_path=file_path,
                    source=source,
                    state=state,
                    default_block_type=BlockType.QUOTE,
                    default_slot_kind="body_paragraph",
                )
            elif env in _TABULAR_ENVS:
                cap_id = float_caption_ref[0] if float_caption_ref else None
                _parse_tabular_environment(
                    node,
                    file_path=file_path,
                    source=source,
                    state=state,
                    caption_block_id=cap_id,
                )
            elif env in _FLOAT_AND_WRAPPER_ENVS:
                local_cap_ref: list[str | None] = [None]
                _walk_body_nodes(
                    list(node.nodelist or []),
                    file_path=file_path,
                    source=source,
                    state=state,
                    default_block_type=BlockType.PARAGRAPH,
                    default_slot_kind="body_paragraph",
                    float_caption_ref=local_cap_ref,
                )
                # Back-patch caption_block_id if caption came AFTER tabular inside table float
                if local_cap_ref[0] is not None:
                    for blk in reversed(state.blocks):
                        if blk.block_type == BlockType.TABLE and blk.table is not None:
                            if blk.table.caption_block_id is None:
                                blk.table.caption_block_id = local_cap_ref[0]
                            break
            elif env in _THEOREM_ENVS:
                _walk_body_nodes(
                    list(node.nodelist or []),
                    file_path=file_path,
                    source=source,
                    state=state,
                    default_block_type=BlockType.PARAGRAPH,
                    default_slot_kind="body_paragraph",
                )
            else:
                # Unknown custom environment: protect to avoid breaking exotic conference macros
                _emit_protected_block(
                    node,
                    file_path=file_path,
                    source=source,
                    state=state,
                    block_type=BlockType.FIGURE,
                    reason=f"unknown_environment:{env}",
                )

            idx += 1
            continue

        # 5. Macros
        if isinstance(node, latexwalker.LatexMacroNode):
            mname = node.macroname

            # 5a. \input / \include / \subfile / \import -> recurse in exact reading order
            if mname in _INCLUDE_MACROS:
                _flush_para()
                nodeargd = getattr(node, "nodeargd", None)
                args = list(nodeargd.argnlist) if nodeargd and nodeargd.argnlist else []
                resolved: str | None = None
                if mname in {"import", "subimport"} and len(args) >= 2:
                    g_dir = args[-2]
                    g_file = args[-1]
                    if isinstance(g_dir, latexwalker.LatexGroupNode) and isinstance(
                        g_file, latexwalker.LatexGroupNode
                    ):
                        ds, de = _group_inner_bounds(g_dir, source)
                        fs, fe = _group_inner_bounds(g_file, source)
                        resolved = _resolve_include_target(
                            state.project.root_path,
                            file_path,
                            source[fs:fe],
                            import_dir=source[ds:de],
                        )
                else:
                    grp = _get_mandatory_group_arg(node, 1)
                    if grp is not None:
                        fs, fe = _group_inner_bounds(grp, source)
                        resolved = _resolve_include_target(
                            state.project.root_path,
                            file_path,
                            source[fs:fe],
                        )
                if (
                    resolved is not None
                    and resolved in state.project.source_files
                    and not resolved.lower().endswith(".bbl")
                    and resolved not in state.active_files
                ):
                    _parse_single_file(resolved, state, is_main=False)
                idx += 1
                continue

            # 5b. Titles inside document body (e.g., acmart/neurips sometimes put \title in body)
            if mname in _TITLE_MACROS:
                _flush_para()
                grp = _get_mandatory_group_arg(node, 1)
                if grp is not None and grp.nodelist:
                    inner_s, inner_e = _group_inner_bounds(grp, source)
                    h_lvl = 2 if mname == "subtitle" else 1
                    blk = _emit_prose_block(
                        list(grp.nodelist),
                        file_path=file_path,
                        source=source,
                        state=state,
                        block_type=BlockType.TITLE,
                        slot_kind="macro_arg",
                        char_bounds=(inner_s, inner_e),
                        heading_level=h_lvl,
                        command_name=mname,
                    )
                    if blk is not None and mname in {"title", "icmltitle"} and not state.title_text:
                        state.title_text = blk.plain_text().strip()
                idx += 1
                continue

            # 5c. Sectioning commands (\section, \subsection, \paragraph, etc.)
            if mname in _SECTION_LEVELS:
                _flush_para()
                grp = _get_mandatory_group_arg(node, 1)
                level = _SECTION_LEVELS[mname]
                if grp is not None and grp.nodelist:
                    inner_s, inner_e = _group_inner_bounds(grp, source)
                    # Build heading block first, then create section for >= 1..3 levels
                    if level <= 3:
                        raw_title = " ".join(
                            strip_latex_comments(source[inner_s:inner_e]).split()
                        )
                        sec = state.push_section(raw_title, level=level)
                        blk = _emit_prose_block(
                            list(grp.nodelist),
                            file_path=file_path,
                            source=source,
                            state=state,
                            block_type=BlockType.HEADING,
                            slot_kind="macro_arg",
                            char_bounds=(inner_s, inner_e),
                            heading_level=level,
                            command_name=mname,
                        )
                        if blk is not None:
                            sec.title = blk.plain_text().strip() or sec.title
                    else:
                        _emit_prose_block(
                            list(grp.nodelist),
                            file_path=file_path,
                            source=source,
                            state=state,
                            block_type=BlockType.HEADING,
                            slot_kind="macro_arg",
                            char_bounds=(inner_s, inner_e),
                            heading_level=level,
                            command_name=mname,
                        )
                idx += 1
                continue

            # 5d. Captions (\caption, \subcaption, \captionof)
            if mname in _CAPTION_MACROS:
                _flush_para()
                grp = _get_mandatory_group_arg(node, 1)
                if grp is not None and grp.nodelist:
                    inner_s, inner_e = _group_inner_bounds(grp, source)
                    blk = _emit_prose_block(
                        list(grp.nodelist),
                        file_path=file_path,
                        source=source,
                        state=state,
                        block_type=BlockType.CAPTION,
                        slot_kind="macro_arg",
                        char_bounds=(inner_s, inner_e),
                        command_name=mname,
                    )
                    if (
                        blk is not None
                        and float_caption_ref is not None
                        and float_caption_ref[0] is None
                    ):
                        float_caption_ref[0] = blk.block_id
                idx += 1
                continue

            # 5e. Wrapper macros that may wrap tables/figures (\resizebox, \scalebox, \twocolumn)
            if mname in _WRAPPER_CONTENT_MACROS:
                inner_grp = None
                if mname == "twocolumn":
                    nodeargd = getattr(node, "nodeargd", None)
                    args = list(nodeargd.argnlist) if nodeargd and nodeargd.argnlist else []
                    if args and isinstance(args[0], latexwalker.LatexGroupNode):
                        inner_grp = args[0]
                else:
                    inner_grp = _get_mandatory_group_arg(node, 1)
                if inner_grp is not None and inner_grp.nodelist and any(
                    isinstance(
                        ch,
                        (latexwalker.LatexEnvironmentNode, latexwalker.LatexMacroNode),
                    )
                    for ch in inner_grp.nodelist
                ):
                    _flush_para()
                    _walk_body_nodes(
                        list(inner_grp.nodelist),
                        file_path=file_path,
                        source=source,
                        state=state,
                        default_block_type=default_block_type,
                        default_slot_kind=default_slot_kind,
                        float_caption_ref=float_caption_ref,
                    )
                    idx += 1
                    continue

            # 5e-bis. Multi-paragraph / structural custom style macros (e.g. \final{P1\n\nP2})
            if mname in state.custom_style_macros:
                grp = _get_mandatory_group_arg(node, 1)
                if grp is not None and grp.nodelist:
                    inner_s, inner_e = _group_inner_bounds(grp, source)
                    inner_raw = source[inner_s:inner_e]
                    has_structural = bool(_BLANK_LINE_RE.search(inner_raw)) or any(
                        isinstance(ch, latexwalker.LatexEnvironmentNode)
                        or (
                            isinstance(ch, latexwalker.LatexMacroNode)
                            and (
                                ch.macroname in _SECTION_LEVELS
                                or ch.macroname in _CAPTION_MACROS
                                or ch.macroname in _TITLE_MACROS
                                or ch.macroname in _WRAPPER_CONTENT_MACROS
                            )
                        )
                        for ch in grp.nodelist
                    )
                    if has_structural:
                        _flush_para()
                        _walk_body_nodes(
                            list(grp.nodelist),
                            file_path=file_path,
                            source=source,
                            state=state,
                            default_block_type=default_block_type,
                            default_slot_kind=default_slot_kind,
                            float_caption_ref=float_caption_ref,
                        )
                        idx += 1
                        continue

            # 5f. Block-level layout/definition/bibliography macros
            if mname in _BLOCK_BOUNDARY_MACROS:
                # Special case: \noindent / \indent at start of paragraph simply don't enter buffer
                if mname in {"noindent", "indent"} and not para_buf:
                    idx += 1
                    continue
                if mname == "label" and para_buf:
                    # Inline \label inside paragraph stays protected inline
                    para_buf.append(node)
                    idx += 1
                    continue
                _flush_para()
                # Skip any unparsed immediate group args on boundary macros (e.g. \renewcommand)
                end_pos = _node_end(node)
                j = idx + 1
                while j < total and isinstance(nodes[j], latexwalker.LatexGroupNode):
                    if nodes[j].pos == end_pos:
                        end_pos = _node_end(nodes[j])
                        j += 1
                        continue
                    break
                idx = j
                continue

            # Inline macro -> goes into paragraph buffer
            para_buf.append(node)
            idx += 1
            continue

        # 6. Groups & specials: recurse into block-level groups wrapping envs/tables/captions
        if isinstance(node, latexwalker.LatexGroupNode) and node.nodelist:
            has_structural_child = any(
                isinstance(ch, latexwalker.LatexEnvironmentNode)
                or (
                    isinstance(ch, latexwalker.LatexMacroNode)
                    and (
                        ch.macroname in _SECTION_LEVELS
                        or ch.macroname in _CAPTION_MACROS
                        or ch.macroname in _TITLE_MACROS
                        or ch.macroname in _WRAPPER_CONTENT_MACROS
                    )
                )
                for ch in node.nodelist
            )
            if has_structural_child:
                _flush_para()
                _walk_body_nodes(
                    list(node.nodelist),
                    file_path=file_path,
                    source=source,
                    state=state,
                    default_block_type=default_block_type,
                    default_slot_kind=default_slot_kind,
                    float_caption_ref=float_caption_ref,
                )
                idx += 1
                continue

        para_buf.append(node)
        idx += 1

    _flush_para()


def _parse_single_file(file_path: str, state: _ParserState, *, is_main: bool) -> None:
    if file_path in state.active_files:
        return
    src_file = state.project.source_files.get(file_path)
    if src_file is None:
        return
    state.active_files.add(file_path)
    if file_path not in state.file_order:
        state.file_order.append(file_path)

    content = src_file.content
    try:
        doc_bounds = _find_document_body_bounds(content)
        if doc_bounds is not None:
            body_start, body_end = doc_bounds
            if is_main:
                _extract_preamble_metadata(content[:body_start], file_path, content, state)
            body_walker = latexwalker.LatexWalker(
                content[body_start:body_end],
                latex_context=state.context_db,
                tolerant_parsing=True,
            )
            body_nodes, _, _ = body_walker.get_latex_nodes()
            _shift_node_positions(body_nodes, body_start)
            _walk_body_nodes(
                list(body_nodes),
                file_path=file_path,
                source=content,
                state=state,
            )
        else:
            # Included fragment file without \begin{document}
            frag_walker = latexwalker.LatexWalker(
                content,
                latex_context=state.context_db,
                tolerant_parsing=True,
            )
            frag_nodes, _, _ = frag_walker.get_latex_nodes()
            _walk_body_nodes(
                list(frag_nodes),
                file_path=file_path,
                source=content,
                state=state,
            )
    finally:
        state.active_files.discard(file_path)


def parse_latex_project(
    project: LatexProject,
    *,
    source_lang: str = "en",
    target_lang: str = "zh",
    doc_id: str | None = None,
) -> ParsedLatexDocument:
    """Parse a loaded ``LatexProject`` into Canonical ``DocumentIR`` + exact source bindings."""
    pure_custom, delim_custom = _discover_custom_text_macros(project)
    db = _build_project_context_db(pure_custom | delim_custom)
    state = _ParserState(
        project=project,
        context_db=db,
        custom_style_macros=pure_custom,
        custom_delimiter_macros=delim_custom,
    )
    _parse_single_file(project.main_tex, state, is_main=True)

    main_file = project.source_files[project.main_tex]
    resolved_doc_id = doc_id or f"latex_{main_file.sha256[:12]}"
    if not main_file.sha256:
        sha = hashlib.sha256(main_file.content.encode("utf-8")).hexdigest()
    else:
        sha = main_file.sha256

    metadata = DocumentMetadata(
        title=state.title_text,
        authors=state.authors,
        source_lang=source_lang,
        target_lang=target_lang,
        track=TrackType.LATEX,
        source_path=str(Path(project.root_dir) / project.main_tex),
        source_sha256=sha,
        extra={
            "main_tex": project.main_tex,
            "document_class": project.document_class,
            "document_class_options": project.document_class_options,
            "arxiv_id": project.arxiv_id,
            "included_files": list(state.file_order),
        },
    )

    doc = DocumentIR(
        doc_id=resolved_doc_id,
        metadata=metadata,
        sections=state.sections,
        pages=[],
        blocks=state.blocks,
    )

    return ParsedLatexDocument(
        doc=doc,
        project=project,
        bindings=state.bindings,
        file_order=state.file_order,
    )
