# PaperTranslator v2

Next-generation **local desktop scientific paper translation and interactive proofreading workbench**, built around a unified **Canonical Document IR** across three input tracks.

## Core Architecture

1. **Track A · Source-Level LaTeX / arXiv Compilation (`backend/app/tracks/latex/`)**
   - Supports arXiv ID/URL fetch, `.tar.gz`/`.zip` source archives, and local `.tex` projects.
   - AST-level extraction protecting math environments, macros, citations, labels, code blocks, and preambles.
   - Injects multi-script typography packages (`xeCJK`/`ctex`/`fontspec`/`polyglossia`) and compiles inside an isolated sandbox with local **TeX Live 2026** (`latexmk` / `xelatex` / `lualatex`) with automatic per-block error self-healing, bilingual source compilation, and **SyncTeX** bidirectional mapping.

2. **Track B · Deep PDF Understanding, VLM Hard-Region Enhancement & HarfBuzz Typesetting (`backend/app/tracks/pdf/`)**
   - Multi-signal layout & **booktabs three-line table** grid parser (`DocLayout-YOLO` ONNX + vector rule analysis + column projection + `pdfplumber`).
   - Native rich inline styling (`bold`, `italic`, `monospace`, `superscript`, `subscript`, colors, links), native page rotation (`0/90/180/270`), and tuned RapidOCR scanned-page support.
   - **Optional VLM Hard-Region Channel (`enable_vlm=True`, default `False`)**: crops high-DPI PNG regions for complex/low-confidence tables, scanned/unparsed display equations (LaTeX extraction), and figure/diagram embedded text annotations with strict graceful fallback and token ledger tracking (`stage="vlm"`).
   - **HarfBuzz (`uharfbuzz`) + `fontTools` Static Font Fallback Engine**: 100% same-source measurement and PDF rendering with zero tofu across Chinese, Japanese, Korean, Latin, Cyrillic, Greek, and math symbols.
   - **Multi-Format Exports**: in-place translated PDF, 2-pass bilingual comparison PDF (`side_by_side` / `interleaved` / `top_bottom`) preserving TOC & cross-page links, **auto-paginated Reflowable Bilingual Reading PDF** (`bilingual_reflow_pdf`), and **enhanced print-friendly Bilingual HTML5** (`bilingual_html` with pure-CSS mode switcher & TOC sidebar).

3. **Track C · Unified Multi-Format Track (`backend/app/tracks/formats/`)**
   - Maps DOCX, PPTX, EPUB, Markdown, HTML, and SRT into the same `DocumentIR`, sharing the 4-stage translation brain, SQLite glossary/TM, interactive workbench, and reflowable exports.

4. **4-Stage Academic Translation Brain & SQLite WAL Storage (`backend/app/brain/`, `backend/app/db/`)**
   - Stage 1: Document profiling & section tree outline.
   - Stage 2: Full-document terminology extraction with language-direction filtering & optional human review pause.
   - Stage 3: Section-path + neighbor sliding-window context + XML inline-tag batch translation (`asyncio` + `httpx.AsyncClient` with immediate cancellation & endpoint capability caching).
   - Stage 4: Language-pair QA checks + optional LLM Critic pass.
   - Persistent SQLite WAL store (`data/workbench.db`): exact + FTS5 fuzzy Translation Memory, scoped glossary, user-locked block overrides, persistent job queue/checkpoints, and token/cost ledger.

5. **Interactive Desktop Workbench (`frontend/`, `desktop/`, `backend/app/api/`)**
   - React + TypeScript + Vite + local PDF.js dual-pane synchronized viewer (no CDN), clickable paragraph overlays, inline edit/lock, alternate-model retranslation, fast single-page partial PDF writeback, glossary/TM drawer, and quality/cost dashboard.
   - Native **WebView2** desktop shell (`pywebview`) with `--browser` and `--headless` modes.

## Quick Start (Windows)

All commands run strictly inside the isolated Conda environment **`paper-workbench`** (Python 3.11) and local **Node 22**, never modifying Conda `base`, MSYS2 Python, or global npm packages.

```powershell
# 1. Run one-click environment & security diagnostics
.\scripts\run_diagnose.ps1 --strict

# 2. Build the local React + Vite frontend bundle (frontend/dist)
.\scripts\build_frontend.ps1

# 3. Launch the interactive desktop workbench (WebView2 window)
.\scripts\run_workbench.ps1

# Alternative launch modes:
.\scripts\run_workbench.ps1 --browser   # Open in default browser
.\scripts\run_workbench.ps1 --headless  # Run local API server only
.\scripts\run_workbench.ps1 --check     # Automated startup smoke check
```

## Scripts Reference

| Script | Purpose |
|---|---|
| `.\scripts\run_workbench.ps1` | Launch desktop workbench (`--browser`, `--headless`, `--check`) |
| `.\scripts\run_diagnose.ps1` | Comprehensive GBK-safe diagnostics (`--strict`, `--json`, `--skip-live-test`) |
| `.\scripts\build_frontend.ps1` | Type-check (`tsc --noEmit`) and build `frontend/dist` with local Node 22 |
| `.\scripts\run_pytest.ps1` | Run automated backend/integration/security/M5 test suite |
| `.\scripts\run_ruff.ps1` | Run Ruff linter across `backend`, `desktop`, `eval`, and `scripts` |
| `.\scripts\run_python.ps1` | Run any Python script strictly with `paper-workbench` interpreter |
| `.\scripts\package_local.ps1` | Build & validate clean local release bundle into `dist/` (`-Zip`, `-BuildFrontend`) |
| `.\scripts\run_python.ps1 eval\stress_100p.py` | Run 100+ page performance, RSS/heap memory & handle stress suite |
| `.\scripts\run_python.ps1 scripts\probe_env.py --strict` | Verify M0–M5 milestone environment readiness |

## Configuration & Optional VLM Setup

Layered precedence: **Explicit runtime args > SQLite DB > `data/config.json` > Environment variables > Defaults**. Empty persisted strings (`""`) never clobber environment variables.

Key environment variables:
- Main LLM: `PAPER_TRANSLATOR_PROVIDER`, `PAPER_TRANSLATOR_API_KEY` (or `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, `MOONSHOT_API_KEY`, `DASHSCOPE_API_KEY`), `PAPER_TRANSLATOR_BASE_URL`, `PAPER_TRANSLATOR_MODEL`
- Optional VLM channel (disabled by default): `PAPER_TRANSLATOR_VLM_PROVIDER`, `PAPER_TRANSLATOR_VLM_API_KEY`, `PAPER_TRANSLATOR_VLM_BASE_URL`, `PAPER_TRANSLATOR_VLM_MODEL`
  - When targeting a different VLM provider or endpoint, the main provider's `api_key` is **never** forwarded across providers.

## Security & Reliability Model

- **Loopback-only binding**: Strictly binds `127.0.0.1` with direct `socket.bind()` retry across Windows Hyper-V/WinNAT excluded ports and ephemeral fallback.
- **Anti-DNS-rebinding & CSRF protection**: Enforces case-insensitive `Host` (including exact port), `Origin`, `Sec-Fetch-Site`, blocks `text/plain` simple requests on mutating routes, and requires a per-launch 256-bit random `X-Workbench-Token` (plus `HttpOnly; SameSite=Strict` session cookie for read-only artifact viewing).
- **Strict `PathWhitelist`**: Blocks path traversal, UNC shares, NTFS alternate data streams, reserved OS device names, and executable extensions; file reveal never executes artifacts.
- **Atomic Persistence**: All PDFs, HTML exports, IR JSON, config files, and SQLite transactions write atomically (`.part` + `fsync` + `os.replace`) with Windows locked-file fallback (`name (1).pdf`).
- **Privacy**: Local databases, caches, uploads, outputs, private benchmarks, and models reside under gitignored `data/` and `benchmarks/private/`.
