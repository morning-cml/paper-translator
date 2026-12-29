# Create a clean local distribution bundle for PaperTranslator v2.
# Output defaults to gitignored `dist\PaperTranslator-v2-<timestamp>`.
# Strictly excludes `data/`, `benchmarks/private/`, `.git/`, `frontend/node_modules/`,
# caches, temporary files, and secrets. Never touches system/global toolchains.
#
# Usage:
#   .\scripts\package_local.ps1
#   .\scripts\package_local.ps1 -OutputDir "dist\release-test" -Zip
#   .\scripts\package_local.ps1 -BuildFrontend

param(
    [string]$OutputDir = "",
    [switch]$BuildFrontend,
    [switch]$Zip
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$Timestamp = Get-Date -Format "yyyyMMdd-HHmmss"

if (-not $OutputDir) {
    $BundleDir = Join-Path $RepoRoot ("dist\PaperTranslator-v2-" + $Timestamp)
} else {
    if ([System.IO.Path]::IsPathRooted($OutputDir)) {
        $BundleDir = $OutputDir
    } else {
        $BundleDir = Join-Path $RepoRoot $OutputDir
    }
}

$FrontendDistIndex = Join-Path $RepoRoot "frontend\dist\index.html"
if ($BuildFrontend -or -not (Test-Path -LiteralPath $FrontendDistIndex)) {
    Write-Host "[INFO] Building frontend production bundle via build_frontend.ps1..."
    & (Join-Path $PSScriptRoot "build_frontend.ps1")
    if ($LASTEXITCODE -ne 0) {
        [Console]::Error.WriteLine("[FAIL] Frontend build failed with exit code $LASTEXITCODE")
        exit $LASTEXITCODE
    }
}

if (-not (Test-Path -LiteralPath $FrontendDistIndex)) {
    [Console]::Error.WriteLine("[FAIL] frontend\dist\index.html missing; cannot package release.")
    exit 2
}

if (Test-Path -LiteralPath $BundleDir) {
    Remove-Item -LiteralPath $BundleDir -Recurse -Force
}
New-Item -ItemType Directory -Path $BundleDir -Force | Out-Null

$ExcludedDirNames = @(
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "node_modules",
    ".git",
    "data",
    "private",
    "dist",
    "build",
    ".venv",
    "venv"
)
$ExcludedFilePatterns = @(
    "*.pyc",
    "*.pyo",
    "*.db",
    "*.db-wal",
    "*.db-shm",
    "*.sqlite",
    "*.sqlite3",
    "*.part",
    "*.log",
    "*.tmp",
    ".env",
    ".env.*"
)

function Copy-CleanTree {
    param(
        [string]$SourceRel,
        [string]$DestRel
    )
    $SrcPath = Join-Path $RepoRoot $SourceRel
    if (-not (Test-Path -LiteralPath $SrcPath)) {
        return
    }
    $DstPath = Join-Path $BundleDir $DestRel
    if (Test-Path -LiteralPath $SrcPath -PathType Leaf) {
        $Parent = Split-Path -Parent $DstPath
        if (-not (Test-Path -LiteralPath $Parent)) {
            New-Item -ItemType Directory -Path $Parent -Force | Out-Null
        }
        Copy-Item -LiteralPath $SrcPath -Destination $DstPath -Force
        return
    }

    $SrcRootFull = (Resolve-Path -LiteralPath $SrcPath).Path
    $Files = Get-ChildItem -LiteralPath $SrcRootFull -Recurse -File -Force
    foreach ($File in $Files) {
        $Rel = $File.FullName.Substring($SrcRootFull.Length).TrimStart("\", "/")
        $Parts = $Rel -split "[\\/]"
        $Skip = $false
        if ($Parts.Length -gt 1) {
            foreach ($Part in $Parts[0..($Parts.Length - 2)]) {
                if ($ExcludedDirNames -contains $Part) {
                    $Skip = $true
                    break
                }
            }
        }
        if ($Skip) { continue }

        foreach ($Pat in $ExcludedFilePatterns) {
            if ($File.Name -like $Pat -and $File.Name -ne ".env.example") {
                $Skip = $true
                break
            }
        }
        if ($Skip) { continue }

        $TargetFile = Join-Path $DstPath $Rel
        $TargetParent = Split-Path -Parent $TargetFile
        if (-not (Test-Path -LiteralPath $TargetParent)) {
            New-Item -ItemType Directory -Path $TargetParent -Force | Out-Null
        }
        Copy-Item -LiteralPath $File.FullName -Destination $TargetFile -Force
    }
}

Write-Host "[INFO] Staging clean local distribution bundle into: $BundleDir"
Copy-CleanTree "README.md" "README.md"
Copy-CleanTree "AGENTS.md" "AGENTS.md"
Copy-CleanTree "docs" "docs"
Copy-CleanTree "backend\pyproject.toml" "backend\pyproject.toml"
Copy-CleanTree "backend\app" "backend\app"
Copy-CleanTree "desktop" "desktop"
Copy-CleanTree "frontend\dist" "frontend\dist"
Copy-CleanTree "eval" "eval"
Copy-CleanTree "scripts" "scripts"
Copy-CleanTree "benchmarks\manifest.json" "benchmarks\manifest.json"
Copy-CleanTree "benchmarks\baselines" "benchmarks\baselines"

# Generate turnkey Release Quickstart guide (prebuilt frontend/dist: zero Node.js needed)
# Strictly single-quoted here-string so backticks are preserved verbatim (no `f/`b escapes!)
$QuickstartPath = Join-Path $BundleDir "RELEASE_QUICKSTART.txt"
$QuickstartText = @'
PaperTranslator v2 - Windows Release Quickstart
================================================

This release bundle already includes the prebuilt frontend (`frontend/dist/`).
You do NOT need Node.js to install or run PaperTranslator v2.

Prerequisites:
- Required : Windows 10/11 + Python 3.11+ (or Miniconda / Anaconda)
- Optional : TeX Live 2026 (only for Track A arXiv/LaTeX source recompilation;
             Track B PDF and Track C DOCX/PPTX/EPUB/Markdown/HTML/SRT work without TeX Live)
- Optional : Microsoft Edge WebView2 Runtime (preinstalled on most Windows 10/11 PCs;
             if absent, launch with `.\scripts\run_workbench.ps1 --browser`)

3-Step Installation & Launch (PowerShell):

  1. Unzip this archive to any local directory (for example, D:\PaperTranslator-v2)
     and open PowerShell inside that folder.

  2. Run one-click setup (creates an isolated `.venv` or Conda `paper-workbench` env,
     never modifying your system Python or Conda base):

       .\scripts\setup.ps1

     (Tip: If Windows blocks script execution, run:
       powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
      To force a local `.venv` without Conda, pass `-UseVenv`.)

  3. Launch the interactive desktop workbench:

       .\scripts\run_workbench.ps1

     Other useful commands:
       .\scripts\run_workbench.ps1 --browser   # Open in your default web browser
       .\scripts\run_diagnose.ps1              # Run full environment & security diagnostics

Configuration:
- Set your LLM API key directly in the Workbench Settings modal, or via environment
  variables (e.g. DEEPSEEK_API_KEY / OPENAI_API_KEY / PAPER_TRANSLATOR_API_KEY).
- Built-in CS starter glossary (`backend/app/db/seed_cs_terms.csv`) is bundled and
  can be imported with one click inside the Glossary & TM drawer.
'@
if ($QuickstartText -match '[\x00-\x08\x0b\x0c\x0e-\x1f]') {
    [Console]::Error.WriteLine("[FAIL] RELEASE_QUICKSTART.txt contains unexpected control characters.")
    exit 3
}
[System.IO.File]::WriteAllText($QuickstartPath, ($QuickstartText.TrimEnd() + "`n"), (New-Object System.Text.UTF8Encoding($false)))

# Verify zero forbidden paths or secret files leaked into the bundle
$BundleFull = (Resolve-Path -LiteralPath $BundleDir).Path
$AllBundled = Get-ChildItem -LiteralPath $BundleFull -Recurse -File -Force
$ForbiddenHits = @()
foreach ($F in $AllBundled) {
    $RelPath = $F.FullName.Substring($BundleFull.Length).TrimStart("\", "/").Replace("\", "/")
    if (
        $RelPath -like "data/*" -or
        $RelPath -like "benchmarks/private/*" -or
        $RelPath -like "frontend/node_modules/*" -or
        $RelPath -like ".git/*" -or
        $F.Extension -in @(".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".part", ".pyc", ".pyo", ".log", ".tmp") -or
        ($F.Name -like ".env*" -and $F.Name -ne ".env.example")
    ) {
        $ForbiddenHits += $RelPath
    }
}

if ($ForbiddenHits.Count -gt 0) {
    [Console]::Error.WriteLine("[FAIL] Forbidden files detected in bundle: $($ForbiddenHits -join ', ')")
    exit 3
}

# Compute git metadata (best-effort; scope ErrorActionPreference for PS 5.1 stderr safety)
$GitSha = "unknown"
$PrevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    $ShaOut = & git -C $RepoRoot rev-parse --short HEAD 2>$null
    if ($LASTEXITCODE -eq 0 -and $ShaOut) {
        $GitSha = ($ShaOut | Select-Object -First 1).ToString().Trim()
    }
} catch {
    $GitSha = "unknown"
} finally {
    $ErrorActionPreference = $PrevEap
}

# Build manifest with SHA-256 checksums
$FileEntries = @()
foreach ($F in ($AllBundled | Sort-Object FullName)) {
    $RelPath = $F.FullName.Substring($BundleFull.Length).TrimStart("\", "/").Replace("\", "/")
    $Hash = (Get-FileHash -LiteralPath $F.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $FileEntries += [ordered]@{
        path = $RelPath
        size_bytes = [int64]$F.Length
        sha256 = $Hash
    }
}

$ManifestObj = [ordered]@{
    name = "PaperTranslator-v2"
    version = "0.1.0"
    git_commit = $GitSha
    created_utc = (Get-Date).ToUniversalTime().ToString("o")
    file_count = $FileEntries.Count
    excluded_verified = @("data/", "benchmarks/private/", ".git/", "frontend/node_modules/", "*.db", "*.part", ".env*")
    files = $FileEntries
}

$ManifestPath = Join-Path $BundleFull "release_manifest.json"
$ManifestPart = $ManifestPath + ".part"
$ManifestJson = ($ManifestObj | ConvertTo-Json -Depth 5) + "`n"
[System.IO.File]::WriteAllText($ManifestPart, $ManifestJson, (New-Object System.Text.UTF8Encoding($false)))
Move-Item -LiteralPath $ManifestPart -Destination $ManifestPath -Force

# Validate required core entries in manifest
$RequiredRel = @(
    "README.md",
    "RELEASE_QUICKSTART.txt",
    "backend/pyproject.toml",
    "backend/app/main.py",
    "backend/app/db/seed_cs_terms.csv",
    "backend/app/tracks/pdf/vlm.py",
    "backend/app/tracks/pdf/reflow.py",
    "desktop/launcher.py",
    "frontend/dist/index.html",
    "scripts/setup.ps1",
    "scripts/run_python.ps1",
    "scripts/diagnose.py",
    "scripts/run_workbench.ps1"
)
$IndexedPaths = @{}
foreach ($Entry in $FileEntries) {
    $IndexedPaths[$Entry.path] = $true
}
$MissingReq = @()
foreach ($Req in $RequiredRel) {
    if (-not $IndexedPaths.ContainsKey($Req)) {
        $MissingReq += $Req
    }
}
if ($MissingReq.Count -gt 0) {
    [Console]::Error.WriteLine("[FAIL] Bundle validation failed; missing core files: $($MissingReq -join ', ')")
    exit 4
}

$ZipPath = ""
if ($Zip) {
    $ZipPath = $BundleFull + ".zip"
    if (Test-Path -LiteralPath $ZipPath) {
        Remove-Item -LiteralPath $ZipPath -Force
    }
    Push-Location -LiteralPath $BundleFull
    try {
        Compress-Archive -Path "*" -DestinationPath $ZipPath -Force
    } finally {
        Pop-Location
    }
    Write-Host "[OK] Created zip archive: $ZipPath"
}

Write-Host "[OK] Local release bundle ready: $BundleFull"
Write-Host "[OK] Validated $($FileEntries.Count) clean files (git=$GitSha, manifest=release_manifest.json)"
exit 0
