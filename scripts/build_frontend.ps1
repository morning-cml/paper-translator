# Build the PaperTranslator v2 React/TS/Vite frontend using auto-discovered Node.js.
# Installs dependencies strictly inside `frontend/node_modules`; NEVER performs
# global npm installations (AGENTS.md Section 2).

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$FrontendDir = Join-Path $RepoRoot "frontend"

function Test-SafeFile {
    param([string]$PathToCheck)
    if ([string]::IsNullOrWhiteSpace($PathToCheck)) { return $false }
    try {
        return (Test-Path -LiteralPath $PathToCheck -PathType Leaf -ErrorAction SilentlyContinue)
    } catch {
        return $false
    }
}

function Find-NodeDir {
    # 1. Explicit environment override
    if (-not [string]::IsNullOrWhiteSpace($env:PAPER_WORKBENCH_NODE_DIR)) {
        $Explicit = $env:PAPER_WORKBENCH_NODE_DIR.Trim()
        if (Test-SafeFile (Join-Path $Explicit "npm.cmd")) {
            return $Explicit
        }
        [Console]::Error.WriteLine("[FAIL] PAPER_WORKBENCH_NODE_DIR is set but npm.cmd was not found at: $Explicit")
        exit 2
    }

    # 2. npm.cmd on PATH
    $NpmOnPath = Get-Command npm.cmd -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $NpmOnPath -and $NpmOnPath.Source) {
        $DirFromPath = Split-Path -Parent $NpmOnPath.Source
        if (Test-SafeFile (Join-Path $DirFromPath "npm.cmd")) {
            return $DirFromPath
        }
    }

    # 3. Standard Windows Node.js locations (no hardcoded username)
    $Candidates = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($env:ProgramFiles)) {
        $Candidates.Add((Join-Path $env:ProgramFiles "nodejs"))
    }
    $ProgFilesX86 = ${env:ProgramFiles(x86)}
    if (-not [string]::IsNullOrWhiteSpace($ProgFilesX86)) {
        $Candidates.Add((Join-Path $ProgFilesX86 "nodejs"))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $Candidates.Add((Join-Path $env:LOCALAPPDATA "Programs\nodejs"))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:NVM_SYMLINK)) {
        $Candidates.Add($env:NVM_SYMLINK.Trim())
    }
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $Candidates.Add((Join-Path $env:USERPROFILE "node22"))
        $Candidates.Add((Join-Path $env:USERPROFILE "nodejs"))
    }

    foreach ($Cand in $Candidates) {
        if (Test-SafeFile (Join-Path $Cand "npm.cmd")) {
            return $Cand
        }
    }
    return $null
}

$NodeDir = Find-NodeDir
if ([string]::IsNullOrWhiteSpace($NodeDir)) {
    [Console]::Error.WriteLine("[FAIL] Node.js / npm.cmd not found on PATH or standard Windows directories.")
    [Console]::Error.WriteLine("[INFO] Install Node.js 18+ (22 LTS recommended) or set PAPER_WORKBENCH_NODE_DIR.")
    [Console]::Error.WriteLine("[INFO] Note: Release zip bundles already include prebuilt frontend/dist and do not require Node.js.")
    exit 2
}

$NpmCmd = Join-Path $NodeDir "npm.cmd"
$NodeExe = Join-Path $NodeDir "node.exe"
if (Test-SafeFile $NodeExe) {
    $PrevVerEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $NodeVerOut = & $NodeExe --version 2>$null
        $NodeVerCode = $LASTEXITCODE
        $NodeVer = ($NodeVerOut | Select-Object -First 1)
        if ($NodeVerCode -eq 0 -and $NodeVer) {
            Write-Host "[INFO] Using Node.js $($NodeVer.ToString().Trim()) from $NodeDir"
        }
    } finally {
        $ErrorActionPreference = $PrevVerEap
    }
}

$PrevPath = $env:PATH
$PrevEap = $ErrorActionPreference
$env:PATH = "$NodeDir;$PrevPath"
Push-Location -LiteralPath $FrontendDir
$ErrorActionPreference = "Continue"
try {
    if (-not (Test-Path -LiteralPath (Join-Path $FrontendDir "node_modules"))) {
        Write-Host "[INFO] Installing local frontend dependencies inside frontend/node_modules..."
        & $NpmCmd install --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    Write-Host "[INFO] Running TypeScript typecheck and Vite production build..."
    & $NpmCmd run build
    $code = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $PrevEap
    Pop-Location
    $env:PATH = $PrevPath
}
exit $code
