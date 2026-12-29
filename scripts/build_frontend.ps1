# Build the PaperTranslator v2 React/TS/Vite frontend strictly using local Node 22.
# NEVER performs global npm installations (AGENTS.md Section 2).

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$FrontendDir = Join-Path $RepoRoot "frontend"
$NodeDir = if ($env:PAPER_WORKBENCH_NODE_DIR) { $env:PAPER_WORKBENCH_NODE_DIR } else { "C:\Users\test\node22" }
$NpmCmd = Join-Path $NodeDir "npm.cmd"

if (-not (Test-Path -LiteralPath $NpmCmd)) {
    [Console]::Error.WriteLine("[FAIL] Expected Node 22 npm not found at: $NpmCmd")
    exit 2
}

$PrevPath = $env:PATH
$env:PATH = "$NodeDir;$PrevPath"
Push-Location $FrontendDir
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
    Pop-Location
    $env:PATH = $PrevPath
}
exit $code
