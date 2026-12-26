# Explicit-binding Python launcher for PaperTranslator v2.
# Always targets the isolated Conda environment `paper-workbench` and refuses
# MSYS2 / Conda base / system Python fallbacks (AGENTS.md Section 2).

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DefaultPython = "D:\miniconda3\envs\paper-workbench\python.exe"
$RawPython = if ($env:PAPER_WORKBENCH_PYTHON) { $env:PAPER_WORKBENCH_PYTHON } else { $DefaultPython }

$NormalizedPython = $RawPython.Trim() -replace '/', '\'
try {
    $NormalizedPython = [System.IO.Path]::GetFullPath($NormalizedPython)
} catch {
    [Console]::Error.WriteLine("[FAIL] Invalid Python path: $RawPython")
    exit 2
}

$LowerPath = $NormalizedPython.ToLowerInvariant()
if ($LowerPath -like "*msys64*" -or $LowerPath -like "*mingw*") {
    [Console]::Error.WriteLine("[FAIL] Refusing to launch MSYS2 Python: $NormalizedPython")
    exit 2
}
if (
    $LowerPath -like "*\miniconda3\python.exe" -or
    $LowerPath -like "*\anaconda3\python.exe" -or
    $LowerPath -like "*\miniforge3\python.exe" -or
    $LowerPath -like "*\mambaforge\python.exe"
) {
    [Console]::Error.WriteLine("[FAIL] Refusing to launch Conda base Python: $NormalizedPython")
    exit 2
}
if (-not ($LowerPath -like "*\envs\paper-workbench\python.exe")) {
    [Console]::Error.WriteLine("[FAIL] Refusing to launch Python outside isolated 'paper-workbench' Conda environment: $NormalizedPython")
    exit 2
}
if (-not (Test-Path -LiteralPath $NormalizedPython)) {
    [Console]::Error.WriteLine("[FAIL] Isolated Conda python not found: $NormalizedPython")
    [Console]::Error.WriteLine("[INFO] Create it with: D:\miniconda3\Scripts\conda.exe create -n paper-workbench python=3.11 -y")
    exit 2
}

$EnvDir = Split-Path -Parent $NormalizedPython
$BackendPath = Join-Path $RepoRoot "backend"
$PrevPythonPath = $env:PYTHONPATH
$PrevPythonHome = $env:PYTHONHOME
$PrevPath = $env:PATH

if ($PrevPythonPath) {
    $env:PYTHONPATH = "$RepoRoot;$BackendPath;$PrevPythonPath"
} else {
    $env:PYTHONPATH = "$RepoRoot;$BackendPath"
}
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
$CondaPathPrefix = "$EnvDir;$EnvDir\Library\bin;$EnvDir\Scripts"
$env:PATH = if ($PrevPath) { "$CondaPathPrefix;$PrevPath" } else { $CondaPathPrefix }

try {
    & $NormalizedPython @args
    $code = $LASTEXITCODE
} finally {
    if ($null -eq $PrevPythonPath) {
        Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONPATH = $PrevPythonPath
    }
    if ($null -eq $PrevPythonHome) {
        Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONHOME = $PrevPythonHome
    }
    $env:PATH = $PrevPath
}
exit $code
