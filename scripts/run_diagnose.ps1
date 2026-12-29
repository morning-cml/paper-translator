# Run PaperTranslator v2 comprehensive one-click diagnostics (GBK-safe).
# Always executes strictly inside the isolated `paper-workbench` Conda environment.
# Usage:
#   .\scripts\run_diagnose.ps1
#   .\scripts\run_diagnose.ps1 --strict
#   .\scripts\run_diagnose.ps1 --json

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonLauncher = Join-Path $PSScriptRoot "run_python.ps1"
$DiagnoseScript = Join-Path $RepoRoot "scripts\diagnose.py"

& $PythonLauncher $DiagnoseScript @args
exit $LASTEXITCODE
