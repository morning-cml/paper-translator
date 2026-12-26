# Run pytest strictly inside the isolated `paper-workbench` Conda environment.
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Launcher = Join-Path $PSScriptRoot "run_python.ps1"
$Pyproject = Join-Path $RepoRoot "backend\pyproject.toml"
& $Launcher -m pytest -c $Pyproject @args
exit $LASTEXITCODE
