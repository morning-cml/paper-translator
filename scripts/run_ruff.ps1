# Run ruff checks strictly inside the isolated `paper-workbench` Conda environment.
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Launcher = Join-Path $PSScriptRoot "run_python.ps1"
$Pyproject = Join-Path $RepoRoot "backend\pyproject.toml"
& $Launcher -m ruff check --config $Pyproject (Join-Path $RepoRoot "backend") (Join-Path $RepoRoot "desktop") (Join-Path $RepoRoot "eval") (Join-Path $RepoRoot "scripts") @args
exit $LASTEXITCODE
