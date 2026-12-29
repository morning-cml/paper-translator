# Run pytest inside the isolated project `.venv` or Conda `paper-workbench` environment.
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$Launcher = Join-Path $PSScriptRoot "run_python.ps1"
$Pyproject = Join-Path $RepoRoot "backend\pyproject.toml"
& $Launcher -m pytest -c $Pyproject @args
exit $LASTEXITCODE
