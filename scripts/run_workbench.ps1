# Launch the PaperTranslator v2 Interactive Desktop Workbench.
# Runs strictly inside the isolated project `.venv` or Conda `paper-workbench` environment.
# Usage:
#   .\scripts\run_workbench.ps1              # Native WebView2 desktop window
#   .\scripts\run_workbench.ps1 --browser    # Open in system browser
#   .\scripts\run_workbench.ps1 --headless   # Run local API server only
#   .\scripts\run_workbench.ps1 --check      # Run automated smoke check

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$PythonLauncher = Join-Path $PSScriptRoot "run_python.ps1"
$DesktopLauncher = Join-Path $RepoRoot "desktop\launcher.py"

& $PythonLauncher $DesktopLauncher @args
exit $LASTEXITCODE
