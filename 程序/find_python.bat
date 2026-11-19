@echo off
set "TRANSLATION_PYTHON="
set "TRANSLATION_PYTHONW="

py -3 -c "import sys; raise SystemExit(sys.version_info < (3, 9))" >nul 2>&1
if not errorlevel 1 (
  set "TRANSLATION_PYTHON=py -3"
  set "TRANSLATION_PYTHONW=pyw -3"
  exit /b 0
)

python -c "import sys; raise SystemExit(sys.version_info < (3, 9))" >nul 2>&1
if not errorlevel 1 (
  set "TRANSLATION_PYTHON=python"
  set "TRANSLATION_PYTHONW=pythonw"
  exit /b 0
)
exit /b 1
