@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
title 回填后端自测

call find_python.bat
if errorlevel 1 (
  echo    [x] 没有检测到 Python，请先运行 启动论文翻译.bat 完成安装。
  pause
  exit /b 1
)

%TRANSLATION_PYTHON% -c "import fitz, fontTools" >nul 2>&1
if errorlevel 1 (
  echo    正在安装 PyMuPDF（精确回填组件）……
  %TRANSLATION_PYTHON% -m pip install "pymupdf>=1.24.0" "fonttools>=4.40.0"
)

%TRANSLATION_PYTHON% selftest_backend.py
exit /b %errorlevel%
