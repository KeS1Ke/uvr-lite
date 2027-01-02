@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================
echo   uvr-lite one-click installer (Windows)
echo ============================================

REM ---- 1. check Python 3.10+ and Rust 1.73+ ----
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.10+ and check "Add to PATH".
    pause & exit /b 1
)
for /f "delims=" %%v in ('python -c "import sys; print(str(sys.version_info[0])+'.'+str(sys.version_info[1]))"') do set PYVER=%%v
echo [1/5] Using Python %PYVER%
REM pyproject 声明 requires-python >= 3.10；Rust 需 >= 1.73（native/lib.rs 使用 usize::div_ceil）。
REM 先检查两项前置再建 venv 与下载 PyTorch，避免用户等完数 GB 下载才失败。
python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
if errorlevel 1 (
    echo [ERROR] Python %PYVER% is too old. uvr-lite requires Python 3.10 or newer.
    pause & exit /b 1
)
where rustc >nul 2>&1
if errorlevel 1 (
    echo [ERROR] rustc not found. Install Rust 1.73+ ^(https://rustup.rs^) and retry.
    pause & exit /b 1
)
for /f "tokens=2" %%r in ('rustc --version') do set RUSTVER=%%r
echo       Using Rust %RUSTVER%
python -c "import re, sys; m = re.match(r'(\d+)\.(\d+)', sys.argv[1]); sys.exit(0 if m and (int(m.group(1)), int(m.group(2))) >= (1, 73) else 1)" "%RUSTVER%"
if errorlevel 1 (
    echo [ERROR] Rust %RUSTVER% is too old. uvr-lite requires Rust 1.73 or newer.
    pause & exit /b 1
)

REM ---- 2. create venv ----
if not exist .venv (
    echo [2/5] Creating virtual environment ".venv" ...
    python -m venv .venv
    if errorlevel 1 ( echo [ERROR] venv creation failed & pause & exit /b 1 )
) else (
    echo [2/5] Virtual environment already exists
)
call .venv\Scripts\activate.bat

REM ---- 3. install torch (auto-detect GPU) ----
echo [3/5] Installing PyTorch (auto-detect GPU) ...
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo       - No NVIDIA GPU detected, installing CPU build (slower separation)
    pip install "torch>=2.1" --quiet
) else (
    echo       - NVIDIA GPU detected, installing CUDA build (cu128)
    pip install "torch>=2.1" --index-url https://download.pytorch.org/whl/cu128 --quiet
)
if errorlevel 1 (
    echo [WARN] torch install failed, retrying with CPU build ...
    pip install "torch>=2.1" --quiet
)
if errorlevel 1 ( echo [ERROR] torch installation failed & pause & exit /b 1 )

REM ---- 4. install package + deps ----
echo [4/5] Building Rust DSP and installing desktop dependencies ...
python scripts/build_native.py || (echo Installation failed & pause & exit /b 1)
python -m pip install -e . --index-url https://pypi.org/simple || (echo Installation failed & pause & exit /b 1)
echo [5/5] Downloading default model ...
python -c "from uvr_lite.download import ensure_model; from uvr_lite.models import DEFAULT_MODEL; ensure_model(DEFAULT_MODEL)" || (echo Installation failed & pause & exit /b 1)
echo Start the app with .venv\Scripts\uvr-lite.exe
pause
