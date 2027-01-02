#!/usr/bin/env bash
# uvr-lite one-click installer (Linux / macOS)
# Usage: bash install.sh
set -euo pipefail
cd "$(dirname "$0")"

echo "============================================"
echo "  uvr-lite one-click installer"
echo "============================================"

# ---- 1. check Python 3.10+ and Rust 1.73+ ----
PY="python3"
command -v "$PY" >/dev/null 2>&1 || { echo "[ERROR] Python 3 not found. Install Python 3.10+ first."; exit 1; }
echo "[1/5] Using $($PY --version)"
# pyproject 声明 requires-python >= 3.10；Rust 需 >= 1.73（native/lib.rs 使用 usize::div_ceil）。
# 先检查两项前置再建 venv 与下载 PyTorch，避免用户等完数 GB 下载才失败。
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "[ERROR] $("$PY" --version 2>&1) is too old. uvr-lite requires Python 3.10 or newer."
    exit 1
fi
command -v rustc >/dev/null 2>&1 || { echo "[ERROR] rustc not found. Install Rust 1.73+ (https://rustup.rs) first."; exit 1; }
RUSTVER="$(rustc --version | awk '{print $2}')"
echo "      Using Rust $RUSTVER"
if ! "$PY" -c 'import re, sys; m = re.match(r"(\d+)\.(\d+)", sys.argv[1]); sys.exit(0 if m and (int(m.group(1)), int(m.group(2))) >= (1, 73) else 1)' "$RUSTVER"; then
    echo "[ERROR] Rust $RUSTVER is too old. uvr-lite requires Rust 1.73 or newer."
    exit 1
fi

# ---- 2. create venv ----
if [ ! -d .venv ]; then
    echo "[2/5] Creating virtual environment .venv ..."
    "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# ---- 3. install torch (auto-detect GPU) ----
echo "[3/5] Installing PyTorch (auto-detect GPU) ..."
if [ "$(uname -s)" = "Darwin" ]; then
    # macOS wheels include CPU/MPS support; the Linux CPU index has no macOS wheel.
    echo "      - macOS detected, installing CPU/MPS build"
    pip install --quiet "torch>=2.1"
elif command -v nvidia-smi >/dev/null 2>&1; then
    echo "      - NVIDIA GPU detected, installing CUDA build (cu128)"
    pip install --quiet "torch>=2.1" --index-url https://download.pytorch.org/whl/cu128 \
        || { echo "      [WARN] CUDA install failed, falling back to official CPU build" >&2
             pip install --quiet "torch>=2.1" --index-url https://download.pytorch.org/whl/cpu; }
else
    echo "      - No NVIDIA GPU detected, installing CPU build (slower separation)"
    pip install --quiet "torch>=2.1" --index-url https://download.pytorch.org/whl/cpu
fi

# ---- 4. install package + deps ----
echo "[4/5] Building Rust DSP and installing desktop dependencies ..."
python scripts/build_native.py
python -m pip install -e . --index-url https://pypi.org/simple
echo "[5/5] Downloading default model ..."
python -c "from uvr_lite.download import ensure_model; from uvr_lite.models import DEFAULT_MODEL; ensure_model(DEFAULT_MODEL)"
echo "Start the app with .venv/bin/uvr-lite"
