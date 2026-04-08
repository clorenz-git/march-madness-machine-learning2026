#!/usr/bin/env bash
set -euo pipefail

WORKDIR="${WORKDIR:-/tmp/march_madness_lightgbm_gpu}"
LIGHTGBM_REF="${LIGHTGBM_REF:-v4.3.0}"
LIGHTGBM_SRC_DIR="${LIGHTGBM_SRC_DIR:-$WORKDIR/LightGBM}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PIP_BIN="${PIP_BIN:-python3 -m pip}"

if [[ -d /opt/rocm ]]; then
  ROCM_ROOT="/opt/rocm"
else
  ROCM_ROOT="$(find /opt -maxdepth 1 -type d -name 'rocm-*' | sort | tail -n 1)"
fi

if [[ -z "${ROCM_ROOT:-}" || ! -d "$ROCM_ROOT" ]]; then
  echo "ROCm root directory was not found under /opt." >&2
  exit 1
fi

OPENCL_LIBRARY="${OPENCL_LIBRARY:-}"
if [[ -z "$OPENCL_LIBRARY" ]]; then
  for candidate in \
    "$ROCM_ROOT/lib/libOpenCL.so" \
    "$ROCM_ROOT/lib/libOpenCL.so.1" \
    /lib/x86_64-linux-gnu/libOpenCL.so.1 \
    /usr/lib/x86_64-linux-gnu/libOpenCL.so \
    /usr/lib/x86_64-linux-gnu/libOpenCL.so.1 \
    /usr/lib/libOpenCL.so.1 \
    /usr/lib/libOpenCL.so
  do
    if [[ -f "$candidate" ]]; then
      OPENCL_LIBRARY="$candidate"
      break
    fi
  done
fi

if [[ -z "$OPENCL_LIBRARY" ]]; then
  echo "OpenCL library was not found. Set OPENCL_LIBRARY before running this script." >&2
  exit 1
fi

echo "Preparing LightGBM GPU build workspace at $WORKDIR"
mkdir -p "$WORKDIR"
cd "$WORKDIR"

sudo apt-get update
sudo apt-get install -y \
  git \
  cmake \
  build-essential \
  ninja-build \
  libboost-dev \
  libboost-system-dev \
  libboost-filesystem-dev \
  libboost-chrono-dev \
  ocl-icd-opencl-dev \
  opencl-headers \
  python3-dev \
  python3-pip

if [[ ! -d "$LIGHTGBM_SRC_DIR/.git" ]]; then
  git clone --recursive https://github.com/microsoft/LightGBM.git "$LIGHTGBM_SRC_DIR"
fi

cd "$LIGHTGBM_SRC_DIR"
git fetch --tags
git checkout "$LIGHTGBM_REF"
git submodule update --init --recursive

export PATH="$ROCM_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_ROOT/lib:${LD_LIBRARY_PATH:-}"

$PIP_BIN uninstall -y lightgbm || true
rm -rf build

cmake -B build -S . -DUSE_GPU=ON -DOpenCL_LIBRARY="$OPENCL_LIBRARY" -DOpenCL_INCLUDE_DIR=/usr/include
cmake --build build -j"$(nproc)"

cd python-package
$PIP_BIN install --no-cache-dir --force-reinstall -v .

$PYTHON_BIN /home/conner/dev/march_madness_ml/scripts/check_amd_lightgbm.py
