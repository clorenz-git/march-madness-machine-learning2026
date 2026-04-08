#!/usr/bin/env bash
set -euo pipefail

ROCM_VERSION="${ROCM_VERSION:-6.3.1}"
AMDGPU_DEB="${AMDGPU_DEB:-amdgpu-install_6.3.60301-1_all.deb}"
AMDGPU_URL="${AMDGPU_URL:-https://repo.radeon.com/amdgpu-install/${ROCM_VERSION}/ubuntu/jammy/${AMDGPU_DEB}}"
WORKDIR="${WORKDIR:-/tmp/march_madness_rocm_setup}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PIP_BIN="${PIP_BIN:-python3 -m pip}"
XGBOOST_REF="${XGBOOST_REF:-v2.1.4}"
XGBOOST_SRC_DIR="${XGBOOST_SRC_DIR:-$WORKDIR/xgboost}"

echo "Preparing ROCm + XGBoost build workspace at $WORKDIR"
mkdir -p "$WORKDIR"
cd "$WORKDIR"

if [[ ! -f "$AMDGPU_DEB" ]]; then
  wget -O "$AMDGPU_DEB" "$AMDGPU_URL"
fi

sudo dpkg -i "$AMDGPU_DEB"
sudo apt-get update
sudo apt-get install -y \
  amdgpu-install \
  git \
  cmake \
  ninja-build \
  build-essential \
  hipcc \
  python3-dev \
  python3-pip \
  python3-venv

sudo amdgpu-install --usecase=rocm,hiplibsdk --no-dkms -y
sudo usermod -a -G render,video "$USER" || true

if [[ -d /opt/rocm ]]; then
  ROCM_ROOT="/opt/rocm"
else
  ROCM_ROOT="$(find /opt -maxdepth 1 -type d -name 'rocm-*' | sort | tail -n 1)"
fi

if [[ -z "${ROCM_ROOT:-}" || ! -d "$ROCM_ROOT" ]]; then
  echo "ROCm root directory was not found under /opt after installation." >&2
  exit 1
fi

if [[ ! -d "$XGBOOST_SRC_DIR/.git" ]]; then
  git clone --recursive https://github.com/dmlc/xgboost.git "$XGBOOST_SRC_DIR"
fi

cd "$XGBOOST_SRC_DIR"
git fetch --tags
git checkout "$XGBOOST_REF"
git submodule update --init --recursive

$PIP_BIN uninstall -y xgboost || true
rm -rf build

CMAKE_ARGS="-DUSE_HIP=ON -DCMAKE_PREFIX_PATH=$ROCM_ROOT" \
  $PIP_BIN install --no-binary xgboost -v .

$PYTHON_BIN /home/conner/dev/march_madness_ml/scripts/check_rocm_xgboost.py
