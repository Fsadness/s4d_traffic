#!/usr/bin/env bash
# 编译 Phase B B0/B1 递推 kernel（独立 .so，避免 torch ABI 冲突）
set -euo pipefail
cd "$(dirname "$0")/.."
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
ARCH="${ARCH:-sm_86}"
"$NVCC" -O3 -shared -Xcompiler -fPIC -arch="$ARCH" quant/int_kernel.cu -o quant/_int_kernel.so
echo "built quant/_int_kernel.so (arch=$ARCH)"
