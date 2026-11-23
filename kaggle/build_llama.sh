#!/usr/bin/env bash
set -euo pipefail
repo="${1:-/kaggle/working/llama.cpp}"
revision=e300919cc704ddde3a8a8346a8714f57eeeee71b
arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '.' | sort -u | paste -sd ';')"
test -n "$arch"
if [[ ! -d "$repo/.git" ]]; then
  git init "$repo"
  git -C "$repo" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
git -C "$repo" fetch --depth=1 origin "$revision"
git -C "$repo" checkout --detach FETCH_HEAD
cmake -S "$repo" -B "$repo/build" -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DCMAKE_CUDA_ARCHITECTURES="$arch"
cmake --build "$repo/build" --config Release --target llama-server llama-quantize -j "$(nproc)"
"$repo/build/bin/llama-server" --version
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
