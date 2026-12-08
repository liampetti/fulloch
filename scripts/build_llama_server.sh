#!/usr/bin/env bash
# Build the exact llama.cpp revision used by the local-LLM backend.
set -euo pipefail

# llama.cpp b13002: Qwen4 support. Keep in sync with Dockerfile.
ref="e339c7d31d5c8eeba9d874277289071a4600c6f3"
root="$(cd "$(dirname "$0")/.." && pwd)"
output_dir="$root/build/llama-cpp"
source_dir="$output_dir/source-$ref"
build_dir="$source_dir/build"

git init "$source_dir"
if ! git -C "$source_dir" rev-parse --verify --quiet "$ref^{commit}" >/dev/null; then
    git -C "$source_dir" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$ref"
fi
git -C "$source_dir" checkout --detach "$ref"
cmake -S "$source_dir" -B "$build_dir" -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "$build_dir" --target llama-server -j "${MAX_JOBS:-4}"
cp "$build_dir/bin/llama-server" "$output_dir/llama-server.tmp"
mv "$output_dir/llama-server.tmp" "$output_dir/llama-server"
