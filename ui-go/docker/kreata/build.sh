#!/usr/bin/env bash
# Build kreata, the Rust Krea 2 renderer (github.com/geocine/kreata), for the
# worker image: one Linux binary per GPU family, against the worker's own CUDA
# 13.0 libraries, into bin/ (the Dockerfile copies bin/ to /app/kreata/).
#   kreata-sm80   compute 8.x: A100, RTX 3090, RTX 4090
#   kreata-sm120  compute 12.x: RTX 5090 and other Blackwell cards
# flash-attn compiles for one compute capability, hence two binaries; the
# engine (kreata_backend.py) picks one by the GPU's major version.
# KREATA_SRC: the krea-rust checkout (default: krea-rust next to this repo).
# Cargo state lives in Docker volumes (kreata-target-<cap>, kreata-cargo), so a
# rebuild after a small change takes about a minute and a half per binary.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${KREATA_SRC:-$(cd "$here/../../../.." && pwd)/krea-rust}
[ -f "$src/Cargo.toml" ] || { echo "kreata build: no krea-rust checkout at $src (set KREATA_SRC)" >&2; exit 1; }
host() { if command -v cygpath >/dev/null; then cygpath -w "$1"; else echo "$1"; fi; }
export MSYS_NO_PATHCONV=1
docker build -q -t kreata-build:cu130 -f "$(host "$here/build.Dockerfile")" "$(host "$here")" >/dev/null
mkdir -p "$here/bin"
for cap in 80 120; do
  echo "kreata: building for compute $cap"
  docker run --rm \
    -v "$(host "$src"):/workspace" -v "kreata-target-$cap:/workspace/target" -v kreata-cargo:/usr/local/cargo/registry \
    -v "$(host "$here/bin"):/out" -e CUDA_COMPUTE_CAP=$cap kreata-build:cu130 \
    sh -c "cargo cuda-release >/dev/null 2>&1 || cargo cuda-release; cp target/release/kreata /out/kreata-sm$cap"
done
ls -la "$here/bin"