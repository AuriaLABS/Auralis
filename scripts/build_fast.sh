#!/usr/bin/env bash
# Builds Auralis for x86-64-v3 (AVX2) into target/x86-64-v3/release/auralis.
#
# Without FMA contraction every f32 multiply and add rounds exactly as in the
# portable build, so training results are bitwise identical to the default
# build (ADR 0002) in the default exact kernel mode. AURALIS_KERNELS=fast
# additionally enables the FMA matmul tile in this build (tolerant, declared
# in ADR 0002 amendment 1). Use it for training; release artifacts stay
# portable.
#
# Usage: scripts/build_fast.sh [--check FILE...]
#   --check: run `train-fresh 3` with both builds and compare checkpoints.
set -euo pipefail
if ! grep -qw avx2 /proc/cpuinfo 2>/dev/null; then
  echo "this CPU does not report avx2; use the default build" >&2
  exit 1
fi
RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=x86-64-v3" \
  cargo build --release --target-dir target/x86-64-v3
echo "built target/x86-64-v3/release/auralis"

if [[ "${1:-}" == "--check" ]]; then
  cargo build --release
  TMP=$(mktemp -d)
  trap 'rm -rf "$TMP"' EXIT
  ./target/release/auralis train-fresh 3 "$TMP/base.bin" > /dev/null
  ./target/x86-64-v3/release/auralis train-fresh 3 "$TMP/v3.bin" > /dev/null
  cmp "$TMP/base.bin" "$TMP/v3.bin"
  echo "checkpoints identical: portable vs x86-64-v3"
fi
