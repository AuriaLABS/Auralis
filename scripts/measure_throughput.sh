#!/usr/bin/env bash
# Measures steady-state training throughput of the C1 reference model
# (6 x 256, context 128, batch 4) for ROADMAP E1.
#
# Steady state is the time difference between a run of LONG and a run of
# SHORT steps, so start-up, BPE and evaluation cancel out:
#   tok/s = (LONG - SHORT) * batch * block / (t_LONG - t_SHORT)
# Each configuration runs ROUNDS times; the best and the median are reported.
#
# Usage: scripts/measure_throughput.sh [ROUNDS] [THREADS...]
#   defaults: 3 rounds, threads 1 2
# Builds: portable (target/release) and x86-64-v3 (scripts/build_fast.sh).
# Modes: AURALIS_KERNELS=exact and fast (ADR 0002).
set -euo pipefail
ROUNDS="${1:-3}"
shift || true
THREADS=("$@")
[[ ${#THREADS[@]} -eq 0 ]] && THREADS=(1 2)
SHORT=4
LONG=20
BATCH=4
BLOCK=128
SEED=659918
CFG=examples/architecture-c1-reference.cfg
CORPUS=data/quijote-i-x.txt

cargo build --release --quiet
BUILDS=(portable=target/release/auralis)
if grep -qw avx2 /proc/cpuinfo 2>/dev/null; then
  scripts/build_fast.sh > /dev/null
  BUILDS+=(x86-64-v3=target/x86-64-v3/release/auralis)
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

train_seconds() { # BIN KERNELS THREADS STEPS
  rm -f "$TMP/ck.bin"
  AURALIS_KERNELS="$2" AURALIS_THREADS="$3" "$1" train-fresh "$4" "$TMP/ck.bin" \
    "$SEED" "$BATCH" 1 --corpus "$CORPUS" --model-config "$CFG" \
    | sed -n 's/.*train_seconds=\([0-9.]*\).*/\1/p' | tail -1
}

echo "throughput_setup | cpu=\"$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)\" cores=$(nproc) rounds=$ROUNDS short=$SHORT long=$LONG batch=$BATCH block=$BLOCK config=$CFG"

# Exact mode must give the same checkpoint in both builds and every thread count.
REF=""
for b in "${BUILDS[@]}"; do
  for th in "${THREADS[@]}"; do
    rm -f "$TMP/ck.bin"
    AURALIS_KERNELS=exact AURALIS_THREADS="$th" "${b#*=}" train-fresh 2 "$TMP/ck.bin" \
      "$SEED" "$BATCH" 1 --corpus "$CORPUS" --model-config "$CFG" > /dev/null
    sum=$(sha256sum "$TMP/ck.bin" | cut -c1-16)
    if [[ -z "$REF" ]]; then REF="$sum"; elif [[ "$sum" != "$REF" ]]; then
      echo "exact checkpoint differs: build=${b%%=*} threads=$th $sum != $REF" >&2
      exit 1
    fi
  done
done
echo "throughput_exactness | exact_checkpoint=$REF identical_across_builds_and_threads=true"

for b in "${BUILDS[@]}"; do
  name="${b%%=*}"
  bin="${b#*=}"
  for kernels in exact fast; do
    for th in "${THREADS[@]}"; do
      rates=()
      for _ in $(seq "$ROUNDS"); do
        ts=$(train_seconds "$bin" "$kernels" "$th" "$SHORT")
        tl=$(train_seconds "$bin" "$kernels" "$th" "$LONG")
        rates+=("$(awk -v s="$ts" -v l="$tl" -v n=$(((LONG - SHORT) * BATCH * BLOCK)) \
          'BEGIN { if (l > s) printf "%.0f", n / (l - s); else print 0 }')")
      done
      sorted=($(printf '%s\n' "${rates[@]}" | sort -n))
      best="${sorted[-1]}"
      median="${sorted[$(((${#sorted[@]} - 1) / 2))]}"
      echo "throughput | build=$name kernels=$kernels threads=$th tok_s_best=$best tok_s_median=$median rounds=${rates[*]}"
    done
  done
done
