#!/usr/bin/env bash
# Genesis exit criterion on a real corpus (docs/genesis-evidence.md).
#
# 1. train-fresh SEG steps, then resume three times (4 x SEG = TOTAL steps),
#    reading validation/test loss after every segment;
# 2. in parallel, one continuous TOTAL-step run with the same seed and configs;
# 3. the resumed checkpoint must be byte-identical to the continuous one
#    (weights + Adam state survive the checkpoint round-trip);
# 4. eval loads the final checkpoint and generates text.
#
# Usage: scripts/genesis_real_corpus.sh [OUT_DIR] [SEG]
set -euo pipefail
OUT=${1:-/tmp/auralis-genesis}
SEG=${2:-500}
TOTAL=$((SEG * 4))
SEED=659918
BATCH=16
BIN=./target/release/auralis
COMMON=(--corpus data/quijote-i-x.txt
        --model-config examples/architecture-genesis-small.cfg
        --scheduler-config examples/scheduler-genesis-cosine.cfg)

mkdir -p "$OUT"
cargo build --release --quiet

"$BIN" train-fresh "$TOTAL" "$OUT/continuous.bin" "$SEED" "$BATCH" 1 "${COMMON[@]}" \
  > "$OUT/continuous.log" 2>&1 &
CONT=$!

"$BIN" train-fresh "$SEG" "$OUT/resumed.bin" "$SEED" "$BATCH" 1 "${COMMON[@]}" \
  > "$OUT/segment-1.log" 2>&1
for i in 2 3 4; do
  "$BIN" train "$SEG" "$OUT/resumed.bin" "$SEED" "$BATCH" 1 "${COMMON[@]}" \
    > "$OUT/segment-$i.log" 2>&1
done
wait "$CONT"

for f in "$OUT"/segment-*.log "$OUT/continuous.log"; do
  echo "== $(basename "$f")"
  grep -E '^(reanuda|step +(0|[0-9]*00) )' "$f" | cut -c1-60 || true
  grep -o 'optimizer_steps=[0-9]*\|validation_loss=[0-9.]*\|validation_ppl=[0-9.]*\|test_loss=[0-9.]*\|test_ppl=[0-9.]*\|tok_per_s=[0-9.]*' "$f" | paste -sd' '
done

grep '^ngram_baseline' "$OUT/segment-1.log"

if cmp -s "$OUT/resumed.bin" "$OUT/continuous.bin"; then
  echo "resume: byte-identical to continuous ($TOTAL steps)"
else
  echo "resume: DIFFERS from continuous" >&2
  exit 1
fi
sha256sum "$OUT/resumed.bin" data/quijote-i-x.txt
"$BIN" eval "$OUT/resumed.bin"
