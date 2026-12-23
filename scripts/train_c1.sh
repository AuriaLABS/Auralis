#!/usr/bin/env bash
# C1 reference training on the c1-es corpus (ROADMAP C1), meant for your own
# machine: about 100M tokens, in resumable segments.
#
# Usage: scripts/train_c1.sh [SEED] [OUT_DIR]
#   SEED     default 659918; C1 needs at least three seeds (run once per seed)
#   OUT_DIR  default runs/c1
# Environment:
#   AURALIS_DEVICE   cpu (default) or gpu: gradients on the GPU (#68, docs/gpu.md);
#                    builds with --features gpu and defaults OUT_DIR to runs/c1-gpu
#   AURALIS_THREADS  worker threads (default: all cores, at most 8)
#   SEG              steps per segment (default 2000, ~4M tokens)
#   TOTAL            total steps (default 49000; must match the scheduler)
#   EVAL_WINDOWS     holdout windows per evaluation (default 1024)
#
# Each segment resumes the previous checkpoint exactly (weights, Adam state,
# scheduler), so stopping the script and running it again continues from the
# last finished segment. Every segment evaluates validation; only the last one
# also evaluates test and the trigram baseline (--skip-test before it), so
# test is read once, at the end.
#
# Bar (ROADMAP C1): final test loss <= 3.630 nats/token (trigram 3.880 - 0.25).
set -euo pipefail
SEED=${1:-659918}
DEVICE=${AURALIS_DEVICE:-cpu}
if [[ "$DEVICE" == gpu ]]; then DEFAULT_OUT=runs/c1-gpu; else DEFAULT_OUT=runs/c1; fi
OUT=${2:-$DEFAULT_OUT}/seed-$SEED
SEG=${SEG:-2000}
TOTAL=${TOTAL:-49000}
EVAL_WINDOWS=${EVAL_WINDOWS:-1024}
BATCH=16
CKPT=$OUT/c1.bin
CONFIGS=(--dataset data/c1-es.dataset
         --model-config examples/architecture-c1-reference.cfg
         --scheduler-config examples/scheduler-c1-cosine-49000.cfg
         --eval-windows "$EVAL_WINDOWS")
export AURALIS_THREADS=${AURALIS_THREADS:-$(nproc)}

mkdir -p "$OUT"
if ! ./target/release/auralis dataset verify data/c1-es.dataset > /dev/null 2>&1; then
  scripts/fetch_c1_corpus.sh
fi
# GPU build when asked; else AVX2 when the CPU has it (exact kernels, ADR 0002);
# portable otherwise.
if [[ "$DEVICE" == gpu ]]; then
  cargo build --release --quiet --features gpu
  BIN=target/release/auralis
elif grep -qw avx2 /proc/cpuinfo 2>/dev/null; then
  scripts/build_fast.sh > /dev/null
  BIN=target/x86-64-v3/release/auralis
else
  cargo build --release --quiet
  BIN=target/release/auralis
fi
"$BIN" dataset verify data/c1-es.dataset

DONE=0
[[ -f "$OUT/progress" ]] && DONE=$(cat "$OUT/progress")
echo "c1 | device=$DEVICE seed=$SEED out=$OUT done=$DONE total=$TOTAL seg=$SEG threads=$AURALIS_THREADS bin=$BIN"
[[ -f "$OUT/curve.tsv" ]] || printf 'steps\tvalidation_loss\tvalidation_stderr\ttest_loss\ttest_stderr\ttok_per_s\n' > "$OUT/curve.tsv"

while (( DONE < TOTAL )); do
  steps=$(( TOTAL - DONE < SEG ? TOTAL - DONE : SEG ))
  log=$OUT/segment-$(printf '%05d' $((DONE + steps))).log
  holdout=(--skip-test)
  (( DONE + steps >= TOTAL )) && holdout=()
  if (( DONE == 0 )); then
    "$BIN" train-fresh "$steps" "$CKPT" "$SEED" "$BATCH" 1 "${CONFIGS[@]}" "${holdout[@]}" > "$log" 2>&1
  else
    "$BIN" train "$steps" "$CKPT" "$SEED" "$BATCH" 1 "${CONFIGS[@]}" "${holdout[@]}" > "$log" 2>&1
  fi
  DONE=$((DONE + steps))
  echo "$DONE" > "$OUT/progress.tmp" && mv "$OUT/progress.tmp" "$OUT/progress"
  val=$(sed -n 's/^validation | loss=\([0-9.]*\).*stderr=\([0-9.]*\).*/\1\t\2/p' "$log")
  tst=$(sed -n 's/^test | loss=\([0-9.]*\).*stderr=\([0-9.]*\).*/\1\t\2/p' "$log")
  [[ -n "$tst" ]] || tst=$'\t'
  tps=$(sed -n 's/.*tok_per_s=\([0-9.]*\).*/\1/p' "$log" | tail -1)
  printf '%s\t%s\t%s\t%s\n' "$DONE" "$val" "$tst" "$tps" >> "$OUT/curve.tsv"
  echo "c1 | steps=$DONE/$TOTAL $(tail -1 "$OUT/curve.tsv" | cut -f2-6 | tr '\t' ' ')"
done

grep '^ngram_baseline' "$log"
echo "c1 | finished seed=$SEED checkpoint=$CKPT sha256=$(sha256sum "$CKPT" | cut -c1-16)"
echo "c1 | bar: test loss <= 3.630 (trigram 3.880 - 0.25); final $(tail -1 "$OUT/curve.tsv" | awk -F'\t' '{print $4 " ± " $5}')"
"$BIN" eval "$CKPT" | tail -5
