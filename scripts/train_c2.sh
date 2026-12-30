#!/usr/bin/env bash
# C2 on c2-es (ROADMAP C2): 12 x 512, context 512, vocabulary ~4k with
# separate embeddings (docs/c2-vocab-experiment.md), one pass over train, in
# resumable segments on the GPU.
#
# Usage: scripts/train_c2.sh [SEED] [OUT_DIR]
#   SEED     default 659918
#   OUT_DIR  default runs/c2
# Environment:
#   BIN            binary to use (default: build target/release/auralis with
#                  --features gpu and copy it into the run folder once, so the
#                  repository can be updated while this trains)
#   AURALIS_DEVICE gpu (default) or cpu
#   SEG            steps per segment (default 10000, ~20M tokens)
#   BATCH          sequences per step (default 4: the fastest on an RTX 3060)
#   LR             peak learning rate (default 0.0006)
#   EVAL_WINDOWS   holdout windows per evaluation (default 1024)
#   DATASET, ARCH  another manifest or architecture file
#   CTX            context length (default 512; must match ARCH)
#   TOKENS         train on at most this many tokens (default: one pass)
#   RETRY_SLEEP    seconds before retrying a segment after a GPU failure (30)
#
# First a short dry run: it counts the tokens (total steps = one pass over
# train), measures speed and memory, and leaves the token cache that every
# segment reuses. Each segment resumes the previous checkpoint exactly;
# running the script again continues from the last finished segment. Every
# segment evaluates validation; only the last one evaluates test and the
# n-gram baseline.
set -euo pipefail
SEED=${1:-659918}
OUT=${2:-runs/c2}/seed-$SEED
DEVICE=${AURALIS_DEVICE:-gpu}
export AURALIS_DEVICE=$DEVICE
SEG=${SEG:-10000}
BATCH=${BATCH:-4}
LR=${LR:-0.0006}
EVAL_WINDOWS=${EVAL_WINDOWS:-1024}
CTX=${CTX:-512}
DATASET=${DATASET:-data/c2-es.dataset}
export AURALIS_THREADS=${AURALIS_THREADS:-8}
mkdir -p "$OUT"

check_checkpoint() {
  local file=$1 expected=$2
  if [[ ! -s "$file" || ! -s "$file.manifest" ]] ||
     ! awk -v step="$expected" '/^global_step=/ { n++; ok = ($0 == "global_step=" step) }
       END { exit !(n == 1 && ok) }' "$file.manifest"; then
    echo "$file: checkpoint ausente o incompatible con el paso $expected" >&2
    exit 1
  fi
}
check_result() {
  local file=$1 expected=$2
  if [[ ! -s "$file" ]] || ! awk -v step="$expected" '
      /^run_summary \| / { s++; for (i = 3; i <= NF; i++) if ($i ~ /^optimizer_steps=/) { n++; ok = ($i == "optimizer_steps=" step) } }
      END { exit !(s == 1 && n == 1 && ok) }' "$file"; then
    echo "$file: se esperaba optimizer_steps=$expected; mira el final de ese log" >&2
    exit 1
  fi
}

# The binary is fixed for the whole run: copied once, reused on resume.
EXE=""
[[ -f target/release/auralis.exe || "${OS:-}" == Windows_NT ]] && EXE=.exe
RUN_BIN=$OUT/auralis$EXE
if [[ -n "${BIN:-}" ]]; then
  RUN_BIN=$BIN
elif [[ ! -x "$RUN_BIN" ]]; then
  if [[ "$DEVICE" == gpu ]]; then cargo build --release --quiet --features gpu; else cargo build --release --quiet; fi
  cp "target/release/auralis$EXE" "$RUN_BIN"
  git rev-parse HEAD > "$OUT/code_revision" 2>/dev/null || true
fi
"$RUN_BIN" dataset verify "$DATASET" > /dev/null

arch=$OUT/architecture.cfg
[[ -n "${ARCH:-}" && ! -f "$arch" ]] && cp "$ARCH" "$arch"
[[ -f "$arch" ]] || printf 'auralis_architecture=5\nn_embd=512\nn_head=8\nn_kv_head=8\nattention_window=0\nn_layer=12\nblock=%s\nn_ff=2048\nnormalization=layernorm\nposition=learned_absolute\n' "$CTX" > "$arch"
run=$OUT/run.cfg
merges=$(sed -n 's/^preprocess=\(byte\)\{0,1\}bpe merges=\([0-9]*\) .*/\2/p' "$DATASET")
[[ $merges =~ ^[1-9][0-9]*$ ]] || { echo "$DATASET: no encuentro preprocess=… merges=N" >&2; exit 1; }
[[ -f "$run" ]] || printf 'auralis_run_config=2\nseed=%s\nbatch_size=%s\ngradient_accumulation_steps=1\nlearning_rate=%s\ngrad_clip_norm=1\ngrad_clip_enabled=true\ntrain_fraction=0.98\nvalidation_fraction=0.01\nbpe_merges=%s\n' \
  "$SEED" "$BATCH" "$LR" "$merges" > "$run"
BATCH=$(sed -n 's/^batch_size=//p' "$run")
CKPT=$OUT/model.bin

if [[ ! -f "$OUT/total_steps" ]]; then
  dry=$OUT/dry
  mkdir -p "$dry"
  echo "c2 | prueba corta: tokeniza el corpus (unos minutos), mide memoria y velocidad"
  "$RUN_BIN" train-fresh 50 "$dry/dry.bin" "$SEED" "$BATCH" 1 --config "$run" --dataset "$DATASET" \
    --model-config "$arch" --eval-windows 8 --skip-test > "$OUT/dry.log" 2>&1 || {
    echo "c2 | la prueba corta falló; últimas líneas de $OUT/dry.log:" >&2; tail -15 "$OUT/dry.log" >&2; exit 1; }
  # tokens= counts the three splits; train is 98 % of the characters.
  tokens=$(sed -n 's/^Auralis train | .* tokens=\([0-9]*\) .*/\1/p' "$OUT/dry.log")
  [[ $tokens =~ ^[1-9][0-9]*$ ]] || { echo "c2 | no encuentro tokens= en $OUT/dry.log" >&2; exit 1; }
  train_tokens=$(awk -v t="$tokens" 'BEGIN { printf "%d", t * 0.98 }')
  budget=$train_tokens
  [[ -n "${TOKENS:-}" ]] && (( TOKENS < train_tokens )) && budget=$TOKENS
  total=$(( budget / (BATCH * CTX) ))
  tps=$(sed -n 's/.*tok_per_s=\([0-9.]*\).*/\1/p' "$OUT/dry.log" | tail -1)
  params=$(sed -n 's/^parameter_count=//p' "$dry/dry.bin.manifest")
  echo "$total" > "$OUT/total_steps"
  printf 'train_tokens=%s\nparameters=%s\ndry_tok_per_s=%s\n' "$train_tokens" "$params" "$tps" > "$OUT/plan.txt"
  # Same tokenizer and split texts: the dry run's token cache serves the run.
  [[ -f "$dry/dry.bin.tokens" && ! -f "$CKPT.tokens" ]] && mv "$dry/dry.bin.tokens" "$CKPT.tokens"
  awk -v t="$train_tokens" -v s="$tps" -v p="$params" -v n="$total" 'BEGIN {
    printf "c2 | %.1f M parámetros, %.0f M tokens de train, %d pasos; a %.0f tok/s, unas %.0f horas\n", p/1e6, t/1e6, n, s, t/s/3600 }'
fi
TOTAL=$(cat "$OUT/total_steps")
[[ $TOTAL =~ ^[1-9][0-9]*$ ]] || { echo "$OUT: total_steps inválido" >&2; exit 1; }
sched=$OUT/scheduler.cfg
warm=$(( TOTAL / 50 < 2000 ? TOTAL / 50 : 2000 ))
printf 'auralis_scheduler=1\nkind=cosine\nwarmup_steps=%s\ndecay_steps=%s\nmin_lr_ratio=0.1\n' "$warm" $((TOTAL - warm)) > "$sched"
CONFIGS=(--config "$run" --dataset "$DATASET" --model-config "$arch" --scheduler-config "$sched" --eval-windows "$EVAL_WINDOWS")

DONE=0
[[ -f "$OUT/progress" ]] && DONE=$(cat "$OUT/progress")
[[ $DONE =~ ^(0|[1-9][0-9]*)$ ]] && (( DONE <= TOTAL )) || { echo "$OUT: progreso inválido" >&2; exit 1; }
(( DONE > 0 )) && check_checkpoint "$CKPT" "$DONE"
echo "c2 | seed=$SEED device=$DEVICE steps=$DONE/$TOTAL batch=$BATCH lr=$LR bin=$RUN_BIN"
[[ -f "$OUT/curve.tsv" ]] || printf 'steps\tvalidation_loss\tvalidation_bits_per_char\ttok_per_s\n' > "$OUT/curve.tsv"
log=""
while (( DONE < TOTAL )); do
  steps=$(( TOTAL - DONE < SEG ? TOTAL - DONE : SEG ))
  log=$OUT/segment-$(printf '%06d' $((DONE + steps))).log
  holdout=(--skip-test)
  (( DONE + steps >= TOTAL )) && holdout=()
  # A GPU that stops answering (a driver reset) ends the process with an
  # error after AURALIS_GPU_TIMEOUT_S; the segment is then run again from the
  # same checkpoint, up to 3 times. Any other failure stops the script.
  for attempt in 1 2 3 4; do
    if (( DONE == 0 )); then
      "$RUN_BIN" train-fresh "$steps" "$CKPT" "$SEED" "$BATCH" 1 "${CONFIGS[@]}" "${holdout[@]}" > "$log" 2>&1 && break
    else
      "$RUN_BIN" train "$steps" "$CKPT" "$SEED" "$BATCH" 1 "${CONFIGS[@]}" "${holdout[@]}" > "$log" 2>&1 && break
    fi
    if (( attempt < 4 )) && grep -qE "la GPU no respondió|Device lost|device lost|fallo al leer el resultado de la GPU" "$log"; then
      cp "$log" "$log.fallo-$attempt"
      echo "c2 | la GPU falló en el tramo hasta $((DONE + steps)); reintento $attempt de 3 en 30 s ($(date +%H:%M))"
      sleep ${RETRY_SLEEP:-30}
      continue
    fi
    break
  done
  check_result "$log" "$((DONE + steps))"
  check_checkpoint "$CKPT" "$((DONE + steps))"
  DONE=$((DONE + steps))
  echo "$DONE" > "$OUT/progress.tmp" && mv "$OUT/progress.tmp" "$OUT/progress"
  val=$(sed -n 's/^validation | loss=\([0-9.]*\).*bits_per_char=\([0-9.]*\).*/\1\t\2/p' "$log")
  tps=$(sed -n 's/.*tok_per_s=\([0-9.]*\).*/\1/p' "$log" | tail -1)
  printf '%s\t%s\t%s\n' "$DONE" "$val" "$tps" >> "$OUT/curve.tsv"
  echo "c2 | steps=$DONE/$TOTAL $(tail -1 "$OUT/curve.tsv" | cut -f2-4 | tr '\t' ' ') $(date +%H:%M)"
done
if [[ -n "$log" ]]; then
  grep -E '^(test|ngram_baseline) \|' "$log" || true
  date -u +%FT%TZ > "$OUT/finished"
fi
echo "c2 | terminado: $OUT"
