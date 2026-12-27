#!/usr/bin/env bash
# C2 design experiment: vocabulary size x tied/untied embeddings on c1-es,
# with the same training budget in characters and the same seed for every
# variant, compared by bits per character on validation and test.
#
# Usage: scripts/ab_vocab.sh [SEED] [OUT_DIR] [VARIANT...]
#   SEED     default 659918
#   OUT_DIR  default runs/ab-vocab
#   VARIANT  any of m4000 m8000 m16000 (BPE merges) x untied tied, written
#            MERGES-EMBEDDINGS, e.g. m8000-tied; default all six. An optional
#            +RECIPE changes how the embedding/output layer trains:
#              +zeroinit  untied output projection starts at zero
#              +scaled    tied output scaled by 1/sqrt(n_embd) (output_scale)
#              +emblr01   token embedding at 0.1 x the learning rate
# Environment:
#   AURALIS_DEVICE  gpu (default here) or cpu
#   CHARS           training characters per variant (default 200000000)
#   SEG             steps per segment (default 2000)
#   EVAL_WINDOWS    holdout windows per evaluation (default 1024)
#   LR              peak learning rate (default 0.001)
#
# Model: 6 layers x 384, 6 heads, context 256, ff 1536, LayerNorm, learned
# positions. Each variant gets its own dataset manifest (data/c1-es-mN.dataset,
# same files and split as c1-es, different BPE merges), a dry run that fits
# the tokenizer to measure characters per token, and then
# steps = CHARS / (batch x context x chars per token), 500 warm-up steps (a
# tenth of the run if shorter) and
# cosine decay to 10 %. Segments resume exactly, so the script can be stopped
# and run again; finished variants are skipped.
#
# scripts/ab_vocab_report.sh OUT_DIR turns the runs into a table.
set -euo pipefail
SEED=${1:-659918}
ROOT=${2:-runs/ab-vocab}
shift $(( $# < 2 ? $# : 2 ))
VARIANTS=("$@")
(( ${#VARIANTS[@]} )) || VARIANTS=(m4000-untied m4000-tied m8000-untied m8000-tied m16000-untied m16000-tied)
DEVICE=${AURALIS_DEVICE:-gpu}
export AURALIS_DEVICE=$DEVICE
CHARS=${CHARS:-200000000}
SEG=${SEG:-2000}
EVAL_WINDOWS=${EVAL_WINDOWS:-1024}
LR=${LR:-0.001}
BATCH=16
CTX=256
export AURALIS_THREADS=${AURALIS_THREADS:-$(nproc)}
[[ $SEG =~ ^[1-9][0-9]*$ ]] || { echo "SEG inválido: $SEG" >&2; exit 2; }

# The CLI can start from zero if its checkpoint is absent. Never let a
# resumed segment do that, or overwrite a checkpoint ahead of progress.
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
      /^run_summary \| / {
        summaries++
        for (i = 3; i <= NF; i++) if ($i ~ /^optimizer_steps=/) {
          n++
          ok = ($i == "optimizer_steps=" step)
        }
      }
      END { exit !(summaries == 1 && n == 1 && ok) }' "$file"; then
    echo "$file: se esperaba optimizer_steps=$expected" >&2
    exit 1
  fi
}

if [[ "$DEVICE" == gpu ]]; then
  cargo build --release --quiet --features gpu
else
  cargo build --release --quiet
fi
BIN=target/release/auralis
if ! "$BIN" dataset verify data/c1-es.dataset > /dev/null 2>&1; then
  scripts/fetch_c1_corpus.sh
fi

# A copy of the c1-es manifest with another BPE merge count: same files,
# transforms and split, so the same text (content fingerprint) and id.
manifest_for() {
  local merges=$1 out=data/c1-es-m$1.dataset
  if [[ ! -f "$out" ]]; then
    local base=data/c1-es.dataset args=() files=()
    while IFS= read -r line; do
      case "$line" in
        source=*) args+=(--source "${line#source=}") ;;
        license=*) args+=(--license "${line#license=}") ;;
        transform=*) local t=${line#transform=* }; args+=(--transform "${t%% *}:${t#* }") ;;
        entry=*) local e=${line#entry=}; files+=("${e%% *}") ;;
      esac
    done < "$base"
    "$BIN" dataset build "c1-es-m$merges" "$out" "${args[@]}" --split 0.96,0.02 --bpe-merges "$merges" "${files[@]}" > /dev/null
  fi
  "$BIN" dataset verify "$out" > /dev/null
  echo "$out"
}

for variant in "${VARIANTS[@]}"; do
  base=${variant%%+*}
  recipe=""
  [[ "$variant" == *+* ]] && recipe=${variant#*+}
  merges=${base%%-*}; merges=${merges#m}
  emb=${base#*-}
  [[ "$emb" == tied || "$emb" == untied ]] || { echo "variante desconocida: $variant" >&2; exit 2; }
  FRESH_EXTRA=()
  EXTRA=()
  case "$recipe" in
    "") ;;
    zeroinit) [[ "$emb" == untied ]] || { echo "$variant: zeroinit es para untied" >&2; exit 2; }; FRESH_EXTRA=(--output-init zero) ;;
    scaled) [[ "$emb" == tied ]] || { echo "$variant: scaled es para tied" >&2; exit 2; } ;;
    emblr01) EXTRA=(--embedding-lr-scale 0.1) ;;
    *) echo "receta desconocida: $recipe" >&2; exit 2 ;;
  esac
  OUT=$ROOT/$variant/seed-$SEED
  mkdir -p "$OUT"
  if [[ -f "$OUT/finished" ]]; then
    echo "ab | $variant seed=$SEED ya terminada"
    continue
  fi
  dataset=$(manifest_for "$merges")

  arch=$OUT/architecture.cfg
  if [[ "$emb" == tied ]]; then schema=6; else schema=5; fi
  {
    echo "auralis_architecture=$schema"
    printf 'n_embd=384\nn_head=6\nn_kv_head=6\nattention_window=0\nn_layer=6\nblock=%s\nn_ff=1536\n' "$CTX"
    printf 'normalization=layernorm\nposition=learned_absolute\n'
    [[ "$emb" == tied ]] && echo "embeddings=tied"
    [[ "$recipe" == scaled ]] && echo "output_scale=inv_sqrt_d"
  } > "$arch"
  run=$OUT/run.cfg
  printf 'auralis_run_config=2\nseed=%s\nbatch_size=%s\ngradient_accumulation_steps=1\nlearning_rate=%s\ngrad_clip_norm=1\ngrad_clip_enabled=true\ntrain_fraction=0.96\nvalidation_fraction=0.02\nbpe_merges=%s\n' \
    "$SEED" "$BATCH" "$LR" "$merges" > "$run"

  # Characters per token of this tokenizer, from a one-step dry run.
  if [[ ! -f "$OUT/total_steps" ]]; then
    dry=$OUT/dry
    mkdir -p "$dry"
    "$BIN" train-fresh 1 "$dry/dry.bin" "$SEED" "$BATCH" 1 --config "$run" --dataset "$dataset" \
      --model-config "$arch" --eval-windows 8 --skip-test > "$OUT/dry.log" 2>&1
    read -r tokens chars < <(sed -n 's/^Auralis train | .* tokens=\([0-9]*\) chars=\([0-9]*\) .*/\1 \2/p' "$OUT/dry.log")
    vocab=$(sed -n 's/^Auralis train | tok=[a-z]* vocab=\([0-9]*\) .*/\1/p' "$OUT/dry.log")
    total=$(awk -v c="$CHARS" -v t="$tokens" -v n="$chars" -v b=$BATCH -v x=$CTX 'BEGIN { printf "%d", c / (b * x * n / t) + 0.5 }')
    printf 'vocab=%s\ntokens=%s\nchars=%s\nchars_per_token=%s\n' "$vocab" "$tokens" "$chars" \
      "$(awk -v t="$tokens" -v n="$chars" 'BEGIN { printf "%.4f", n / t }')" > "$OUT/tokenizer.txt"
    echo "$total" > "$OUT/total_steps"
  fi
  TOTAL=$(cat "$OUT/total_steps")
  [[ $TOTAL =~ ^[1-9][0-9]*$ ]] || { echo "$OUT: total_steps inválido" >&2; exit 1; }
  sched=$OUT/scheduler.cfg
  warm=$(( TOTAL / 10 < 500 ? TOTAL / 10 : 500 ))
  printf 'auralis_scheduler=1\nkind=cosine\nwarmup_steps=%s\ndecay_steps=%s\nmin_lr_ratio=0.1\n' "$warm" $((TOTAL - warm)) > "$sched"
  CONFIGS=(--config "$run" --dataset "$dataset" --model-config "$arch" --scheduler-config "$sched" --eval-windows "$EVAL_WINDOWS" "${EXTRA[@]}")

  DONE=0
  [[ -f "$OUT/progress" ]] && DONE=$(cat "$OUT/progress")
  if [[ ! $DONE =~ ^(0|[1-9][0-9]*)$ ]] || (( DONE > TOTAL )); then
    echo "$OUT: progreso inválido" >&2
    exit 1
  fi
  echo "ab | $variant seed=$SEED device=$DEVICE steps=$DONE/$TOTAL $(tr '\n' ' ' < "$OUT/tokenizer.txt")"
  [[ -f "$OUT/curve.tsv" ]] || printf 'steps\tvalidation_loss\tvalidation_bits_per_char\ttok_per_s\n' > "$OUT/curve.tsv"
  CKPT=$OUT/model.bin
  if (( DONE == 0 )); then
    if [[ -e "$CKPT" || -e "$CKPT.manifest" ]]; then
      echo "$OUT: checkpoint sin progreso, revisa el último tramo" >&2
      exit 1
    fi
  else
    check_checkpoint "$CKPT" "$DONE"
    # A stop between the last progress update and finished is recoverable.
    log=$OUT/segment-$(printf '%06d' "$DONE").log
    if (( DONE == TOTAL )); then check_result "$log" "$DONE"; fi
  fi
  while (( DONE < TOTAL )); do
    steps=$(( TOTAL - DONE < SEG ? TOTAL - DONE : SEG ))
    log=$OUT/segment-$(printf '%06d' $((DONE + steps))).log
    holdout=(--skip-test)
    (( DONE + steps >= TOTAL )) && holdout=()
    if (( DONE == 0 )); then
      "$BIN" train-fresh "$steps" "$CKPT" "$SEED" "$BATCH" 1 "${CONFIGS[@]}" "${FRESH_EXTRA[@]}" "${holdout[@]}" > "$log" 2>&1
    else
      "$BIN" train "$steps" "$CKPT" "$SEED" "$BATCH" 1 "${CONFIGS[@]}" "${holdout[@]}" > "$log" 2>&1
    fi
    check_result "$log" "$((DONE + steps))"
    check_checkpoint "$CKPT" "$((DONE + steps))"
    DONE=$((DONE + steps))
    echo "$DONE" > "$OUT/progress.tmp" && mv "$OUT/progress.tmp" "$OUT/progress"
    val=$(sed -n 's/^validation | loss=\([0-9.]*\).*bits_per_char=\([0-9.]*\).*/\1\t\2/p' "$log")
    tps=$(sed -n 's/.*tok_per_s=\([0-9.]*\).*/\1/p' "$log" | tail -1)
    printf '%s\t%s\t%s\n' "$DONE" "$val" "$tps" >> "$OUT/curve.tsv"
    echo "ab | $variant steps=$DONE/$TOTAL $(tail -1 "$OUT/curve.tsv" | cut -f2-4 | tr '\t' ' ')"
  done
  result=$(grep '^test | loss=' "$log") || { echo "$log: falta test" >&2; exit 1; }
  date -u +%FT%TZ > "$OUT/finished"
  echo "ab | $variant terminada: $result"
done
