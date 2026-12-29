#!/usr/bin/env bash
# C2 evaluation report (ROADMAP C2, docs/c2-evaluacion.md) from a run of
# scripts/train_c2.sh, as Markdown on stdout. It also works on a run that is
# still training: it copies the last finished checkpoint to
# RUN/eval/step-N/ and evaluates the copy, so the training is never touched.
#
# Usage: scripts/c2_report.sh [RUN] [BIN] > docs/c2-evidence.md
#   RUN  default runs/c2/seed-659918
#   BIN  auralis binary (default: build target/release/auralis, CPU only;
#        the binary copied into RUN is older and lacks ngram-baseline)
# Environment: DATASET (default data/c2-es.dataset)
#
# Bar: the final test loss below the test loss of the interpolated 5-gram
# (auralis ngram-baseline, fitted like the C1 trigram on a prefix of train,
# on the same tokens). eval-es-v1 and fixed samples are reported next to it.
# Each result is computed once and kept under RUN/eval/: running it again
# only evaluates checkpoints that are new.
set -euo pipefail
RUN=${1:-runs/c2/seed-659918}
BIN=${2:-}
DATASET=${DATASET:-data/c2-es.dataset}
EXE=""
[[ -f target/release/auralis.exe || "${OS:-}" == Windows_NT ]] && EXE=.exe
if [[ -z "$BIN" ]]; then
  cargo build --release --quiet >&2
  BIN=target/release/auralis$EXE
fi
log() { echo "c2_report | $*" >&2; }

[[ -s "$RUN/total_steps" && -s "$RUN/progress" ]] || {
  echo "$RUN: no hay ningún tramo terminado de scripts/train_c2.sh" >&2; exit 1; }
TOTAL=$(cat "$RUN/total_steps")
DONE=$(cat "$RUN/progress")
[[ $TOTAL =~ ^[1-9][0-9]*$ && $DONE =~ ^[1-9][0-9]*$ ]] || { echo "$RUN: progreso inválido" >&2; exit 1; }
CKPT=$RUN/model.bin
SNAP=$RUN/eval/step-$(printf '%06d' "$DONE")

# A copy of the checkpoint of step DONE. The training writes model.bin in
# place at the end of each segment and only then updates progress: the copy
# is kept only if the file did not change while it was copied and its
# manifest says step DONE.
snapshot() {
  local tmp=$SNAP.tmp before after
  rm -rf "$tmp"
  mkdir -p "$tmp"
  before=$(stat -c '%s %Y' "$CKPT")
  cp "$CKPT" "$tmp/model.bin"
  for side in manifest architecture scheduler; do
    [[ -f "$CKPT.$side" ]] && cp "$CKPT.$side" "$tmp/model.bin.$side"
  done
  after=$(stat -c '%s %Y' "$CKPT")
  if [[ "$before" != "$after" || "$(cat "$RUN/progress")" != "$DONE" ]] ||
     ! grep -qx "global_step=$DONE" "$tmp/model.bin.manifest"; then
    rm -rf "$tmp"
    echo "c2_report | el checkpoint cambió mientras se copiaba (acaba de terminar un tramo): vuelve a ejecutarlo" >&2
    exit 1
  fi
  mv "$tmp" "$SNAP"
}
if [[ ! -d "$SNAP" ]]; then
  log "copia del checkpoint del paso $DONE en $SNAP"
  snapshot
fi

# Runs "$@" into FILE once; a failed run leaves no FILE.
once() {
  local file=$1; shift
  [[ -s "$file" ]] && return 0
  if ! "$@" > "$file.tmp" 2>&1; then
    echo "c2_report | falló: $*; últimas líneas:" >&2
    tail -15 "$file.tmp" >&2
    exit 1
  fi
  mv "$file.tmp" "$file"
}

NG=$RUN/eval/ngram5.log
if [[ ! -s "$NG" ]]; then
  log "5-grama interpolado: una vez por ejecución, unos minutos y unos 5 GB de RAM"
fi
once "$NG" "$BIN" ngram-baseline "$SNAP/model.bin" --dataset "$DATASET" --order 5 --tokens-cache "$CKPT.tokens"
[[ -s "$SNAP/eval-es.log" ]] || log "eval-es-v1 del paso $DONE (CPU, unos minutos)"
once "$SNAP/eval-es.log" "$BIN" eval-es "$SNAP/model.bin"
PROMPTS=(
  "Galicia es una comunidad autónoma"
  "El sistema solar está formado por"
  "Para preparar una buena tortilla de patatas,"
  "Ayer por la tarde, María fue al mercado y"
  "La fotosíntesis es el proceso"
  "En el siglo XIX, la ciudad"
)
sample_args=()
for p in "${PROMPTS[@]}"; do sample_args+=(--prompt "$p"); done
once "$SNAP/samples.txt" "$BIN" sample "$SNAP/model.bin" --seed 0 --tokens 120 --temperature 0.7 --temperature 1.0 "${sample_args[@]}"

ng() { sed -n "s/^ngram_n | order=5 fit_tokens=.* $1=\([^ ]*\).*/\1/p" "$NG"; }
n5_val=$(ng n5_validation_loss); n5_test=$(ng n5_test_loss)
n3_test=$(ng n3_test_loss)
fit=$(sed -n 's/^ngram_n | vocab=\([0-9]*\) train_tokens=\([0-9]*\) fit_tokens=\([0-9]*\).*/\3 tokens de train (de \2; vocabulario de \1)/p' "$NG")
n5_bpc=$(sed -n 's/^ngram_n | order=5 validation_bits_per_char=\([^ ]*\) test_bits_per_char=\([^ ]*\).*/\1 \2/p' "$NG")
[[ -n "$n5_test" && -n "$n5_bpc" ]] || { echo "$NG: no encuentro la línea del 5-grama" >&2; exit 1; }
dataset=$(sed -n 's/^dataset | id=\([^ ]*\).*/\1/p' "$NG")
params=$(sed -n 's/^parameters=//p' "$RUN/plan.txt" 2>/dev/null || true)

pct() { awk -v a="$1" -v s="$2" 'BEGIN { x = sprintf("%.1f %% ± %.1f", 100 * a, 100 * s); gsub(/\./, ",", x); print x }'; }
eval_row() {
  local f=$1 row="" t a s
  for t in concordancia hilo preguntas total; do
    a=$(sed -n "s/^eval_es | task=$t .* accuracy=\([^ ]*\) stderr=\([^ ]*\).*/\1 \2/p" "$f")
    if [[ -n "$a" ]]; then row+=" $(pct $a) |"; else row+=" — |"; fi
  done
  echo "$row"
}

echo "# C2 — evaluación (generada por \`scripts/c2_report.sh\`)"
echo
echo "- Ejecución: \`${RUN}\`, paso $DONE de $TOTAL$( (( DONE < TOTAL )) && echo ' (**en curso**)')."
echo "- Dataset: \`$dataset\`${params:+; modelo de $(awk -v p="$params" 'BEGIN { x = sprintf("%.1f M", p / 1e6); sub(/\./, ",", x); print x }') parámetros}."
echo "- 5-grama interpolado (Jelinek-Mercer, pesos elegidos en validación), ajustado sobre $fit: validación $n5_val, test **$n5_test** (bits por carácter: ${n5_bpc% *} y ${n5_bpc#* }). Trigrama con el mismo ajuste: test $n3_test."
echo "- Listón ([ROADMAP](../ROADMAP.md)): pérdida de test final por debajo de la del 5-grama. C2 se entrena solo en español (decisión del 29 de diciembre de 2026), así que es la única lengua con peso propio."
echo
final_log=$RUN/segment-$(printf '%06d' "$TOTAL").log
if (( DONE >= TOTAL )) && grep -q '^test | loss=' "$final_log"; then
  tl=$(sed -n 's/^test | loss=\([^ ]*\).*/\1/p' "$final_log")
  tse=$(sed -n 's/^test | .* stderr=\([^ ]*\).*/\1/p' "$final_log")
  tbpc=$(sed -n 's/^test | .* bits_per_char=\([^ ]*\).*/\1/p' "$final_log")
  tri_run=$(sed -n 's/^ngram_baseline | .* trigram_test_loss=\([^ ]*\).*/\1/p' "$final_log")
  verdict=$(awk -v t="$tl" -v b="$n5_test" 'BEGIN { print (t < b) ? "cumple" : "no cumple" }')
  echo "| | pérdida de test | bits por carácter |"
  echo "|---|---:|---:|"
  echo "| C2 | $tl${tse:+ ± $tse} | $tbpc |"
  echo "| 5-grama | $n5_test | ${n5_bpc#* } |"
  echo
  echo "- **Veredicto: $verdict** (test − 5-grama = $(awk -v a="$tl" -v b="$n5_test" 'BEGIN { printf "%+.4f", a - b }'))."
  if [[ -n "$tri_run" ]]; then
    echo "- Comprobación: el trigrama del último tramo del entrenamiento da $tri_run, y el de \`ngram-baseline\`, $n3_test; tienen que coincidir."
  fi
else
  echo "**El test se lee solo en el último tramo**: hasta entonces, el listón queda pendiente y se sigue la validación."
fi
echo

echo "## Curva de validación"
echo
echo "| pasos | pérdida | bits por carácter | tok/s |"
echo "|---:|---:|---:|---:|"
tail -n +2 "$RUN/curve.tsv" | awk -F'\t' '{ printf "| %s | %s | %s | %.0f |\n", $1, $2, $3, $4 }'
echo

echo "## eval-es-v1 ([docs/eval-es.md](eval-es.md))"
echo
echo "Opción múltiple con cuatro candidatos: el azar es el 25 %."
echo
echo "| modelo | concordancia | hilo | preguntas | total |"
echo "|---|---:|---:|---:|---:|"
echo "| C1 (referencia) | 38,5 % ± 3,4 | 26,0 % ± 3,1 | 19,0 % ± 2,8 | 27,8 % ± 1,8 |"
echo "| \`m4000-untied\` (referencia) | 58,5 % ± 3,5 | 25,5 % ± 3,1 | 16,5 % ± 2,6 | 33,5 % ± 1,9 |"
for f in "$RUN"/eval/step-*/eval-es.log; do
  [[ -s "$f" ]] || continue
  grep -q '^eval_es | suite=.* official=true' "$f" || { log "$f: no es la suite oficial; se omite"; continue; }
  step=$(basename "$(dirname "$f")"); step=$((10#${step#step-}))
  echo "| C2, paso $step |$(eval_row "$f")"
done
echo

echo "## Muestras (paso $DONE, reproducibles con \`auralis sample\`)"
echo
echo "Para valorarlas a mano con la rúbrica de [docs/c2-evaluacion.md](c2-evaluacion.md#rúbrica-de-coherencia)."
echo
echo '```'
sed "s|ckpt=$RUN/|ckpt=|" "$SNAP/samples.txt"
echo '```'
echo
echo "Plataforma: $(uname -sm); binario \`$BIN\`."
