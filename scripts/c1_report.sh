#!/usr/bin/env bash
# Builds the C1 evidence report (ROADMAP C1) from the runs of
# scripts/train_c1.sh, as Markdown on stdout.
#
# Usage: scripts/c1_report.sh [RUNS_DIR] [BIN] > docs/c1-evidence.md
#   RUNS_DIR  default runs/c1 (one seed-N/ folder per seed)
#   BIN       auralis binary for the samples (default: the x86-64-v3 build if
#             present, else target/release/auralis)
# Environment: TOTAL (default 49000) marks which seeds finished.
#
# Bar: every finished seed's final test loss <= trigram test loss - 0.25.
# Validation is reported next to it; checkpoints are never chosen on test.
set -euo pipefail
RUNS=${1:-runs/c1}
BIN=${2:-}
TOTAL=${TOTAL:-49000}
MARGIN=0.25
if [[ -z "$BIN" ]]; then
  BIN=target/release/auralis
  [[ -x target/x86-64-v3/release/auralis || -x target/x86-64-v3/release/auralis.exe ]] && BIN=target/x86-64-v3/release/auralis
fi

seeds=()
for d in "$RUNS"/seed-*/; do
  [[ -f "$d/curve.tsv" ]] && seeds+=("$(basename "$d")")
done
[[ ${#seeds[@]} -gt 0 ]] || { echo "no runs under $RUNS" >&2; exit 1; }

last_log() { ls "$RUNS/$1"/segment-*.log | tail -1; }
field() { sed -n "s/.*[ |]$2=\([^ ]*\).*/\1/p" "$1" | tail -1; }

first=${seeds[0]}
base_log=$(last_log "$first")
# The baseline is printed only by segments that read test (the last one of a
# run); take it from any log that has it.
baseline=$(cat "$RUNS"/seed-*/segment-*.log | grep '^ngram_baseline | unigram' | tail -1 || true)
[[ -n "$baseline" ]] || { echo "no ngram_baseline line yet under $RUNS" >&2; exit 1; }
tri_val=$(sed -n 's/.*trigram_validation_loss=\([^ ]*\).*/\1/p' <<< "$baseline")
tri_test=$(sed -n 's/.*trigram_test_loss=\([^ ]*\).*/\1/p' <<< "$baseline")
bar=$(awk -v t="$tri_test" -v m="$MARGIN" 'BEGIN { printf "%.4f", t - m }')
dataset=$(sed -n 's/^dataset | \(verified=true \)\{0,1\}id=\([^ ]*\).*/\2/p' "$base_log" | tail -1)
params=$(field "$base_log" params)

echo "# C1 — evidencia (generada por \`scripts/c1_report.sh\`)"
echo
echo "- Dataset: \`$dataset\`; modelo de \`examples/architecture-c1-reference.cfg\` ($params parámetros)."
echo "- Baseline (trigrama interpolado, splits completos): validación $tri_val, test $tri_test."
echo "- Listón: test ≤ **$bar** (trigrama − $MARGIN) en cada semilla terminada."
echo "- Evaluación del modelo: \`--eval-windows\` con su error estándar (±). Las semillas en GPU usan la numérica tolerante declarada en \`docs/gpu.md\`; la evaluación es siempre en CPU."
echo
echo "| semilla | dispositivo | pasos | validación | test | test − trigrama | tok/s medio | checkpoint (sha256) | estado |"
echo "|---|---|---:|---:|---:|---:|---:|---|---|"
finished_tests=()
finished_vals=()
pass=true
for s in "${seeds[@]}"; do
  row=$(tail -1 "$RUNS/$s/curve.tsv")
  steps=$(cut -f1 <<< "$row")
  val=$(cut -f2 <<< "$row"); vse=$(cut -f3 <<< "$row")
  tst=$(cut -f4 <<< "$row"); tse=$(cut -f5 <<< "$row")
  tps=$(awk -F'\t' 'NR > 1 { s += $6; n++ } END { if (n) printf "%.0f", s / n }' "$RUNS/$s/curve.tsv")
  sum=$(sha256sum "$RUNS/$s/c1.bin" | cut -c1-16)
  gpu=$(cat "$RUNS/$s"/segment-*.log | sed -n 's/^device | gpu name="\([^"]*\)".*/\1/p' | tail -1)
  if [[ -n "$gpu" ]]; then device="GPU, $gpu (tolerante)"; else device="CPU (exacto)"; fi
  if [[ -n "$tst" ]]; then
    delta=$(awk -v a="$tst" -v b="$tri_test" 'BEGIN { printf "%+.4f", a - b }')
    test_cell="$tst ± $tse"
  else
    delta="—"
    test_cell="— (se lee al final)"
  fi
  if [[ "$steps" -ge "$TOTAL" ]]; then
    state=$(awk -v t="$tst" -v b="$bar" 'BEGIN { print (t <= b) ? "cumple" : "no cumple" }')
    [[ "$state" == "cumple" ]] || pass=false
    finished_tests+=("$tst"); finished_vals+=("$val")
  else
    state="en curso"
  fi
  echo "| ${s#seed-} | $device | $steps | $val ± $vse | $test_cell | $delta | $tps | \`$sum\` | $state |"
done
echo

stats() { printf '%s\n' "$@" | awk '{ x[NR] = $1; s += $1 } END {
  m = s / NR; v = 0; for (i = 1; i <= NR; i++) v += (x[i] - m) ^ 2
  if (NR > 1) printf "%.4f ± %.4f (desviación entre %d semillas)", m, sqrt(v / (NR - 1)), NR
  else printf "%.4f (una semilla)", m }'; }
n=${#finished_tests[@]}
if (( n == 0 )); then
  echo "**Ninguna semilla ha terminado todavía.**"
else
  echo "- Test final: $(stats "${finished_tests[@]}")."
  echo "- Validación final: $(stats "${finished_vals[@]}")."
  if (( n < 3 )); then
    echo "- **Pendiente:** C1 pide al menos tres semillas; hay $n terminada(s)."
  elif $pass; then
    echo "- **Veredicto: cumple** el listón en las $n semillas."
  else
    echo "- **Veredicto: no cumple** el listón en todas las semillas."
  fi
fi
echo

echo "## Curva de validación"
echo
header="| pasos |"; sep="|---:|"
for s in "${seeds[@]}"; do header+=" ${s#seed-} |"; sep+="---:|"; done
echo "$header"; echo "$sep"
cut -f1 "$RUNS/$first/curve.tsv" | tail -n +2 | while read -r step; do
  line="| $step |"
  for s in "${seeds[@]}"; do
    v=$(awk -F'\t' -v st="$step" '$1 == st { print $2 }' "$RUNS/$s/curve.tsv")
    line+=" ${v:-} |"
  done
  echo "$line"
done
echo

echo "## Muestras (semilla ${first#seed-}, reproducibles con \`auralis sample\`)"
echo
echo '```'
"$BIN" sample "$RUNS/$first/c1.bin" --seed 0 --tokens 80 --temperature 0.7 --temperature 1.0 | sed "s|ckpt=$RUNS/|ckpt=|"
echo '```'
echo
echo "Plataforma: $(uname -sm); binario \`$BIN\`."
