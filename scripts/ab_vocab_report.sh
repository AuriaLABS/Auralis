#!/usr/bin/env bash
# Markdown table of scripts/ab_vocab.sh runs: one row per variant and seed,
# sorted by test bits per character, plus each variant's mean over seeds.
#
# Usage: scripts/ab_vocab_report.sh [OUT_DIR]   (default runs/ab-vocab)
set -euo pipefail
ROOT=${1:-runs/ab-vocab}
rows=()
for dir in "$ROOT"/*/seed-*; do
  [[ -f "$dir/finished" ]] || continue
  variant=$(basename "$(dirname "$dir")")
  seed=${dir##*/seed-}
  last=$(ls "$dir"/segment-*.log | sort | tail -1)
  val=$(sed -n 's/^validation | loss=\([0-9.]*\).*stderr=\([0-9.]*\).*bits_per_char=\([0-9.]*\).*/\1 \2 \3/p' "$last")
  tst=$(sed -n 's/^test | loss=\([0-9.]*\).*stderr=\([0-9.]*\).*bits_per_char=\([0-9.]*\).*/\1 \2 \3/p' "$last")
  params=$(sed -n 's/^params=\([0-9]*\) .*/\1/p' "$last" | head -1)
  vocab=$(sed -n 's/^vocab=//p' "$dir/tokenizer.txt")
  cpt=$(sed -n 's/^chars_per_token=//p' "$dir/tokenizer.txt")
  steps=$(cat "$dir/total_steps")
  # Mean tokens/s over segments (each segment prints its own).
  tps=$(cat "$dir"/segment-*.log | sed -n 's/.*tok_per_s=\([0-9.]*\).*/\1/p' | awk '{s += $1; n++} END { if (n) printf "%.0f", s / n }')
  read -r vl vs vb <<< "$val"
  read -r tl ts tb <<< "$tst"
  # Standard error of the loss as bits per character (same scale factor).
  tbs=$(awk -v l="$tl" -v s="$ts" -v b="$tb" 'BEGIN { printf "%.4f", (l > 0 ? s * b / l : 0) }')
  rows+=("$tb|$variant|$seed|$vocab|$params|$cpt|$steps|$vb|$tb|$tbs|$tps|$(awk -v t="$tps" -v c="$cpt" 'BEGIN { printf "%.0f", t * c }')")
done
if (( ${#rows[@]} == 0 )); then
  echo "no hay variantes terminadas en $ROOT" >&2
  exit 1
fi
echo "| variante | semilla | vocabulario | parámetros | caracteres/token | pasos | validación (bits/carácter) | test (bits/carácter) | tok/s | caracteres/s |"
echo "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
printf '%s\n' "${rows[@]}" | sort -t'|' -k1,1g | while IFS='|' read -r _ variant seed vocab params cpt steps vb tb tbs tps cps; do
  echo "| $variant | $seed | $vocab | $params | $cpt | $steps | $vb | $tb ± $tbs | $tps | $cps |"
done
echo
echo "| variante | semillas | test medio (bits/carácter) | desviación entre semillas |"
echo "|---|---:|---:|---:|"
printf '%s\n' "${rows[@]}" | awk -F'|' '{ n[$2]++; s[$2] += $9; q[$2] += $9 * $9 }
  END { for (v in n) { m = s[v] / n[v]; sd = n[v] > 1 ? sqrt((q[v] - n[v] * m * m) / (n[v] - 1)) : 0;
        printf "%.4f\t| %s | %d | %.4f | %.4f |\n", m, v, n[v], m, sd } }' | sort -k1,1g | cut -f2-
