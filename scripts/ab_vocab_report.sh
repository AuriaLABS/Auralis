#!/usr/bin/env bash
# Descriptive report by default. For a paired comparison, request the same
# seeds for every variant: SEEDS=1,2 scripts/ab_vocab_report.sh DIR VARIANT...
set -euo pipefail
export LC_ALL=C
ROOT=${1:-runs/ab-vocab}
if (( $# )); then shift; fi
parser=$(dirname "$0")/ab_vocab_run.awk
die() { echo "$*" >&2; exit 1; }

variants=("$@")
if (( ! ${#variants[@]} )); then
  for path in "$ROOT"/*/; do
    [[ -d $path ]] && variants+=("$(basename "$path")")
  done
fi
if [[ -n ${SEEDS:-} ]]; then
  [[ $SEEDS =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))+$ ]] || die 'SEEDS requiere al menos dos semillas distintas'
  IFS=, read -ra seeds <<< "$SEEDS"
  [[ $(printf '%s\n' "${seeds[@]}" | sort -u | wc -l) -eq ${#seeds[@]} ]] || die 'semilla repetida'
fi

rows=()
for variant in "${variants[@]}"; do
  [[ $variant =~ ^m([0-9]+)-(untied(\+zeroinit)?|tied(\+scaled)?|(un)?tied\+emblr01)$ ]] || die "variante inválida: $variant"
  merges=${BASH_REMATCH[1]}
  if [[ -z ${SEEDS:-} ]]; then
    seeds=()
    for path in "$ROOT/$variant"/seed-*; do
      [[ -f "$path/finished" ]] && seeds+=("${path##*/seed-}")
    done
  fi
  for seed in "${seeds[@]}"; do
    [[ $seed =~ ^(0|[1-9][0-9]*)$ ]] || die "semilla inválida: $seed"
    dir=$ROOT/$variant/seed-$seed
    [[ -s "$dir/finished" ]] || die "$dir: ejecución sin terminar"
    total=$(<"$dir/total_steps")
    [[ $total =~ ^[1-9][0-9]*$ && $(<"$dir/progress") == "$total" ]] || die "$dir: progreso incoherente"
    row=$(awk -v seed="$seed" -v total="$total" -v variant="$variant" -v merges="$merges" \
      -f "$parser" "$dir"/segment-*.log)
    rows+=("$row")
  done
done
(( ${#rows[@]} )) || die "no hay variantes terminadas en $ROOT"

# Validate all the rows before emitting any Markdown. Across tokenizers
# the requested character budget can vary by half of one step (rounding).
summary=$(printf '%s\n' "${rows[@]}" | awk -F'|' -v paired="${SEEDS:-}" '
  function reject(msg) { print $1 "/" $2 ": " msg > "/dev/stderr"; exit 1 }
  function sd(n, m2) { return n > 1 ? sprintf("%.4f", sqrt(m2 / (n - 1))) : "—" }
  {
    v = $1
    if (seen[v,$2]++) reject("semilla duplicada")
    signature = $3 FS $4 FS $6 FS $12 FS $13 FS $14 FS $15 FS $16
    if (n[v] && signature != config[v]) reject("configuración distinta entre semillas")
    config[v] = signature
    if (paired != "") {
      key = $12 FS $13 FS $14 FS $15
      if (NR > 1 && key != common) reject("datos, split, LR o ventanas incompatibles")
      common = key
      if (NR == 1 || $17 - $18/2 > low) low = $17 - $18/2
      if (NR == 1 || $17 + $18/2 < high) high = $17 + $18/2
      if (low >= high) reject("presupuestos de caracteres incompatibles")
    }
    # Welford sample variance across seeds, independent of window stderr.
    n[v]++
    dv = $7 - val[v]; val[v] += dv/n[v]; mv[v] += dv*($7-val[v])
    dt = $8 - test[v]; test[v] += dt/n[v]; mt[v] += dt*($8-test[v])
  }
  END {
    for (v in n)
      printf "| %s | %d | %.4f | %s | %.4f | %s |\n", v,n[v],val[v],sd(n[v],mv[v]),test[v],sd(n[v],mt[v])
  }' | sort -t'|' -k2,2)

echo "| variante | semilla | vocabulario | parámetros | caracteres/token | pasos | validación (bits/carácter) | test (bits/carácter) | tok/s | caracteres/s |"
echo "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
printf '%s\n' "${rows[@]}" | sort -t'|' -k1,1 -k2,2n |
  awk -F'|' '{printf "| %s | %s | %s | %s | %s | %s | %s | %s%s | %s | %s |\n",$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11}'
echo
if [[ -n ${SEEDS:-} ]]; then
  echo "Semillas comunes: $SEEDS. Orden por validación, menor es mejor. Test descriptivo."
else
  echo "Resumen descriptivo sin clasificación. Con una semilla no se estima la desviación (—)."
fi
echo
echo "| variante | semillas | validación media (bits/carácter) | desv. validación | test medio (bits/carácter) | desv. test |"
echo "|---|---:|---:|---:|---:|---:|"
if [[ -n ${SEEDS:-} ]]; then
  sort -t'|' -k4,4n -k2,2 <<< "$summary"
else
  echo "$summary"
fi
