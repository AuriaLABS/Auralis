#!/usr/bin/env bash
# Rebuilds the C1 Spanish corpus (ROADMAP C1) from public-domain Project
# Gutenberg ebooks mirrored by GITenberg, each at a pinned commit, and checks
# every extracted text against its sha256 in data/c1-sources.tsv.
#
# Usage: scripts/fetch_c1_corpus.sh [JOBS]   (default: 4 parallel fetches)
# Writes data/c1/<ebook>.txt (gitignored, ~79 MB); the dataset manifest
# data/c1-es.dataset lists them in ebook order. Verify with
#   auralis dataset verify data/c1-es.dataset
#
# Selection rule (applied when the table was built, re-checked here):
# Spanish-language ebooks (metadata language: es) whose author died in or
# before DEATH_CUTOFF, so the work is in the public domain in Spain and the EU
# (life + 80 years) as well as in the USA. Translations, anonymous
# collections and editions with English apparatus are excluded.
set -euo pipefail
JOBS=${1:-4}
DEATH_CUTOFF=1945
SOURCES=data/c1-sources.tsv
OUT=data/c1
mkdir -p "$OUT"

extract() { # EBOOK REPO COMMIT FILE SHA256
  local ebook=$1 repo=$2 commit=$3 file=$4 want=$5 d
  d=$(mktemp -d)
  git -C "$d" init -q
  git -C "$d" fetch -q --depth 1 "https://github.com/GITenberg/$repo" "$commit"
  git -C "$d" show "$commit:$file" > "$d/raw"
  if iconv -f UTF-8 -t UTF-8 "$d/raw" > /dev/null 2>&1; then
    cp "$d/raw" "$d/u"
  else
    iconv -f ISO-8859-1 -t UTF-8 "$d/raw" > "$d/u"
  fi
  tr -d '\r' < "$d/u" | sed '1s/^\xEF\xBB\xBF//' > "$d/t"
  local start end
  start=$(grep -n -m1 -E '^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG' "$d/t" | cut -d: -f1 || true)
  end=$(grep -n -m1 -E '^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG|^End of (the )?Project Gutenberg' "$d/t" | cut -d: -f1 || true)
  if [[ -z "$start" || -z "$end" ]]; then
    echo "ebook $ebook: Gutenberg markers not found" >&2
    rm -rf "$d"
    return 1
  fi
  # Body only, one paragraph per line, without production credits.
  sed -n "$((start + 1)),$((end - 1))p" "$d/t" \
    | awk 'BEGIN{p=""} /^[[:space:]]*$/{ if(p!=""){print p; p=""} next }
           { gsub(/^[ \t]+|[ \t]+$/,""); p = (p=="" ? $0 : p" "$0) }
           END{ if(p!="") print p }' \
    | grep -v -E '^(Produced by|E-text prepared by|This file was produced|Nota del Transcriptor|Transcriber)' \
    > "$OUT/$ebook.txt"
  rm -rf "$d"
  echo "$want  $OUT/$ebook.txt" | sha256sum -c --quiet - || { echo "ebook $ebook: sha256 mismatch" >&2; return 1; }
}
export -f extract
export OUT

grep -v '^#' "$SOURCES" | awk -F'\t' -v cutoff="$DEATH_CUTOFF" '
  $6 > cutoff { print "ebook " $1 " by " $5 " (d. " $6 ") is after the cutoff" > "/dev/stderr"; bad = 1 }
  END { exit bad }'
grep -v '^#' "$SOURCES" | awk -F'\t' '{ print $1, $2, $3, $4, $7 }' \
  | xargs -P "$JOBS" -L 1 bash -c 'extract "$@"' _
echo "c1 corpus: $(grep -vc '^#' "$SOURCES") ebooks, $(cat "$OUT"/*.txt | wc -c) bytes in $OUT"
