#!/usr/bin/env bash
# Rebuilds the Don Quijote corpora from the public-domain Gutenberg text
# (ebook #2000, mirror GITenberg/Don-Quijote_2000, pinned commit) and checks
# their sha256. data/quijote-i-x.txt is committed; the full novel (2 MB) is not.
#
# Usage: scripts/fetch_quijote.sh [OUT_DIR]   (default: data)
# Writes OUT_DIR/quijote-i-x.txt and OUT_DIR/quijote-completo.txt.
set -euo pipefail
OUT=${1:-data}
REPO=https://github.com/GITenberg/Don-Quijote_2000
COMMIT=7879f2c1653ec515d125f49b177c3ef7f596bc3f
SHA_I_X=c120ae01af8f3cd9eed759fd8f2d2981cccee3bc7d67afd0e1faef6a2d908d95
SHA_FULL=05d023b02025bbcb97fa653a6c9ae625e0680b7ec4166a733211d574702660bb

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git -C "$TMP" init -q src
git -C "$TMP/src" fetch -q --depth 1 "$REPO" "$COMMIT"
git -C "$TMP/src" show "$COMMIT:2000-8.txt" | iconv -f ISO-8859-1 -t UTF-8 | tr -d '\r' > "$TMP/q.txt"

# One paragraph per line: join wrapped lines, drop blank separators.
unwrap() {
  awk 'BEGIN{p=""} /^[[:space:]]*$/{ if(p!=""){print p; p=""} next }
       { gsub(/^[ \t]+|[ \t]+$/,""); p = (p=="" ? $0 : p" "$0) }
       END{ if(p!="") print p }'
}

START=$(grep -n '^Capítulo primero\. Que trata de la condición' "$TMP/q.txt" | cut -d: -f1)
CH11=$(grep -n '^Capítulo XI\. De lo que le sucedió a don Quijote con unos cabreros' "$TMP/q.txt" | cut -d: -f1)
END=$(grep -n '\*\*\* END OF THIS PROJECT GUTENBERG EBOOK' "$TMP/q.txt" | cut -d: -f1)

mkdir -p "$OUT"
sed -n "${START},$((CH11 - 1))p" "$TMP/q.txt" | unwrap > "$OUT/quijote-i-x.txt"
sed -n "${START},$((END - 1))p" "$TMP/q.txt" | unwrap \
  | grep -v "^End of Project Gutenberg" > "$OUT/quijote-completo.txt"

echo "$SHA_I_X  $OUT/quijote-i-x.txt" | sha256sum -c -
echo "$SHA_FULL  $OUT/quijote-completo.txt" | sha256sum -c -
