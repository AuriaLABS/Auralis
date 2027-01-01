#!/usr/bin/env bash
# C3 on one GPU (ROADMAP C3; decision of 31 December 2026: the long run on
# the RTX 3060 instead of C3 small): 24 x 1024, 16 heads, context 1 024, the
# 32k BPE over bytes, multilingual c2-multi (es 50.6 %, en, pt, ca, gl, fr,
# it and code), about 369 M parameters, one pass over train, resumable
# segments on the GPU.
#
# Usage: scripts/train_c3.sh [SEED] [OUT_DIR]   (default runs/c3)
#
# Needs data/c2-multi-32k.dataset (the shards of c2-multi):
#   python3 scripts/fetch_c2m_corpus.py --manifest-only --name c2-multi-32k \
#       --tokenizer bytebpe --bpe-merges 32000
# Batch 8 (16 384 tokens per step) and lr 1.5e-4. The first run (seed
# 333111, batch 2, lr 3e-4) reached its best loss around step 13 000 and then
# diverged: gradient norms up to 500, validation worse at 20 000 than at
# 10 000. Parameters and Adam take 5.9 GB; with recomputed activations batch 8
# fits in the 12 GB of an RTX 3060. One pass over c2-multi (~1 900 M tokens)
# is ~117 000 steps, about four weeks.
# Everything else is scripts/train_c2.sh (dry run, segments, resume).
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=${1:-333112}
OUT=${2:-runs/c3}
arch=$(mktemp)
printf 'auralis_architecture=5\nn_embd=1024\nn_head=16\nn_kv_head=16\nattention_window=0\nn_layer=24\nblock=1024\nn_ff=4096\nnormalization=layernorm\nposition=learned_absolute\n' > "$arch"
DATASET=${DATASET:-data/c2-multi-32k.dataset} ARCH=$arch CTX=1024 BATCH=${BATCH:-8} LR=${LR:-0.00015} \
  exec scripts/train_c2.sh "$SEED" "$OUT"
