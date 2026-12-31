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
# Measured on an RTX 3060 (docs/gpu.md): batch 2 at context 1 024 runs at
# ~800 tok/s in 6.6 GB with recomputed activations: one pass over c2-multi
# (~1 800 M tokens) takes about four weeks.
# Everything else is scripts/train_c2.sh (dry run, segments, resume).
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=${1:-333111}
OUT=${2:-runs/c3}
arch=$(mktemp)
printf 'auralis_architecture=5\nn_embd=1024\nn_head=16\nn_kv_head=16\nattention_window=0\nn_layer=24\nblock=1024\nn_ff=4096\nnormalization=layernorm\nposition=learned_absolute\n' > "$arch"
DATASET=${DATASET:-data/c2-multi-32k.dataset} ARCH=$arch CTX=1024 BATCH=${BATCH:-2} LR=${LR:-0.0003} \
  exec scripts/train_c2.sh "$SEED" "$OUT"
