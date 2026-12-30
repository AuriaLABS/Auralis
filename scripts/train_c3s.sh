#!/usr/bin/env bash
# C3 small (ROADMAP C3, first step on one GPU): 24 x 768, 12 heads, context
# 1 024, the 32k BPE over bytes on c2-multi (7 languages), about 220 M
# parameters, 1 000 M training tokens, resumable segments on the GPU.
#
# Usage: scripts/train_c3s.sh [SEED] [OUT_DIR]   (default runs/c3s)
#
# Needs data/c2-multi-32k.dataset:
#   python3 scripts/fetch_c2m_corpus.py --manifest-only --name c2-multi-32k \
#       --tokenizer bytebpe --bpe-merges 32000
# Measured on an RTX 3060 (docs/gpu.md): batch 2 recomputes activations in
# 4.1 GB and runs at ~1 150 tok/s, so 1 000 M tokens take about ten days.
# Everything else is scripts/train_c2.sh (dry run, segments, resume).
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=${1:-332211}
OUT=${2:-runs/c3s}
arch=$(mktemp)
printf 'auralis_architecture=5\nn_embd=768\nn_head=12\nn_kv_head=12\nattention_window=0\nn_layer=24\nblock=1024\nn_ff=3072\nnormalization=layernorm\nposition=learned_absolute\n' > "$arch"
DATASET=${DATASET:-data/c2-multi-32k.dataset} ARCH=$arch CTX=1024 BATCH=${BATCH:-2} LR=${LR:-0.0003} \
  TOKENS=${TOKENS:-1000000000} exec scripts/train_c2.sh "$SEED" "$OUT"
