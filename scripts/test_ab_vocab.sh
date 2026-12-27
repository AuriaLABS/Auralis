#!/usr/bin/env bash
# Regression tests for ab_vocab.sh. No Rust, network, GPU or corpus required.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
mkdir -p target/release data
touch data/c1-es.dataset data/c1-es-m8000.dataset
export PATH="$PWD/target/release:$PATH" AURALIS_DEVICE=cpu AURALIS_THREADS=1
# Two characters per token, 3 steps of 4096 tokens in segments of 2 and 1.
unset SEEDS SUMMARY_STEP
export CHARS=24576 SEG=2 EVAL_WINDOWS=8
printf '#!/usr/bin/env bash\nexit 0\n' > target/release/cargo
cat > target/release/auralis <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 == dataset ]] && exit 0
echo "Auralis train | tok=bpe vocab=8269 tokens=1000000 chars=2000000 steps=$2 batch=16 accum=1 effective_batch=16 seed=$4 lr=0.001 clip_enabled=true clip_threshold=1 split=0.960/0.020/0.020 bpe_merges=8000"
echo "experiment | seed=$4 dataset=2d9fea16d2cfd6ad train=960000 validation=20000 test=20000"
echo "architecture | schema=6 n_embd=384 n_head=6 n_kv_head=6 attention_window=0 n_layer=6 block=256 n_ff=1536 normalization=layernorm position=learned_absolute embeddings=tied fingerprint=abdf12214f312d11"
[[ $3 == */dry.bin ]] && exit 0
echo "$1 $2" >> calls
[[ " $* " == *" --embedding-lr-scale 0.1 "* ]] || exit 91
echo "optimizer | embedding_lr_scale=0.1 (tok_emb, experimental, no se guarda)"
if [[ $1 == train-fresh ]]; then
  start=0 seconds=2 speed=4096
else
  [[ ! -f interrupt ]] || exit 92
  start=2 seconds=4 speed=1024
fi
end=$((start + $2))
echo "params=13999999 optimizer=adam global_step=$start lr=0.001"
echo "validation | loss=2.2000 ppl=9.025 predictions=2048 windows=8 total_windows=70 stderr=0.0123 bits_per_char=1.5870"
if [[ " $* " == *" --skip-test "* ]]; then
  echo 'test | skipped (--skip-test)'
else
  echo 'test | loss=2.2181 ppl=9.190 predictions=2048 windows=8 total_windows=70 stderr=0.0156 bits_per_char=1.6000'
fi
echo checkpoint > "$3"
echo "global_step=$end" > "$3.manifest"
echo "run_summary | params=13999999 optimizer_steps=${SUMMARY_STEP:-$end} architecture_fingerprint=abdf12214f312d11 batch=16 accum=1 train_tokens=$(($2 * 4096)) train_seconds=$seconds.000000 tok_per_s=$speed.000"
STUB
chmod +x target/release/{cargo,auralis}
variant=m8000-tied+emblr01
out=runs/$variant/seed-1
run_ab() { bash "$repo/scripts/ab_vocab.sh" 1 runs "$variant" >stdout 2>stderr; }
reject() {
  : > calls
  if run_ab; then echo "Unexpected success: $1" >&2; exit 1; fi
  [[ $(<"$out/progress") == 2 && ! -e $out/finished ]] || exit 1
  [[ $(wc -l < "$out/curve.tsv") -eq 2 ]] || exit 1
}

# Stop after the first committed segment. All resume guards must run before train.
touch interrupt
reject interrupted
[[ $(<calls) == $'train-fresh 2\ntrain 1' ]]
grep -Fxq 'test | skipped (--skip-test)' "$out/segment-000002.log"
rm interrupt "$out/model.bin"
reject missing_checkpoint
[[ ! -s calls ]]
echo checkpoint > "$out/model.bin"
echo global_step=1 > "$out/model.bin.manifest"
reject stale_manifest
[[ ! -s calls ]]
printf 'global_step=2\nglobal_step=2\n' > "$out/model.bin.manifest"
reject duplicate_step
[[ ! -s calls ]]

# A successful process and a matching new manifest cannot override a bad summary.
echo global_step=2 > "$out/model.bin.manifest"
SUMMARY_STEP=1 reject wrong_optimizer_step
[[ $(<calls) == 'train 1' ]]
grep -q ' optimizer_steps=1 ' "$out/segment-000003.log"

# Restore the simulated step-2 checkpoint and finish normally.
echo global_step=2 > "$out/model.bin.manifest"
: > calls
run_ab || { cat stderr >&2; exit 1; }
[[ $(<calls) == 'train 1' && $(<"$out/progress") == 3 && -s $out/finished ]]
[[ $(wc -l < "$out/curve.tsv") -eq 3 ]]
grep -q '^test | loss=' "$out/segment-000003.log"
echo 'ab_vocab: OK'
report() { bash "$repo/scripts/ab_vocab_report.sh" runs "$@"; }
report > actual
grep -Fq '| 1.5870 | 1.6000 ± 0.0113 | 2048 | 4096 |' actual
grep -Fq "| $variant | 1 | 1.5870 | — | 1.6000 | — |" actual

# A complete holdout legitimately has no stderr. A missing result is different.
last=$out/segment-000003.log
cp "$last" valid
reject_report() {
  if report "$@" > actual 2> error; then echo "Unexpected report: $*" >&2; exit 1; fi
  [[ ! -s actual && -s error ]]
}
sed -E 's/ total_windows=70 stderr=[0-9.]+//g' valid > "$last"
report > actual
grep -Fq '| 1.5870 | 1.6000 | 2048 | 4096 |' actual
sed 's/loss=2.2181/loss=0.0000/;s/1.6000/0.0000/' valid > "$last"
report > actual
grep -Fq '| 1.5870 | 0.0000 | 2048 |' actual
for change in '/^test |/d' '/^validation |/d' '/^run_summary |/d' '/^run_summary |/p' \
              '/^optimizer |/d' 's/1.6000/NaN/' 's/1.5870/-1/' 's/4.000000/0.000000/' \
              's/optimizer_steps=3/optimizer_steps=2/' '/^experiment |/s/seed=1/seed=2/' \
              's/train_tokens=4096/train_tokens=4095/' 's/ stderr=0.0156//'; do
  sed "$change" valid > "$last"
  reject_report
done
cp valid "$last"
SEEDS=1,2 reject_report "$variant"
SEEDS=1,1 reject_report "$variant"
SEEDS=1 reject_report "$variant"

# Same seeds. The best TEST is intentionally worse on VALIDATION.
cp -R "$out" "runs/$variant/seed-2"
sed -i 's/seed=1/seed=2/g; s/1.5870/1.6070/g' runs/"$variant"/seed-2/segment-*.log
other=m8000-tied+scaled
cp -R "runs/$variant" "runs/$other"
sed -i '/^optimizer |/d; s/embeddings=tied/embeddings=tied output_scale=inv_sqrt_d/; s/1.6000/1.4000/; s/1.5870/1.7000/; s/1.6070/1.7000/' runs/"$other"/seed-*/segment-*.log
SEEDS=1,2 report "$other" "$variant" > actual
[[ $(tail -2 actual | head -1) == "| $variant | 2 | 1.5970 | 0.0141 | 1.6000 | 0.0000 |" ]]
[[ $(tail -1 actual) == "| $other | 2 | 1.7000 | 0.0000 | 1.4000 | 0.0000 |" ]]
SEEDS=1,2 reject_report "$other" "$other"

# One ingredient changes at a time, consistently across the second variant.
cp -R "runs/$other" original
for change in 's/2d9fea16d2cfd6ad/2d9fea16d2cfd6ae/' 's/chars=2000000/chars=4000000/' \
              's/ output_scale=inv_sqrt_d//' '/^validation |/s/ total_windows=70 stderr=0.0123//'; do
  cp -R original/. "runs/$other/"
  sed -i "$change" runs/"$other"/seed-*/segment-*.log
  SEEDS=1,2 reject_report "$variant" "$other"
done
# Exhaustive validation may use different numbers of windows per tokenizer.
sed -i '/^validation |/s/ total_windows=70 stderr=0.0123//; /^validation |/s/windows=8/windows=9/' runs/"$variant"/seed-*/segment-*.log
SEEDS=1,2 report "$variant" "$other" > actual
echo 'ab_vocab_report: OK'

# cargo test --test ab_vocab supplies the real CLI as an absolute path.
# Train a tiny default model, with the same log format as the C2 runner.
if (( $# )); then
  real=cli/m64-untied+zeroinit/seed-7
  mkdir -p "$real"
  awk 'BEGIN { for (i=0; i<500; i++) print "Texto de prueba para Auralis", i, i*i }' > corpus
  args=(1 "$real/model.bin" 7 1 1 --corpus corpus --eval-windows 2)
  "$1" train-fresh "${args[@]}" --output-init zero --skip-test > "$real/segment-000001.log"
  "$1" train "${args[@]}" > "$real/segment-000002.log"
  echo 2 > "$real/total_steps"
  echo 2 > "$real/progress"
  echo ok > "$real/finished"
  bash "$repo/scripts/ab_vocab_report.sh" cli > actual
  grep -Fq '| m64-untied+zeroinit | 7 |' actual
  echo 'ab_vocab CLI: OK'
fi
