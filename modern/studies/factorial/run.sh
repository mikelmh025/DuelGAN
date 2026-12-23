#!/usr/bin/env bash
# Run at the repository root. Each score gets its own evaluation process.
set -euo pipefail
out=${1:-runs/soft-factorial}
data=${2:-data}
for cell in 00 10 01 11; do
  for seed in 0 1 2; do
    dir="$out/$cell/seed-$seed"
    mkdir -p "$dir"
    args=(--dataset stl10 --arch deep32 --root "$data" --out "$dir"
          --methods soft-arc --seeds "$seed" --epochs 250 --ema-kimg 10 --count 5000)
    if [[ $cell = 1? ]]; then args+=(--limit); fi
    if [[ $cell = ?1 ]]; then args+=(--pairs); fi
    python -u -m modern.cifar "${args[@]}" --resume | tee -a "$dir/train.log"
    python -m modern.cifar "${args[@]}" --evaluate --diversity
    python -m modern.cifar "${args[@]}" --evaluate --diversity --use-ema
  done
done
python modern/studies/factorial/summary.py "$out"
