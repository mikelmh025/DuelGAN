#!/usr/bin/env bash
# From the repo root, start one worker per device with a shared output path.
set -euo pipefail
root=${1:?Provide the STL-10 dataset root}
out=${2:?Provide the output directory}
python=${PYTHON:-python}

run() (
    local method=$1 seed=$2
    local dir="$out/seed-$seed/$method"
    mkdir -p "$dir"
    exec 9>"$dir/worker.lock"
    flock -n 9 || exit 0
    if [[ -f "$dir/DONE" ]]; then exit 0; fi
    if [[ -n "${MIN_FREE_MIB:-}" ]]; then
        until (( $(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:?}" --query-gpu=memory.free --format=csv,noheader,nounits) >= MIN_FREE_MIB )); do
            sleep 30
        done
    fi
    echo "$(date -u) start $dir"
    args=(--root "$root" --out "$dir" --dataset stl10 --arch deep32 --epochs 250
          --count 5000 --ema-kimg 10 --methods "$method" --seeds "$seed")
    "$python" -u -m modern.cifar "${args[@]}" --resume >>"$dir/train.log" 2>&1
    "$python" -u -m modern.cifar "${args[@]}" --evaluate >>"$dir/eval.log" 2>&1
    "$python" -u -m modern.cifar "${args[@]}" --evaluate --use-ema >>"$dir/eval.log" 2>&1
    for scores in scores.csv scores.ema.csv; do
        test "$(wc -l < "$dir/$scores")" -eq 2
    done
    touch "$dir/DONE"
    echo "$(date -u) complete $dir"
)

for method in hinge lsgan rsgan ragan ralsgan wgan-gp; do
    for seed in 0 1 2; do run "$method" "$seed"; done
done
