#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
detect=${DETECT_PYTHON:-python}
build() {
    local variant=$1 seed=$2
    [ -f "datasets/controlled/${variant}_${seed}/dataset.yaml" ] || "$detect" scripts/build_controlled_training.py --out "datasets/controlled/${variant}_${seed}" --variant "$variant" --seed 42
}
train() {
    local variant=$1 seed=$2
    [ -f "runs/controlled/${variant}_${seed}/weights/best.pt" ] || "$detect" scripts/controlled_training.py --data "datasets/controlled/${variant}_${seed}/dataset.yaml" --seed "$seed" --name "${variant}_${seed}"
}
for variant in clean clahe mixed; do
    for seed in 0 1 2; do
        build "$variant" "$seed"
        train "$variant" "$seed"
    done
done
build mixed42 0
for seed in 42 0 1; do
    train mixed42 "$seed"
done
