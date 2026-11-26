#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
detect=${DETECT_PYTHON:-python}
source_data=/home/pc/claude/Study_I_handoff_v3/Study_I_main/data/converted/bdd100k_study2
mkdir -p datasets/controlled runs/controlled
for variant in clean clahe mixed; do
    for seed in 0 1 2; do
        out=datasets/controlled/${variant}_${seed}
        if [ ! -f "$out/dataset.yaml" ]; then
            "$detect" scripts/build_controlled_training.py --images "$source_data/images/train" --labels "$source_data/labels/train" --enhanced datasets/bdd100k/clahe_train --out "$out" --variant "$variant" --seed "$seed"
        fi
        if [ ! -f "runs/controlled/${variant}_${seed}/summary.json" ]; then
            "$detect" scripts/controlled_training.py --data "$out/dataset.yaml" --seed "$seed" --name "${variant}_${seed}"
        fi
    done
done
