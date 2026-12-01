#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
detect=${DETECT_PYTHON:-python}
for seed in 0 1 2; do
    [ -f "runs/controlled/mixed_${seed}/weights/best.pt" ] || "$detect" scripts/controlled_training.py --data "datasets/controlled/mixed_0/dataset.yaml" --seed "$seed" --name "mixed_${seed}"
done
