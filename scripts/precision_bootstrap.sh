#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
restore=${RESTORE_PYTHON:-python}
detect=${DETECT_PYTHON:-python}
weights=experiments/mobile_v4_feat/nafnet_mobile_M.pth
for set in rtts bdd100k; do
    source=datasets/$set/$([ "$set" = rtts ] && echo hazy || echo original)
    target=datasets/$set/restored_m16
    if [ ! -d "$target/labels" ]; then
        "$restore" scripts/restore_folder.py --weights "$weights" --precision fp16 --source "$source/images" --target "$target/images"
        cp -r "$source/labels" "$target/labels"
    fi
done
sed 's#datasets/rtts/restored_m#datasets/rtts/restored_m16#' options/local/rtts_restored_m.yaml > options/local/rtts_restored_m16.yaml
for subset in all rainy snowy night; do
    sed 's/\.jpg$/.png/' "datasets/bdd100k/original/$subset.txt" > "datasets/bdd100k/restored_m16/$subset.txt"
    sed 's#datasets/bdd100k/restored_m$#datasets/bdd100k/restored_m16#' "options/local/bdd_restored_m_$subset.yaml" > "options/local/bdd_restored_m16_$subset.yaml"
done
for detector in yolov8s yolo11s yolo26s; do
    out=results/yolo/fp16_bootstrap_${detector}_rtts.json
    [ -f "$out" ] || "$detect" scripts/rtts_bootstrap.py --weights "pretrained_models/$detector.pt" --treated options/local/rtts_restored_m16.yaml --out "$out"
    for subset in all rainy snowy night; do
        out=results/yolo/fp16_bootstrap_${detector}_$subset.json
        [ -f "$out" ] || "$detect" scripts/rtts_bootstrap.py --weights "pretrained_models/$detector.pt" --base "options/local/bdd_original_$subset.yaml" --treated "options/local/bdd_restored_m16_$subset.yaml" --out "$out"
    done
done
