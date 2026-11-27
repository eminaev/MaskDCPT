import argparse
import json
import os
from pathlib import Path

from ultralytics import YOLO

DETECTIONS = {
    "bdd100k": "bdd100k_study2/bdd100k_study2.yaml",
    "rtts": "rtts/rtts.yaml",
    "dawn": "dawn_split/dawn_split.yaml",
    "acdc": "acdc/acdc.yaml",
    "coco_road8": "road_subsets/coco_road8/coco_road8.yaml",
}


def prepared(config, cache):
    folder = os.path.dirname(config)
    target = os.path.join(cache, os.path.basename(folder) + ".yaml")
    text = Path(config).read_text(encoding="utf-8-sig").replace("\r", "")
    lines = [line for line in text.split("\n") if line.strip() and not line.startswith("path:")]
    Path(target).write_text("\n".join([f"path: {folder}"] + lines) + "\n")
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/home/pc/claude/Study_I_handoff_v3/Study_I_main/data/converted")
    parser.add_argument("--runs", default="runs/controlled")
    parser.add_argument("--out", default="results/controlled")
    parser.add_argument("--cache", default="options/local/controlled")
    parser.add_argument("--splits", default="bdd100k,rtts,dawn,acdc,coco_road8")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)
    for name in sorted(os.listdir(args.runs)):
        weights, target = os.path.join(args.runs, name, "weights/best.pt"), os.path.join(args.out, f"{name}.json")
        if not os.path.exists(weights) or os.path.exists(target):
            continue
        model = YOLO(weights)
        measured = {}
        for dataset in args.splits.split(","):
            config = prepared(os.path.join(args.data, DETECTIONS[dataset]), args.cache)
            result = model.val(data=config, split="val" if dataset != "dawn" else "test", plots=False, verbose=False)
            measured[dataset] = {"map50": float(result.box.map50), "map": float(result.box.map), "precision": float(result.box.mp), "recall": float(result.box.mr)}
            print(name, dataset, round(measured[dataset]["map50"], 4), flush=True)
        json.dump(measured, open(target, "w"), indent=1)


if __name__ == "__main__":
    main()
