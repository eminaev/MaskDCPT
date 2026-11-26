import argparse
import json
import shutil
import os
import random
from pathlib import Path

import cv2

from enhance import OPERATORS

NAMES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light"]


def pairs(images, labels):
    names = sorted(name for name in os.listdir(images) if name.endswith(".jpg"))
    found = [(name, os.path.splitext(name)[0] + ".txt") for name in names]
    return [(os.path.join(images, name), os.path.join(labels, tag)) for name, tag in found if os.path.exists(os.path.join(labels, tag))]


def chosen(variant, chooser):
    return variant == "clean" or (variant == "mixed" and chooser.random() < 0.5)


def link(source, folder, name):
    if not os.path.exists(os.path.join(folder, name)):
        os.link(source, os.path.join(folder, name))


def picture(source, target):
    cv2.imwrite(target, OPERATORS["clahe"](cv2.imread(source, cv2.IMREAD_COLOR)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="/home/pc/claude/Study_I_handoff_v3/Study_I_main/data/converted/bdd100k_study2/images/train")
    parser.add_argument("--labels", default="/home/pc/claude/Study_I_handoff_v3/Study_I_main/data/converted/bdd100k_study2/labels/train")
    parser.add_argument("--enhanced", default="datasets/bdd100k/clahe/images")
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", choices=["clean", "clahe", "mixed"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    chooser = random.Random(args.seed)
    images, tags = os.path.join(args.out, "images/train"), os.path.join(args.out, "labels/train")
    for folder in [images, tags]:
        os.makedirs(folder, exist_ok=True)
    for source, label in pairs(args.images, args.labels):
        stem = os.path.splitext(os.path.basename(source))[0]
        target = os.path.join(images, os.path.basename(source)) if chosen(args.variant, chooser) else os.path.join(images, stem + ".png")
        if not os.path.exists(target):
            shutil.copy2(source, target) if target.endswith(".jpg") else picture(os.path.join(args.enhanced, stem + ".png"), target)
        link(label, tags, os.path.basename(label))
    Path(os.path.join(args.out, "dataset.yaml")).write_text("\n".join([
        f"path: {os.path.abspath(args.out)}",
        "train: images/train",
        "val: images/train",
        "names:",
        *[f"  {index}: {label}" for index, label in enumerate(NAMES)],
    ]) + "\n")


if __name__ == "__main__":
    main()
