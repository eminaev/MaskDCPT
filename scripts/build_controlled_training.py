import argparse
import os
import random
import shutil
from pathlib import Path

import cv2

from enhance import OPERATORS

NAMES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light"]


def pictures(folder):
    return sorted(name for name in os.listdir(folder) if name.endswith(".jpg"))


def touching(source, target):
    if not os.path.exists(target):
        os.link(source, target)


def copy(source, target):
    if not os.path.exists(target):
        shutil.copy2(source, target)


def raw(source, target):
    copy(source, target)


def enhanced(source, target):
    if not os.path.exists(target):
        cv2.imwrite(target, OPERATORS["clahe"](cv2.imread(source, cv2.IMREAD_COLOR)))


def label(source, target):
    if not os.path.exists(target):
        Path(target).write_text(Path(source).read_text() if os.path.exists(source) else "")


def sample(images, count, seed):
    names = [os.path.splitext(name)[0] for name in pictures(images)]
    random.Random(seed).shuffle(names)
    return names[:count]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/home/pc/claude/Study_I_handoff_v3/Study_I_main/data/converted/bdd100k_study2")
    parser.add_argument("--images")
    parser.add_argument("--labels")
    parser.add_argument("--enhanced", default="datasets/bdd100k/clahe_train")
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", choices=["clean", "clahe", "mixed"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=30000)
    args = parser.parse_args()
    images = args.images or os.path.join(args.data, "images/train")
    tags = args.labels or os.path.join(args.data, "labels/train")
    validation = os.path.join(args.data, "images/val")
    target_images, target_tags = os.path.join(args.out, "images/train"), os.path.join(args.out, "labels/train")
    for folder in [target_images, target_tags]:
        os.makedirs(folder, exist_ok=True)
    for stem in sample(images, args.count, args.seed):
        label(os.path.join(tags, stem + ".txt"), os.path.join(target_tags, stem + ".txt"))
        if args.variant == "clean":
            raw(os.path.join(images, stem + ".jpg"), os.path.join(target_images, stem + ".jpg"))
        elif args.variant == "clahe":
            enhanced(os.path.join(args.enhanced, stem + ".png"), os.path.join(target_images, stem + ".png"))
        else:
            copy(os.path.join(images, stem + ".jpg"), os.path.join(target_images, stem + ".jpg"))
            copy(os.path.join(args.enhanced, stem + ".png"), os.path.join(target_images, f"{stem}_clahe.png"))
            label(os.path.join(target_tags, stem + ".txt"), os.path.join(target_tags, f"{stem}_clahe.txt"))
    Path(os.path.join(args.out, "dataset.yaml")).write_text("\n".join([
        f"path: {os.path.abspath(args.out)}",
        "train: images/train",
        f"val: {os.path.abspath(validation) if os.path.isdir(validation) else 'images/train'}",
        "names:",
        *[f"  {index}: {name}" for index, name in enumerate(NAMES)],
    ]) + "\n")


if __name__ == "__main__":
    main()
