
# tools/build_bdd100k_study2_mixed.py

from pathlib import Path
import random
import shutil
import os
import cv2

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/converted/bdd100k_study2"
OUTPUT = ROOT / "data/training/bdd100k_study2/mixed_clean_clahe"

SEED = 42
N_TRAIN = 30000

NAMES = [
    "person", "bicycle", "car", "motorcycle",
    "airplane", "bus", "train", "truck",
    "boat", "traffic light"
]


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def make_clahe(src, dst):
    image = cv2.imread(str(src))
    if image is None:
        raise RuntimeError(f"Cannot read {src}")

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)
    result = cv2.cvtColor(
        cv2.merge((l, a, b)),
        cv2.COLOR_LAB2BGR
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst), result):
        raise RuntimeError(f"Cannot write {dst}")


def process(split, images, suffixes):
    for index, src in enumerate(images, 1):
        label = SOURCE / "labels" / split / f"{src.stem}.txt"

        for suffix in suffixes:
            name = f"{src.stem}_{suffix}"
            dst_image = OUTPUT / "images" / (
                "train" if split == "train" else f"val_{suffix}"
            ) / f"{name}{src.suffix}"

            dst_label = OUTPUT / "labels" / (
                "train" if split == "train" else f"val_{suffix}"
            ) / f"{name}.txt"

            if suffix == "clean":
                link_or_copy(src, dst_image)
            else:
                make_clahe(src, dst_image)

            dst_label.parent.mkdir(parents=True, exist_ok=True)
            if label.exists():
                link_or_copy(label, dst_label)
            else:
                dst_label.write_text("", encoding="utf-8")

        if index % 1000 == 0:
            print(f"{split}: {index}/{len(images)}", flush=True)


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Refusing to overwrite."
        )

    train = sorted((SOURCE / "images/train").glob("*.jpg"))
    val = sorted((SOURCE / "images/val").glob("*.jpg"))

    assert len(train) == 70000, len(train)
    assert len(val) == 10000, len(val)

    rng = random.Random(SEED)
    rng.shuffle(train)
    train = train[:N_TRAIN]

    process("train", train, ("clean", "clahe"))
    process("val", val, ("clean", "clahe"))

    names = "names:\n" + "".join(
        f"  {i}: {name}\n"
        for i, name in enumerate(NAMES)
    )

    for split in ("val_clean", "val_clahe"):
        text = (
            f"path: {OUTPUT.as_posix()}\n"
            "train: images/train\n"
            f"val: images/{split}\n\n"
            f"{names}"
        )
        (OUTPUT / f"mixed_{split}.yaml").write_text(
            text, encoding="utf-8"
        )

    print("Completed:", OUTPUT)


if __name__ == "__main__":
    main()
