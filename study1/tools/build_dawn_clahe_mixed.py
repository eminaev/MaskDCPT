from pathlib import Path
import shutil

import cv2


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT
    / "data"
    / "converted"
    / "dawn_split"
)

OUTPUT = (
    ROOT
    / "data"
    / "converted"
    / "dawn_clahe_mixed"
)


def apply_clahe(image):
    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB,
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    l = clahe.apply(l)

    result = cv2.merge(
        [l, a, b]
    )

    return cv2.cvtColor(
        result,
        cv2.COLOR_LAB2BGR,
    )


def copy_original_split(split):
    src_images = SOURCE / "images" / split
    src_labels = SOURCE / "labels" / split

    dst_images = OUTPUT / "images" / split
    dst_labels = OUTPUT / "labels" / split

    dst_images.mkdir(
        parents=True,
        exist_ok=True,
    )

    dst_labels.mkdir(
        parents=True,
        exist_ok=True,
    )

    for image in src_images.iterdir():
        if not image.is_file():
            continue

        shutil.copy2(
            image,
            dst_images / image.name,
        )

        label = (
            src_labels
            / f"{image.stem}.txt"
        )

        if label.exists():
            shutil.copy2(
                label,
                dst_labels / label.name,
            )


def build_mixed_train():
    src_images = SOURCE / "images" / "train"
    src_labels = SOURCE / "labels" / "train"

    dst_images = OUTPUT / "images" / "train"
    dst_labels = OUTPUT / "labels" / "train"

    dst_images.mkdir(
        parents=True,
        exist_ok=True,
    )

    dst_labels.mkdir(
        parents=True,
        exist_ok=True,
    )

    count_original = 0
    count_clahe = 0

    for image_path in src_images.iterdir():

        if (
            not image_path.is_file()
            or image_path.suffix.lower()
            not in [".jpg", ".jpeg", ".png"]
        ):
            continue

        label_path = (
            src_labels
            / f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            continue

        # -----------------------------
        # Original
        # -----------------------------

        shutil.copy2(
            image_path,
            dst_images / image_path.name,
        )

        shutil.copy2(
            label_path,
            dst_labels / label_path.name,
        )

        count_original += 1

        # -----------------------------
        # CLAHE
        # -----------------------------

        image = cv2.imread(
            str(image_path)
        )

        if image is None:
            print(
                f"[ERROR] Cannot read {image_path}"
            )
            continue

        processed = apply_clahe(image)

        new_name = (
            f"{image_path.stem}_clahe"
            f"{image_path.suffix}"
        )

        new_label = (
            f"{image_path.stem}_clahe.txt"
        )

        cv2.imwrite(
            str(dst_images / new_name),
            processed,
        )

        shutil.copy2(
            label_path,
            dst_labels / new_label,
        )

        count_clahe += 1

    print(
        f"Original train: {count_original}"
    )

    print(
        f"CLAHE train:    {count_clahe}"
    )


def write_yaml():
    yaml = """path: data/converted/dawn_clahe_mixed
train: images/train
val: images/val
test: images/test

names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: airplane
  5: bus
  6: train
  7: truck
"""

    path = (
        OUTPUT
        / "dawn_clahe_mixed.yaml"
    )

    path.write_text(
        yaml,
        encoding="utf-8",
    )

    print(f"Saved: {path}")


def main():
    # val/test остаются ORIGINAL.
    copy_original_split("val")
    copy_original_split("test")

    # train содержит original + CLAHE.
    build_mixed_train()

    write_yaml()


if __name__ == "__main__":
    main()