from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
CLEAN_ROOT = ROOT / "data" / "converted" / "bdd100k_coco"
CLAHE_ROOT = (
    ROOT
    / "data"
    / "training"
    / "bdd100k_coco"
    / "clahe"
)

OUTPUT_ROOT = (
    ROOT
    / "data"
    / "training"
    / "bdd100k_coco"
    / "mixed_clean_clahe"
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-images",
        type=int,
        default=30000,
        help="Количество исходных train-изображений.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    return parser.parse_args()


def resolve_dir(root: Path, kind: str, split: str) -> Path:
    candidates = [
        root / kind / split,
        root / split / kind,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Не найдено {kind}/{split} в {root}"
    )


def link_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def apply_clahe(image_path: Path, output_path: Path) -> None:
    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise RuntimeError(
            f"Не удалось прочитать {image_path}"
        )

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB,
    )

    lightness, channel_a, channel_b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    transformed_lightness = clahe.apply(lightness)

    transformed = cv2.cvtColor(
        cv2.merge(
            (
                transformed_lightness,
                channel_a,
                channel_b,
            )
        ),
        cv2.COLOR_LAB2BGR,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not cv2.imwrite(
        str(output_path),
        transformed,
    ):
        raise RuntimeError(
            f"Не удалось записать {output_path}"
        )


def collect_images(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def build_train(
    requested_images: int,
    seed: int,
) -> None:
    clean_images_dir = resolve_dir(
        CLEAN_ROOT,
        "images",
        "train",
    )

    clean_labels_dir = resolve_dir(
        CLEAN_ROOT,
        "labels",
        "train",
    )

    output_images = OUTPUT_ROOT / "images" / "train"
    output_labels = OUTPUT_ROOT / "labels" / "train"

    images = collect_images(clean_images_dir)

    random_generator = random.Random(seed)
    random_generator.shuffle(images)

    selected = images[:requested_images]

    processed = 0
    skipped = 0

    for image_path in selected:
        label_path = (
            clean_labels_dir
            / f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            skipped += 1
            continue

        clean_name = f"{image_path.stem}_clean{image_path.suffix}"
        clahe_name = f"{image_path.stem}_clahe{image_path.suffix}"

        clean_label_name = f"{image_path.stem}_clean.txt"
        clahe_label_name = f"{image_path.stem}_clahe.txt"

        link_file(
            image_path,
            output_images / clean_name,
        )

        link_file(
            label_path,
            output_labels / clean_label_name,
        )

        apply_clahe(
            image_path,
            output_images / clahe_name,
        )

        link_file(
            label_path,
            output_labels / clahe_label_name,
        )

        processed += 1

        if processed % 500 == 0:
            print(
                f"Train: {processed}/{len(selected)}"
            )

    print(f"Train source images: {processed}")
    print(f"Train total images: {processed * 2}")
    print(f"Skipped: {skipped}")


def build_validation() -> None:
    clean_images_dir = resolve_dir(
        CLEAN_ROOT,
        "images",
        "val",
    )

    clean_labels_dir = resolve_dir(
        CLEAN_ROOT,
        "labels",
        "val",
    )

    clean_out_images = (
        OUTPUT_ROOT
        / "images"
        / "val_clean"
    )

    clean_out_labels = (
        OUTPUT_ROOT
        / "labels"
        / "val_clean"
    )

    clahe_out_images = (
        OUTPUT_ROOT
        / "images"
        / "val_clahe"
    )

    clahe_out_labels = (
        OUTPUT_ROOT
        / "labels"
        / "val_clahe"
    )

    images = collect_images(clean_images_dir)

    processed = 0

    for image_path in images:
        label_path = (
            clean_labels_dir
            / f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            continue

        link_file(
            image_path,
            clean_out_images / image_path.name,
        )

        link_file(
            label_path,
            clean_out_labels / label_path.name,
        )

        apply_clahe(
            image_path,
            clahe_out_images / image_path.name,
        )

        link_file(
            label_path,
            clahe_out_labels / label_path.name,
        )

        processed += 1

        if processed % 1000 == 0:
            print(
                f"Validation: {processed}/{len(images)}"
            )

    print(f"Validation images per version: {processed}")


def write_yaml_files() -> None:
    names = """names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: airplane
  5: bus
  6: train
  7: truck
  8: boat
  9: traffic light
"""

    clean_yaml = OUTPUT_ROOT / "mixed_val_clean.yaml"
    clahe_yaml = OUTPUT_ROOT / "mixed_val_clahe.yaml"

    clean_yaml.write_text(
        (
            f"path: {OUTPUT_ROOT.as_posix()}\n\n"
            "train: images/train\n"
            "val: images/val_clean\n\n"
            f"{names}"
        ),
        encoding="utf-8",
    )

    clahe_yaml.write_text(
        (
            f"path: {OUTPUT_ROOT.as_posix()}\n\n"
            "train: images/train\n"
            "val: images/val_clahe\n\n"
            f"{names}"
        ),
        encoding="utf-8",
    )

    print(f"Clean YAML: {clean_yaml}")
    print(f"CLAHE YAML: {clahe_yaml}")


def main() -> None:
    args = parse_args()

    if OUTPUT_ROOT.exists():
        if not args.force:
            raise FileExistsError(
                f"{OUTPUT_ROOT} уже существует. "
                "Добавь --force для пересоздания."
            )

        shutil.rmtree(OUTPUT_ROOT)

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    build_train(
        requested_images=args.train_images,
        seed=args.seed,
    )

    build_validation()
    write_yaml_files()


if __name__ == "__main__":
    main()