from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.corruptions.base import read_image, write_image
from src.preprocessors.registry import get_preprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "bdd100k_coco": {
        "root": PROJECT_ROOT / "data" / "converted" / "bdd100k_coco",
        "yaml": PROJECT_ROOT
        / "data"
        / "converted"
        / "bdd100k_coco"
        / "bdd100k_coco.yaml",
    },
    "acdc": {
        "root": PROJECT_ROOT / "data" / "converted" / "acdc",
        "yaml": PROJECT_ROOT
        / "data"
        / "converted"
        / "acdc"
        / "acdc.yaml",
    },
    "bdd100k_study2": {
    "root": PROJECT_ROOT / "data" / "converted" / "bdd100k_study2",
    "yaml": PROJECT_ROOT / "data" / "converted" / "bdd100k_study2" / "bdd100k_study2.yaml",
    },
}

PREPROCESSORS = [
    "clahe",
    "gamma",
    "dcp",
    "retinex",
    "msrcr",
]

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=DATASETS.keys(),
    )
    parser.add_argument(
        "--preprocessor",
        required=True,
        choices=PREPROCESSORS,
    )
    parser.add_argument(
        "--force",
        action="store_true",
    )

    return parser.parse_args()


def resolve_split_dir(root: Path, kind: str, split: str) -> Path:
    candidates = [
        root / kind / split,
        root / split / kind,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Не найдена папка {kind} для split={split}. "
        f"Проверены: {candidates}"
    )


def extract_names_section(source_yaml: Path) -> str:
    text = source_yaml.read_text(encoding="utf-8")
    position = text.find("names:")

    if position == -1:
        raise ValueError(
            f"В YAML отсутствует секция names: {source_yaml}"
        )

    return text[position:].rstrip()


def process_split(
    source_root: Path,
    output_root: Path,
    split: str,
    preprocessor,
) -> dict[str, int]:
    source_images = resolve_split_dir(
        source_root,
        "images",
        split,
    )
    source_labels = resolve_split_dir(
        source_root,
        "labels",
        split,
    )

    output_images = output_root / "images" / split
    output_labels = output_root / "labels" / split

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        path
        for path in source_images.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
    )

    processed = 0
    missing_labels = 0
    failed = 0

    for image_path in image_paths:
        label_path = source_labels / f"{image_path.stem}.txt"

        if not label_path.exists():
            missing_labels += 1
            continue

        try:
            image = read_image(image_path)
            transformed = preprocessor.apply(image)

            write_image(
                output_images / image_path.name,
                transformed,
            )
            shutil.copy2(
                label_path,
                output_labels / label_path.name,
            )

            processed += 1

        except Exception as error:
            failed += 1
            print(f"[ERROR] {image_path.name}: {error}")

        if processed > 0 and processed % 500 == 0:
            print(
                f"{split}: {processed}/{len(image_paths)}"
            )

    return {
        "found": len(image_paths),
        "processed": processed,
        "missing_labels": missing_labels,
        "failed": failed,
    }


def write_yaml(
    source_yaml: Path,
    output_root: Path,
    dataset_name: str,
    preprocessor_name: str,
) -> Path:
    names = extract_names_section(source_yaml)

    output_yaml = (
        output_root
        / f"{dataset_name}_{preprocessor_name}.yaml"
    )

    yaml_text = (
        f"path: {output_root.as_posix()}\n\n"
        "train: images/train\n"
        "val: images/val\n\n"
        f"{names}\n"
    )

    output_yaml.write_text(
        yaml_text,
        encoding="utf-8",
    )

    return output_yaml


def main() -> None:
    args = parse_args()
    cfg = DATASETS[args.dataset]

    source_root = cfg["root"]
    source_yaml = cfg["yaml"]

    output_root = (
        PROJECT_ROOT
        / "data"
        / "training"
        / args.dataset
        / args.preprocessor
    )

    done_file = output_root / ".done"

    if done_file.exists() and not args.force:
        print(f"Dataset already prepared: {output_root}")
        return

    if output_root.exists():
        shutil.rmtree(output_root)

    preprocessor = get_preprocessor(args.preprocessor)

    statistics = {}

    for split in ["train", "val"]:
        print("=" * 80)
        print(
            f"Dataset: {args.dataset}; "
            f"preprocessor: {args.preprocessor}; "
            f"split: {split}"
        )
        print("=" * 80)

        statistics[split] = process_split(
            source_root=source_root,
            output_root=output_root,
            split=split,
            preprocessor=preprocessor,
        )

    yaml_path = write_yaml(
        source_yaml=source_yaml,
        output_root=output_root,
        dataset_name=args.dataset,
        preprocessor_name=args.preprocessor,
    )

    lines = [
        f"dataset={args.dataset}",
        f"preprocessor={args.preprocessor}",
        f"yaml={yaml_path}",
    ]

    for split, stats in statistics.items():
        for key, value in stats.items():
            lines.append(f"{split}_{key}={value}")

    done_file.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nDataset preparation completed")
    print(f"Output: {output_root}")
    print(f"YAML: {yaml_path}")

    for split, stats in statistics.items():
        print(f"{split}: {stats}")

    for split in ["train", "val"]:
        if statistics[split]["processed"] == 0:
            raise RuntimeError(
                f"No images processed for split={split}"
            )


if __name__ == "__main__":
    main()