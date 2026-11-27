from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from ultralytics import YOLO

from src.corruptions.base import read_image, write_image
from src.preprocessors.registry import get_preprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DATASETS = {
    "coco_c": {
        "root": PROJECT_ROOT / "data" / "corruptions" / "coco_c",
        "labels": (
            PROJECT_ROOT
            / "data"
            / "converted"
            / "coco_val2017"
            / "labels"
            / "val"
        ),
        "source_yaml": (
            PROJECT_ROOT
            / "data"
            / "converted"
            / "coco_val2017"
            / "coco_val2017.yaml"
        ),
        "split": "val",
    },
    "bdd100k_c": {
        "root": PROJECT_ROOT / "data" / "corruptions" / "bdd100k_c",
        "labels": (
            PROJECT_ROOT
            / "data"
            / "converted"
            / "bdd100k_coco"
            / "labels"
            / "val"
        ),
        "source_yaml": (
            PROJECT_ROOT
            / "data"
            / "converted"
            / "bdd100k_coco"
            / "bdd100k_coco.yaml"
        ),
        "split": "val",
    },
}


PREPROCESSORS = [
    "none",
    "clahe",
    "gamma",
    "dcp",
    "retinex",
    "msrcr",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=EXTERNAL_DATASETS.keys(),
    )

    parser.add_argument(
        "--corruption",
        required=True,
    )

    parser.add_argument(
        "--level",
        required=True,
    )

    parser.add_argument(
        "--preprocessor",
        required=True,
        choices=PREPROCESSORS,
    )

    parser.add_argument(
        "--model",
        default="yolo26s.pt",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--device",
        default="0",
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    return parser.parse_args()


def normalize_level(level: str) -> str:
    if level == "1.0":
        return "1"

    return level


def create_yaml(
    source_yaml: Path,
    output_root: Path,
    split: str,
    output_yaml: Path,
) -> None:
    source_text = source_yaml.read_text(encoding="utf-8")

    names_position = source_text.find("names:")

    if names_position == -1:
        raise ValueError(
            f"Section 'names' not found in YAML: {source_yaml}"
        )

    names_section = source_text[names_position:]

    yaml_text = (
        f"path: {output_root.as_posix()}\n"
        f"train: images/{split}\n"
        f"val: images/{split}\n\n"
        f"{names_section.rstrip()}\n"
    )

    output_yaml.write_text(
        yaml_text,
        encoding="utf-8",
    )


def prepare_dataset(
    dataset_name: str,
    corruption_name: str,
    level: str,
    preprocessor_name: str,
    force: bool,
) -> tuple[Path, Path]:
    cfg = EXTERNAL_DATASETS[dataset_name]

    level = normalize_level(level)

    source_images = (
        cfg["root"]
        / corruption_name
        / level
    )

    source_labels = cfg["labels"]
    source_yaml = cfg["source_yaml"]
    split = cfg["split"]

    if not source_images.exists():
        raise FileNotFoundError(
            f"Corrupted images not found: {source_images}"
        )

    if not source_labels.exists():
        raise FileNotFoundError(
            f"Labels not found: {source_labels}"
        )

    if not source_yaml.exists():
        raise FileNotFoundError(
            f"Source YAML not found: {source_yaml}"
        )

    output_root = (
        cfg["root"]
        / "_preprocessed"
        / corruption_name
        / level
        / preprocessor_name
    )

    output_images = output_root / "images" / split
    output_labels = output_root / "labels" / split

    output_yaml = (
        output_root
        / (
            f"{dataset_name}_"
            f"{corruption_name}_"
            f"{level}_"
            f"{preprocessor_name}.yaml"
        )
    )

    done_file = output_root / ".done"

    if done_file.exists() and not force:
        print(f"Using existing dataset: {output_root}")
        return output_root, output_yaml

    if output_root.exists():
        shutil.rmtree(output_root)

    output_images.mkdir(
        parents=True,
        exist_ok=True,
    )
    output_labels.mkdir(
        parents=True,
        exist_ok=True,
    )

    if preprocessor_name == "none":
        preprocessor = None
    else:
        preprocessor = get_preprocessor(preprocessor_name)

    image_paths = sorted(source_images.glob("*.*"))

    processed = 0
    skipped = 0
    missing_labels = 0

    for image_path in image_paths:
        label_path = (
            source_labels
            / f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            missing_labels += 1
            continue

        try:
            if preprocessor is None:
                shutil.copy2(
                    image_path,
                    output_images / image_path.name,
                )
            else:
                image = read_image(image_path)

                processed_image = preprocessor.apply(
                    image
                )

                write_image(
                    output_images / image_path.name,
                    processed_image,
                )

            shutil.copy2(
                label_path,
                output_labels / label_path.name,
            )

            processed += 1

        except Exception as error:
            skipped += 1
            print(
                f"[SKIP] {image_path.name}: {error}"
            )

        if processed > 0 and processed % 500 == 0:
            print(
                f"Processed: "
                f"{processed}/{len(image_paths)}"
            )

    create_yaml(
        source_yaml=source_yaml,
        output_root=output_root,
        split=split,
        output_yaml=output_yaml,
    )

    done_file.write_text(
        (
            f"dataset={dataset_name}\n"
            f"corruption={corruption_name}\n"
            f"level={level}\n"
            f"preprocessor={preprocessor_name}\n"
            f"processed={processed}\n"
            f"skipped={skipped}\n"
            f"missing_labels={missing_labels}\n"
            f"expected={len(image_paths)}\n"
        ),
        encoding="utf-8",
    )

    print("Prepared dataset")
    print(f"Dataset: {dataset_name}")
    print(f"Corruption: {corruption_name}")
    print(f"Level: {level}")
    print(f"Preprocessor: {preprocessor_name}")
    print(f"Processed: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Missing labels: {missing_labels}")
    print(f"Output: {output_root}")

    if processed == 0:
        raise RuntimeError(
            "No images were prepared. "
            "Check image and label names."
        )

    return output_root, output_yaml


def append_result(row: dict) -> None:
    output_csv = (
        PROJECT_ROOT
        / "results"
        / "external_preprocessing_summary.csv"
    )

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_exists = output_csv.exists()

    fields = [
        "dataset",
        "corruption",
        "level",
        "preprocessor",
        "model",
        "precision",
        "recall",
        "map50",
        "map50_95",
        "run_dir",
        "yaml",
    ]

    with output_csv.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

    print(f"Summary updated: {output_csv}")


def validate(
    dataset_name: str,
    corruption_name: str,
    level: str,
    preprocessor_name: str,
    model_name: str,
    yaml_path: Path,
    imgsz: int,
    batch: int,
    device: str,
) -> None:
    model = YOLO(model_name)

    run_name = (
        f"{dataset_name}_"
        f"{corruption_name}_"
        f"{level}_"
        f"{preprocessor_name}_"
        f"{Path(model_name).stem}"
    )

    metrics = model.val(
        data=str(yaml_path),
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(
            PROJECT_ROOT
            / "runs"
            / "external_preprocessing"
        ),
        name=run_name,
        exist_ok=True,
    )

    row = {
        "dataset": dataset_name,
        "corruption": corruption_name,
        "level": level,
        "preprocessor": preprocessor_name,
        "model": model_name,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "run_dir": str(metrics.save_dir),
        "yaml": str(yaml_path),
    }

    append_result(row)

    print(row)


def main() -> None:
    args = parse_args()

    _, yaml_path = prepare_dataset(
        dataset_name=args.dataset,
        corruption_name=args.corruption,
        level=args.level,
        preprocessor_name=args.preprocessor,
        force=args.force,
    )

    validate(
        dataset_name=args.dataset,
        corruption_name=args.corruption,
        level=args.level,
        preprocessor_name=args.preprocessor,
        model_name=args.model,
        yaml_path=yaml_path,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )


if __name__ == "__main__":
    main()