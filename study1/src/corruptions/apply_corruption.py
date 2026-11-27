import argparse
import shutil
from pathlib import Path

from src.corruptions.base import read_image, write_image
from src.corruptions.registry import get_corruption


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS = {
    "coco": {
        "root": PROJECT_ROOT / "data" / "converted" / "coco_val2017",
        "yaml": "coco_val2017.yaml",
        "split": "val",
    },
    "bdd": {
        "root": PROJECT_ROOT / "data" / "converted" / "bdd100k",
        "yaml": "bdd100k.yaml",
        "split": "val",
    },
    "rtts": {
        "root": PROJECT_ROOT / "data" / "converted" / "rtts",
        "yaml": "rtts.yaml",
        "split": "test",
    },
    "dawn": {
        "root": PROJECT_ROOT / "data" / "converted" / "dawn",
        "yaml": "dawn.yaml",
        "split": "test",
    },
    "acdc": {
        "root": PROJECT_ROOT / "data" / "converted" / "acdc",
        "yaml": "acdc.yaml",
        "split": "val",
    },
}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=DATASETS.keys(),
    )

    parser.add_argument(
        "--corruption",
        required=True,
        choices=["fog", "rain", "gaussian_noise", "gaussian_blur", "motion_blur"],
    )

    parser.add_argument(
        "--severity",
        required=True,
        type=int,
        choices=[1, 2, 3],
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild corrupted dataset if it already exists.",
    )

    return parser.parse_args()


def write_yaml(output_root: Path, yaml_name: str, split: str, source_yaml: Path) -> Path:
    text = source_yaml.read_text(encoding="utf-8")

    lines = []
    for line in text.splitlines():
        if line.startswith("path:"):
            lines.append(f"path: {output_root.as_posix()}")
        else:
            lines.append(line)

    yaml_path = output_root / yaml_name
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return yaml_path


def copy_labels(source_labels: Path, output_labels: Path) -> None:
    output_labels.mkdir(parents=True, exist_ok=True)

    for label_path in source_labels.glob("*.txt"):
        shutil.copy2(label_path, output_labels / label_path.name)


def apply_corruption_to_dataset(
    dataset_name: str,
    corruption_name: str,
    severity: int,
    force: bool = False,
) -> Path:
    dataset_cfg = DATASETS[dataset_name]

    source_root = dataset_cfg["root"]
    split = dataset_cfg["split"]
    source_yaml = source_root / dataset_cfg["yaml"]

    source_images = source_root / "images" / split
    source_labels = source_root / "labels" / split

    if not source_images.exists():
        raise FileNotFoundError(f"Images dir not found: {source_images}")

    if not source_labels.exists():
        raise FileNotFoundError(f"Labels dir not found: {source_labels}")

    if not source_yaml.exists():
        raise FileNotFoundError(f"YAML not found: {source_yaml}")

    output_root = (
        PROJECT_ROOT
        / "data"
        / "corruptions"
        / dataset_name
        / f"{corruption_name}_{severity}"
    )

    output_images = output_root / "images" / split
    output_labels = output_root / "labels" / split

    done_file = output_root / ".done"

    if done_file.exists() and not force:
        print(f"Using existing corrupted dataset: {output_root}")
        return output_root

    if output_root.exists():
        shutil.rmtree(output_root)

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    corruption = get_corruption(corruption_name, severity)

    image_paths = sorted(source_images.glob("*.*"))

    processed = 0
    skipped = 0

    for image_path in image_paths:
        label_path = source_labels / f"{image_path.stem}.txt"

        if not label_path.exists():
            skipped += 1
            continue

        try:
            image = read_image(image_path)
            corrupted = corruption.apply(image)
            write_image(output_images / image_path.name, corrupted)
            shutil.copy2(label_path, output_labels / label_path.name)
            processed += 1
        except Exception as e:
            skipped += 1
            print(f"[SKIP] {image_path}: {e}")

        if processed % 500 == 0 and processed > 0:
            print(f"Processed: {processed}/{len(image_paths)}")

    yaml_path = write_yaml(
        output_root=output_root,
        yaml_name=f"{dataset_name}_{corruption_name}_{severity}.yaml",
        split=split,
        source_yaml=source_yaml,
    )

    done_file.write_text(
        f"dataset={dataset_name}\n"
        f"corruption={corruption_name}\n"
        f"severity={severity}\n"
        f"processed={processed}\n"
        f"skipped={skipped}\n"
        f"expected={len(image_paths)}\n"
        f"yaml={yaml_path}\n",
        encoding="utf-8",
    )

    print("Corruption generation finished")
    print(f"Dataset: {dataset_name}")
    print(f"Corruption: {corruption_name}")
    print(f"Severity: {severity}")
    print(f"Processed: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Output: {output_root}")
    print(f"YAML: {yaml_path}")

    return output_root


def main():
    args = parse_args()

    apply_corruption_to_dataset(
        dataset_name=args.dataset,
        corruption_name=args.corruption,
        severity=args.severity,
        force=args.force,
    )


if __name__ == "__main__":
    main()