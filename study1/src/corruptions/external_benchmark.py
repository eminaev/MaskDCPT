import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DATASETS = {
    "coco_c": {
        "root": PROJECT_ROOT / "data" / "corruptions" / "coco_c",
        "labels": PROJECT_ROOT / "data" / "converted" / "coco_val2017" / "labels" / "val",
        "source_yaml": PROJECT_ROOT / "data" / "converted" / "coco_val2017" / "coco_val2017.yaml",
        "split": "val",
    },
    "bdd100k_c": {
        "root": PROJECT_ROOT / "data" / "corruptions" / "bdd100k_c",
        "labels": PROJECT_ROOT / "data" / "raw" / "bdd100k" / "val" / "labels",
        "source_yaml": PROJECT_ROOT / "data" / "raw" / "bdd100k" / "bdd100k.yaml",
        "split": "val",
    },
}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", required=True, choices=EXTERNAL_DATASETS.keys())
    parser.add_argument("--corruption", required=True)
    parser.add_argument("--level", required=True)

    parser.add_argument("--model", default="yolo26s.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")

    parser.add_argument("--force", action="store_true")

    return parser.parse_args()


def normalize_level(level: str) -> str:
    if level == "1.0":
        return "1"
    return level


def prepare_yolo_dataset(
    dataset: str,
    corruption: str,
    level: str,
    force: bool = False,
) -> Path:
    cfg = EXTERNAL_DATASETS[dataset]

    level = normalize_level(level)

    images_dir = cfg["root"] / corruption / level
    labels_dir = cfg["labels"]
    source_yaml = cfg["source_yaml"]
    split = cfg["split"]

    if not images_dir.exists():
        raise FileNotFoundError(f"Images dir not found: {images_dir}")

    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels dir not found: {labels_dir}")

    if not source_yaml.exists():
        raise FileNotFoundError(f"YAML not found: {source_yaml}")

    output_root = cfg["root"] / "_prepared" / corruption / level
    output_images = output_root / "images" / split
    output_labels = output_root / "labels" / split
    yaml_path = output_root / f"{dataset}_{corruption}_{level}.yaml"
    done_file = output_root / ".done"

    if done_file.exists() and not force:
        return output_root

    if output_root.exists():
        shutil.rmtree(output_root)

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(images_dir.glob("*.*"))

    copied_images = 0
    copied_labels = 0
    missing_labels = 0

    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            missing_labels += 1
            continue

        shutil.copy2(image_path, output_images / image_path.name)
        shutil.copy2(label_path, output_labels / label_path.name)

        copied_images += 1
        copied_labels += 1

        if copied_images % 500 == 0:
            print(f"Prepared: {copied_images}/{len(image_paths)}")

    yaml_text = source_yaml.read_text(encoding="utf-8")
    yaml_lines = []

    for line in yaml_text.splitlines():
        if line.startswith("path:"):
            yaml_lines.append(f"path: {output_root.as_posix()}")
        else:
            yaml_lines.append(line)

    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    done_file.write_text(
        f"dataset={dataset}\n"
        f"corruption={corruption}\n"
        f"level={level}\n"
        f"images={copied_images}\n"
        f"labels={copied_labels}\n"
        f"missing_labels={missing_labels}\n"
        f"yaml={yaml_path}\n",
        encoding="utf-8",
    )

    print(f"Prepared external dataset: {output_root}")
    print(f"Images: {copied_images}")
    print(f"Labels: {copied_labels}")
    print(f"Missing labels: {missing_labels}")

    return output_root


def find_yaml(root: Path) -> Path:
    yamls = list(root.glob("*.yaml"))

    if not yamls:
        raise FileNotFoundError(f"No yaml found in {root}")

    return yamls[0]


def append_result(row: dict):
    out = PROJECT_ROOT / "results" / "external_corruptions_summary.csv"

    out.parent.mkdir(parents=True, exist_ok=True)

    exists = out.exists()

    import csv

    fields = [
        "dataset",
        "corruption",
        "level",
        "model",
        "precision",
        "recall",
        "map50",
        "map50_95",
        "run_dir",
        "yaml",
    ]

    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)

        if not exists:
            writer.writeheader()

        writer.writerow(row)

    print(f"Summary updated: {out}")


def validate(
    dataset: str,
    corruption: str,
    level: str,
    yaml_path: Path,
    model_name: str,
    imgsz: int,
    batch: int,
    device: str,
):
    model = YOLO(model_name)

    run_name = f"{dataset}_{corruption}_{level}_{Path(model_name).stem}"

    metrics = model.val(
        data=str(yaml_path),
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(PROJECT_ROOT / "runs" / "external_corruptions"),
        name=run_name,
        exist_ok=True,
    )

    row = {
        "dataset": dataset,
        "corruption": corruption,
        "level": level,
        "model": model_name,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "run_dir": str(metrics.save_dir),
        "yaml": str(yaml_path),
    }

    append_result(row)


def main():
    args = parse_args()

    prepared_root = prepare_yolo_dataset(
        dataset=args.dataset,
        corruption=args.corruption,
        level=args.level,
        force=args.force,
    )

    yaml_path = find_yaml(prepared_root)

    validate(
        dataset=args.dataset,
        corruption=args.corruption,
        level=args.level,
        yaml_path=yaml_path,
        model_name=args.model,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )


if __name__ == "__main__":
    main()