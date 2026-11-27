import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

from src.corruptions.apply_corruption import apply_corruption_to_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORRUPTIONS = [
    "fog",
    "rain",
    "gaussian_noise",
    "gaussian_blur",
    "motion_blur",
]

SEVERITIES = [1, 2, 3]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["coco", "bdd", "rtts", "dawn", "acdc"],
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
        help="Regenerate corrupted datasets.",
    )

    return parser.parse_args()


def find_yaml(dataset_root: Path) -> Path:
    yamls = list(dataset_root.glob("*.yaml"))

    if not yamls:
        raise FileNotFoundError(f"No YAML found in {dataset_root}")

    if len(yamls) > 1:
        print(f"[WARN] multiple YAML files found, using: {yamls[0]}")

    return yamls[0]


def append_result(
    csv_path: Path,
    row: dict,
):
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = csv_path.exists()

    fieldnames = [
        "dataset",
        "model",
        "corruption",
        "severity",
        "precision",
        "recall",
        "map50",
        "map50_95",
        "run_dir",
        "yaml",
    ]

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def validate_corruption(
    model_name: str,
    data_yaml: Path,
    dataset: str,
    corruption: str,
    severity: int,
    imgsz: int,
    batch: int,
    device: str,
):
    model = YOLO(model_name)

    run_name = f"{dataset}_{corruption}_{severity}_{Path(model_name).stem}"

    metrics = model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(PROJECT_ROOT / "runs" / "corruptions"),
        name=run_name,
        exist_ok=True,
    )

    return {
        "dataset": dataset,
        "model": model_name,
        "corruption": corruption,
        "severity": severity,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "run_dir": str(metrics.save_dir),
        "yaml": str(data_yaml),
    }


def main():
    args = parse_args()

    output_csv = (
        PROJECT_ROOT
        / "results"
        / f"{args.dataset}_corruptions_{Path(args.model).stem}.csv"
    )

    for corruption in CORRUPTIONS:
        for severity in SEVERITIES:
            print("=" * 80)
            print(f"Dataset: {args.dataset}")
            print(f"Corruption: {corruption}")
            print(f"Severity: {severity}")
            print("=" * 80)

            corrupted_root = apply_corruption_to_dataset(
                dataset_name=args.dataset,
                corruption_name=corruption,
                severity=severity,
                force=args.force,
            )

            data_yaml = find_yaml(corrupted_root)

            row = validate_corruption(
                model_name=args.model,
                data_yaml=data_yaml,
                dataset=args.dataset,
                corruption=corruption,
                severity=severity,
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
            )

            append_result(output_csv, row)

            print(f"Saved result to: {output_csv}")
            print(row)


if __name__ == "__main__":
    main()