from pathlib import Path
import csv

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "dawn_finetuning"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_CSV = (
    OUTPUT_DIR
    / "cross_domain_comparison.csv"
)


MODELS = {
    "DAWN original FT": (
        PROJECT_ROOT
        / "runs"
        / "training"
        / "dawn_original_yolo11s"
        / "weights"
        / "best.pt"
    ),

    "DAWN CLAHE mixed FT": (
        PROJECT_ROOT
        / "runs"
        / "training"
        / "dawn_clahe_mixed_yolo11s"
        / "weights"
        / "best.pt"
    ),
}


DATASETS = {
    "RTTS": (
        PROJECT_ROOT
        / "data"
        / "converted"
        / "rtts"
        / "rtts.yaml"
    ),

    "ACDC": (
        PROJECT_ROOT
        / "data"
        / "converted"
        / "acdc"
        / "acdc.yaml"
    ),

    "COCO road8": (
        PROJECT_ROOT
        / "data"
        / "converted"
        / "road_subsets"
        / "coco_road8"
        / "coco_road8.yaml"
    ),

    "BDD100K": (
        PROJECT_ROOT
        / "data"
        / "converted"
        / "bdd100k_coco"
        / "bdd100k_coco.yaml"
    ),
}


def validate_paths():
    for name, path in MODELS.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found:\n{name}\n{path}"
            )

    for name, path in DATASETS.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found:\n{name}\n{path}"
            )


def run_validation(
    model_name,
    model_path,
    dataset_name,
    dataset_yaml,
):

    print()
    print("=" * 100)
    print(f"MODEL:   {model_name}")
    print(f"DATASET: {dataset_name}")
    print("=" * 100)

    model = YOLO(str(model_path))

    results = model.val(
        data=str(dataset_yaml),
        imgsz=640,
        batch=8,
        device=0,
        verbose=False,
        plots=False,
    )

    box = results.box

    row = {
        "dataset": dataset_name,
        "model": model_name,

        "precision": float(
            box.mp
        ),

        "recall": float(
            box.mr
        ),

        "map50": float(
            box.map50
        ),

        "map50_95": float(
            box.map
        ),
    }

    print()
    print(
        f"P={row['precision']:.4f}  "
        f"R={row['recall']:.4f}  "
        f"mAP50={row['map50']:.4f}  "
        f"mAP50-95={row['map50_95']:.4f}"
    )

    return row


def save_results(rows):

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "dataset",
                "model",
                "precision",
                "recall",
                "map50",
                "map50_95",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print("=" * 100)
    print(f"Saved: {OUTPUT_CSV}")
    print("=" * 100)


def main():

    validate_paths()

    rows = []

    for model_name, model_path in MODELS.items():

        for dataset_name, dataset_yaml in DATASETS.items():

            row = run_validation(
                model_name,
                model_path,
                dataset_name,
                dataset_yaml,
            )

            rows.append(row)

    save_results(rows)


if __name__ == "__main__":
    main()