import csv
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "bdd100k_study2_cross_domain.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

MODELS = {
    "yolo11s_mixed": ROOT / "runs/training/yolo11s_bdd100k_study2_mixed_freeze10/weights/best.pt",
    "yolo26s_clahe": ROOT / "runs/training/bdd100k_study2_clahe_yolo26s/weights/best.pt",
}

DATASETS = {
    "rtts": ROOT / "data/converted/rtts/rtts.yaml",
    "dawn": ROOT / "data/converted/dawn/dawn.yaml",
    "acdc": ROOT / "data/converted/acdc/acdc.yaml",
    "coco_road8": ROOT / "data/converted/road_subsets/coco_road8/coco_road8.yaml",
}

FIELDS = [
    "model", "dataset", "split", "precision", "recall",
    "map50", "map50_95", "weights", "yaml", "run_dir",
]

if OUT.exists():
    with OUT.open(newline="", encoding="utf-8") as f:
        completed = {
            (r["model"], r["dataset"])
            for r in csv.DictReader(f)
        }
else:
    completed = set()

for model_name, weights in MODELS.items():
    if not weights.is_file():
        raise FileNotFoundError(weights)

    model = YOLO(str(weights))

    for dataset_name, yaml_path in DATASETS.items():
        if (model_name, dataset_name) in completed:
            print(f"[SKIP COMPLETED] {model_name} / {dataset_name}")
            continue

        if not yaml_path.is_file():
            raise FileNotFoundError(yaml_path)

        # RTTS and DAWN use their test split; ACDC and COCO use val.
        split = "val"
        run_name = f"study2_cross_{model_name}_{dataset_name}"

        print(f"\n{'=' * 70}", flush=True)
        print(f"MODEL: {model_name}", flush=True)
        print(f"DATASET: {dataset_name}", flush=True)
        print(f"SPLIT: {split}", flush=True)

        metrics = model.val(
            data=str(yaml_path),
            split=split,
            imgsz=640,
            batch=16,
            workers=0,
            device=0,
            plots=False,
            project=str(ROOT / "runs" / "cross_domain"),
            name=run_name,
            exist_ok=True,
        )

        row = {
            "model": model_name,
            "dataset": dataset_name,
            "split": split,
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "weights": str(weights),
            "yaml": str(yaml_path),
            "run_dir": str(metrics.save_dir),
        }

        write_header = not OUT.exists() or OUT.stat().st_size == 0
        with OUT.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        print(f"[SAVED] {row}", flush=True)

print(f"\nDONE. Results: {OUT}")


