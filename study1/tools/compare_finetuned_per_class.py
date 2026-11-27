from pathlib import Path

import pandas as pd
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "YOLO11s pretrained": "yolo11s.pt",
    "YOLO11s mixed": str(
        ROOT / "weights" / "yolo11s_bdd100k_mixed.pt"
    ),
}

DATASETS = {
    "BDD100K": {
        "yaml": str(
            ROOT
            / "data"
            / "converted"
            / "bdd100k_coco"
            / "bdd100k_coco.yaml"
        ),
        "labels": (
            ROOT
            / "data"
            / "converted"
            / "bdd100k_coco"
            / "labels"
            / "val"
        ),
    },

    "COCO road8": {
        "yaml": str(
            ROOT
            / "data"
            / "converted"
            / "road_subsets"
            / "coco_road8"
            / "coco_road8.yaml"
        ),
        "labels": (
            ROOT
            / "data"
            / "converted"
            / "road_subsets"
            / "coco_road8"
            / "labels"
            / "val"
        ),
    },
}

CLASS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
}

OUTPUT = ROOT / "results" / "finetuning_analysis_v2"
OUTPUT.mkdir(parents=True, exist_ok=True)


def get_present_classes(labels_dir: Path) -> list[int]:
    classes = set()

    for txt in labels_dir.glob("*.txt"):
        for line in txt.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines():

            line = line.strip()

            if not line:
                continue

            class_id = int(line.split()[0])
            classes.add(class_id)

    return sorted(classes)


def validate(
    model_name: str,
    model_path: str,
    dataset_name: str,
    dataset_config: dict,
):
    present_classes = get_present_classes(
        dataset_config["labels"]
    )

    print("\n" + "=" * 90)
    print(f"MODEL:   {model_name}")
    print(f"DATASET: {dataset_name}")
    print(f"CLASSES: {present_classes}")
    print("=" * 90)

    model = YOLO(model_path)

    metrics = model.val(
        data=dataset_config["yaml"],
        imgsz=640,
        batch=8,
        device=0,
        verbose=False,
        plots=False,
        project=str(OUTPUT / "runs"),
        name=(
            dataset_name.replace(" ", "_")
            + "_"
            + model_name.replace(" ", "_")
        ),
        exist_ok=True,
    )

    rows = []

    # В Ultralytics class_result() индексируется
    # по классу, который реально участвовал
    # в расчёте AP.
    #
    # metrics.box.ap_class_index содержит ID
    # классов, представленных в валидации.
    ap_class_ids = [
        int(x)
        for x in metrics.box.ap_class_index
    ]

    for metric_index, class_id in enumerate(
        ap_class_ids
    ):
        if class_id not in present_classes:
            continue

        precision, recall, ap50, ap50_95 = (
            metrics.box.class_result(metric_index)
        )

        rows.append({
            "dataset": dataset_name,
            "model": model_name,
            "class_id": class_id,
            "class_name": CLASS_NAMES.get(
                class_id,
                str(class_id),
            ),
            "precision": float(precision),
            "recall": float(recall),
            "ap50": float(ap50),
            "ap50_95": float(ap50_95),
        })

    overall = {
        "dataset": dataset_name,
        "model": model_name,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
    }

    return rows, overall


def main():
    all_class_rows = []
    all_overall_rows = []

    for dataset_name, dataset_config in DATASETS.items():
        for model_name, model_path in MODELS.items():

            rows, overall = validate(
                model_name,
                model_path,
                dataset_name,
                dataset_config,
            )

            all_class_rows.extend(rows)
            all_overall_rows.append(overall)

    classes = pd.DataFrame(all_class_rows)
    overall = pd.DataFrame(all_overall_rows)

    classes.to_csv(
        OUTPUT / "per_class_results.csv",
        index=False,
    )

    overall.to_csv(
        OUTPUT / "overall_results.csv",
        index=False,
    )

    comparison = classes.pivot_table(
        index=[
            "dataset",
            "class_id",
            "class_name",
        ],
        columns="model",
        values=[
            "precision",
            "recall",
            "ap50",
            "ap50_95",
        ],
        aggfunc="first",
    )

    comparison.columns = [
        f"{metric}_{model}"
        for metric, model
        in comparison.columns
    ]

    comparison = comparison.reset_index()

    comparison["delta_ap50"] = (
        comparison[
            "ap50_YOLO11s mixed"
        ]
        - comparison[
            "ap50_YOLO11s pretrained"
        ]
    )

    comparison["delta_ap50_95"] = (
        comparison[
            "ap50_95_YOLO11s mixed"
        ]
        - comparison[
            "ap50_95_YOLO11s pretrained"
        ]
    )

    comparison.to_csv(
        OUTPUT / "per_class_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 90)
    print("OVERALL")
    print("=" * 90)

    print(
        overall.round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("PER CLASS")
    print("=" * 90)

    print(
        comparison.round(4)
        .to_string(index=False)
    )

    print("\nSaved:")
    print(OUTPUT / "overall_results.csv")
    print(OUTPUT / "per_class_results.csv")
    print(OUTPUT / "per_class_comparison.csv")


if __name__ == "__main__":
    main()