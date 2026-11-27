from pathlib import Path
import csv

from src.core.detector import YoloValidationResult


def append_experiment_summary(
    summary_csv: Path,
    experiment_name: str,
    dataset: str,
    preprocessor: str,
    model: str,
    result: YoloValidationResult,
):
    summary_csv.parent.mkdir(parents=True, exist_ok=True)

    file_exists = summary_csv.exists()

    fieldnames = [
        "experiment",
        "dataset",
        "preprocessor",
        "model",
        "precision",
        "recall",
        "map50",
        "map50_95",
        "run_dir",
    ]

    with summary_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "experiment": experiment_name,
            "dataset": dataset,
            "preprocessor": preprocessor,
            "model": model,
            "precision": result.precision,
            "recall": result.recall,
            "map50": result.map50,
            "map50_95": result.map50_95,
            "run_dir": str(result.run_dir),
        })

    print(f"Summary updated: {summary_csv}")