from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "analyzed"

PREPROCESSING_SOURCE = RESULTS / "external_preprocessing_summary.csv"
BASELINE_SOURCE = RESULTS / "external_corruptions_summary.csv"

OUT.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    df = pd.read_csv(path)
    return df.dropna(how="all")


def normalize_level(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def main() -> None:
    preprocessing = read_csv(PREPROCESSING_SOURCE)
    baseline = read_csv(BASELINE_SOURCE)

    print(f"Preprocessing rows loaded: {len(preprocessing)}")
    print(f"Baseline rows loaded: {len(baseline)}")

    preprocessing = preprocessing.drop_duplicates(
        subset=[
            "dataset",
            "corruption",
            "level",
            "preprocessor",
            "model",
        ],
        keep="last",
    ).copy()

    baseline = baseline.drop_duplicates(
        subset=[
            "dataset",
            "corruption",
            "level",
            "model",
        ],
        keep="last",
    ).copy()

    preprocessing["level"] = normalize_level(preprocessing["level"])
    baseline["level"] = normalize_level(baseline["level"])

    # Оставляем только одинаковую модель.
    preprocessing = preprocessing[
        preprocessing["model"] == "yolo26s.pt"
    ].copy()

    baseline = baseline[
        baseline["model"] == "yolo26s.pt"
    ].copy()

    # Результаты без предобработки из external_corruptions_summary.csv.
    baseline = baseline.rename(
        columns={
            "precision": "baseline_precision",
            "recall": "baseline_recall",
            "map50": "baseline_map50",
            "map50_95": "baseline_map50_95",
        }
    )[
        [
            "dataset",
            "corruption",
            "level",
            "model",
            "baseline_precision",
            "baseline_recall",
            "baseline_map50",
            "baseline_map50_95",
        ]
    ]

    merged = preprocessing.merge(
        baseline,
        on=[
            "dataset",
            "corruption",
            "level",
            "model",
        ],
        how="left",
        validate="many_to_one",
    )

    missing_baseline = merged[
        merged["baseline_map50"].isna()
    ].copy()

    if not missing_baseline.empty:
        print("\n[WARN] Rows without baseline:")

        print(
            missing_baseline[
                [
                    "dataset",
                    "corruption",
                    "level",
                    "preprocessor",
                ]
            ]
            .drop_duplicates()
            .to_string(index=False)
        )

    # Не удаляем записи молча, а явно оставляем только сопоставленные.
    analyzed = merged[
        merged["baseline_map50"].notna()
    ].copy()

    analyzed["delta_precision"] = (
        analyzed["precision"]
        - analyzed["baseline_precision"]
    )

    analyzed["delta_recall"] = (
        analyzed["recall"]
        - analyzed["baseline_recall"]
    )

    analyzed["delta_map50"] = (
        analyzed["map50"]
        - analyzed["baseline_map50"]
    )

    analyzed["delta_map50_95"] = (
        analyzed["map50_95"]
        - analyzed["baseline_map50_95"]
    )

    analyzed["delta_map50_percent"] = (
        analyzed["delta_map50"]
        / analyzed["baseline_map50"]
        * 100
    )

    analyzed["improved_map50"] = (
        analyzed["delta_map50"] > 0
    )

    analyzed = analyzed.sort_values(
        [
            "dataset",
            "corruption",
            "level",
            "preprocessor",
        ]
    )

    # Лучший вариант для каждого corruption + level.
    best = (
        analyzed.sort_values(
            "map50",
            ascending=False,
        )
        .groupby(
            [
                "dataset",
                "corruption",
                "level",
            ],
            as_index=False,
        )
        .first()
    )

    best = best[
        [
            "dataset",
            "corruption",
            "level",
            "preprocessor",
            "baseline_map50",
            "map50",
            "delta_map50",
            "delta_map50_percent",
        ]
    ].rename(
        columns={
            "preprocessor": "best_preprocessor",
            "map50": "best_map50",
        }
    )

    # Сводка по каждому методу.
    summary = (
        analyzed.groupby(
            ["dataset", "preprocessor"],
            as_index=False,
        )
        .agg(
            mean_map50=("map50", "mean"),
            mean_delta_map50=("delta_map50", "mean"),
            median_delta_map50=("delta_map50", "median"),
            max_delta_map50=("delta_map50", "max"),
            min_delta_map50=("delta_map50", "min"),
            improved_levels=("improved_map50", "sum"),
            total_levels=("improved_map50", "count"),
        )
    )

    summary["improvement_rate_percent"] = (
        summary["improved_levels"]
        / summary["total_levels"]
        * 100
    )

    # Сводка отдельно по corruption и методу.
    by_corruption = (
        analyzed.groupby(
            [
                "dataset",
                "corruption",
                "preprocessor",
            ],
            as_index=False,
        )
        .agg(
            mean_map50=("map50", "mean"),
            mean_delta_map50=("delta_map50", "mean"),
            max_delta_map50=("delta_map50", "max"),
            improved_levels=("improved_map50", "sum"),
            total_levels=("improved_map50", "count"),
        )
    )

    by_corruption["improvement_rate_percent"] = (
        by_corruption["improved_levels"]
        / by_corruption["total_levels"]
        * 100
    )

    # Округление только для выходных аналитических таблиц.
    numeric_columns = [
        "baseline_map50",
        "baseline_map50_95",
        "map50",
        "map50_95",
        "delta_precision",
        "delta_recall",
        "delta_map50",
        "delta_map50_95",
        "delta_map50_percent",
    ]

    for column in numeric_columns:
        if column in analyzed.columns:
            analyzed[column] = analyzed[column].round(6)

    for df in [best, summary, by_corruption]:
        numeric = df.select_dtypes(include="number").columns
        df[numeric] = df[numeric].round(6)

    full_path = OUT / "external_preprocessing_full.csv"
    best_path = OUT / "external_preprocessing_best.csv"
    summary_path = OUT / "external_preprocessing_summary.csv"
    corruption_path = OUT / "external_preprocessing_by_corruption.csv"

    analyzed.to_csv(full_path, index=False)
    best.to_csv(best_path, index=False)
    summary.to_csv(summary_path, index=False)
    by_corruption.to_csv(corruption_path, index=False)

    print("\nMethod summary:")
    print(summary.to_string(index=False))

    print("\nBest preprocessors:")
    print(best.to_string(index=False))

    print("\nSaved:")
    print(full_path)
    print(best_path)
    print(summary_path)
    print(corruption_path)


if __name__ == "__main__":
    main()