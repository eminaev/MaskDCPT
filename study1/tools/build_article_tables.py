from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "experiments_summary.csv"

OUTPUT = ROOT / "results" / "article_tables"

DATASETS = [
    "rtts",
    "dawn",
    "acdc",
    "bdd100k",
]

MODELS = [
    "yolov8s.pt",
    "yolo11s.pt",
    "yolo26s.pt",
]

MODEL_DISPLAY = {
    "yolov8s.pt": "YOLOv8s",
    "yolo11s.pt": "YOLO11s",
    "yolo26s.pt": "YOLO26s",
}

DATASET_DISPLAY = {
    "rtts": "RTTS",
    "dawn": "DAWN",
    "acdc": "ACDC",
    "bdd100k": "BDD100K",
}

PREPROCESSORS = [
    "none",
    "clahe",
    "gamma",
    "dcp",
    "retinex",
    "msrcr",
]

PREPROCESSOR_DISPLAY = {
    "none": "None",
    "clahe": "CLAHE",
    "gamma": "Gamma",
    "dcp": "DCP",
    "retinex": "Retinex",
    "msrcr": "MSRCR",
}


def load_results() -> pd.DataFrame:
    df = pd.read_csv(SOURCE)

    df = df[
        df["dataset"].isin(DATASETS)
        & df["model"].isin(MODELS)
        & df["preprocessor"].isin(PREPROCESSORS)
    ].copy()

    # В experiments_summary результаты добавлялись последовательно.
    # Оставляем последний запуск каждой комбинации.
    #
    # Это особенно важно для BDD100K, поскольку ранние результаты
    # были получены до исправления COCO-compatible разметки.
    df["_row"] = range(len(df))

    df = (
        df.sort_values("_row")
        .drop_duplicates(
            subset=[
                "dataset",
                "model",
                "preprocessor",
            ],
            keep="last",
        )
        .drop(columns="_row")
    )

    return df


def validate_matrix(df: pd.DataFrame) -> None:
    expected = {
        (dataset, model, preprocessor)
        for dataset in DATASETS
        for model in MODELS
        for preprocessor in PREPROCESSORS
    }

    actual = set(
        zip(
            df["dataset"],
            df["model"],
            df["preprocessor"],
        )
    )

    missing = sorted(expected - actual)

    print("=" * 80)
    print("EXPERIMENT MATRIX")
    print("=" * 80)

    print(f"Expected: {len(expected)}")
    print(f"Found:    {len(actual)}")

    if missing:
        print("\nMISSING EXPERIMENTS:")

        for dataset, model, preprocessor in missing:
            print(
                f"{dataset:10s} "
                f"{model:12s} "
                f"{preprocessor}"
            )

        raise RuntimeError(
            f"Missing {len(missing)} experiments."
        )

    print("\nAll 72 experiments are present.")


def add_deltas(df: pd.DataFrame) -> pd.DataFrame:
    baseline = (
        df[df["preprocessor"] == "none"]
        [
            [
                "dataset",
                "model",
                "map50",
                "map50_95",
            ]
        ]
        .rename(
            columns={
                "map50": "baseline_map50",
                "map50_95": "baseline_map50_95",
            }
        )
    )

    result = df.merge(
        baseline,
        on=["dataset", "model"],
        how="left",
    )

    result["delta_map50"] = (
        result["map50"]
        - result["baseline_map50"]
    )

    result["delta_map50_95"] = (
        result["map50_95"]
        - result["baseline_map50_95"]
    )

    result["relative_delta_map50_percent"] = (
        result["delta_map50"]
        / result["baseline_map50"]
        * 100
    )

    result["relative_delta_map50_95_percent"] = (
        result["delta_map50_95"]
        / result["baseline_map50_95"]
        * 100
    )

    result["improved_map50"] = (
        result["delta_map50"] > 0
    )

    return result


def build_baseline_table(
    df: pd.DataFrame,
) -> pd.DataFrame:
    baseline = df[
        df["preprocessor"] == "none"
    ].copy()

    table = baseline.pivot(
        index="dataset",
        columns="model",
        values="map50",
    )

    table = table.reindex(
        index=DATASETS,
        columns=MODELS,
    )

    table = table.rename(
        index=DATASET_DISPLAY,
        columns=MODEL_DISPLAY,
    )

    table.loc["Mean"] = table.mean()

    table["Best model"] = (
        table[
            [
                "YOLOv8s",
                "YOLO11s",
                "YOLO26s",
            ]
        ]
        .idxmax(axis=1)
    )

    return table.reset_index(
        names="Dataset"
    )


def build_map50_table(
    df: pd.DataFrame,
) -> pd.DataFrame:
    table = df.pivot_table(
        index=["dataset", "model"],
        columns="preprocessor",
        values="map50",
        aggfunc="last",
    )

    table = table.reindex(
        columns=PREPROCESSORS
    )

    table = table.reset_index()

    table["Dataset"] = (
        table["dataset"]
        .map(DATASET_DISPLAY)
    )

    table["Model"] = (
        table["model"]
        .map(MODEL_DISPLAY)
    )

    table = table[
        [
            "Dataset",
            "Model",
            *PREPROCESSORS,
        ]
    ]

    table = table.rename(
        columns=PREPROCESSOR_DISPLAY
    )

    method_columns = list(
        PREPROCESSOR_DISPLAY.values()
    )

    table["Best"] = (
        table[method_columns]
        .idxmax(axis=1)
    )

    table["Best mAP50"] = (
        table[method_columns]
        .max(axis=1)
    )

    return table


def build_map95_table(
    df: pd.DataFrame,
) -> pd.DataFrame:
    table = df.pivot_table(
        index=["dataset", "model"],
        columns="preprocessor",
        values="map50_95",
        aggfunc="last",
    )

    table = table.reindex(
        columns=PREPROCESSORS
    )

    table = table.reset_index()

    table["Dataset"] = (
        table["dataset"]
        .map(DATASET_DISPLAY)
    )

    table["Model"] = (
        table["model"]
        .map(MODEL_DISPLAY)
    )

    table = table[
        [
            "Dataset",
            "Model",
            *PREPROCESSORS,
        ]
    ]

    table = table.rename(
        columns=PREPROCESSOR_DISPLAY
    )

    return table


def build_delta_table(
    df: pd.DataFrame,
) -> pd.DataFrame:
    processed = df[
        df["preprocessor"] != "none"
    ].copy()

    table = processed.pivot_table(
        index=["dataset", "model"],
        columns="preprocessor",
        values="delta_map50",
        aggfunc="last",
    )

    methods = [
        "clahe",
        "gamma",
        "dcp",
        "retinex",
        "msrcr",
    ]

    table = table.reindex(
        columns=methods
    )

    table = table.reset_index()

    table["Dataset"] = (
        table["dataset"]
        .map(DATASET_DISPLAY)
    )

    table["Model"] = (
        table["model"]
        .map(MODEL_DISPLAY)
    )

    table = table[
        [
            "Dataset",
            "Model",
            *methods,
        ]
    ]

    table = table.rename(
        columns=PREPROCESSOR_DISPLAY
    )

    return table


def build_preprocessor_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    processed = df[
        df["preprocessor"] != "none"
    ]

    summary = (
        processed
        .groupby(
            "preprocessor",
            as_index=False,
        )
        .agg(
            mean_map50=("map50", "mean"),
            mean_map50_95=("map50_95", "mean"),
            mean_delta_map50=("delta_map50", "mean"),
            mean_delta_map50_95=(
                "delta_map50_95",
                "mean",
            ),
            median_delta_map50=(
                "delta_map50",
                "median",
            ),
            max_improvement=(
                "delta_map50",
                "max",
            ),
            worst_degradation=(
                "delta_map50",
                "min",
            ),
            improvements=(
                "improved_map50",
                "sum",
            ),
            experiments=(
                "improved_map50",
                "count",
            ),
        )
    )

    summary["degradations"] = (
        summary["experiments"]
        - summary["improvements"]
    )

    summary["improvement_rate_percent"] = (
        summary["improvements"]
        / summary["experiments"]
        * 100
    )

    summary["Method"] = (
        summary["preprocessor"]
        .map(PREPROCESSOR_DISPLAY)
    )

    summary["Rank"] = (
        summary["mean_delta_map50"]
        .rank(
            ascending=False,
            method="min",
        )
        .astype(int)
    )

    summary = summary.sort_values(
        "Rank"
    )

    return summary[
        [
            "Rank",
            "Method",
            "mean_map50",
            "mean_map50_95",
            "mean_delta_map50",
            "mean_delta_map50_95",
            "median_delta_map50",
            "max_improvement",
            "worst_degradation",
            "improvements",
            "degradations",
            "experiments",
            "improvement_rate_percent",
        ]
    ]


def build_by_model_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    processed = df[
        df["preprocessor"] != "none"
    ].copy()

    summary = (
        processed
        .groupby(
            ["model", "preprocessor"],
            as_index=False,
        )
        .agg(
            mean_map50=("map50", "mean"),
            mean_delta_map50=(
                "delta_map50",
                "mean",
            ),
            mean_delta_map50_95=(
                "delta_map50_95",
                "mean",
            ),
            improvements=(
                "improved_map50",
                "sum",
            ),
            experiments=(
                "improved_map50",
                "count",
            ),
        )
    )

    summary["Model"] = (
        summary["model"]
        .map(MODEL_DISPLAY)
    )

    summary["Method"] = (
        summary["preprocessor"]
        .map(PREPROCESSOR_DISPLAY)
    )

    summary["improvement_rate_percent"] = (
        summary["improvements"]
        / summary["experiments"]
        * 100
    )

    return summary[
        [
            "Model",
            "Method",
            "mean_map50",
            "mean_delta_map50",
            "mean_delta_map50_95",
            "improvements",
            "experiments",
            "improvement_rate_percent",
        ]
    ]


def build_by_dataset_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    processed = df[
        df["preprocessor"] != "none"
    ].copy()

    summary = (
        processed
        .groupby(
            ["dataset", "preprocessor"],
            as_index=False,
        )
        .agg(
            mean_map50=("map50", "mean"),
            mean_delta_map50=(
                "delta_map50",
                "mean",
            ),
            mean_delta_map50_95=(
                "delta_map50_95",
                "mean",
            ),
            improvements=(
                "improved_map50",
                "sum",
            ),
            experiments=(
                "improved_map50",
                "count",
            ),
        )
    )

    summary["Dataset"] = (
        summary["dataset"]
        .map(DATASET_DISPLAY)
    )

    summary["Method"] = (
        summary["preprocessor"]
        .map(PREPROCESSOR_DISPLAY)
    )

    summary["improvement_rate_percent"] = (
        summary["improvements"]
        / summary["experiments"]
        * 100
    )

    return summary[
        [
            "Dataset",
            "Method",
            "mean_map50",
            "mean_delta_map50",
            "mean_delta_map50_95",
            "improvements",
            "experiments",
            "improvement_rate_percent",
        ]
    ]


def round_tables(
    *tables: pd.DataFrame,
) -> None:
    for table in tables:
        numeric = table.select_dtypes(
            include="number"
        ).columns

        table[numeric] = (
            table[numeric]
            .round(4)
        )


def main() -> None:
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_results()

    validate_matrix(df)

    df = add_deltas(df)

    baseline = build_baseline_table(df)
    map50 = build_map50_table(df)
    map95 = build_map95_table(df)
    delta = build_delta_table(df)

    preprocessor_summary = (
        build_preprocessor_summary(df)
    )

    by_model = build_by_model_summary(df)
    by_dataset = build_by_dataset_summary(df)

    round_tables(
        baseline,
        map50,
        map95,
        delta,
        preprocessor_summary,
        by_model,
        by_dataset,
    )

    tables = {
        "01_baselines": baseline,
        "02_map50_full": map50,
        "03_map50_95_full": map95,
        "04_delta_map50": delta,
        "05_preprocessor_summary": (
            preprocessor_summary
        ),
        "06_preprocessing_by_model": (
            by_model
        ),
        "07_preprocessing_by_dataset": (
            by_dataset
        ),
    }

    for name, table in tables.items():
        path = OUTPUT / f"{name}.csv"

        table.to_csv(
            path,
            index=False,
        )

        print(f"Saved: {path}")

    excel_path = (
        OUTPUT
        / "article_experiment_tables.xlsx"
    )

    with pd.ExcelWriter(
        excel_path,
        engine="openpyxl",
    ) as writer:
        for name, table in tables.items():
            sheet = name[:31]

            table.to_excel(
                writer,
                sheet_name=sheet,
                index=False,
            )

    print(
        f"\nSaved Excel: {excel_path}"
    )

    print("\n" + "=" * 80)
    print("PREPROCESSOR SUMMARY")
    print("=" * 80)

    print(
        preprocessor_summary.to_string(
            index=False
        )
    )

    print("\n" + "=" * 80)
    print("BASELINES")
    print("=" * 80)

    print(
        baseline.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()