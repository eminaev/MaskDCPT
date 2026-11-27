from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "experiments_summary.csv"
OUTPUT_DIR = ROOT / "results" / "yolo11_preprocessing"

MODEL = "yolo11s.pt"
DATASETS = ["rtts", "dawn", "acdc"]

PREPROCESSORS = [
    "none",
    "clahe",
    "dcp",
    "gamma",
    "retinex",
    "msrcr",
]

METRICS = [
    "precision",
    "recall",
    "map50",
    "map50_95",
]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not SOURCE.exists():
        raise FileNotFoundError(f"Не найден файл: {SOURCE}")

    df = pd.read_csv(SOURCE).dropna(how="all")

    required = {
        "dataset",
        "preprocessor",
        "model",
        *METRICS,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"В CSV отсутствуют столбцы: {sorted(missing)}"
        )

    df["model"] = (
        df["model"]
        .astype(str)
        .map(lambda value: Path(value).name.lower())
    )

    df["dataset"] = df["dataset"].astype(str).str.lower()
    df["preprocessor"] = (
        df["preprocessor"].astype(str).str.lower()
    )

    df = df[
        (df["model"] == MODEL)
        & (df["dataset"].isin(DATASETS))
        & (df["preprocessor"].isin(PREPROCESSORS))
    ].copy()

    # При повторных запусках оставляем последнюю запись.
    df = df.drop_duplicates(
        subset=["dataset", "preprocessor", "model"],
        keep="last",
    )

    coverage = df.pivot_table(
        index="dataset",
        columns="preprocessor",
        values="map50",
        aggfunc="last",
    )

    print("\nПокрытие экспериментов:")
    print(coverage.notna().to_string())

    expected = {
        (dataset, preprocessor)
        for dataset in DATASETS
        for preprocessor in PREPROCESSORS
    }

    actual = set(
        zip(df["dataset"], df["preprocessor"])
    )

    missing_experiments = sorted(expected - actual)

    if missing_experiments:
        print("\nОтсутствующие эксперименты:")

        for dataset, preprocessor in missing_experiments:
            print(
                "python -m src.experiments.run "
                f"--dataset {dataset} "
                f"--preprocessor {preprocessor} "
                f"--model {MODEL}"
            )

    baseline = (
        df[df["preprocessor"] == "none"]
        [["dataset", *METRICS]]
        .rename(
            columns={
                metric: f"baseline_{metric}"
                for metric in METRICS
            }
        )
    )

    comparison = df.merge(
        baseline,
        on="dataset",
        how="left",
    )

    for metric in METRICS:
        comparison[f"delta_{metric}"] = (
            comparison[metric]
            - comparison[f"baseline_{metric}"]
        )

        comparison[f"relative_{metric}_percent"] = (
            comparison[f"delta_{metric}"]
            / comparison[f"baseline_{metric}"]
            * 100
        )

    comparison["map50_rank_dataset"] = (
        comparison.groupby("dataset")["map50"]
        .rank(ascending=False, method="min")
        .astype("Int64")
    )

    comparison["map50_95_rank_dataset"] = (
        comparison.groupby("dataset")["map50_95"]
        .rank(ascending=False, method="min")
        .astype("Int64")
    )

    comparison = comparison.sort_values(
        ["dataset", "map50_rank_dataset", "preprocessor"]
    )

    summary = (
        comparison.groupby("preprocessor", as_index=False)
        .agg(
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_map50=("map50", "mean"),
            mean_map50_95=("map50_95", "mean"),
            mean_delta_map50=("delta_map50", "mean"),
            mean_delta_map50_95=("delta_map50_95", "mean"),
            mean_relative_map50_percent=(
                "relative_map50_percent",
                "mean",
            ),
            mean_relative_map50_95_percent=(
                "relative_map50_95_percent",
                "mean",
            ),
            datasets=("dataset", "nunique"),
        )
    )

    summary["map50_rank"] = (
        summary["mean_map50"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    summary["map50_95_rank"] = (
        summary["mean_map50_95"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    summary = summary.sort_values(
        ["map50_rank", "map50_95_rank"]
    )

    winners = comparison[
        comparison["map50_rank_dataset"] == 1
    ]

    wins = (
        winners.groupby("preprocessor", as_index=False)
        .agg(dataset_wins=("dataset", "nunique"))
    )

    all_preprocessors = pd.DataFrame(
        {"preprocessor": PREPROCESSORS}
    )

    wins = all_preprocessors.merge(
        wins,
        on="preprocessor",
        how="left",
    )

    wins["dataset_wins"] = (
        wins["dataset_wins"].fillna(0).astype(int)
    )

    wins["win_rate_percent"] = (
        wins["dataset_wins"]
        / len(DATASETS)
        * 100
    )

    wins = wins.sort_values(
        "dataset_wins",
        ascending=False,
    )

    round_columns = comparison.select_dtypes(
        include="number"
    ).columns

    comparison[round_columns] = (
        comparison[round_columns].round(4)
    )

    summary_columns = summary.select_dtypes(
        include="number"
    ).columns

    summary[summary_columns] = (
        summary[summary_columns].round(4)
    )

    wins["win_rate_percent"] = (
        wins["win_rate_percent"].round(2)
    )

    comparison.to_csv(
        OUTPUT_DIR / "preprocessing_by_dataset.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "preprocessing_summary.csv",
        index=False,
    )

    wins.to_csv(
        OUTPUT_DIR / "preprocessing_wins.csv",
        index=False,
    )

    print("\n" + "=" * 80)
    print("YOLO11S PREPROCESSING COMPARISON")
    print("=" * 80)

    print("\nСредние результаты:")
    print(summary.to_string(index=False))

    print("\nПобеды по датасетам:")
    print(wins.to_string(index=False))

    print("\nЛучший метод на каждом датасете:")

    best_by_dataset = comparison[
        comparison["map50_rank_dataset"] == 1
    ][
        [
            "dataset",
            "preprocessor",
            "map50",
            "map50_95",
            "delta_map50",
            "delta_map50_95",
        ]
    ]

    print(best_by_dataset.to_string(index=False))

    print(f"\nРезультаты сохранены в: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()