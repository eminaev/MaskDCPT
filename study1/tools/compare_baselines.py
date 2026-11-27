from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_CSV = PROJECT_ROOT / "results" / "experiments_summary.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "baseline_comparison"
TABLES_DIR = OUTPUT_DIR / "tables"
PLOTS_DIR = OUTPUT_DIR / "plots"

MODELS = [
    "yolov8s.pt",
    "yolo11s.pt",
    "yolo26s.pt",
]

MODEL_NAMES = {
    "yolov8s.pt": "YOLOv8s",
    "yolo11s.pt": "YOLO11s",
    "yolo26s.pt": "YOLO26s",
}

DATASET_NAMES = {
    "rtts": "RTTS",
    "dawn": "DAWN",
    "acdc": "ACDC",
    "coco": "COCO val2017",
    "bdd100k_coco": "BDD100K",
}


def prepare_directories() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def normalize_model_name(value: str) -> str:
    return Path(str(value)).name.lower()


def load_baselines() -> pd.DataFrame:
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(f"CSV not found: {SOURCE_CSV}")

    df = pd.read_csv(SOURCE_CSV).dropna(how="all")

    required_columns = {
        "dataset",
        "preprocessor",
        "model",
        "precision",
        "recall",
        "map50",
        "map50_95",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    df["model"] = df["model"].map(normalize_model_name)

    df = df[
        (df["preprocessor"] == "none")
        & (df["model"].isin(MODELS))
    ].copy()

    # Исключаем старый BDD100K с неправильным mapping классов.
    df = df[df["dataset"] != "bdd100k"].copy()

    df = df.drop_duplicates(
        subset=["dataset", "model", "preprocessor"],
        keep="last",
    )

    df["model_display"] = (
        df["model"].map(MODEL_NAMES).fillna(df["model"])
    )

    df["dataset_display"] = (
        df["dataset"].map(DATASET_NAMES).fillna(df["dataset"])
    )

    return df


def keep_common_datasets(df: pd.DataFrame) -> pd.DataFrame:
    model_counts = df.groupby("dataset")["model"].nunique()

    common_datasets = model_counts[
        model_counts == len(MODELS)
    ].index

    excluded = model_counts[
        model_counts != len(MODELS)
    ]

    if not excluded.empty:
        print("\nDatasets excluded because not all models were tested:")

        for dataset, count in excluded.items():
            tested_models = sorted(
                df[df["dataset"] == dataset]["model_display"].unique()
            )

            print(
                f"- {dataset}: {count}/{len(MODELS)} models; "
                f"{tested_models}"
            )

    result = df[
        df["dataset"].isin(common_datasets)
    ].copy()

    print(
        f"\nCommon datasets used: "
        f"{result['dataset'].nunique()}"
    )

    print(
        sorted(result["dataset_display"].unique())
    )

    if result.empty:
        raise RuntimeError(
            "No datasets contain results for all three models."
        )

    return result


def build_metric_table(
    df: pd.DataFrame,
    metric: str,
    display_name: str,
) -> pd.DataFrame:
    pivot = df.pivot_table(
        index="dataset_display",
        columns="model_display",
        values=metric,
        aggfunc="last",
    )

    desired_columns = [
        MODEL_NAMES[model]
        for model in MODELS
        if MODEL_NAMES[model] in pivot.columns
    ]

    pivot = pivot[desired_columns].reset_index()
    pivot.columns.name = None

    pivot = pivot.rename(
        columns={"dataset_display": "Dataset"}
    )

    pivot["Best model"] = pivot[desired_columns].idxmax(axis=1)
    pivot[f"Best {display_name}"] = pivot[desired_columns].max(axis=1)

    numeric_columns = pivot.select_dtypes(include="number").columns
    pivot[numeric_columns] = pivot[numeric_columns].round(4)

    return pivot


def build_model_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["model", "model_display"], as_index=False)
        .agg(
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_map50=("map50", "mean"),
            mean_map50_95=("map50_95", "mean"),
            median_map50=("map50", "median"),
            min_map50=("map50", "min"),
            max_map50=("map50", "max"),
            datasets=("dataset", "nunique"),
        )
    )

    summary["rank_map50"] = (
        summary["mean_map50"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    summary["rank_map50_95"] = (
        summary["mean_map50_95"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    summary = summary.sort_values(
        ["rank_map50", "rank_map50_95"]
    )

    summary = summary.rename(
        columns={
            "model_display": "Model",
            "mean_precision": "Mean precision",
            "mean_recall": "Mean recall",
            "mean_map50": "Mean mAP50",
            "mean_map50_95": "Mean mAP50-95",
            "median_map50": "Median mAP50",
            "min_map50": "Minimum mAP50",
            "max_map50": "Maximum mAP50",
            "datasets": "Datasets",
            "rank_map50": "mAP50 rank",
            "rank_map50_95": "mAP50-95 rank",
        }
    )

    result = summary[
        [
            "mAP50 rank",
            "mAP50-95 rank",
            "Model",
            "Mean precision",
            "Mean recall",
            "Mean mAP50",
            "Mean mAP50-95",
            "Median mAP50",
            "Minimum mAP50",
            "Maximum mAP50",
            "Datasets",
        ]
    ].copy()

    for column in [
        "Mean precision",
        "Mean recall",
        "Mean mAP50",
        "Mean mAP50-95",
        "Median mAP50",
        "Minimum mAP50",
        "Maximum mAP50",
    ]:
        result[column] = result[column].round(4)

    return result


def build_wins_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for dataset, group in df.groupby("dataset"):
        best_map50 = group["map50"].max()

        winners = group[
            np.isclose(
                group["map50"],
                best_map50,
                rtol=1e-9,
                atol=1e-12,
            )
        ]

        win_credit = 1.0 / len(winners)

        for _, winner in winners.iterrows():
            rows.append(
                {
                    "model": winner["model"],
                    "model_display": winner["model_display"],
                    "win_credit": win_credit,
                }
            )

    wins = pd.DataFrame(rows)

    summary = (
        wins.groupby(
            ["model", "model_display"],
            as_index=False,
        )
        .agg(wins=("win_credit", "sum"))
    )

    all_models = pd.DataFrame(
        {
            "model": MODELS,
            "model_display": [
                MODEL_NAMES[model] for model in MODELS
            ],
        }
    )

    summary = all_models.merge(
        summary,
        on=["model", "model_display"],
        how="left",
    )

    summary["wins"] = summary["wins"].fillna(0)
    summary["win_rate_percent"] = (
        summary["wins"] / df["dataset"].nunique() * 100
    )

    summary = summary.sort_values(
        "wins",
        ascending=False,
    )

    summary = summary.rename(
        columns={
            "model_display": "Model",
            "wins": "Dataset wins",
            "win_rate_percent": "Win rate, %",
        }
    )

    result = summary[
        ["Model", "Dataset wins", "Win rate, %"]
    ].copy()

    result["Dataset wins"] = result["Dataset wins"].round(2)
    result["Win rate, %"] = result["Win rate, %"].round(2)

    return result


def save_table(df: pd.DataFrame, name: str) -> None:
    csv_path = TABLES_DIR / f"{name}.csv"
    md_path = TABLES_DIR / f"{name}.md"

    df.to_csv(csv_path, index=False)

    md_path.write_text(
        df.to_markdown(index=False),
        encoding="utf-8",
    )

    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")


def save_figure(fig: plt.Figure, name: str) -> None:
    png_path = PLOTS_DIR / f"{name}.png"
    pdf_path = PLOTS_DIR / f"{name}.pdf"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def plot_dataset_comparison(
    map50_table: pd.DataFrame,
) -> None:
    model_columns = [
        MODEL_NAMES[model]
        for model in MODELS
        if MODEL_NAMES[model] in map50_table.columns
    ]

    x = np.arange(len(map50_table))
    width = 0.8 / len(model_columns)

    fig, ax = plt.subplots(figsize=(11, 6))

    for index, model in enumerate(model_columns):
        offset = (
            index - (len(model_columns) - 1) / 2
        ) * width

        bars = ax.bar(
            x + offset,
            map50_table[model],
            width,
            label=model,
        )

        for bar, value in zip(
            bars,
            map50_table[model],
        ):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_title(
        "Сравнение baseline-моделей на общих датасетах"
    )
    ax.set_xlabel("Датасет")
    ax.set_ylabel("mAP50")
    ax.set_xticks(x)
    ax.set_xticklabels(
        map50_table["Dataset"],
        rotation=15,
        ha="right",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    save_figure(
        fig,
        "baseline_map50_by_dataset",
    )


def plot_mean_metrics(
    summary: pd.DataFrame,
) -> None:
    models = summary["Model"].tolist()
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bars_map50 = ax.bar(
        x - width / 2,
        summary["Mean mAP50"],
        width,
        label="mAP50",
    )

    bars_map95 = ax.bar(
        x + width / 2,
        summary["Mean mAP50-95"],
        width,
        label="mAP50-95",
    )

    ax.set_title(
        "Средние baseline-метрики моделей"
    )
    ax.set_xlabel("Модель")
    ax.set_ylabel("Значение метрики")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    for bars in [bars_map50, bars_map95]:
        for bar in bars:
            value = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.005,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    save_figure(
        fig,
        "baseline_mean_metrics",
    )


def plot_wins(wins: pd.DataFrame) -> None:
    ordered = wins.sort_values(
        "Dataset wins",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.barh(
        ordered["Model"],
        ordered["Dataset wins"],
    )

    ax.set_title(
        "Количество побед моделей на общих датасетах"
    )
    ax.set_xlabel("Число датасетов с лучшим mAP50")
    ax.set_ylabel("Модель")
    ax.grid(axis="x", alpha=0.25)

    for bar, value in zip(
        bars,
        ordered["Dataset wins"],
    ):
        ax.text(
            value + 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}",
            va="center",
        )

    save_figure(fig, "baseline_dataset_wins")


def build_report(
    summary: pd.DataFrame,
    map50_table: pd.DataFrame,
    wins: pd.DataFrame,
) -> None:
    winner = summary.iloc[0]

    lines = [
        "# Сравнение baseline-моделей",
        "",
        (
            "В сравнении используются только результаты без "
            "предобработки (`preprocessor=none`) и только датасеты, "
            "на которых протестированы все три модели."
        ),
        "",
        "## Средние показатели",
        "",
        summary.to_markdown(index=False),
        "",
        "## mAP50 по датасетам",
        "",
        map50_table.to_markdown(index=False),
        "",
        "## Количество побед",
        "",
        wins.to_markdown(index=False),
        "",
        "## Вывод",
        "",
        (
            f"По среднему mAP50 среди общих датасетов лидирует "
            f"**{winner['Model']}** со значением "
            f"**{winner['Mean mAP50']:.4f}**."
        ),
        "",
        (
            "При окончательном выборе модели также необходимо "
            "учитывать mAP50-95, скорость инференса, количество "
            "параметров и вычислительную сложность."
        ),
    ]

    report_path = OUTPUT_DIR / "baseline_comparison_report.md"

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"Saved: {report_path}")


def main() -> None:
    prepare_directories()

    baselines = load_baselines()
    common = keep_common_datasets(baselines)

    map50_table = build_metric_table(
        common,
        metric="map50",
        display_name="mAP50",
    )

    map95_table = build_metric_table(
        common,
        metric="map50_95",
        display_name="mAP50-95",
    )

    summary = build_model_summary(common)
    wins = build_wins_table(common)

    save_table(map50_table, "baseline_map50")
    save_table(map95_table, "baseline_map50_95")
    save_table(summary, "baseline_model_summary")
    save_table(wins, "baseline_model_wins")

    plot_dataset_comparison(map50_table)
    plot_mean_metrics(summary)
    plot_wins(wins)

    build_report(
        summary=summary,
        map50_table=map50_table,
        wins=wins,
    )

    print("\n" + "=" * 80)
    print("BASELINE COMPARISON")
    print("=" * 80)

    print("\nModel summary:")
    print(summary.to_string(index=False))

    print("\nmAP50 by dataset:")
    print(map50_table.to_string(index=False))

    print("\nWins:")
    print(wins.to_string(index=False))

    print(f"\nResults: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()