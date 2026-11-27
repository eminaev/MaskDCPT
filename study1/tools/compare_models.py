from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables" / "model_comparison"
PLOTS_DIR = RESULTS_DIR / "plots" / "model_comparison"
ANALYZED_DIR = RESULTS_DIR / "analyzed"

REAL_RESULTS_PATH = RESULTS_DIR / "experiments_summary.csv"
EXTERNAL_RESULTS_PATH = RESULTS_DIR / "external_corruptions_summary.csv"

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
    "coco": "COCO val2017",
    "bdd100k": "BDD100K (old mapping)",
    "bdd100k_coco": "BDD100K",
    "coco_c": "COCO-C",
}

PREPROCESSOR_ORDER = [
    "none",
    "clahe",
    "gamma",
    "dcp",
    "retinex",
    "msrcr",
]

GENERATED_DATASETS = [
    "coco",
    "acdc",
]


def ensure_directories() -> None:
    for path in [
        TABLES_DIR,
        PLOTS_DIR,
        ANALYZED_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"[SKIP] File not found: {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)
    return df.dropna(how="all")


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


def normalize_model_name(value: str) -> str:
    return Path(str(value)).name.lower()


def prepare_real_results() -> pd.DataFrame:
    df = read_csv(REAL_RESULTS_PATH)

    if df.empty:
        return df

    required = {
        "dataset",
        "preprocessor",
        "model",
        "precision",
        "recall",
        "map50",
        "map50_95",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {REAL_RESULTS_PATH}: "
            f"{sorted(missing)}"
        )

    df = df.copy()
    df["model"] = df["model"].map(normalize_model_name)

    df = df[df["model"].isin(MODELS)].copy()

    df = df.drop_duplicates(
        subset=[
            "dataset",
            "preprocessor",
            "model",
        ],
        keep="last",
    )

    # Старый BDD100K с локальной нумерацией классов нельзя
    # корректно сравнивать с COCO-pretrained моделями.
    if "bdd100k_coco" in df["dataset"].unique():
        df = df[df["dataset"] != "bdd100k"].copy()

    df["model_display"] = (
        df["model"]
        .map(MODEL_DISPLAY)
        .fillna(df["model"])
    )

    df["dataset_display"] = (
        df["dataset"]
        .map(DATASET_DISPLAY)
        .fillna(df["dataset"])
    )

    return df.reset_index(drop=True)


def prepare_generated_results() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    for dataset in GENERATED_DATASETS:
        for model in MODELS:
            model_stem = Path(model).stem

            path = (
                RESULTS_DIR
                / f"{dataset}_corruptions_{model_stem}.csv"
            )

            df = read_csv(path)

            if df.empty:
                continue

            required = {
                "dataset",
                "corruption",
                "severity",
                "model",
                "map50",
                "map50_95",
            }

            missing = required - set(df.columns)

            if missing:
                print(
                    f"[SKIP] Invalid schema in {path}: "
                    f"missing {sorted(missing)}"
                )
                continue

            df = df.copy()
            df["model"] = df["model"].map(
                normalize_model_name
            )

            df = df[df["model"].isin(MODELS)]

            frames.append(df)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)

    result = result.drop_duplicates(
        subset=[
            "dataset",
            "corruption",
            "severity",
            "model",
        ],
        keep="last",
    )

    result["severity"] = pd.to_numeric(
        result["severity"],
        errors="coerce",
    )

    result["model_display"] = (
        result["model"]
        .map(MODEL_DISPLAY)
        .fillna(result["model"])
    )

    result["dataset_display"] = (
        result["dataset"]
        .map(DATASET_DISPLAY)
        .fillna(result["dataset"])
    )

    return result.reset_index(drop=True)


def prepare_external_results() -> pd.DataFrame:
    df = read_csv(EXTERNAL_RESULTS_PATH)

    if df.empty:
        return df

    required = {
        "dataset",
        "corruption",
        "level",
        "model",
        "map50",
        "map50_95",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {EXTERNAL_RESULTS_PATH}: "
            f"{sorted(missing)}"
        )

    df = df.copy()
    df["model"] = df["model"].map(normalize_model_name)

    df = df[df["model"].isin(MODELS)].copy()

    df = df.drop_duplicates(
        subset=[
            "dataset",
            "corruption",
            "level",
            "model",
        ],
        keep="last",
    )

    df["level"] = pd.to_numeric(
        df["level"],
        errors="coerce",
    )

    df["model_display"] = (
        df["model"]
        .map(MODEL_DISPLAY)
        .fillna(df["model"])
    )

    df["dataset_display"] = (
        df["dataset"]
        .map(DATASET_DISPLAY)
        .fillna(df["dataset"])
    )

    return df.reset_index(drop=True)


def build_clean_baseline_table(
    real_df: pd.DataFrame,
) -> pd.DataFrame:
    if real_df.empty:
        return pd.DataFrame()

    clean = real_df[
        real_df["preprocessor"] == "none"
    ].copy()

    pivot = clean.pivot_table(
        index="dataset_display",
        columns="model_display",
        values="map50",
        aggfunc="last",
    )

    desired_columns = [
        MODEL_DISPLAY[model]
        for model in MODELS
        if MODEL_DISPLAY[model] in pivot.columns
    ]

    pivot = pivot.reindex(columns=desired_columns)
    pivot = pivot.reset_index()
    pivot.columns.name = None

    pivot = pivot.rename(
        columns={
            "dataset_display": "Dataset",
        }
    )

    numeric = pivot.select_dtypes(
        include="number"
    ).columns

    pivot[numeric] = pivot[numeric].round(4)

    return pivot


def build_clean_model_summary(
    real_df: pd.DataFrame,
) -> pd.DataFrame:
    if real_df.empty:
        return pd.DataFrame()

    clean = real_df[
        real_df["preprocessor"] == "none"
    ].copy()

    summary = (
        clean.groupby(
            ["model", "model_display"],
            as_index=False,
        )
        .agg(
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_map50=("map50", "mean"),
            mean_map50_95=("map50_95", "mean"),
            datasets=("dataset", "nunique"),
        )
    )

    summary = summary.sort_values(
        "mean_map50",
        ascending=False,
    )

    summary["rank_clean"] = (
        summary["mean_map50"]
        .rank(
            ascending=False,
            method="min",
        )
        .astype(int)
    )

    summary = summary.rename(
        columns={
            "model_display": "Model",
            "mean_precision": "Mean precision",
            "mean_recall": "Mean recall",
            "mean_map50": "Mean mAP50",
            "mean_map50_95": "Mean mAP50-95",
            "datasets": "Datasets",
            "rank_clean": "Clean rank",
        }
    )

    result = summary[
        [
            "Clean rank",
            "Model",
            "Mean precision",
            "Mean recall",
            "Mean mAP50",
            "Mean mAP50-95",
            "Datasets",
        ]
    ].copy()

    numeric = result.select_dtypes(
        include="number"
    ).columns

    for column in numeric:
        if column not in ["Clean rank", "Datasets"]:
            result[column] = result[column].round(4)

    return result


def get_clean_baselines(
    real_df: pd.DataFrame,
) -> pd.DataFrame:
    if real_df.empty:
        return pd.DataFrame()

    return real_df[
        real_df["preprocessor"] == "none"
    ][
        [
            "dataset",
            "model",
            "map50",
            "map50_95",
        ]
    ].rename(
        columns={
            "map50": "clean_map50",
            "map50_95": "clean_map50_95",
        }
    )


def add_generated_robustness(
    generated_df: pd.DataFrame,
    real_df: pd.DataFrame,
) -> pd.DataFrame:
    if generated_df.empty:
        return pd.DataFrame()

    baselines = get_clean_baselines(real_df)

    merged = generated_df.merge(
        baselines,
        on=[
            "dataset",
            "model",
        ],
        how="left",
        validate="many_to_one",
    )

    merged["absolute_drop_map50"] = (
        merged["clean_map50"]
        - merged["map50"]
    )

    merged["relative_drop_percent"] = (
        merged["absolute_drop_map50"]
        / merged["clean_map50"]
        * 100
    )

    merged["robustness"] = (
        merged["map50"]
        / merged["clean_map50"]
    )

    return merged


def add_external_robustness(
    external_df: pd.DataFrame,
    real_df: pd.DataFrame,
) -> pd.DataFrame:
    if external_df.empty:
        return pd.DataFrame()

    baselines = get_clean_baselines(real_df).copy()

    # COCO-C использует clean COCO как baseline.
    external = external_df.copy()
    external["clean_dataset"] = external["dataset"].replace(
        {
            "coco_c": "coco",
            "bdd100k_c": "bdd100k_coco",
        }
    )

    baselines = baselines.rename(
        columns={
            "dataset": "clean_dataset",
        }
    )

    merged = external.merge(
        baselines,
        on=[
            "clean_dataset",
            "model",
        ],
        how="left",
        validate="many_to_one",
    )

    merged["absolute_drop_map50"] = (
        merged["clean_map50"]
        - merged["map50"]
    )

    merged["relative_drop_percent"] = (
        merged["absolute_drop_map50"]
        / merged["clean_map50"]
        * 100
    )

    merged["robustness"] = (
        merged["map50"]
        / merged["clean_map50"]
    )

    return merged


def build_robustness_summary(
    generated: pd.DataFrame,
    external: pd.DataFrame,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    if not generated.empty:
        generated_copy = generated.copy()
        generated_copy["source"] = "generated"
        frames.append(generated_copy)

    if not external.empty:
        external_copy = external.copy()
        external_copy["source"] = "external"
        frames.append(external_copy)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )

    combined = combined[
        combined["robustness"].notna()
    ].copy()

    summary = (
        combined.groupby(
            ["model", "model_display"],
            as_index=False,
        )
        .agg(
            mean_corrupted_map50=("map50", "mean"),
            mean_robustness=("robustness", "mean"),
            median_robustness=("robustness", "median"),
            worst_robustness=("robustness", "min"),
            mean_relative_drop_percent=(
                "relative_drop_percent",
                "mean",
            ),
            experiments=("robustness", "count"),
        )
    )

    summary["robustness_rank"] = (
        summary["mean_robustness"]
        .rank(
            ascending=False,
            method="min",
        )
        .astype(int)
    )

    summary = summary.sort_values(
        "mean_robustness",
        ascending=False,
    )

    summary = summary.rename(
        columns={
            "model_display": "Model",
            "mean_corrupted_map50": "Mean corrupted mAP50",
            "mean_robustness": "Mean robustness",
            "median_robustness": "Median robustness",
            "worst_robustness": "Worst robustness",
            "mean_relative_drop_percent": "Mean relative drop, %",
            "experiments": "Experiments",
            "robustness_rank": "Robustness rank",
        }
    )

    result = summary[
        [
            "Robustness rank",
            "Model",
            "Mean corrupted mAP50",
            "Mean robustness",
            "Median robustness",
            "Worst robustness",
            "Mean relative drop, %",
            "Experiments",
        ]
    ].copy()

    for column in [
        "Mean corrupted mAP50",
        "Mean robustness",
        "Median robustness",
        "Worst robustness",
        "Mean relative drop, %",
    ]:
        result[column] = result[column].round(4)

    return result


def build_preprocessing_gain_summary(
    real_df: pd.DataFrame,
) -> pd.DataFrame:
    if real_df.empty:
        return pd.DataFrame()

    baselines = (
        real_df[
            real_df["preprocessor"] == "none"
        ][
            [
                "dataset",
                "model",
                "map50",
            ]
        ]
        .rename(
            columns={
                "map50": "baseline_map50",
            }
        )
    )

    merged = real_df.merge(
        baselines,
        on=[
            "dataset",
            "model",
        ],
        how="left",
        validate="many_to_one",
    )

    merged["delta_map50"] = (
        merged["map50"]
        - merged["baseline_map50"]
    )

    processed = merged[
        merged["preprocessor"] != "none"
    ].copy()

    summary = (
        processed.groupby(
            [
                "model_display",
                "preprocessor",
            ],
            as_index=False,
        )
        .agg(
            mean_delta_map50=("delta_map50", "mean"),
            max_delta_map50=("delta_map50", "max"),
            min_delta_map50=("delta_map50", "min"),
            improved_datasets=(
                "delta_map50",
                lambda values: int((values > 0).sum()),
            ),
            evaluated_datasets=("dataset", "nunique"),
        )
    )

    summary["improvement_rate_percent"] = (
        summary["improved_datasets"]
        / summary["evaluated_datasets"]
        * 100
    )

    summary = summary.rename(
        columns={
            "model_display": "Model",
            "preprocessor": "Preprocessor",
            "mean_delta_map50": "Mean delta mAP50",
            "max_delta_map50": "Max delta mAP50",
            "min_delta_map50": "Min delta mAP50",
            "improved_datasets": "Improved datasets",
            "evaluated_datasets": "Evaluated datasets",
            "improvement_rate_percent": "Improvement rate, %",
        }
    )

    for column in [
        "Mean delta mAP50",
        "Max delta mAP50",
        "Min delta mAP50",
        "Improvement rate, %",
    ]:
        summary[column] = summary[column].round(4)

    return summary.sort_values(
        [
            "Model",
            "Mean delta mAP50",
        ],
        ascending=[
            True,
            False,
        ],
    )


def build_model_wins(
    real_df: pd.DataFrame,
    generated: pd.DataFrame,
    external: pd.DataFrame,
) -> pd.DataFrame:
    conditions: list[pd.DataFrame] = []

    if not real_df.empty:
        clean = real_df[
            real_df["preprocessor"] == "none"
        ].copy()

        clean["condition"] = (
            "clean:"
            + clean["dataset"].astype(str)
        )

        conditions.append(
            clean[
                [
                    "condition",
                    "model",
                    "model_display",
                    "map50",
                ]
            ]
        )

    if not generated.empty:
        gen = generated.copy()

        gen["condition"] = (
            "generated:"
            + gen["dataset"].astype(str)
            + ":"
            + gen["corruption"].astype(str)
            + ":"
            + gen["severity"].astype(str)
        )

        conditions.append(
            gen[
                [
                    "condition",
                    "model",
                    "model_display",
                    "map50",
                ]
            ]
        )

    if not external.empty:
        ext = external.copy()

        ext["condition"] = (
            "external:"
            + ext["dataset"].astype(str)
            + ":"
            + ext["corruption"].astype(str)
            + ":"
            + ext["level"].astype(str)
        )

        conditions.append(
            ext[
                [
                    "condition",
                    "model",
                    "model_display",
                    "map50",
                ]
            ]
        )

    if not conditions:
        return pd.DataFrame()

    combined = pd.concat(
        conditions,
        ignore_index=True,
    )

    winners: list[pd.DataFrame] = []

    for _, group in combined.groupby("condition"):
        maximum = group["map50"].max()

        winner_rows = group[
            np.isclose(
                group["map50"],
                maximum,
                rtol=1e-9,
                atol=1e-12,
            )
        ].copy()

        winner_rows["win_credit"] = (
            1.0 / len(winner_rows)
        )

        winners.append(winner_rows)

    winner_df = pd.concat(
        winners,
        ignore_index=True,
    )

    summary = (
        winner_df.groupby(
            ["model", "model_display"],
            as_index=False,
        )
        .agg(
            wins=("win_credit", "sum"),
            winning_conditions=("condition", "count"),
        )
    )

    all_models = pd.DataFrame(
        {
            "model": MODELS,
            "model_display": [
                MODEL_DISPLAY[model]
                for model in MODELS
            ],
        }
    )

    summary = all_models.merge(
        summary,
        on=[
            "model",
            "model_display",
        ],
        how="left",
    )

    summary[
        [
            "wins",
            "winning_conditions",
        ]
    ] = summary[
        [
            "wins",
            "winning_conditions",
        ]
    ].fillna(0)

    total_conditions = combined[
        "condition"
    ].nunique()

    summary["win_rate_percent"] = (
        summary["wins"]
        / total_conditions
        * 100
    )

    summary = summary.sort_values(
        "wins",
        ascending=False,
    )

    summary = summary.rename(
        columns={
            "model_display": "Model",
            "wins": "Wins",
            "winning_conditions": "Winning conditions",
            "win_rate_percent": "Win rate, %",
        }
    )

    result = summary[
        [
            "Model",
            "Wins",
            "Winning conditions",
            "Win rate, %",
        ]
    ].copy()

    result["Wins"] = result["Wins"].round(2)
    result["Win rate, %"] = result[
        "Win rate, %"
    ].round(2)

    return result


def build_overall_ranking(
    clean_summary: pd.DataFrame,
    robustness_summary: pd.DataFrame,
    wins: pd.DataFrame,
) -> pd.DataFrame:
    if clean_summary.empty:
        return pd.DataFrame()

    result = clean_summary[
        [
            "Model",
            "Mean mAP50",
        ]
    ].copy()

    if not robustness_summary.empty:
        result = result.merge(
            robustness_summary[
                [
                    "Model",
                    "Mean robustness",
                    "Mean relative drop, %",
                ]
            ],
            on="Model",
            how="left",
        )

    if not wins.empty:
        result = result.merge(
            wins[
                [
                    "Model",
                    "Wins",
                    "Win rate, %",
                ]
            ],
            on="Model",
            how="left",
        )

    # Нормализация внутри сравниваемых моделей.
    result["Clean score"] = (
        result["Mean mAP50"]
        / result["Mean mAP50"].max()
    )

    if "Mean robustness" in result.columns:
        result["Robustness score"] = (
            result["Mean robustness"]
            / result["Mean robustness"].max()
        )
    else:
        result["Robustness score"] = np.nan

    if "Wins" in result.columns and result["Wins"].max() > 0:
        result["Win score"] = (
            result["Wins"]
            / result["Wins"].max()
        )
    else:
        result["Win score"] = np.nan

    # Итоговый балл:
    # 50% clean accuracy,
    # 35% robustness,
    # 15% wins.
    weights = {
        "Clean score": 0.50,
        "Robustness score": 0.35,
        "Win score": 0.15,
    }

    weighted_sum = pd.Series(
        0.0,
        index=result.index,
    )

    weight_sum = pd.Series(
        0.0,
        index=result.index,
    )

    for column, weight in weights.items():
        available = result[column].notna()

        weighted_sum.loc[available] += (
            result.loc[available, column]
            * weight
        )

        weight_sum.loc[available] += weight

    result["Overall score"] = (
        weighted_sum / weight_sum
    )

    result["Overall score, %"] = (
        result["Overall score"] * 100
    )

    result["Overall rank"] = (
        result["Overall score"]
        .rank(
            ascending=False,
            method="min",
        )
        .astype(int)
    )

    result = result.sort_values(
        "Overall rank"
    )

    output_columns = [
        "Overall rank",
        "Model",
        "Mean mAP50",
    ]

    for column in [
        "Mean robustness",
        "Mean relative drop, %",
        "Wins",
        "Win rate, %",
    ]:
        if column in result.columns:
            output_columns.append(column)

    output_columns.append(
        "Overall score, %"
    )

    output = result[
        output_columns
    ].copy()

    for column in output.select_dtypes(
        include="number"
    ).columns:
        if column != "Overall rank":
            output[column] = output[column].round(4)

    return output


def plot_clean_baseline(
    clean_table: pd.DataFrame,
) -> None:
    if clean_table.empty:
        return

    model_columns = [
        MODEL_DISPLAY[model]
        for model in MODELS
        if MODEL_DISPLAY[model]
        in clean_table.columns
    ]

    x = np.arange(len(clean_table))
    width = 0.8 / max(len(model_columns), 1)

    fig, ax = plt.subplots(
        figsize=(11, 6),
    )

    for index, model in enumerate(model_columns):
        offset = (
            index
            - (len(model_columns) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            clean_table[model],
            width,
            label=model,
        )

    ax.set_title(
        "Сравнение моделей на исходных датасетах"
    )
    ax.set_xlabel("Датасет")
    ax.set_ylabel("mAP50")
    ax.set_xticks(x)
    ax.set_xticklabels(
        clean_table["Dataset"],
        rotation=20,
        ha="right",
    )
    ax.grid(
        axis="y",
        alpha=0.25,
    )
    ax.legend()

    save_figure(
        fig,
        "models_clean_map50_comparison",
    )


def plot_model_summary(
    summary: pd.DataFrame,
) -> None:
    if summary.empty:
        return

    ordered = summary.sort_values(
        "Mean mAP50",
        ascending=True,
    )

    fig, ax = plt.subplots(
        figsize=(8.5, 5.5),
    )

    ax.barh(
        ordered["Model"],
        ordered["Mean mAP50"],
    )

    ax.set_title(
        "Средний mAP50 моделей на исходных датасетах"
    )
    ax.set_xlabel("Средний mAP50")
    ax.set_ylabel("Модель")
    ax.grid(
        axis="x",
        alpha=0.25,
    )

    for index, value in enumerate(
        ordered["Mean mAP50"]
    ):
        ax.text(
            value + 0.003,
            index,
            f"{value:.4f}",
            va="center",
        )

    save_figure(
        fig,
        "models_mean_clean_map50",
    )


def plot_robustness(
    summary: pd.DataFrame,
) -> None:
    if summary.empty:
        return

    ordered = summary.sort_values(
        "Mean robustness",
        ascending=True,
    )

    fig, ax = plt.subplots(
        figsize=(8.5, 5.5),
    )

    ax.barh(
        ordered["Model"],
        ordered["Mean robustness"],
    )

    ax.set_title(
        "Средняя устойчивость моделей к деградациям"
    )
    ax.set_xlabel(
        "mAP50 на деградированных данных / clean mAP50"
    )
    ax.set_ylabel("Модель")
    ax.grid(
        axis="x",
        alpha=0.25,
    )

    for index, value in enumerate(
        ordered["Mean robustness"]
    ):
        ax.text(
            value + 0.005,
            index,
            f"{value:.3f}",
            va="center",
        )

    save_figure(
        fig,
        "models_mean_robustness",
    )


def plot_wins(
    wins: pd.DataFrame,
) -> None:
    if wins.empty:
        return

    ordered = wins.sort_values(
        "Wins",
        ascending=True,
    )

    fig, ax = plt.subplots(
        figsize=(8.5, 5.5),
    )

    ax.barh(
        ordered["Model"],
        ordered["Wins"],
    )

    ax.set_title(
        "Количество побед моделей по экспериментальным условиям"
    )
    ax.set_xlabel("Число побед")
    ax.set_ylabel("Модель")
    ax.grid(
        axis="x",
        alpha=0.25,
    )

    for index, value in enumerate(
        ordered["Wins"]
    ):
        ax.text(
            value + 0.2,
            index,
            f"{value:.1f}",
            va="center",
        )

    save_figure(
        fig,
        "models_wins",
    )


def plot_corruption_curves(
    generated: pd.DataFrame,
) -> None:
    if generated.empty:
        return

    for dataset, dataset_group in generated.groupby(
        "dataset_display"
    ):
        for corruption, group in dataset_group.groupby(
            "corruption"
        ):
            fig, ax = plt.subplots(
                figsize=(8, 5.5),
            )

            for model in MODELS:
                model_group = group[
                    group["model"] == model
                ].sort_values("severity")

                if model_group.empty:
                    continue

                ax.plot(
                    model_group["severity"],
                    model_group["map50"],
                    marker="o",
                    linewidth=2,
                    markersize=7,
                    label=MODEL_DISPLAY[model],
                )

            ax.set_title(
                f"{dataset}: {corruption}"
            )
            ax.set_xlabel(
                "Уровень деградации"
            )
            ax.set_ylabel("mAP50")
            ax.set_xticks(
                sorted(
                    group["severity"]
                    .dropna()
                    .unique()
                )
            )
            ax.grid(alpha=0.25)
            ax.legend()

            safe_dataset = (
                dataset.lower()
                .replace(" ", "_")
            )

            save_figure(
                fig,
                f"{safe_dataset}_{corruption}_models",
            )


def build_markdown_report(
    overall: pd.DataFrame,
    clean_summary: pd.DataFrame,
    robustness_summary: pd.DataFrame,
    wins: pd.DataFrame,
) -> None:
    lines = [
        "# Сравнение YOLOv8s, YOLO11s и YOLO26s",
        "",
    ]

    if not overall.empty:
        lines.extend(
            [
                "## Итоговый рейтинг",
                "",
                overall.to_markdown(index=False),
                "",
            ]
        )

    if not clean_summary.empty:
        lines.extend(
            [
                "## Точность на исходных данных",
                "",
                clean_summary.to_markdown(index=False),
                "",
            ]
        )

    if not robustness_summary.empty:
        lines.extend(
            [
                "## Устойчивость к деградациям",
                "",
                robustness_summary.to_markdown(index=False),
                "",
            ]
        )

    if not wins.empty:
        lines.extend(
            [
                "## Количество побед",
                "",
                wins.to_markdown(index=False),
                "",
            ]
        )

    if not overall.empty:
        best = overall.iloc[0]

        lines.extend(
            [
                "## Предварительный вывод",
                "",
                (
                    f"По используемой интегральной оценке первое место "
                    f"заняла модель **{best['Model']}** с итоговым "
                    f"баллом **{best['Overall score, %']:.2f}%**."
                ),
                "",
                (
                    "Интегральный рейтинг не заменяет анализ отдельных "
                    "метрик. Для итогового вывода необходимо отдельно "
                    "учитывать clean mAP50, устойчивость к деградациям, "
                    "скорость инференса и вычислительную сложность."
                ),
            ]
        )

    output = RESULTS_DIR / "model_comparison_report.md"

    output.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"Saved: {output}")


def main() -> None:
    ensure_directories()

    real = prepare_real_results()
    generated_raw = prepare_generated_results()
    external_raw = prepare_external_results()

    clean_table = build_clean_baseline_table(real)
    clean_summary = build_clean_model_summary(real)

    generated = add_generated_robustness(
        generated_raw,
        real,
    )

    external = add_external_robustness(
        external_raw,
        real,
    )

    robustness_summary = build_robustness_summary(
        generated,
        external,
    )

    preprocessing_summary = (
        build_preprocessing_gain_summary(real)
    )

    wins = build_model_wins(
        real,
        generated,
        external,
    )

    overall = build_overall_ranking(
        clean_summary,
        robustness_summary,
        wins,
    )

    if not clean_table.empty:
        save_table(
            clean_table,
            "models_clean_map50",
        )
        plot_clean_baseline(clean_table)

    if not clean_summary.empty:
        save_table(
            clean_summary,
            "models_clean_summary",
        )
        plot_model_summary(clean_summary)

    if not robustness_summary.empty:
        save_table(
            robustness_summary,
            "models_robustness_summary",
        )
        plot_robustness(
            robustness_summary
        )

    if not preprocessing_summary.empty:
        save_table(
            preprocessing_summary,
            "models_preprocessing_gain",
        )

    if not wins.empty:
        save_table(
            wins,
            "models_wins",
        )
        plot_wins(wins)

    if not overall.empty:
        save_table(
            overall,
            "models_overall_ranking",
        )

    if not generated.empty:
        generated.to_csv(
            ANALYZED_DIR
            / "models_generated_robustness.csv",
            index=False,
        )

        plot_corruption_curves(generated)

    if not external.empty:
        external.to_csv(
            ANALYZED_DIR
            / "models_external_robustness.csv",
            index=False,
        )

    build_markdown_report(
        overall=overall,
        clean_summary=clean_summary,
        robustness_summary=robustness_summary,
        wins=wins,
    )

    print("\n" + "=" * 80)
    print("MODEL COMPARISON COMPLETED")
    print("=" * 80)

    if not overall.empty:
        print("\nOverall ranking:")
        print(overall.to_string(index=False))

    print(f"\nTables: {TABLES_DIR}")
    print(f"Plots: {PLOTS_DIR}")
    print(
        f"Report: "
        f"{RESULTS_DIR / 'model_comparison_report.md'}"
    )


if __name__ == "__main__":
    main()