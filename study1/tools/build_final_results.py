from __future__ import annotations

from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
ANALYZED_DIR = RESULTS_DIR / "analyzed"
TABLES_DIR = RESULTS_DIR / "tables" / "final"
PLOTS_DIR = RESULTS_DIR / "plots" / "final"

REAL_RESULTS = ANALYZED_DIR / "real_results_final.csv"
EXTERNAL_FULL = ANALYZED_DIR / "external_preprocessing_full.csv"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


METHOD_ORDER = [
    "none",
    "clahe",
    "gamma",
    "dcp",
    "retinex",
    "msrcr",
]

METHOD_DISPLAY = {
    "none": "Без обработки",
    "clahe": "CLAHE",
    "gamma": "Gamma",
    "dcp": "DCP",
    "retinex": "Retinex",
    "msrcr": "MSRCR",
}

DATASET_DISPLAY = {
    "rtts": "RTTS",
    "dawn": "DAWN",
    "acdc": "ACDC",
    "coco": "COCO",
    "bdd100k_coco": "BDD100K",
}

CORRUPTION_DISPLAY = {
    "lenshading": "COCO-C Lens Shading",
    "memory": "COCO-C Memory",
    "raindrop": "COCO-C Raindrop",
}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    return pd.read_csv(path).dropna(how="all")


def save_figure(fig: plt.Figure, filename: str) -> None:
    png_path = PLOTS_DIR / f"{filename}.png"
    pdf_path = PLOTS_DIR / f"{filename}.pdf"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def save_table(df: pd.DataFrame, filename: str) -> None:
    csv_path = TABLES_DIR / f"{filename}.csv"
    md_path = TABLES_DIR / f"{filename}.md"

    df.to_csv(csv_path, index=False)

    md_path.write_text(
        df.to_markdown(index=False),
        encoding="utf-8",
    )

    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")


def prepare_real_results() -> pd.DataFrame:
    df = read_csv(REAL_RESULTS)

    df = df[df["model"] == "yolo26s.pt"].copy()

    # Старый некорректный BDD100K исключаем.
    df = df[df["dataset"] != "bdd100k"].copy()

    df = df.drop_duplicates(
        subset=["dataset", "preprocessor", "model"],
        keep="last",
    )

    df["condition"] = (
        df["dataset"]
        .map(DATASET_DISPLAY)
        .fillna(df["dataset"])
    )

    return df[
        [
            "condition",
            "preprocessor",
            "map50",
            "map50_95",
        ]
    ]


def prepare_external_results() -> pd.DataFrame:
    df = read_csv(EXTERNAL_FULL)

    df = df[df["model"] == "yolo26s.pt"].copy()

    df = df.drop_duplicates(
        subset=[
            "dataset",
            "corruption",
            "level",
            "preprocessor",
            "model",
        ],
        keep="last",
    )

    # Усредняем mAP50 по пяти уровням каждой деградации.
    grouped = (
        df.groupby(
            ["corruption", "preprocessor"],
            as_index=False,
        )
        .agg(
            map50=("map50", "mean"),
            map50_95=("map50_95", "mean"),
        )
    )

    grouped["condition"] = (
        grouped["corruption"]
        .map(CORRUPTION_DISPLAY)
        .fillna(grouped["corruption"])
    )

    return grouped[
        [
            "condition",
            "preprocessor",
            "map50",
            "map50_95",
        ]
    ]


def combine_results() -> pd.DataFrame:
    real = prepare_real_results()
    external = prepare_external_results()

    combined = pd.concat(
        [real, external],
        ignore_index=True,
    )

    combined["method_display"] = (
        combined["preprocessor"]
        .map(METHOD_DISPLAY)
        .fillna(combined["preprocessor"])
    )

    return combined


def normalize_within_condition(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    result = combined.copy()

    best_values = (
        result.groupby("condition")["map50"]
        .transform("max")
    )

    result["normalized_score"] = (
        result["map50"] / best_values
    )

    result["relative_to_best_percent"] = (
        result["normalized_score"] * 100
    )

    return result


def build_condition_table(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    pivot = combined.pivot_table(
        index="condition",
        columns="preprocessor",
        values="map50",
        aggfunc="mean",
    )

    available_methods = [
        method
        for method in METHOD_ORDER
        if method in pivot.columns
    ]

    pivot = pivot[available_methods]

    pivot["best_preprocessor"] = pivot.idxmax(axis=1)
    pivot["best_map50"] = pivot[available_methods].max(axis=1)

    pivot = pivot.reset_index()
    pivot.columns.name = None

    pivot["best_preprocessor"] = (
        pivot["best_preprocessor"]
        .map(METHOD_DISPLAY)
        .fillna(pivot["best_preprocessor"])
    )

    for column in available_methods:
        pivot = pivot.rename(
            columns={column: METHOD_DISPLAY[column]}
        )

    numeric_columns = pivot.select_dtypes(
        include="number"
    ).columns

    pivot[numeric_columns] = pivot[numeric_columns].round(4)

    return pivot


def build_method_ranking(
    normalized: pd.DataFrame,
) -> pd.DataFrame:
    ranking = (
        normalized.groupby(
            ["preprocessor", "method_display"],
            as_index=False,
        )
        .agg(
            mean_normalized_score=(
                "relative_to_best_percent",
                "mean",
            ),
            mean_map50=("map50", "mean"),
            best_cases=(
                "normalized_score",
                lambda values: int(
                    np.isclose(values, 1.0).sum()
                ),
            ),
            evaluated_cases=("condition", "nunique"),
        )
    )

    ranking = ranking.sort_values(
        [
            "mean_normalized_score",
            "mean_map50",
        ],
        ascending=False,
    )

    ranking["mean_normalized_score"] = (
        ranking["mean_normalized_score"].round(2)
    )
    ranking["mean_map50"] = ranking["mean_map50"].round(4)

    return ranking.rename(
        columns={
            "method_display": "Метод",
            "mean_normalized_score": "Средний результат относительно лучшего, %",
            "mean_map50": "Средний mAP50",
            "best_cases": "Число лучших результатов",
            "evaluated_cases": "Число условий",
        }
    )[
        [
            "Метод",
            "Средний результат относительно лучшего, %",
            "Средний mAP50",
            "Число лучших результатов",
            "Число условий",
        ]
    ]


def plot_method_ranking(ranking: pd.DataFrame) -> None:
    ordered = ranking.sort_values(
        "Средний результат относительно лучшего, %",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        ordered["Метод"],
        ordered[
            "Средний результат относительно лучшего, %"
        ],
    )

    ax.set_title(
        "Общий рейтинг методов предобработки"
    )
    ax.set_xlabel(
        "Средний результат относительно лучшего метода, %"
    )
    ax.set_ylabel("Метод предобработки")
    ax.grid(axis="x", alpha=0.25)

    minimum = max(
        0,
        math.floor(
            ordered[
                "Средний результат относительно лучшего, %"
            ].min()
            / 10
        )
        * 10
        - 5,
    )

    ax.set_xlim(minimum, 102)

    for index, value in enumerate(
        ordered[
            "Средний результат относительно лучшего, %"
        ]
    ):
        ax.text(
            value + 0.4,
            index,
            f"{value:.1f}%",
            va="center",
        )

    save_figure(
        fig,
        "preprocessing_overall_ranking",
    )


def build_heatmap_data(
    normalized: pd.DataFrame,
) -> pd.DataFrame:
    heatmap = normalized.pivot_table(
        index="method_display",
        columns="condition",
        values="relative_to_best_percent",
        aggfunc="mean",
    )

    method_names = [
        METHOD_DISPLAY[method]
        for method in METHOD_ORDER
        if METHOD_DISPLAY[method] in heatmap.index
    ]

    return heatmap.reindex(method_names)


def plot_heatmap(normalized: pd.DataFrame) -> None:
    heatmap = build_heatmap_data(normalized)

    values = heatmap.to_numpy(dtype=float)

    fig_width = max(11, len(heatmap.columns) * 1.8)

    fig, ax = plt.subplots(
        figsize=(fig_width, 6),
    )

    image = ax.imshow(
        values,
        aspect="auto",
        vmin=70,
        vmax=100,
    )

    ax.set_xticks(
        np.arange(len(heatmap.columns))
    )
    ax.set_xticklabels(
        heatmap.columns,
        rotation=30,
        ha="right",
    )

    ax.set_yticks(
        np.arange(len(heatmap.index))
    )
    ax.set_yticklabels(heatmap.index)

    ax.set_title(
        "Эффективность методов предобработки по условиям"
    )
    ax.set_xlabel("Датасет или тип деградации")
    ax.set_ylabel("Метод предобработки")

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label(
        "Результат относительно лучшего метода, %"
    )

    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]

            if np.isnan(value):
                label = "—"
            else:
                label = f"{value:.1f}"

            ax.text(
                column,
                row,
                label,
                ha="center",
                va="center",
            )

    save_figure(
        fig,
        "preprocessing_effectiveness_heatmap",
    )


def plot_radar(normalized: pd.DataFrame) -> None:
    pivot = normalized.pivot_table(
        index="method_display",
        columns="condition",
        values="relative_to_best_percent",
        aggfunc="mean",
    )

    conditions = list(pivot.columns)
    count = len(conditions)

    if count < 3:
        print("[SKIP] Недостаточно условий для radar chart")
        return

    angles = np.linspace(
        0,
        2 * np.pi,
        count,
        endpoint=False,
    ).tolist()

    angles += angles[:1]

    fig, ax = plt.subplots(
        figsize=(10, 9),
        subplot_kw={"polar": True},
    )

    preferred_methods = [
        "Без обработки",
        "CLAHE",
        "Gamma",
        "DCP",
        "Retinex",
    ]

    for method in preferred_methods:
        if method not in pivot.index:
            continue

        values = pivot.loc[method].tolist()
        values += values[:1]

        ax.plot(
            angles,
            values,
            linewidth=2,
            marker="o",
            label=method,
        )

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(conditions)

    ax.set_ylim(70, 101)
    ax.set_yticks([70, 80, 90, 100])
    ax.set_yticklabels(
        ["70%", "80%", "90%", "100%"]
    )

    ax.set_title(
        "Устойчивость методов предобработки в различных условиях",
        pad=25,
    )

    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.3, 1.15),
    )

    save_figure(
        fig,
        "preprocessing_radar_comparison",
    )


def build_decision_matrix(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    for condition, group in combined.groupby("condition"):
        group = group.sort_values(
            "map50",
            ascending=False,
        )

        best = group.iloc[0]

        baseline_rows = group[
            group["preprocessor"] == "none"
        ]

        baseline = (
            baseline_rows.iloc[0]
            if not baseline_rows.empty
            else None
        )

        if baseline is None:
            baseline_map50 = np.nan
            gain = np.nan
        else:
            baseline_map50 = float(
                baseline["map50"]
            )
            gain = (
                float(best["map50"])
                - baseline_map50
            )

        if gain is not np.nan and gain <= 0.002:
            recommendation = "Без обработки"
        else:
            recommendation = best["method_display"]

        rows.append(
            {
                "Условие": condition,
                "Рекомендуемый метод": recommendation,
                "Лучший метод по mAP50": best[
                    "method_display"
                ],
                "Baseline mAP50": baseline_map50,
                "Лучший mAP50": float(best["map50"]),
                "Прирост mAP50": gain,
            }
        )

    result = pd.DataFrame(rows)

    for column in [
        "Baseline mAP50",
        "Лучший mAP50",
        "Прирост mAP50",
    ]:
        result[column] = result[column].round(4)

    return result.sort_values("Условие")


def plot_decision_matrix(
    decision_matrix: pd.DataFrame,
) -> None:
    conditions = decision_matrix["Условие"].tolist()
    methods = decision_matrix[
        "Рекомендуемый метод"
    ].tolist()

    unique_methods = list(dict.fromkeys(methods))
    method_to_index = {
        method: index
        for index, method in enumerate(unique_methods)
    }

    values = np.array(
        [
            [method_to_index[method]]
            for method in methods
        ]
    )

    fig, ax = plt.subplots(
        figsize=(10, max(5, len(conditions) * 0.75)),
    )

    ax.imshow(
        values,
        aspect="auto",
    )

    ax.set_xticks([0])
    ax.set_xticklabels(
        ["Рекомендуемая предобработка"]
    )

    ax.set_yticks(
        np.arange(len(conditions))
    )
    ax.set_yticklabels(conditions)

    ax.set_title(
        "Матрица выбора метода предобработки"
    )

    for row, method in enumerate(methods):
        ax.text(
            0,
            row,
            method,
            ha="center",
            va="center",
            fontweight="bold",
        )

    save_figure(
        fig,
        "preprocessing_decision_matrix",
    )


def build_text_summary(
    ranking: pd.DataFrame,
    decision_matrix: pd.DataFrame,
) -> None:
    best_overall = ranking.iloc[0]

    lines = [
        "# Итоговый анализ методов предобработки",
        "",
        "## Общий рейтинг",
        "",
        ranking.to_markdown(index=False),
        "",
        "## Матрица рекомендаций",
        "",
        decision_matrix.to_markdown(index=False),
        "",
        "## Основные выводы",
        "",
        (
            f"- Наиболее стабильным методом по совокупности "
            f"условий оказался **{best_overall['Метод']}**."
        ),
        (
            "- На реальных adverse-weather датасетах RTTS и "
            "DAWN наилучший результат показывает CLAHE."
        ),
        (
            "- На ACDC предварительная обработка не обеспечивает "
            "устойчивого улучшения относительно исходных изображений."
        ),
        (
            "- На внешних деградациях COCO-C наиболее конкурентной "
            "оказалась гамма-коррекция."
        ),
        (
            "- DCP и Retinex в большинстве исследованных условий "
            "ухудшают качество детекции."
        ),
        (
            "- Полученные результаты не подтверждают существование "
            "одного универсального метода предобработки для всех "
            "типов деградации."
        ),
    ]

    output = RESULTS_DIR / "final_analysis.md"
    output.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"Saved: {output}")


def main() -> None:
    combined = combine_results()
    normalized = normalize_within_condition(combined)

    combined.to_csv(
        ANALYZED_DIR / "final_combined_results.csv",
        index=False,
    )

    normalized.to_csv(
        ANALYZED_DIR / "final_normalized_results.csv",
        index=False,
    )

    condition_table = build_condition_table(combined)
    ranking = build_method_ranking(normalized)
    decision_matrix = build_decision_matrix(combined)

    save_table(
        condition_table,
        "preprocessing_by_condition",
    )

    save_table(
        ranking,
        "preprocessing_overall_ranking",
    )

    save_table(
        decision_matrix,
        "preprocessing_decision_matrix",
    )

    plot_method_ranking(ranking)
    plot_heatmap(normalized)
    plot_radar(normalized)
    plot_decision_matrix(decision_matrix)

    build_text_summary(
        ranking,
        decision_matrix,
    )

    print("\nFinal compilation completed.")
    print(f"Plots: {PLOTS_DIR}")
    print(f"Tables: {TABLES_DIR}")
    print(
        f"Analysis: {RESULTS_DIR / 'final_analysis.md'}"
    )


if __name__ == "__main__":
    main()