from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

ANALYZED_DIR = RESULTS_DIR / "analyzed"
TABLES_DIR = RESULTS_DIR / "tables"
PLOTS_DIR = RESULTS_DIR / "plots"

PREPROCESSING_PLOTS_DIR = PLOTS_DIR / "preprocessing"
GENERATED_PLOTS_DIR = PLOTS_DIR / "generated_corruptions"
EXTERNAL_PLOTS_DIR = PLOTS_DIR / "external_corruptions"

REAL_SOURCE = RESULTS_DIR / "experiments_summary.csv"
COCO_GENERATED_SOURCE = RESULTS_DIR / "coco_corruptions_yolo26s.csv"
ACDC_GENERATED_SOURCE = RESULTS_DIR / "acdc_corruptions_yolo26s.csv"
EXTERNAL_SOURCE = RESULTS_DIR / "external_corruptions_summary.csv"

MODEL = "yolo26s.pt"

# Старый BDD100K использует локальные class id и не совместим
# с COCO-pretrained YOLO26. Его не включаем в итоговые таблицы.
INVALID_DATASET_NAMES = {"bdd100k"}

# Когда появится корректный результат, он должен называться так.
DISPLAY_NAMES = {
    "rtts": "RTTS",
    "dawn": "DAWN",
    "acdc": "ACDC",
    "coco": "COCO val2017",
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

CORRUPTION_ORDER = [
    "fog",
    "rain",
    "gaussian_noise",
    "gaussian_blur",
    "motion_blur",
]


def ensure_directories() -> None:
    for directory in [
        ANALYZED_DIR,
        TABLES_DIR,
        PREPROCESSING_PLOTS_DIR,
        GENERATED_PLOTS_DIR,
        EXTERNAL_PLOTS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"[SKIP] File not found: {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)
    return df.dropna(how="all")


def save_table(df: pd.DataFrame, stem: str) -> None:
    csv_path = TABLES_DIR / f"{stem}.csv"
    md_path = TABLES_DIR / f"{stem}.md"

    df.to_csv(csv_path, index=False)
    md_path.write_text(df.to_markdown(index=False), encoding="utf-8")

    print(f"Saved table: {csv_path}")
    print(f"Saved table: {md_path}")


def save_figure(fig: plt.Figure, stem: str, directory: Path) -> None:
    png_path = directory / f"{stem}.png"
    pdf_path = directory / f"{stem}.pdf"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot: {png_path}")
    print(f"Saved plot: {pdf_path}")


def clean_real_results() -> pd.DataFrame:
    df = read_csv(REAL_SOURCE)

    if df.empty:
        return df

    df = df.drop_duplicates(
        subset=["dataset", "preprocessor", "model"],
        keep="last",
    )

    df = df[df["model"] == MODEL].copy()
    df = df[~df["dataset"].isin(INVALID_DATASET_NAMES)].copy()

    df["dataset_display"] = df["dataset"].map(DISPLAY_NAMES).fillna(df["dataset"])

    order_map = {
        name: index for index, name in enumerate(PREPROCESSOR_ORDER)
    }
    df["preprocessor_order"] = (
        df["preprocessor"].map(order_map).fillna(999)
    )

    return df.sort_values(
        ["dataset_display", "preprocessor_order"]
    ).reset_index(drop=True)


def build_real_long_table(real_df: pd.DataFrame) -> pd.DataFrame:
    if real_df.empty:
        return real_df

    result = real_df[
        [
            "dataset_display",
            "preprocessor",
            "precision",
            "recall",
            "map50",
            "map50_95",
        ]
    ].copy()

    result = result.rename(
        columns={
            "dataset_display": "Dataset",
            "preprocessor": "Preprocessor",
            "precision": "Precision",
            "recall": "Recall",
            "map50": "mAP50",
            "map50_95": "mAP50-95",
        }
    )

    for column in ["Precision", "Recall", "mAP50", "mAP50-95"]:
        result[column] = result[column].round(4)

    return result


def build_preprocessing_comparison(real_df: pd.DataFrame) -> pd.DataFrame:
    if real_df.empty:
        return real_df

    pivot = real_df.pivot_table(
        index="dataset_display",
        columns="preprocessor",
        values="map50",
        aggfunc="last",
    )

    existing_order = [
        item for item in PREPROCESSOR_ORDER if item in pivot.columns
    ]

    pivot = pivot[existing_order]
    pivot = pivot.reset_index()
    pivot.columns.name = None
    pivot = pivot.rename(columns={"dataset_display": "Dataset"})

    for column in pivot.columns:
        if column != "Dataset":
            pivot[column] = pivot[column].round(4)

    return pivot


def build_best_preprocessors(real_df: pd.DataFrame) -> pd.DataFrame:
    if real_df.empty:
        return real_df

    rows: list[dict] = []

    for dataset, group in real_df.groupby("dataset_display"):
        baseline_rows = group[group["preprocessor"] == "none"]

        if baseline_rows.empty:
            continue

        baseline = baseline_rows.iloc[-1]
        best = group.sort_values("map50", ascending=False).iloc[0]

        delta = float(best["map50"] - baseline["map50"])
        relative = (
            delta / baseline["map50"] * 100
            if baseline["map50"] != 0
            else 0.0
        )

        rows.append(
            {
                "Dataset": dataset,
                "Baseline mAP50": round(float(baseline["map50"]), 4),
                "Best preprocessor": best["preprocessor"],
                "Best mAP50": round(float(best["map50"]), 4),
                "Absolute change": round(delta, 4),
                "Relative change, %": round(relative, 2),
            }
        )

    return pd.DataFrame(rows).sort_values("Dataset")


def plot_preprocessing(real_df: pd.DataFrame) -> None:
    for dataset, group in real_df.groupby("dataset_display"):
        group = group.sort_values("preprocessor_order")

        fig, ax = plt.subplots(figsize=(9, 5.5))

        ax.bar(
            group["preprocessor"],
            group["map50"],
        )

        ax.set_title(f"{dataset}: влияние предобработки на YOLO26s")
        ax.set_xlabel("Метод предобработки")
        ax.set_ylabel("mAP50")
        ax.grid(axis="y", alpha=0.25)

        for index, value in enumerate(group["map50"]):
            ax.text(
                index,
                value,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        safe_name = dataset.lower().replace(" ", "_")
        save_figure(
            fig,
            f"{safe_name}_preprocessing_map50",
            PREPROCESSING_PLOTS_DIR,
        )


def get_clean_baselines(real_df: pd.DataFrame) -> dict[str, float]:
    if real_df.empty:
        return {}

    baselines = real_df[
        real_df["preprocessor"] == "none"
    ].copy()

    return {
        str(row["dataset"]): float(row["map50"])
        for _, row in baselines.iterrows()
    }


def clean_generated_results(
    path: Path,
    baseline_map50: float | None,
) -> pd.DataFrame:
    df = read_csv(path)

    if df.empty:
        return df

    df = df.drop_duplicates(
        subset=["dataset", "corruption", "severity", "model"],
        keep="last",
    )

    df = df[df["model"] == MODEL].copy()
    df["severity"] = pd.to_numeric(df["severity"], errors="coerce")

    if baseline_map50 is not None:
        df["clean_map50"] = baseline_map50
        df["absolute_drop"] = baseline_map50 - df["map50"]
        df["relative_drop_percent"] = (
            df["absolute_drop"] / baseline_map50 * 100
        )

    order_map = {
        name: index for index, name in enumerate(CORRUPTION_ORDER)
    }
    df["corruption_order"] = (
        df["corruption"].map(order_map).fillna(999)
    )

    return df.sort_values(
        ["corruption_order", "severity"]
    ).reset_index(drop=True)


def build_generated_table(
    df: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:
    if df.empty:
        return df

    columns = [
        "corruption",
        "severity",
        "map50",
        "map50_95",
    ]

    if "absolute_drop" in df.columns:
        columns.extend(
            ["absolute_drop", "relative_drop_percent"]
        )

    result = df[columns].copy()

    result = result.rename(
        columns={
            "corruption": "Corruption",
            "severity": "Severity",
            "map50": "mAP50",
            "map50_95": "mAP50-95",
            "absolute_drop": "Absolute mAP50 drop",
            "relative_drop_percent": "Relative mAP50 drop, %",
        }
    )

    result.insert(0, "Dataset", dataset_name)

    numeric_columns = [
        "mAP50",
        "mAP50-95",
        "Absolute mAP50 drop",
        "Relative mAP50 drop, %",
    ]

    for column in numeric_columns:
        if column in result.columns:
            decimals = 2 if "%" in column else 4
            result[column] = result[column].round(decimals)

    return result


def plot_generated_corruptions(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(9.5, 5.8))

    for corruption, group in df.groupby("corruption", sort=False):
        group = group.sort_values("severity")

        ax.plot(
            group["severity"],
            group["map50"],
            marker="o",
            label=corruption,
        )

    ax.set_title(
        f"{dataset_name}: устойчивость YOLO26s к синтетическим деградациям"
    )
    ax.set_xlabel("Уровень деградации")
    ax.set_ylabel("mAP50")
    ax.set_xticks([1, 2, 3])
    ax.grid(alpha=0.25)
    ax.legend()

    safe_name = dataset_name.lower().replace(" ", "_")
    save_figure(
        fig,
        f"{safe_name}_generated_corruptions_map50",
        GENERATED_PLOTS_DIR,
    )

    # Отдельный график для каждой деградации.
    for corruption, group in df.groupby("corruption", sort=False):
        group = group.sort_values("severity")

        fig, ax = plt.subplots(figsize=(7.5, 5))

        ax.plot(
            group["severity"],
            group["map50"],
            marker="o",
        )

        ax.set_title(f"{dataset_name}: {corruption}")
        ax.set_xlabel("Уровень деградации")
        ax.set_ylabel("mAP50")
        ax.set_xticks([1, 2, 3])
        ax.grid(alpha=0.25)

        for _, row in group.iterrows():
            ax.annotate(
                f"{row['map50']:.3f}",
                (row["severity"], row["map50"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
            )

        save_figure(
            fig,
            f"{safe_name}_{corruption}_map50",
            GENERATED_PLOTS_DIR,
        )


def clean_external_results(
    baseline_map50: float | None,
) -> pd.DataFrame:
    df = read_csv(EXTERNAL_SOURCE)

    if df.empty:
        return df

    df = df.drop_duplicates(
        subset=["dataset", "corruption", "level", "model"],
        keep="last",
    )

    df = df[df["model"] == MODEL].copy()
    df["level"] = pd.to_numeric(df["level"], errors="coerce")

    if baseline_map50 is not None:
        df["clean_map50"] = baseline_map50
        df["absolute_drop"] = baseline_map50 - df["map50"]
        df["relative_drop_percent"] = (
            df["absolute_drop"] / baseline_map50 * 100
        )

    return df.sort_values(
        ["dataset", "corruption", "level"]
    ).reset_index(drop=True)


def build_external_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    columns = [
        "dataset",
        "corruption",
        "level",
        "map50",
        "map50_95",
    ]

    if "absolute_drop" in df.columns:
        columns.extend(
            ["absolute_drop", "relative_drop_percent"]
        )

    result = df[columns].copy()

    result["dataset"] = (
        result["dataset"]
        .map(DISPLAY_NAMES)
        .fillna(result["dataset"])
    )

    result = result.rename(
        columns={
            "dataset": "Dataset",
            "corruption": "Corruption",
            "level": "Level",
            "map50": "mAP50",
            "map50_95": "mAP50-95",
            "absolute_drop": "Absolute mAP50 drop",
            "relative_drop_percent": "Relative mAP50 drop, %",
        }
    )

    for column in [
        "mAP50",
        "mAP50-95",
        "Absolute mAP50 drop",
    ]:
        if column in result.columns:
            result[column] = result[column].round(4)

    if "Relative mAP50 drop, %" in result.columns:
        result["Relative mAP50 drop, %"] = (
            result["Relative mAP50 drop, %"].round(2)
        )

    return result


def plot_external_corruptions(df: pd.DataFrame) -> None:
    if df.empty:
        return

    for dataset, dataset_group in df.groupby("dataset"):
        dataset_name = DISPLAY_NAMES.get(dataset, dataset)

        fig, ax = plt.subplots(figsize=(9.5, 5.8))

        for corruption, group in dataset_group.groupby("corruption"):
            group = group.sort_values("level")

            ax.plot(
                group["level"],
                group["map50"],
                marker="o",
                label=corruption,
            )

        ax.set_title(
            f"{dataset_name}: устойчивость YOLO26s"
        )
        ax.set_xlabel("Уровень деградации")
        ax.set_ylabel("mAP50")
        ax.grid(alpha=0.25)
        ax.legend()

        safe_name = dataset.lower().replace(" ", "_")
        save_figure(
            fig,
            f"{safe_name}_external_corruptions_map50",
            EXTERNAL_PLOTS_DIR,
        )

        for corruption, group in dataset_group.groupby("corruption"):
            group = group.sort_values("level")

            fig, ax = plt.subplots(figsize=(7.5, 5))

            ax.plot(
                group["level"],
                group["map50"],
                marker="o",
            )

            ax.set_title(f"{dataset_name}: {corruption}")
            ax.set_xlabel("Уровень деградации")
            ax.set_ylabel("mAP50")
            ax.grid(alpha=0.25)

            for _, row in group.iterrows():
                ax.annotate(
                    f"{row['map50']:.3f}",
                    (row["level"], row["map50"]),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                )

            save_figure(
                fig,
                f"{safe_name}_{corruption}_map50",
                EXTERNAL_PLOTS_DIR,
            )


def build_summary_report(
    real_df: pd.DataFrame,
    coco_generated: pd.DataFrame,
    acdc_generated: pd.DataFrame,
    external_df: pd.DataFrame,
) -> None:
    lines: list[str] = [
        "# Итоговая сводка экспериментов",
        "",
        "## Реальные датасеты",
        "",
    ]

    best = build_best_preprocessors(real_df)

    if not best.empty:
        lines.append(best.to_markdown(index=False))
        lines.append("")

    for name, df in [
        ("COCO: собственные синтетические деградации", coco_generated),
        ("ACDC: собственные синтетические деградации", acdc_generated),
        ("Внешний COCO-C", external_df),
    ]:
        lines.extend([f"## {name}", ""])

        if df.empty:
            lines.extend(["Данные отсутствуют.", ""])
            continue

        worst = df.sort_values("map50").iloc[0]
        best_corrupted = df.sort_values("map50", ascending=False).iloc[0]

        level_column = (
            "severity" if "severity" in df.columns else "level"
        )

        lines.append(
            f"- Наименьший mAP50: **{worst['map50']:.4f}** "
            f"для `{worst['corruption']}`, "
            f"уровень `{worst[level_column]}`."
        )
        lines.append(
            f"- Наибольший mAP50 среди деградированных наборов: "
            f"**{best_corrupted['map50']:.4f}** "
            f"для `{best_corrupted['corruption']}`, "
            f"уровень `{best_corrupted[level_column]}`."
        )
        lines.append("")

    report_path = RESULTS_DIR / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved report: {report_path}")


def main() -> None:
    ensure_directories()

    real_df = clean_real_results()

    if not real_df.empty:
        real_df.to_csv(
            ANALYZED_DIR / "real_results_final.csv",
            index=False,
        )

        save_table(
            build_real_long_table(real_df),
            "real_results_long",
        )
        save_table(
            build_preprocessing_comparison(real_df),
            "preprocessing_map50_comparison",
        )
        save_table(
            build_best_preprocessors(real_df),
            "best_preprocessors",
        )
        plot_preprocessing(real_df)

    baselines = get_clean_baselines(real_df)

    coco_generated = clean_generated_results(
        COCO_GENERATED_SOURCE,
        baselines.get("coco"),
    )
    acdc_generated = clean_generated_results(
        ACDC_GENERATED_SOURCE,
        baselines.get("acdc"),
    )

    if not coco_generated.empty:
        coco_generated.to_csv(
            ANALYZED_DIR / "coco_generated_final.csv",
            index=False,
        )
        save_table(
            build_generated_table(
                coco_generated,
                "COCO val2017",
            ),
            "coco_generated_corruptions",
        )
        plot_generated_corruptions(
            coco_generated,
            "COCO val2017",
        )

    if not acdc_generated.empty:
        acdc_generated.to_csv(
            ANALYZED_DIR / "acdc_generated_final.csv",
            index=False,
        )
        save_table(
            build_generated_table(
                acdc_generated,
                "ACDC",
            ),
            "acdc_generated_corruptions",
        )
        plot_generated_corruptions(
            acdc_generated,
            "ACDC",
        )

    external_df = clean_external_results(
        baselines.get("coco"),
    )

    if not external_df.empty:
        external_df.to_csv(
            ANALYZED_DIR / "external_corruptions_final.csv",
            index=False,
        )
        save_table(
            build_external_table(external_df),
            "external_corruptions",
        )
        plot_external_corruptions(external_df)

    build_summary_report(
        real_df=real_df,
        coco_generated=coco_generated,
        acdc_generated=acdc_generated,
        external_df=external_df,
    )

    print("\nCompilation completed.")
    print(f"Tables: {TABLES_DIR}")
    print(f"Plots: {PLOTS_DIR}")
    print(f"Report: {RESULTS_DIR / 'report.md'}")


if __name__ == "__main__":
    main()