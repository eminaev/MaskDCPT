from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ANALYZED = ROOT / "results" / "analyzed"
PLOTS = ROOT / "results" / "plots" / "external_preprocessing"
TABLES = ROOT / "results" / "tables"

FULL_CSV = ANALYZED / "external_preprocessing_full.csv"
SUMMARY_CSV = ANALYZED / "external_preprocessing_summary.csv"
BY_CORRUPTION_CSV = ANALYZED / "external_preprocessing_by_corruption.csv"

BASELINE_CSV = ROOT / "results" / "external_corruptions_summary.csv"

PLOTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


PREPROCESSOR_ORDER = [
    "none",
    "clahe",
    "gamma",
    "dcp",
    "retinex",
    "msrcr",
]


def save_figure(fig: plt.Figure, name: str) -> None:
    png_path = PLOTS / f"{name}.png"
    pdf_path = PLOTS / f"{name}.pdf"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def load_results() -> pd.DataFrame:
    if not FULL_CSV.exists():
        raise FileNotFoundError(f"File not found: {FULL_CSV}")

    df = pd.read_csv(FULL_CSV)

    df["level"] = pd.to_numeric(df["level"], errors="coerce")
    df["map50"] = pd.to_numeric(df["map50"], errors="coerce")
    df["baseline_map50"] = pd.to_numeric(
        df["baseline_map50"],
        errors="coerce",
    )

    return df.dropna(
        subset=[
            "corruption",
            "level",
            "preprocessor",
            "map50",
        ]
    )


def add_none_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, row in (
        df[
            [
                "dataset",
                "corruption",
                "level",
                "model",
                "baseline_map50",
                "baseline_map50_95",
            ]
        ]
        .drop_duplicates()
        .iterrows()
    ):
        rows.append(
            {
                "dataset": row["dataset"],
                "corruption": row["corruption"],
                "level": row["level"],
                "preprocessor": "none",
                "model": row["model"],
                "map50": row["baseline_map50"],
                "map50_95": row["baseline_map50_95"],
                "baseline_map50": row["baseline_map50"],
                "baseline_map50_95": row["baseline_map50_95"],
                "delta_map50": 0.0,
                "delta_map50_percent": 0.0,
            }
        )

    baseline_df = pd.DataFrame(rows)

    combined = pd.concat(
        [df, baseline_df],
        ignore_index=True,
    )

    return combined.drop_duplicates(
        subset=[
            "dataset",
            "corruption",
            "level",
            "preprocessor",
            "model",
        ],
        keep="last",
    )


def add_severity_index(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    result["severity_index"] = (
        result.groupby("corruption")["level"]
        .rank(method="dense")
        .astype(int)
    )

    return result


def plot_corruption_comparison(df: pd.DataFrame) -> None:
    for corruption, group in df.groupby("corruption"):
        fig, ax = plt.subplots(figsize=(9.5, 5.8))

        for preprocessor in PREPROCESSOR_ORDER:
            method_group = group[
                group["preprocessor"] == preprocessor
            ].sort_values("severity_index")

            if method_group.empty:
                continue

            ax.plot(
                method_group["severity_index"],
                method_group["map50"],
                marker="o",
                linewidth=2.2,
                markersize=7,
                label=preprocessor,
            )

        levels = (
            group[
                ["severity_index", "level"]
            ]
            .drop_duplicates()
            .sort_values("severity_index")
        )

        ax.set_xticks(levels["severity_index"])
        ax.set_xticklabels(
            [
                f"{value:g}"
                for value in levels["level"]
            ]
        )

        ax.set_title(
            f"COCO-C: {corruption} — влияние предобработки"
        )
        ax.set_xlabel("Уровень деградации")
        ax.set_ylabel("mAP50")
        ax.grid(alpha=0.25)
        ax.legend(title="Предобработка")

        save_figure(
            fig,
            f"coco_c_{corruption}_preprocessing_map50",
        )


def plot_normalized_comparison(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))

    for corruption, corruption_group in df.groupby("corruption"):
        best_by_level = (
            corruption_group.sort_values(
                "map50",
                ascending=False,
            )
            .groupby(
                "severity_index",
                as_index=False,
            )
            .first()
            .sort_values("severity_index")
        )

        ax.plot(
            best_by_level["severity_index"],
            best_by_level["map50"],
            marker="o",
            linewidth=2.2,
            markersize=7,
            label=corruption,
        )

    ax.set_title(
        "COCO-C: лучший результат предобработки по уровням деградации"
    )
    ax.set_xlabel("Нормализованный уровень деградации")
    ax.set_ylabel("Лучший mAP50")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(alpha=0.25)
    ax.legend(title="Деградация")

    save_figure(
        fig,
        "coco_c_best_preprocessing_by_severity",
    )


def plot_mean_delta(df: pd.DataFrame) -> None:
    methods = df[
        df["preprocessor"] != "none"
    ].copy()

    summary = (
        methods.groupby(
            "preprocessor",
            as_index=False,
        )
        .agg(
            mean_delta_map50=("delta_map50", "mean"),
            median_delta_map50=("delta_map50", "median"),
            improved_levels=("delta_map50", lambda x: int((x > 0).sum())),
            total_levels=("delta_map50", "count"),
        )
    )

    summary["improvement_rate_percent"] = (
        summary["improved_levels"]
        / summary["total_levels"]
        * 100
    )

    order = {
        name: index
        for index, name in enumerate(PREPROCESSOR_ORDER)
    }

    summary["order"] = (
        summary["preprocessor"]
        .map(order)
        .fillna(999)
    )

    summary = summary.sort_values("order")

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.bar(
        summary["preprocessor"],
        summary["mean_delta_map50"],
    )

    ax.axhline(
        0,
        linewidth=1,
    )

    ax.set_title(
        "COCO-C: среднее изменение mAP50 после предобработки"
    )
    ax.set_xlabel("Метод предобработки")
    ax.set_ylabel("Среднее ΔmAP50")
    ax.grid(axis="y", alpha=0.25)

    for index, value in enumerate(
        summary["mean_delta_map50"]
    ):
        offset = 0.001 if value >= 0 else -0.003

        ax.text(
            index,
            value + offset,
            f"{value:+.4f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
        )

    save_figure(
        fig,
        "coco_c_mean_delta_map50_by_preprocessor",
    )

    summary_out = summary.drop(columns=["order"])
    summary_out.to_csv(
        TABLES / "coco_c_preprocessing_method_summary.csv",
        index=False,
    )

    (
        TABLES
        / "coco_c_preprocessing_method_summary.md"
    ).write_text(
        summary_out.round(4).to_markdown(index=False),
        encoding="utf-8",
    )


def build_pivot_table(df: pd.DataFrame) -> None:
    pivot = df.pivot_table(
        index=[
            "corruption",
            "level",
        ],
        columns="preprocessor",
        values="map50",
        aggfunc="last",
    ).reset_index()

    pivot.columns.name = None

    available_methods = [
        method
        for method in PREPROCESSOR_ORDER
        if method in pivot.columns
    ]

    pivot = pivot[
        [
            "corruption",
            "level",
            *available_methods,
        ]
    ]

    method_columns = [
        column
        for column in available_methods
        if column in pivot.columns
    ]

    pivot["best_preprocessor"] = pivot[
        method_columns
    ].idxmax(axis=1)

    pivot["best_map50"] = pivot[
        method_columns
    ].max(axis=1)

    if "none" in pivot.columns:
        pivot["best_delta_vs_none"] = (
            pivot["best_map50"]
            - pivot["none"]
        )

    pivot = pivot.sort_values(
        [
            "corruption",
            "level",
        ]
    )

    pivot.to_csv(
        TABLES / "coco_c_preprocessing_comparison.csv",
        index=False,
    )

    (
        TABLES
        / "coco_c_preprocessing_comparison.md"
    ).write_text(
        pivot.round(4).to_markdown(index=False),
        encoding="utf-8",
    )

    print(
        pivot.round(4).to_string(index=False)
    )


def main() -> None:
    df = load_results()
    df = add_none_rows(df)
    df = add_severity_index(df)

    print(
        f"Rows: {len(df)}, "
        f"methods: {sorted(df['preprocessor'].unique())}"
    )

    plot_corruption_comparison(df)
    plot_normalized_comparison(df)
    plot_mean_delta(df)
    build_pivot_table(df)

    print("\nCompleted.")
    print(f"Plots: {PLOTS}")
    print(f"Tables: {TABLES}")


if __name__ == "__main__":
    main()