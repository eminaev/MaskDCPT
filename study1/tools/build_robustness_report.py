from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "robustness_report"
TABLES = OUT / "tables"
PLOTS = OUT / "plots"

TABLES.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIG
# ============================================================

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

DATASETS = ["coco", "acdc"]

DATASET_NAMES = {
    "coco": "COCO",
    "acdc": "ACDC",
}

CORRUPTIONS = [
    "fog",
    "rain",
    "gaussian_noise",
    "gaussian_blur",
    "motion_blur",
]

CORRUPTION_NAMES = {
    "fog": "Fog",
    "rain": "Rain",
    "gaussian_noise": "Gaussian noise",
    "gaussian_blur": "Gaussian blur",
    "motion_blur": "Motion blur",
}

PREPROCESSORS = [
    "clahe",
    "gamma",
    "dcp",
    "retinex",
    "msrcr",
]

PREPROCESSOR_NAMES = {
    "none": "None",
    "clahe": "CLAHE",
    "gamma": "Gamma",
    "dcp": "DCP",
    "retinex": "Retinex",
    "msrcr": "MSRCR",
}


# ============================================================
# HELPERS
# ============================================================

def save_csv(df: pd.DataFrame, name: str):
    path = TABLES / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


def save_plot(fig, name: str):
    png = PLOTS / f"{name}.png"
    pdf = PLOTS / f"{name}.pdf"

    fig.savefig(
        png,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {png}")
    print(f"Saved: {pdf}")


# ============================================================
# LOAD SYNTHETIC CORRUPTIONS
# ============================================================

def load_synthetic() -> pd.DataFrame:

    files = [
        RESULTS / "coco_corruptions_yolov8s.csv",
        RESULTS / "coco_corruptions_yolo11s.csv",
        RESULTS / "coco_corruptions_yolo26s.csv",
        RESULTS / "acdc_corruptions_yolov8s.csv",
        RESULTS / "acdc_corruptions_yolo11s.csv",
        RESULTS / "acdc_corruptions_yolo26s.csv",
    ]

    frames = []

    for path in files:

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        frames.append(df)

    data = pd.concat(
        frames,
        ignore_index=True,
    )

    data = data[
        data["dataset"].isin(DATASETS)
        & data["model"].isin(MODELS)
        & data["corruption"].isin(CORRUPTIONS)
        & data["severity"].isin([1, 2, 3])
    ].copy()

    data = data.drop_duplicates(
        subset=[
            "dataset",
            "model",
            "corruption",
            "severity",
        ],
        keep="last",
    )

    return data


# ============================================================
# CLEAN BASELINES
# ============================================================

def load_baselines() -> pd.DataFrame:

    source = RESULTS / "experiments_summary.csv"

    df = pd.read_csv(source)

    df = df[
        df["dataset"].isin(DATASETS)
        & df["model"].isin(MODELS)
        & (df["preprocessor"] == "none")
    ].copy()

    df = df.drop_duplicates(
        subset=[
            "dataset",
            "model",
            "preprocessor",
        ],
        keep="last",
    )

    return df[
        [
            "dataset",
            "model",
            "map50",
            "map50_95",
        ]
    ].rename(
        columns={
            "map50": "baseline_map50",
            "map50_95": "baseline_map50_95",
        }
    )


# ============================================================
# VALIDATE SYNTHETIC MATRIX
# ============================================================

def validate_synthetic(data: pd.DataFrame):

    expected = {
        (dataset, model, corruption, severity)
        for dataset in DATASETS
        for model in MODELS
        for corruption in CORRUPTIONS
        for severity in [1, 2, 3]
    }

    actual = set(
        zip(
            data["dataset"],
            data["model"],
            data["corruption"],
            data["severity"],
        )
    )

    missing = sorted(expected - actual)

    print("\n" + "=" * 90)
    print("SYNTHETIC ROBUSTNESS MATRIX")
    print("=" * 90)

    print(f"Expected: {len(expected)}")
    print(f"Found:    {len(actual)}")

    if missing:

        print("\nMissing:")

        for item in missing:
            print(item)

        raise RuntimeError(
            f"Missing {len(missing)} experiments."
        )

    print("All 90 experiments are present.")


# ============================================================
# SYNTHETIC ANALYSIS
# ============================================================

def analyze_synthetic(
    data: pd.DataFrame,
    baselines: pd.DataFrame,
):

    result = data.merge(
        baselines,
        on=["dataset", "model"],
        how="left",
    )

    result["delta_map50"] = (
        result["map50"]
        - result["baseline_map50"]
    )

    result["relative_drop_percent"] = (
        (
            result["baseline_map50"]
            - result["map50"]
        )
        / result["baseline_map50"]
        * 100
    )

    result["robustness_ratio"] = (
        result["map50"]
        / result["baseline_map50"]
    )

    return result


# ============================================================
# SUMMARY BY MODEL
# ============================================================

def synthetic_model_summary(
    df: pd.DataFrame,
):

    result = (
        df.groupby(
            "model",
            as_index=False,
        )
        .agg(
            mean_corrupted_map50=(
                "map50",
                "mean",
            ),
            mean_map50_95=(
                "map50_95",
                "mean",
            ),
            mean_robustness=(
                "robustness_ratio",
                "mean",
            ),
            mean_relative_drop_percent=(
                "relative_drop_percent",
                "mean",
            ),
            minimum_map50=(
                "map50",
                "min",
            ),
        )
    )

    result["Model"] = (
        result["model"]
        .map(MODEL_NAMES)
    )

    result["robustness_percent"] = (
        result["mean_robustness"]
        * 100
    )

    result["robustness_rank"] = (
        result["mean_robustness"]
        .rank(
            ascending=False,
            method="min",
        )
        .astype(int)
    )

    result = result.sort_values(
        "robustness_rank"
    )

    return result[
        [
            "robustness_rank",
            "Model",
            "mean_corrupted_map50",
            "mean_map50_95",
            "mean_robustness",
            "robustness_percent",
            "mean_relative_drop_percent",
            "minimum_map50",
        ]
    ]


# ============================================================
# SUMMARY BY CORRUPTION
# ============================================================

def corruption_summary(
    df: pd.DataFrame,
):

    result = (
        df.groupby(
            ["model", "corruption"],
            as_index=False,
        )
        .agg(
            mean_map50=("map50", "mean"),
            mean_map50_95=("map50_95", "mean"),
            mean_robustness=(
                "robustness_ratio",
                "mean",
            ),
            mean_relative_drop_percent=(
                "relative_drop_percent",
                "mean",
            ),
        )
    )

    result["Model"] = (
        result["model"]
        .map(MODEL_NAMES)
    )

    result["Corruption"] = (
        result["corruption"]
        .map(CORRUPTION_NAMES)
    )

    return result[
        [
            "Model",
            "Corruption",
            "mean_map50",
            "mean_map50_95",
            "mean_robustness",
            "mean_relative_drop_percent",
        ]
    ]


# ============================================================
# SUMMARY BY SEVERITY
# ============================================================

def severity_summary(
    df: pd.DataFrame,
):

    result = (
        df.groupby(
            ["model", "severity"],
            as_index=False,
        )
        .agg(
            mean_map50=("map50", "mean"),
            mean_map50_95=("map50_95", "mean"),
            mean_relative_drop_percent=(
                "relative_drop_percent",
                "mean",
            ),
        )
    )

    result["Model"] = (
        result["model"]
        .map(MODEL_NAMES)
    )

    return result[
        [
            "Model",
            "severity",
            "mean_map50",
            "mean_map50_95",
            "mean_relative_drop_percent",
        ]
    ]


# ============================================================
# SYNTHETIC HEATMAP
# ============================================================

def plot_synthetic_heatmap(
    corruption_table: pd.DataFrame,
):

    pivot = corruption_table.pivot(
        index="Model",
        columns="Corruption",
        values="mean_relative_drop_percent",
    )

    desired_rows = [
        "YOLOv8s",
        "YOLO11s",
        "YOLO26s",
    ]

    desired_cols = [
        CORRUPTION_NAMES[x]
        for x in CORRUPTIONS
    ]

    pivot = pivot.reindex(
        index=desired_rows,
        columns=desired_cols,
    )

    values = pivot.to_numpy()

    fig, ax = plt.subplots(
        figsize=(10, 4.5)
    )

    image = ax.imshow(
        values,
        aspect="auto",
    )

    ax.set_xticks(
        np.arange(len(pivot.columns))
    )

    ax.set_xticklabels(
        pivot.columns,
        rotation=25,
        ha="right",
    )

    ax.set_yticks(
        np.arange(len(pivot.index))
    )

    ax.set_yticklabels(
        pivot.index
    )

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):

            ax.text(
                j,
                i,
                f"{values[i, j]:.1f}%",
                ha="center",
                va="center",
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean relative mAP50 drop, %",
    )

    ax.set_title(
        "Robustness of YOLO models by corruption type"
    )

    save_plot(
        fig,
        "01_synthetic_robustness_heatmap",
    )


# ============================================================
# SEVERITY CURVES
# ============================================================

def plot_severity_curves(
    severity_table: pd.DataFrame,
):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for model in [
        "YOLOv8s",
        "YOLO11s",
        "YOLO26s",
    ]:

        subset = (
            severity_table[
                severity_table["Model"] == model
            ]
            .sort_values("severity")
        )

        ax.plot(
            subset["severity"],
            subset["mean_map50"],
            marker="o",
            label=model,
        )

    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Corruption severity")
    ax.set_ylabel("Mean mAP50")

    ax.set_title(
        "Detection performance with increasing corruption severity"
    )

    ax.legend()

    ax.grid(
        alpha=0.25
    )

    save_plot(
        fig,
        "02_severity_degradation_curves",
    )


# ============================================================
# MODEL ROBUSTNESS BAR
# ============================================================

def plot_model_robustness(
    summary: pd.DataFrame,
):

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    bars = ax.bar(
        summary["Model"],
        summary["robustness_percent"],
    )

    for bar, value in zip(
        bars,
        summary["robustness_percent"],
    ):

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            value,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
        )

    ax.set_ylabel(
        "Mean retained mAP50, %"
    )

    ax.set_title(
        "Overall robustness of YOLO architectures"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    save_plot(
        fig,
        "03_model_robustness",
    )


# ============================================================
# COCO-C
# ============================================================

def load_external():

    baseline_path = (
        RESULTS
        / "external_corruptions_summary.csv"
    )

    prep_path = (
        RESULTS
        / "external_preprocessing_summary.csv"
    )

    baseline = pd.read_csv(
        baseline_path
    )

    prep = pd.read_csv(
        prep_path
    )

    baseline = baseline[
        (baseline["dataset"] == "coco_c")
        & (baseline["model"] == "yolo26s.pt")
    ].copy()

    prep = prep[
        (prep["dataset"] == "coco_c")
        & (prep["model"] == "yolo26s.pt")
    ].copy()

    baseline = baseline.drop_duplicates(
        subset=[
            "corruption",
            "level",
            "model",
        ],
        keep="last",
    )

    prep = prep.drop_duplicates(
        subset=[
            "corruption",
            "level",
            "preprocessor",
            "model",
        ],
        keep="last",
    )

    return baseline, prep


# ============================================================
# VALIDATE COCO-C
# ============================================================

def validate_external(
    baseline: pd.DataFrame,
    prep: pd.DataFrame,
):

    expected_baseline = 15
    expected_preprocessing = 75

    print("\n" + "=" * 90)
    print("COCO-C MATRIX")
    print("=" * 90)

    print(
        f"Baseline expected: {expected_baseline}, "
        f"found: {len(baseline)}"
    )

    print(
        f"Preprocessing expected: {expected_preprocessing}, "
        f"found: {len(prep)}"
    )

    if len(baseline) != expected_baseline:
        raise RuntimeError(
            "Incomplete COCO-C baseline matrix."
        )

    if len(prep) != expected_preprocessing:
        raise RuntimeError(
            "Incomplete COCO-C preprocessing matrix."
        )

    print("COCO-C matrix complete.")


# ============================================================
# COCO-C ANALYSIS
# ============================================================

def analyze_external(
    baseline: pd.DataFrame,
    prep: pd.DataFrame,
):

    base = baseline[
        [
            "corruption",
            "level",
            "map50",
            "map50_95",
        ]
    ].rename(
        columns={
            "map50": "baseline_map50",
            "map50_95": "baseline_map50_95",
        }
    )

    result = prep.merge(
        base,
        on=[
            "corruption",
            "level",
        ],
        how="left",
    )

    result["delta_map50"] = (
        result["map50"]
        - result["baseline_map50"]
    )

    result["relative_delta_percent"] = (
        result["delta_map50"]
        / result["baseline_map50"]
        * 100
    )

    result["improved"] = (
        result["delta_map50"] > 0
    )

    return result


# ============================================================
# COCO-C METHOD SUMMARY
# ============================================================

def external_method_summary(
    df: pd.DataFrame,
):

    result = (
        df.groupby(
            "preprocessor",
            as_index=False,
        )
        .agg(
            mean_map50=("map50", "mean"),
            mean_map50_95=("map50_95", "mean"),
            mean_delta_map50=(
                "delta_map50",
                "mean",
            ),
            mean_relative_delta_percent=(
                "relative_delta_percent",
                "mean",
            ),
            improvements=(
                "improved",
                "sum",
            ),
            experiments=(
                "improved",
                "count",
            ),
            maximum_gain=(
                "delta_map50",
                "max",
            ),
            maximum_loss=(
                "delta_map50",
                "min",
            ),
        )
    )

    result["Method"] = (
        result["preprocessor"]
        .map(PREPROCESSOR_NAMES)
    )

    result["improvement_rate_percent"] = (
        result["improvements"]
        / result["experiments"]
        * 100
    )

    result["rank"] = (
        result["mean_delta_map50"]
        .rank(
            ascending=False,
            method="min",
        )
        .astype(int)
    )

    result = result.sort_values(
        "rank"
    )

    return result[
        [
            "rank",
            "Method",
            "mean_map50",
            "mean_map50_95",
            "mean_delta_map50",
            "mean_relative_delta_percent",
            "improvements",
            "experiments",
            "improvement_rate_percent",
            "maximum_gain",
            "maximum_loss",
        ]
    ]


# ============================================================
# COCO-C BY CORRUPTION
# ============================================================

def external_by_corruption(
    df: pd.DataFrame,
):

    result = (
        df.groupby(
            [
                "corruption",
                "preprocessor",
            ],
            as_index=False,
        )
        .agg(
            mean_map50=("map50", "mean"),
            mean_delta_map50=(
                "delta_map50",
                "mean",
            ),
            improvements=(
                "improved",
                "sum",
            ),
            experiments=(
                "improved",
                "count",
            ),
        )
    )

    result["Corruption"] = (
        result["corruption"]
        .map({
            "lenshading": "Lens shading",
            "memory": "Memory",
            "raindrop": "Raindrop",
        })
    )

    result["Method"] = (
        result["preprocessor"]
        .map(PREPROCESSOR_NAMES)
    )

    return result[
        [
            "Corruption",
            "Method",
            "mean_map50",
            "mean_delta_map50",
            "improvements",
            "experiments",
        ]
    ]


# ============================================================
# COCO-C PLOT
# ============================================================

def plot_external_methods(
    summary: pd.DataFrame,
):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(
        summary["Method"],
        summary["mean_delta_map50"],
    )

    ax.axhline(
        0,
        linewidth=1,
    )

    for bar, value in zip(
        bars,
        summary["mean_delta_map50"],
    ):

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            value,
            f"{value:+.4f}",
            ha="center",
            va=(
                "bottom"
                if value >= 0
                else "top"
            ),
        )

    ax.set_ylabel(
        "Mean ΔmAP50"
    )

    ax.set_title(
        "Preprocessing effectiveness on COCO-C"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    save_plot(
        fig,
        "04_cococ_preprocessing_effect",
    )


# ============================================================
# EXCEL
# ============================================================

def save_excel(
    synthetic,
    model_summary,
    corruption_table,
    severity_table,
    external,
    external_summary,
    external_corruption,
):

    path = (
        OUT
        / "robustness_report.xlsx"
    )

    with pd.ExcelWriter(
        path,
        engine="openpyxl",
    ) as writer:

        synthetic.to_excel(
            writer,
            sheet_name="Synthetic full",
            index=False,
        )

        model_summary.to_excel(
            writer,
            sheet_name="Model robustness",
            index=False,
        )

        corruption_table.to_excel(
            writer,
            sheet_name="By corruption",
            index=False,
        )

        severity_table.to_excel(
            writer,
            sheet_name="By severity",
            index=False,
        )

        external.to_excel(
            writer,
            sheet_name="COCO-C full",
            index=False,
        )

        external_summary.to_excel(
            writer,
            sheet_name="COCO-C methods",
            index=False,
        )

        external_corruption.to_excel(
            writer,
            sheet_name="COCO-C by corruption",
            index=False,
        )

    print(f"Saved: {path}")


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------
    # Synthetic robustness
    # --------------------------

    synthetic_raw = load_synthetic()

    validate_synthetic(
        synthetic_raw
    )

    baselines = load_baselines()

    synthetic = analyze_synthetic(
        synthetic_raw,
        baselines,
    )

    model_summary = (
        synthetic_model_summary(
            synthetic
        )
    )

    corruption_table = (
        corruption_summary(
            synthetic
        )
    )

    severity_table = (
        severity_summary(
            synthetic
        )
    )

    save_csv(
        synthetic,
        "01_synthetic_full",
    )

    save_csv(
        model_summary,
        "02_model_robustness",
    )

    save_csv(
        corruption_table,
        "03_robustness_by_corruption",
    )

    save_csv(
        severity_table,
        "04_robustness_by_severity",
    )

    plot_synthetic_heatmap(
        corruption_table
    )

    plot_severity_curves(
        severity_table
    )

    plot_model_robustness(
        model_summary
    )

    # --------------------------
    # COCO-C
    # --------------------------

    external_baseline, external_prep = (
        load_external()
    )

    validate_external(
        external_baseline,
        external_prep,
    )

    external = analyze_external(
        external_baseline,
        external_prep,
    )

    external_summary = (
        external_method_summary(
            external
        )
    )

    external_corruption = (
        external_by_corruption(
            external
        )
    )

    save_csv(
        external,
        "05_cococ_full",
    )

    save_csv(
        external_summary,
        "06_cococ_method_summary",
    )

    save_csv(
        external_corruption,
        "07_cococ_by_corruption",
    )

    plot_external_methods(
        external_summary
    )

    save_excel(
        synthetic,
        model_summary,
        corruption_table,
        severity_table,
        external,
        external_summary,
        external_corruption,
    )

    # --------------------------
    # Console
    # --------------------------

    print("\n" + "=" * 100)
    print("MODEL ROBUSTNESS")
    print("=" * 100)

    print(
        model_summary
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("COCO-C PREPROCESSING")
    print("=" * 100)

    print(
        external_summary
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("ROBUSTNESS REPORT COMPLETE")
    print("=" * 100)

    print(f"Output: {OUT}")


if __name__ == "__main__":
    main()