from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "article_tables"
OUTPUT = ROOT / "results" / "article_tables" / "plots"

OUTPUT.mkdir(parents=True, exist_ok=True)


MODELS = ["YOLOv8s", "YOLO11s", "YOLO26s"]

METHODS = [
    "None",
    "CLAHE",
    "Gamma",
    "DCP",
    "Retinex",
    "MSRCR",
]

PROCESSED_METHODS = [
    "CLAHE",
    "Gamma",
    "DCP",
    "Retinex",
    "MSRCR",
]

DATASETS = [
    "RTTS",
    "DAWN",
    "ACDC",
    "BDD100K",
]


def save(fig, name):
    fig.savefig(
        OUTPUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT / f"{name}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def annotate_bars(ax, bars, fmt=".3f"):
    for bar in bars:
        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            format(height, fmt),
            ha="center",
            va="bottom",
            fontsize=8,
        )


# ============================================================
# 1. BASELINE MODELS
# ============================================================

baseline = pd.read_csv(
    TABLES / "01_baselines.csv"
)

baseline_without_mean = baseline[
    baseline["Dataset"] != "Mean"
].copy()

x = np.arange(len(DATASETS))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 5.5))

for i, model in enumerate(MODELS):
    bars = ax.bar(
        x + (i - 1) * width,
        baseline_without_mean[model],
        width,
        label=model,
    )

    annotate_bars(ax, bars)

ax.set_ylabel("mAP50")
ax.set_xlabel("Dataset")
ax.set_title("Baseline performance of YOLO models")
ax.set_xticks(x)
ax.set_xticklabels(DATASETS)
ax.legend()
ax.grid(axis="y", alpha=0.25)

save(fig, "01_baseline_models")


# ============================================================
# 2. MEAN BASELINE
# ============================================================

mean_row = baseline[
    baseline["Dataset"] == "Mean"
].iloc[0]

values = [
    mean_row["YOLOv8s"],
    mean_row["YOLO11s"],
    mean_row["YOLO26s"],
]

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    MODELS,
    values,
)

annotate_bars(ax, bars, ".4f")

ax.set_ylabel("Mean mAP50")
ax.set_title(
    "Mean baseline performance across datasets"
)
ax.grid(axis="y", alpha=0.25)

save(fig, "02_mean_baseline")


# ============================================================
# 3. PREPROCESSOR SUMMARY
# ============================================================

summary = pd.read_csv(
    TABLES / "05_preprocessor_summary.csv"
)

fig, ax = plt.subplots(figsize=(9, 5))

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
    offset = 0.001 if value >= 0 else -0.003

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + offset,
        f"{value:+.4f}",
        ha="center",
        va="bottom" if value >= 0 else "top",
        fontsize=9,
    )

ax.set_ylabel("Mean ΔmAP50")
ax.set_title(
    "Average effect of preprocessing on detection accuracy"
)
ax.grid(axis="y", alpha=0.25)

save(fig, "03_mean_delta_map50")


# ============================================================
# 4. IMPROVEMENT RATE
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    summary["Method"],
    summary["improvement_rate_percent"],
)

for bar, value in zip(
    bars,
    summary["improvement_rate_percent"],
):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.1f}%",
        ha="center",
        fontsize=9,
    )

ax.set_ylim(0, 105)
ax.set_ylabel("Improved experiments, %")
ax.set_title(
    "Frequency of preprocessing improvements"
)
ax.grid(axis="y", alpha=0.25)

save(fig, "04_improvement_rate")


# ============================================================
# 5. DELTA MAP50 HEATMAP
# ============================================================

delta = pd.read_csv(
    TABLES / "04_delta_map50.csv"
)

delta["Label"] = (
    delta["Dataset"]
    + " / "
    + delta["Model"]
)

matrix = delta[
    PROCESSED_METHODS
].to_numpy()

fig, ax = plt.subplots(
    figsize=(9, 8)
)

image = ax.imshow(
    matrix,
    aspect="auto",
)

ax.set_xticks(
    np.arange(len(PROCESSED_METHODS))
)

ax.set_xticklabels(
    PROCESSED_METHODS
)

ax.set_yticks(
    np.arange(len(delta))
)

ax.set_yticklabels(
    delta["Label"]
)

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        value = matrix[i, j]

        ax.text(
            j,
            i,
            f"{value:+.3f}",
            ha="center",
            va="center",
            fontsize=8,
        )

fig.colorbar(
    image,
    ax=ax,
    label="ΔmAP50",
)

ax.set_title(
    "Effect of preprocessing relative to baseline"
)

save(fig, "05_delta_map50_heatmap")


# ============================================================
# 6. ABSOLUTE MAP50 HEATMAP
# ============================================================

full = pd.read_csv(
    TABLES / "02_map50_full.csv"
)

full["Label"] = (
    full["Dataset"]
    + " / "
    + full["Model"]
)

matrix = full[METHODS].to_numpy()

fig, ax = plt.subplots(
    figsize=(10, 8)
)

image = ax.imshow(
    matrix,
    aspect="auto",
)

ax.set_xticks(
    np.arange(len(METHODS))
)

ax.set_xticklabels(
    METHODS
)

ax.set_yticks(
    np.arange(len(full))
)

ax.set_yticklabels(
    full["Label"]
)

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        value = matrix[i, j]

        ax.text(
            j,
            i,
            f"{value:.3f}",
            ha="center",
            va="center",
            fontsize=8,
        )

fig.colorbar(
    image,
    ax=ax,
    label="mAP50",
)

ax.set_title(
    "Detection accuracy across models and preprocessing methods"
)

save(fig, "06_map50_heatmap")


# ============================================================
# 7. PREPROCESSING BY MODEL
# ============================================================

by_model = pd.read_csv(
    TABLES / "06_preprocessing_by_model.csv"
)

fig, ax = plt.subplots(
    figsize=(10, 5.5)
)

x = np.arange(len(PROCESSED_METHODS))
width = 0.25

for index, model in enumerate(MODELS):

    subset = (
        by_model[
            by_model["Model"] == model
        ]
        .set_index("Method")
        .reindex(PROCESSED_METHODS)
    )

    ax.bar(
        x + (index - 1) * width,
        subset["mean_delta_map50"],
        width,
        label=model,
    )

ax.axhline(
    0,
    linewidth=1,
)

ax.set_xticks(x)
ax.set_xticklabels(PROCESSED_METHODS)

ax.set_ylabel("Mean ΔmAP50")
ax.set_title(
    "Preprocessing effect by YOLO architecture"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

save(fig, "07_preprocessing_by_model")


# ============================================================
# 8. PREPROCESSING BY DATASET
# ============================================================

by_dataset = pd.read_csv(
    TABLES / "07_preprocessing_by_dataset.csv"
)

fig, ax = plt.subplots(
    figsize=(11, 6)
)

x = np.arange(len(PROCESSED_METHODS))
width = 0.18

for index, dataset in enumerate(DATASETS):

    subset = (
        by_dataset[
            by_dataset["Dataset"] == dataset
        ]
        .set_index("Method")
        .reindex(PROCESSED_METHODS)
    )

    ax.bar(
        x
        + (
            index
            - (len(DATASETS) - 1) / 2
        )
        * width,
        subset["mean_delta_map50"],
        width,
        label=dataset,
    )

ax.axhline(
    0,
    linewidth=1,
)

ax.set_xticks(x)
ax.set_xticklabels(
    PROCESSED_METHODS
)

ax.set_ylabel("Mean ΔmAP50")

ax.set_title(
    "Preprocessing effect by dataset"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

save(fig, "08_preprocessing_by_dataset")


print("=" * 80)
print("ARTICLE PLOTS CREATED")
print("=" * 80)
print(OUTPUT)