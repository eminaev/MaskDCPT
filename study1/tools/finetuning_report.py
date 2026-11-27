from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
FINETUNING_DIR = ROOT / "results" / "finetuning_analysis"

FINAL_FILE = FINETUNING_DIR / "finetuning_final_full.csv"
PER_CLASS_FILE = FINETUNING_DIR / "per_class_comparison.csv"

OUTPUT_DIR = FINETUNING_DIR / "report"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

DATASET_ORDER = [
    "bdd100k",
    "rtts",
    "dawn",
    "acdc",
    "coco_road8",
]

DATASET_NAMES = {
    "bdd100k": "BDD100K",
    "rtts": "RTTS",
    "dawn": "DAWN",
    "acdc": "ACDC",
    "coco_road8": "COCO road8",
}


# ============================================================
# LOAD DATA
# ============================================================

if not FINAL_FILE.exists():
    raise FileNotFoundError(
        f"Final fine-tuning file not found:\n{FINAL_FILE}"
    )

final = pd.read_csv(FINAL_FILE)

final["_order"] = final["dataset"].map(
    {name: i for i, name in enumerate(DATASET_ORDER)}
)

final = (
    final
    .sort_values("_order")
    .drop(columns="_order")
)

final["Dataset"] = final["dataset"].map(DATASET_NAMES)


# ============================================================
# TABLE 1
# MAIN FINE-TUNING COMPARISON
# ============================================================

main_table = pd.DataFrame({
    "Dataset": final["Dataset"],

    "Pretrained mAP50":
        final["pretrained_map50"],

    "Fine-tuned mAP50":
        final["finetuned_map50"],

    "Fine-tuned + CLAHE mAP50":
        final["clahe_map50"],

    "Pretrained mAP50-95":
        final["pretrained_map50_95"],

    "Fine-tuned mAP50-95":
        final["finetuned_map50_95"],

    "Fine-tuned + CLAHE mAP50-95":
        final["clahe_map50_95"],
})

main_table = main_table.round(4)

main_table.to_csv(
    OUTPUT_DIR / "01_finetuning_main_table.csv",
    index=False
)


# ============================================================
# TABLE 2
# EFFECT OF FINE-TUNING
# ============================================================

effect_table = pd.DataFrame({
    "Dataset": final["Dataset"],

    "Delta mAP50":
        final["ft_delta_map50"],

    "Relative mAP50 change (%)":
        final["ft_relative_map50_percent"],

    "Delta mAP50-95":
        final["ft_delta_map50_95"],

    "Relative mAP50-95 change (%)":
        final["ft_relative_map50_95_percent"],
})

effect_table = effect_table.round(4)

effect_table.to_csv(
    OUTPUT_DIR / "02_finetuning_effect.csv",
    index=False
)


# ============================================================
# TABLE 3
# EFFECT OF CLAHE AFTER FINE-TUNING
# ============================================================

clahe_table = pd.DataFrame({
    "Dataset": final["Dataset"],

    "Fine-tuned mAP50":
        final["finetuned_map50"],

    "Fine-tuned + CLAHE mAP50":
        final["clahe_map50"],

    "Delta mAP50":
        final["clahe_delta_map50"],

    "Fine-tuned mAP50-95":
        final["finetuned_map50_95"],

    "Fine-tuned + CLAHE mAP50-95":
        final["clahe_map50_95"],

    "Delta mAP50-95":
        final["clahe_delta_map50_95"],
})

clahe_table = clahe_table.round(4)

clahe_table.to_csv(
    OUTPUT_DIR / "03_clahe_after_finetuning.csv",
    index=False
)


# ============================================================
# TABLE 4
# FINAL RESULT VS ORIGINAL PRETRAINED
# ============================================================

final_effect = pd.DataFrame({
    "Dataset": final["Dataset"],

    "Original mAP50":
        final["pretrained_map50"],

    "Final mAP50":
        final["clahe_map50"],

    "Delta mAP50":
        final["final_delta_map50"],

    "Relative mAP50 change (%)":
        final["final_relative_map50_percent"],

    "Original mAP50-95":
        final["pretrained_map50_95"],

    "Final mAP50-95":
        final["clahe_map50_95"],

    "Delta mAP50-95":
        final["final_delta_map50_95"],

    "Relative mAP50-95 change (%)":
        final["final_relative_map50_95_percent"],
})

final_effect = final_effect.round(4)

final_effect.to_csv(
    OUTPUT_DIR / "04_final_vs_pretrained.csv",
    index=False
)


# ============================================================
# FIGURE 1
# mAP50 COMPARISON
# ============================================================

datasets = final["Dataset"].tolist()

x = np.arange(len(datasets))
width = 0.25

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x - width,
    final["pretrained_map50"],
    width,
    label="Pretrained",
)

ax.bar(
    x,
    final["finetuned_map50"],
    width,
    label="Fine-tuned",
)

ax.bar(
    x + width,
    final["clahe_map50"],
    width,
    label="Fine-tuned + CLAHE",
)

ax.set_ylabel("mAP@0.5")
ax.set_xlabel("Dataset")

ax.set_title(
    "YOLO11s performance before and after fine-tuning"
)

ax.set_xticks(x)
ax.set_xticklabels(datasets)

ax.set_ylim(
    0,
    max(
        final["pretrained_map50"].max(),
        final["finetuned_map50"].max(),
        final["clahe_map50"].max(),
    ) * 1.15
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "05_finetuning_map50.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# FIGURE 2
# mAP50-95 COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x - width,
    final["pretrained_map50_95"],
    width,
    label="Pretrained",
)

ax.bar(
    x,
    final["finetuned_map50_95"],
    width,
    label="Fine-tuned",
)

ax.bar(
    x + width,
    final["clahe_map50_95"],
    width,
    label="Fine-tuned + CLAHE",
)

ax.set_ylabel("mAP@0.5:0.95")
ax.set_xlabel("Dataset")

ax.set_title(
    "YOLO11s localization performance before and after fine-tuning"
)

ax.set_xticks(x)
ax.set_xticklabels(datasets)

ax.set_ylim(
    0,
    max(
        final["pretrained_map50_95"].max(),
        final["finetuned_map50_95"].max(),
        final["clahe_map50_95"].max(),
    ) * 1.15
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "06_finetuning_map50_95.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# FIGURE 3
# RELATIVE CHANGE
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6))

values = final["ft_relative_map50_percent"].to_numpy()

ax.bar(
    x,
    values,
)

ax.axhline(
    0,
    linewidth=1,
)

ax.set_ylabel("Relative mAP@0.5 change (%)")
ax.set_xlabel("Dataset")

ax.set_title(
    "Relative effect of fine-tuning on YOLO11s"
)

ax.set_xticks(x)
ax.set_xticklabels(datasets)

ax.grid(
    axis="y",
    alpha=0.25
)

for i, value in enumerate(values):

    offset = 4 if value >= 0 else -8

    va = "bottom" if value >= 0 else "top"

    ax.annotate(
        f"{value:+.1f}%",
        xy=(i, value),
        xytext=(0, offset),
        textcoords="offset points",
        ha="center",
        va=va,
    )

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "07_relative_finetuning_effect.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# PER-CLASS ANALYSIS
# ============================================================

per_class_available = PER_CLASS_FILE.exists()

if per_class_available:

    pc = pd.read_csv(PER_CLASS_FILE)

    # --------------------------------------------------------
    # Detect relevant columns
    # --------------------------------------------------------

    mixed_col = None
    pretrained_col = None

    for column in pc.columns:

        lower = column.lower()

        if (
            "ap50" in lower
            and "mixed" in lower
            and "95" not in lower
        ):
            mixed_col = column

        if (
            "ap50" in lower
            and "pretrained" in lower
            and "95" not in lower
        ):
            pretrained_col = column

    if mixed_col is None or pretrained_col is None:
        print(
            "\nWARNING: Could not automatically detect "
            "per-class AP50 columns."
        )

        per_class_available = False


# ============================================================
# PER-CLASS FIGURES
# ============================================================

if per_class_available:

    for dataset_name in ["BDD100K", "COCO road8"]:

        subset = pc[
            pc["dataset"].str.lower()
            == dataset_name.lower()
        ].copy()

        if subset.empty:
            print(
                f"\nWARNING: No per-class data for "
                f"{dataset_name}"
            )
            continue

        subset["delta_ap50"] = (
            subset[mixed_col]
            - subset[pretrained_col]
        )

        # Save table
        safe_name = (
            dataset_name
            .lower()
            .replace(" ", "_")
        )

        subset.to_csv(
            OUTPUT_DIR
            / f"08_per_class_{safe_name}.csv",
            index=False,
        )

        # ----------------------------------------------------
        # AP50 comparison
        # ----------------------------------------------------

        classes = subset["class_name"].tolist()

        xx = np.arange(len(classes))
        w = 0.36

        fig, ax = plt.subplots(figsize=(12, 6))

        ax.bar(
            xx - w / 2,
            subset[pretrained_col],
            w,
            label="Pretrained",
        )

        ax.bar(
            xx + w / 2,
            subset[mixed_col],
            w,
            label="Fine-tuned",
        )

        ax.set_ylabel("AP@0.5")

        ax.set_title(
            f"Per-class YOLO11s performance: {dataset_name}"
        )

        ax.set_xticks(xx)

        ax.set_xticklabels(
            classes,
            rotation=35,
            ha="right",
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.25
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR
            / f"09_per_class_{safe_name}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        # ----------------------------------------------------
        # AP50 delta
        # ----------------------------------------------------

        fig, ax = plt.subplots(figsize=(12, 6))

        ax.bar(
            xx,
            subset["delta_ap50"],
        )

        ax.axhline(
            0,
            linewidth=1,
        )

        ax.set_ylabel(
            "Fine-tuned AP50 - Pretrained AP50"
        )

        ax.set_title(
            f"Per-class fine-tuning effect: {dataset_name}"
        )

        ax.set_xticks(xx)

        ax.set_xticklabels(
            classes,
            rotation=35,
            ha="right",
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR
            / f"10_per_class_delta_{safe_name}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


# ============================================================
# SUMMARY
# ============================================================

summary = []

for _, row in final.iterrows():

    summary.append({
        "Dataset": row["Dataset"],

        "Pretrained mAP50":
            row["pretrained_map50"],

        "Fine-tuned mAP50":
            row["finetuned_map50"],

        "Fine-tuning relative change (%)":
            row["ft_relative_map50_percent"],

        "Fine-tuned + CLAHE mAP50":
            row["clahe_map50"],

        "Final relative change (%)":
            row["final_relative_map50_percent"],
    })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUTPUT_DIR / "11_summary.csv",
    index=False
)


# ============================================================
# EXCEL REPORT
# ============================================================

excel_path = OUTPUT_DIR / "finetuning_report.xlsx"

with pd.ExcelWriter(
    excel_path,
    engine="openpyxl"
) as writer:

    main_table.to_excel(
        writer,
        sheet_name="Main comparison",
        index=False,
    )

    effect_table.to_excel(
        writer,
        sheet_name="Fine-tuning effect",
        index=False,
    )

    clahe_table.to_excel(
        writer,
        sheet_name="CLAHE effect",
        index=False,
    )

    final_effect.to_excel(
        writer,
        sheet_name="Final vs pretrained",
        index=False,
    )

    summary.to_excel(
        writer,
        sheet_name="Summary",
        index=False,
    )

    if per_class_available:

        pc.to_excel(
            writer,
            sheet_name="Per-class",
            index=False,
        )


# ============================================================
# CONSOLE REPORT
# ============================================================

print("\n")
print("=" * 110)
print("FINE-TUNING REPORT")
print("=" * 110)

print("\n1. MAIN RESULTS\n")

print(
    main_table.to_string(index=False)
)

print("\n")
print("=" * 110)
print("2. FINE-TUNING EFFECT")
print("=" * 110)

print(
    effect_table.to_string(index=False)
)

print("\n")
print("=" * 110)
print("3. CLAHE AFTER FINE-TUNING")
print("=" * 110)

print(
    clahe_table.to_string(index=False)
)

print("\n")
print("=" * 110)
print("4. FINAL RESULT VS PRETRAINED")
print("=" * 110)

print(
    final_effect.to_string(index=False)
)


# ============================================================
# AUTOMATIC INTERPRETATION
# ============================================================

bdd = final[
    final["dataset"] == "bdd100k"
].iloc[0]

external = final[
    final["dataset"] != "bdd100k"
]

print("\n")
print("=" * 110)
print("5. KEY FINDINGS")
print("=" * 110)

print(
    "\nBDD100K:"
)

print(
    f"  mAP50: "
    f"{bdd['pretrained_map50']:.4f} -> "
    f"{bdd['finetuned_map50']:.4f} "
    f"({bdd['ft_relative_map50_percent']:+.2f}%)"
)

print(
    f"  mAP50-95: "
    f"{bdd['pretrained_map50_95']:.4f} -> "
    f"{bdd['finetuned_map50_95']:.4f} "
    f"({bdd['ft_relative_map50_95_percent']:+.2f}%)"
)

print(
    "\nExternal datasets:"
)

for _, row in external.iterrows():

    print(
        f"  {row['Dataset']:<12} "
        f"{row['pretrained_map50']:.4f} -> "
        f"{row['finetuned_map50']:.4f} "
        f"({row['ft_relative_map50_percent']:+.2f}%)"
    )


mean_external_change = (
    external["ft_relative_map50_percent"].mean()
)

mean_clahe_delta = (
    final["clahe_delta_map50"].mean()
)

clahe_wins = (
    final["clahe_delta_map50"] > 0
).sum()

print(
    f"\nMean relative mAP50 change on external datasets: "
    f"{mean_external_change:+.2f}%"
)

print(
    f"Mean CLAHE delta after fine-tuning: "
    f"{mean_clahe_delta:+.4f}"
)

print(
    f"CLAHE improved mAP50 on "
    f"{clahe_wins}/{len(final)} datasets."
)


# ============================================================
# FILE LIST
# ============================================================

print("\n")
print("=" * 110)
print("REPORT GENERATED")
print("=" * 110)

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file)

print(
    f"\nExcel report:\n{excel_path}"
)