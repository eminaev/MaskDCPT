from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = (
    ROOT
    / "results"
    / "baseline_comparison"
    / "plots"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


datasets = [
    "RTTS",
    "DAWN",
    "ACDC",
    "BDD100K",
    "COCO road8",
]

yolov8s = [
    0.5772,
    0.5248,
    0.3037,
    0.1764,
    0.691122,
]

yolo11s = [
    0.5978,
    0.5667,
    0.3234,
    0.1850,
    0.709015,
]

yolo26s = [
    0.5869,
    0.5613,
    0.3182,
    0.1869,
    0.707836,
]


x = np.arange(len(datasets))
width = 0.25

fig, ax = plt.subplots(
    figsize=(11, 6)
)

ax.bar(
    x - width,
    yolov8s,
    width,
    label="YOLOv8s",
)

ax.bar(
    x,
    yolo11s,
    width,
    label="YOLO11s",
)

ax.bar(
    x + width,
    yolo26s,
    width,
    label="YOLO26s",
)

ax.set_ylabel("mAP@0.5")

ax.set_title(
    "Baseline model comparison"
)

ax.set_xticks(x)
ax.set_xticklabels(datasets)

ax.set_ylim(0, 0.8)

ax.grid(
    axis="y",
    alpha=0.25,
)

ax.legend()

fig.tight_layout()

png_path = (
    OUTPUT_DIR
    / "baseline_map50_by_dataset.png"
)

pdf_path = (
    OUTPUT_DIR
    / "baseline_map50_by_dataset.pdf"
)

fig.savefig(
    png_path,
    dpi=200,
    bbox_inches="tight",
)

fig.savefig(
    pdf_path,
    bbox_inches="tight",
)

plt.close(fig)

print(f"Saved: {png_path}")
print(f"Saved: {pdf_path}")