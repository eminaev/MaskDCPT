from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = (
    ROOT
    / "results"
    / "finetuning_analysis"
    / "per_class_comparison.csv"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "finetuning_analysis"
    / "report"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_dataset(
    df: pd.DataFrame,
    dataset: str,
    output_name: str,
):
    ROAD_CLASS_IDS = [0, 1, 2, 3, 5, 6, 7, 9]

    data = df[
        (df["dataset"] == dataset)
        & (df["class_id"].isin(ROAD_CLASS_IDS))
    ].copy()

    if data.empty:
        print(f"[SKIP] No data for {dataset}")
        return

    data = data.sort_values("class_id")

    class_names = (
        data["class_name"]
        .astype(str)
        .tolist()
    )

    pretrained = pd.to_numeric(
        data["YOLO11s pretrained"],
        errors="coerce",
    )

    finetuned = pd.to_numeric(
        data["YOLO11s mixed"],
        errors="coerce",
    )

    x = list(range(len(data)))
    width = 0.38

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.bar(
        [i - width / 2 for i in x],
        pretrained,
        width,
        label="YOLO11s pretrained",
    )

    ax.bar(
        [i + width / 2 for i in x],
        finetuned,
        width,
        label="YOLO11s fine-tuned",
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        class_names,
        rotation=35,
        ha="right",
    )

    ax.set_ylabel("AP@0.5")
    ax.set_ylim(0, 1.0)

    ax.set_title(
        f"Per-class AP@0.5 — {dataset}"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    ax.legend()

    fig.tight_layout()

    png_path = (
        OUTPUT_DIR
        / f"{output_name}.png"
    )

    pdf_path = (
        OUTPUT_DIR
        / f"{output_name}.pdf"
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


def main():
    df = pd.read_csv(INPUT)

    print("Columns:")
    for column in df.columns:
        print(f"  {column}")

    print(
        "\nDatasets:",
        df["dataset"]
        .drop_duplicates()
        .tolist()
    )

    plot_dataset(
        df,
        "BDD100K",
        "09_per_class_bdd100k",
    )

    plot_dataset(
        df,
        "COCO road8",
        "09_per_class_coco_road8",
    )


if __name__ == "__main__":
    main()