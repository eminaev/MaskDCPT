from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "report_figures"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


FILES = [
    # ========================================================
    # BASELINE
    # ========================================================

    PROJECT_ROOT
    / "results"
    / "baseline_comparison"
    / "plots"
    / "baseline_map50_by_dataset.png",

    # ========================================================
    # PREPROCESSING
    # ========================================================

    PROJECT_ROOT
    / "results"
    / "article_tables"
    / "plots"
    / "07_preprocessing_by_model.png",

    PROJECT_ROOT
    / "results"
    / "article_tables"
    / "plots"
    / "08_preprocessing_by_dataset.png",

    # ========================================================
    # SYNTHETIC ROBUSTNESS
    # ========================================================

    PROJECT_ROOT
    / "results"
    / "robustness_report"
    / "plots"
    / "01_synthetic_robustness_heatmap.png",

    PROJECT_ROOT
    / "results"
    / "robustness_report"
    / "plots"
    / "02_severity_degradation_curves.png",

    PROJECT_ROOT
    / "results"
    / "robustness_report"
    / "plots"
    / "03_model_robustness.png",

    # ========================================================
    # COCO-C
    #
    # Общий coco_c_external_corruptions_map50.png
    # специально НЕ используем:
    # разные corruption имеют разные шкалы level.
    # ========================================================

    PROJECT_ROOT
    / "results"
    / "plots"
    / "external_corruptions"
    / "coco_c_lenshading_map50.png",

    PROJECT_ROOT
    / "results"
    / "plots"
    / "external_corruptions"
    / "coco_c_memory_map50.png",

    PROJECT_ROOT
    / "results"
    / "plots"
    / "external_corruptions"
    / "coco_c_raindrop_map50.png",

    # ========================================================
    # COCO-C PREPROCESSING
    # ========================================================

    PROJECT_ROOT
    / "results"
    / "plots"
    / "external_preprocessing"
    / "coco_c_mean_delta_map50_by_preprocessor.png",

    # ========================================================
    # FINE-TUNING
    # ========================================================

    PROJECT_ROOT
    / "results"
    / "finetuning_analysis"
    / "report"
    / "05_finetuning_map50.png",

    PROJECT_ROOT
    / "results"
    / "finetuning_analysis"
    / "report"
    / "07_relative_finetuning_effect.png",

    PROJECT_ROOT
    / "results"
    / "finetuning_analysis"
    / "report"
    / "09_per_class_bdd100k.png",

    PROJECT_ROOT
    / "results"
    / "finetuning_analysis"
    / "report"
    / "09_per_class_coco_road8.png",
]


MAX_WIDTH = 1600
JPEG_QUALITY = 88


def convert_image(source: Path) -> None:
    if not source.exists():
        print(f"[MISSING] {source}")
        return

    image = Image.open(source)

    # JPEG не поддерживает alpha-канал.
    if image.mode != "RGB":
        image = image.convert("RGB")

    original_width = image.width
    original_height = image.height

    if image.width > MAX_WIDTH:
        scale = MAX_WIDTH / image.width

        new_width = MAX_WIDTH
        new_height = round(
            image.height * scale
        )

        image = image.resize(
            (
                new_width,
                new_height,
            ),
            Image.Resampling.LANCZOS,
        )

    destination = (
        OUTPUT_DIR
        / f"{source.stem}.jpg"
    )

    image.save(
        destination,
        format="JPEG",
        quality=JPEG_QUALITY,
        optimize=True,
    )

    input_size = (
        source.stat().st_size
        / 1024
        / 1024
    )

    output_size = (
        destination.stat().st_size
        / 1024
        / 1024
    )

    print(
        f"[OK] {source.name}"
    )

    print(
        f"     {original_width}x{original_height}"
        f" -> {image.width}x{image.height}"
    )

    print(
        f"     {input_size:.2f} MB"
        f" -> {output_size:.2f} MB"
    )

    print(
        f"     {destination}"
    )


def main() -> None:
    print("=" * 80)
    print("PREPARING REPORT FIGURES")
    print("=" * 80)

    print(
        f"\nOutput directory:\n"
        f"{OUTPUT_DIR}\n"
    )

    converted = 0
    missing = 0

    for source in FILES:
        if source.exists():
            converted += 1
        else:
            missing += 1

        convert_image(source)

        print()

    print("=" * 80)
    print("DONE")
    print("=" * 80)

    print(
        f"Expected files: {len(FILES)}"
    )

    print(
        f"Existing:       {converted}"
    )

    print(
        f"Missing:        {missing}"
    )

    print(
        f"\nPrepared figures:\n"
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()