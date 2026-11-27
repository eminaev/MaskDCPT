from pathlib import Path
import random
import shutil


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "converted" / "dawn"

SOURCE_IMAGES = SOURCE / "images" / "test"
SOURCE_LABELS = SOURCE / "labels" / "test"

OUTPUT = ROOT / "data" / "converted" / "dawn_split"

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def main():
    random.seed(SEED)

    images = sorted(
        list(SOURCE_IMAGES.glob("*.jpg"))
        + list(SOURCE_IMAGES.glob("*.jpeg"))
        + list(SOURCE_IMAGES.glob("*.png"))
    )

    if not images:
        raise RuntimeError("No images found")

    valid = []

    for image in images:
        label = SOURCE_LABELS / f"{image.stem}.txt"

        if label.exists():
            valid.append(image)

    print(f"Images with labels: {len(valid)}")

    random.shuffle(valid)

    n = len(valid)

    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)

    splits = {
        "train": valid[:train_end],
        "val": valid[train_end:val_end],
        "test": valid[val_end:],
    }

    for split, split_images in splits.items():

        image_dir = OUTPUT / "images" / split
        label_dir = OUTPUT / "labels" / split

        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for image in split_images:

            label = SOURCE_LABELS / f"{image.stem}.txt"

            shutil.copy2(
                image,
                image_dir / image.name,
            )

            shutil.copy2(
                label,
                label_dir / label.name,
            )

        print(
            f"{split}: {len(split_images)}"
        )

    yaml = """path: data/converted/dawn_split
train: images/train
val: images/val
test: images/test

names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: airplane
  5: bus
  6: train
  7: truck
"""

    yaml_path = OUTPUT / "dawn_split.yaml"

    yaml_path.write_text(
        yaml,
        encoding="utf-8",
    )

    print(f"Saved YAML: {yaml_path}")


if __name__ == "__main__":
    main()