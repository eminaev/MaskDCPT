
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/bdd100k"
OUT = ROOT / "data/converted/bdd100k_study2"

CLASS_MAPPING = {
    "person": 0,
    "rider": 0,
    "bike": 1,
    "car": 2,
    "motor": 3,
    "bus": 5,
    "train": 6,
    "truck": 7,
    "traffic light": 9,
}

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light"
]


def convert(split):
    candidates = list(RAW.rglob(f"bdd100k_labels_images_{split}.json"))
    candidates += list(RAW.rglob(f"det_{split}.json"))

    if not candidates:
        print(f"{split}: JSON not found, skipping")
        return

    json_path = candidates[0]
    image_dir = RAW / split / "images"
    label_dir = OUT / "labels" / split
    label_dir.mkdir(parents=True, exist_ok=True)

    with json_path.open(encoding="utf-8") as f:
        records = json.load(f)

    counts = Counter()
    missing = 0

    for record in records:
        name = record.get("name")
        image_path = image_dir / name

        if not image_path.exists():
            missing += 1
            continue

        # BDD100K images are typically 1280 x 720.
        # Read actual dimensions rather than assuming them.
        from PIL import Image
        with Image.open(image_path) as image:
            width, height = image.size

        output = []

        for obj in record.get("labels", []):
            category = obj.get("category")
            box = obj.get("box2d")

            if category not in CLASS_MAPPING or not box:
                continue

            x1 = max(0.0, min(float(box["x1"]), width))
            y1 = max(0.0, min(float(box["y1"]), height))
            x2 = max(0.0, min(float(box["x2"]), width))
            y2 = max(0.0, min(float(box["y2"]), height))

            if x2 <= x1 or y2 <= y1:
                continue

            xc = (x1 + x2) / (2 * width)
            yc = (y1 + y2) / (2 * height)
            bw = (x2 - x1) / width
            bh = (y2 - y1) / height

            cls = CLASS_MAPPING[category]

            output.append(
                f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
            )
            counts[category] += 1

        (label_dir / f"{Path(name).stem}.txt").write_text(
            "\n".join(output), encoding="utf-8"
        )

    print(f"\n{split}: {len(records)} records, {missing} missing images")
    print("Total boxes:", sum(counts.values()))
    for category, count in counts.most_common():
        print(f"  {category}: {count}")


def main():
    for split in ("train", "val"):
        convert(split)

    yaml_path = OUT / "bdd100k_study2.yaml"
    yaml_path.write_text(
        f"path: {OUT.as_posix()}\n"
        f"train: {RAW.as_posix()}/train/images\n"
        f"val: {RAW.as_posix()}/val/images\n"
        "names:\n"
        + "".join(
            f"  {i}: {name}\n"
            for i, name in enumerate(COCO_NAMES)
        ),
        encoding="utf-8",
    )

    print("\nYAML:", yaml_path)


if __name__ == "__main__":
    main()
