from pathlib import Path
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "data" / "raw" / "bdd100k"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "converted" / "bdd100k_coco"


# BDD100K class id -> COCO class id
# 0 pedestrian    -> 0 person
# 1 rider         -> 0 person
# 2 car           -> 2 car
# 3 truck         -> 7 truck
# 4 bus           -> 5 bus
# 5 train         -> 6 train
# 6 motorcycle    -> 3 motorcycle
# 7 bicycle       -> 1 bicycle
# 8 traffic light -> 9 traffic light
# 9 traffic sign  -> skip
CLASS_MAPPING = {
    0: 0,
    1: 0,
    2: 2,
    3: 7,
    4: 5,
    5: 6,
    6: 3,
    7: 1,
    8: 9,
}


def convert_label_file(source_label: Path, output_label: Path) -> int:
    lines_out = []

    if not source_label.exists():
        output_label.write_text("", encoding="utf-8")
        return 0

    for line in source_label.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            continue

        old_class_id = int(parts[0])

        if old_class_id not in CLASS_MAPPING:
            continue

        new_class_id = CLASS_MAPPING[old_class_id]

        lines_out.append(
            f"{new_class_id} {parts[1]} {parts[2]} {parts[3]} {parts[4]}"
        )

    output_label.write_text("\n".join(lines_out), encoding="utf-8")

    return len(lines_out)


def convert_split(split: str):
    source_images = SOURCE_ROOT / split / "images"
    source_labels = SOURCE_ROOT / split / "labels"

    output_images = OUTPUT_ROOT / "images" / split
    output_labels = OUTPUT_ROOT / "labels" / split

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(source_images.glob("*.*"))

    converted_images = 0
    converted_boxes = 0
    empty_labels = 0

    for image_path in image_paths:
        source_label = source_labels / f"{image_path.stem}.txt"
        output_label = output_labels / f"{image_path.stem}.txt"

        shutil.copy2(image_path, output_images / image_path.name)

        boxes = convert_label_file(source_label, output_label)

        converted_images += 1
        converted_boxes += boxes

        if boxes == 0:
            empty_labels += 1

        if converted_images % 1000 == 0:
            print(f"{split}: converted {converted_images}/{len(image_paths)}")

    print(f"{split} finished")
    print(f"Images: {converted_images}")
    print(f"Boxes: {converted_boxes}")
    print(f"Empty labels: {empty_labels}")


def write_yaml():
    yaml_text = f"""path: {OUTPUT_ROOT.as_posix()}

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
  8: boat
  9: traffic light
"""

    yaml_path = OUTPUT_ROOT / "bdd100k_coco.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"YAML written: {yaml_path}")


def main():
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)

    for split in ["train", "val", "test"]:
        split_root = SOURCE_ROOT / split

        if split_root.exists():
            convert_split(split)

    write_yaml()


if __name__ == "__main__":
    main()