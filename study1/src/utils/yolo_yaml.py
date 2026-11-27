from pathlib import Path


COCO_SUBSET_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
}


def write_yolo_yaml(
    dataset_root: Path,
    yaml_name: str,
    split: str = "test",
) -> Path:
    names_text = "\n".join(
        f"  {class_id}: {name}"
        for class_id, name in COCO_SUBSET_NAMES.items()
    )

    yaml_text = f"""path: {dataset_root.as_posix()}
train: images/{split}
val: images/{split}

names:
{names_text}
"""

    yaml_path = dataset_root / yaml_name
    yaml_path.write_text(yaml_text, encoding="utf-8")

    return yaml_path