from pathlib import Path
import json
import shutil

from tools.coco_to_yolo import convert_coco_json_to_yolo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COCO_RAW = PROJECT_ROOT / "data" / "raw" / "coco"
IMAGES_ROOT = COCO_RAW / "val2017"
ANNOTATION_JSON = COCO_RAW / "annotations" / "instances_val2017.json"

OUTPUT_ROOT = PROJECT_ROOT / "data" / "converted" / "coco_val2017"


def get_coco_names() -> dict[int, str]:
    data = json.loads(ANNOTATION_JSON.read_text(encoding="utf-8"))

    categories = sorted(data["categories"], key=lambda x: x["id"])

    # COCO category ids не идут подряд: 1,2,3,4,5,6,7,8,9,10,11,13...
    # Наш coco_to_yolo.py перенумеровывает их в 0..79 в порядке category id.
    return {
        idx: cat["name"]
        for idx, cat in enumerate(categories)
    }


def write_yaml():
    names = get_coco_names()

    names_text = "\n".join(
        f"  {idx}: {name}"
        for idx, name in names.items()
    )

    yaml_text = f"""path: {OUTPUT_ROOT.as_posix()}
train: images/val
val: images/val

names:
{names_text}
"""

    yaml_path = OUTPUT_ROOT / "coco_val2017.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")

    print(f"YAML written: {yaml_path}")


def main():
    if not IMAGES_ROOT.exists():
        raise FileNotFoundError(f"Images dir not found: {IMAGES_ROOT}")

    if not ANNOTATION_JSON.exists():
        raise FileNotFoundError(f"Annotation JSON not found: {ANNOTATION_JSON}")

    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)

    convert_coco_json_to_yolo(
        annotation_json=ANNOTATION_JSON,
        images_root=IMAGES_ROOT,
        output_root=OUTPUT_ROOT,
        split="val",
        category_id_to_yolo_id=None,
        copy_images=True,
    )

    write_yaml()


if __name__ == "__main__":
    main()