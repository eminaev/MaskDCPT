from pathlib import Path
import shutil

from tools.coco_to_yolo import convert_coco_json_to_yolo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ACDC_ROOT = PROJECT_ROOT / "data" / "raw" / "ACDC"
RGB_ROOT = ACDC_ROOT / "rgb_anon"
GT_DETECTION_ROOT = ACDC_ROOT / "gt_detection"

OUTPUT_ROOT = PROJECT_ROOT / "data" / "converted" / "acdc"

# ACDC detection категории обычно Cityscapes-like.
# Сначала оставляем локальные id 0..N-1.
# После первого запуска посмотрим categories из JSON и при необходимости сопоставим с COCO id.
CATEGORY_ID_TO_YOLO_ID = {
    24: 0,
    26: 2,
    27: 7,
    28: 5,
    31: 6,
    32: 3,
    33: 1,
}


def remove_output():
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)


def write_yaml():
    yaml_text = f"""path: {OUTPUT_ROOT.as_posix()}
train: images/train
val: images/val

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

    yaml_path = OUTPUT_ROOT / "acdc.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"YAML written: {yaml_path}")


def main():
    train_json = GT_DETECTION_ROOT / "instancesonly_train_gt_detection.json"
    val_json = GT_DETECTION_ROOT / "instancesonly_val_gt_detection.json"

    if not train_json.exists():
        raise FileNotFoundError(f"Train JSON not found: {train_json}")

    if not val_json.exists():
        raise FileNotFoundError(f"Val JSON not found: {val_json}")

    remove_output()

    convert_coco_json_to_yolo(
        annotation_json=train_json,
        images_root=RGB_ROOT,
        output_root=OUTPUT_ROOT,
        split="train",
        category_id_to_yolo_id=CATEGORY_ID_TO_YOLO_ID,
    )

    convert_coco_json_to_yolo(
        annotation_json=val_json,
        images_root=RGB_ROOT,
        output_root=OUTPUT_ROOT,
        split="val",
        category_id_to_yolo_id=CATEGORY_ID_TO_YOLO_ID,
    )

    write_yaml()


if __name__ == "__main__":
    main()