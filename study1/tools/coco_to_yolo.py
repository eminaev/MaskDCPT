from pathlib import Path
import json
import shutil
from collections import defaultdict
from typing import Dict, Iterable


def coco_bbox_to_yolo(
    bbox: list[float],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    x, y, w, h = bbox

    x_center = (x + w / 2.0) / image_width
    y_center = (y + h / 2.0) / image_height
    width = w / image_width
    height = h / image_height

    return x_center, y_center, width, height


def find_image(images_root: Path, file_name: str) -> Path | None:
    direct = images_root / file_name
    if direct.exists():
        return direct

    name = Path(file_name).name

    matches = list(images_root.rglob(name))
    if matches:
        return matches[0]

    return None


def convert_coco_json_to_yolo(
    annotation_json: Path,
    images_root: Path,
    output_root: Path,
    split: str,
    category_id_to_yolo_id: Dict[int, int] | None = None,
    copy_images: bool = True,
) -> None:
    annotation_json = Path(annotation_json)
    images_root = Path(images_root)
    output_root = Path(output_root)

    images_out = output_root / "images" / split
    labels_out = output_root / "labels" / split

    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    data = json.loads(annotation_json.read_text(encoding="utf-8"))

    images = {img["id"]: img for img in data["images"]}
    categories = data.get("categories", [])

    if category_id_to_yolo_id is None:
        sorted_category_ids = sorted(cat["id"] for cat in categories)
        category_id_to_yolo_id = {
            cat_id: idx for idx, cat_id in enumerate(sorted_category_ids)
        }

    annotations_by_image = defaultdict(list)

    for ann in data.get("annotations", []):
        if ann.get("iscrowd", 0) == 1:
            continue

        image_id = ann["image_id"]
        category_id = ann["category_id"]

        if category_id not in category_id_to_yolo_id:
            continue

        annotations_by_image[image_id].append(ann)

    converted_images = 0
    converted_boxes = 0
    missing_images = 0
    empty_images = 0

    for image_id, image_info in images.items():
        file_name = image_info["file_name"]
        image_width = int(image_info["width"])
        image_height = int(image_info["height"])

        image_path = find_image(images_root, file_name)

        if image_path is None:
            missing_images += 1
            continue

        yolo_lines = []

        for ann in annotations_by_image.get(image_id, []):
            bbox = ann["bbox"]

            if bbox[2] <= 0 or bbox[3] <= 0:
                continue

            yolo_id = category_id_to_yolo_id[ann["category_id"]]

            x, y, w, h = coco_bbox_to_yolo(
                bbox=bbox,
                image_width=image_width,
                image_height=image_height,
            )

            x = min(max(x, 0.0), 1.0)
            y = min(max(y, 0.0), 1.0)
            w = min(max(w, 0.0), 1.0)
            h = min(max(h, 0.0), 1.0)

            if w <= 0 or h <= 0:
                continue

            yolo_lines.append(f"{yolo_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

        if not yolo_lines:
            empty_images += 1
            continue

        output_image_path = images_out / image_path.name
        output_label_path = labels_out / f"{image_path.stem}.txt"

        if copy_images:
            shutil.copy2(image_path, output_image_path)

        output_label_path.write_text("\n".join(yolo_lines), encoding="utf-8")

        converted_images += 1
        converted_boxes += len(yolo_lines)

        if converted_images % 500 == 0:
            print(f"Converted images: {converted_images}")

    print("COCO -> YOLO conversion finished")
    print(f"Annotation: {annotation_json}")
    print(f"Images root: {images_root}")
    print(f"Output root: {output_root}")
    print(f"Split: {split}")
    print(f"Converted images: {converted_images}")
    print(f"Converted boxes: {converted_boxes}")
    print(f"Missing images: {missing_images}")
    print(f"Empty images skipped: {empty_images}")