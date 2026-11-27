from __future__ import annotations

import argparse
import os
import shutil
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Оставляем class ID без перенумерации.
# Они совпадают с первыми классами COCO и с головой обученной модели.
ROAD_CLASS_IDS = {
    0,  # person
    1,  # bicycle
    2,  # car
    3,  # motorcycle
    5,  # bus
    6,  # train
    7,  # truck
    9,  # traffic light
}

# YAML должен описывать все 10 выходов обученной модели.
# Классы 4 и 8 остаются в names, но не используются в разметке subset.
MODEL_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
}

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    root: Path
    split: str


DATASETS = {
    "coco": DatasetConfig(
        name="coco",
        root=PROJECT_ROOT / "data" / "converted" / "coco_val2017",
        split="val",
    ),
    "rtts": DatasetConfig(
        name="rtts",
        root=PROJECT_ROOT / "data" / "converted" / "rtts",
        split="test",
    ),
    "dawn": DatasetConfig(
        name="dawn",
        root=PROJECT_ROOT / "data" / "converted" / "dawn",
        split="test",
    ),
    "acdc": DatasetConfig(
        name="acdc",
        root=PROJECT_ROOT / "data" / "converted" / "acdc",
        split="val",
    ),
    "bdd100k": DatasetConfig(
        name="bdd100k",
        root=PROJECT_ROOT / "data" / "converted" / "bdd100k_coco",
        split="val",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Создаёт YOLO subset с дорожными классами "
            "0,1,2,3,5,6,7,9 без перенумерации."
        )
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=DATASETS.keys(),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Удалить и заново создать существующий subset.",
    )

    parser.add_argument(
        "--copy-images",
        action="store_true",
        help=(
            "Копировать изображения вместо hardlink. "
            "По умолчанию используются hardlink."
        ),
    )

    return parser.parse_args()


def resolve_split_dir(
    root: Path,
    kind: str,
    split: str,
) -> Path:
    candidates = [
        root / kind / split,
        root / split / kind,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Не найдена директория {kind} для split={split}.\n"
        f"Проверены пути:\n"
        + "\n".join(str(path) for path in candidates)
    )


def find_image(
    images_dir: Path,
    stem: str,
) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        candidate = images_dir / f"{stem}{suffix}"

        if candidate.exists():
            return candidate

        upper_candidate = images_dir / f"{stem}{suffix.upper()}"

        if upper_candidate.exists():
            return upper_candidate

    return None


def filter_label_lines(
    label_path: Path,
) -> tuple[list[str], dict[int, int]]:
    kept_lines: list[str] = []
    class_counts: dict[int, int] = {}

    for line_number, raw_line in enumerate(
        label_path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines(),
        start=1,
    ):
        line = raw_line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"Некорректная YOLO-строка: "
                f"{label_path}:{line_number}: {line}"
            )

        try:
            class_id = int(parts[0])

            coordinates = [
                float(value)
                for value in parts[1:]
            ]
        except ValueError as error:
            raise ValueError(
                f"Ошибка разбора label: "
                f"{label_path}:{line_number}: {line}"
            ) from error

        if not all(0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError(
                f"Координаты вне диапазона [0, 1]: "
                f"{label_path}:{line_number}: {line}"
            )

        if class_id not in ROAD_CLASS_IDS:
            continue

        kept_lines.append(
            f"{class_id} "
            f"{parts[1]} {parts[2]} {parts[3]} {parts[4]}"
        )

        class_counts[class_id] = (
            class_counts.get(class_id, 0) + 1
        )

    return kept_lines, class_counts


def link_or_copy_image(
    source: Path,
    destination: Path,
    copy_images: bool,
) -> None:
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if copy_images:
        shutil.copy2(source, destination)
        return

    try:
        os.link(source, destination)
    except OSError:
        # Если hardlink недоступен, используем обычное копирование.
        shutil.copy2(source, destination)


def write_yaml(
    output_root: Path,
    dataset_name: str,
    split: str,
) -> Path:
    yaml_path = (
        output_root
        / f"{dataset_name}_road8.yaml"
    )

    names_lines = "\n".join(
        f"  {class_id}: {class_name}"
        for class_id, class_name
        in MODEL_NAMES.items()
    )

    yaml_text = (
        f"path: {output_root.as_posix()}\n\n"
        f"train: images/{split}\n"
        f"val: images/{split}\n"
        f"test: images/{split}\n\n"
        f"names:\n"
        f"{names_lines}\n"
    )

    yaml_path.write_text(
        yaml_text,
        encoding="utf-8",
    )

    return yaml_path


def create_subset(
    config: DatasetConfig,
    force: bool,
    copy_images: bool,
) -> None:
    source_images = resolve_split_dir(
        config.root,
        "images",
        config.split,
    )

    source_labels = resolve_split_dir(
        config.root,
        "labels",
        config.split,
    )

    output_root = (
        PROJECT_ROOT
        / "data"
        / "converted"
        / "road_subsets"
        / f"{config.name}_road8"
    )

    output_images = (
        output_root
        / "images"
        / config.split
    )

    output_labels = (
        output_root
        / "labels"
        / config.split
    )

    if output_root.exists():
        if not force:
            raise FileExistsError(
                f"Subset уже существует: {output_root}\n"
                f"Для пересоздания добавь --force."
            )

        shutil.rmtree(output_root)

    output_images.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_labels.mkdir(
        parents=True,
        exist_ok=True,
    )

    label_paths = sorted(
        source_labels.glob("*.txt")
    )

    if not label_paths:
        raise RuntimeError(
            f"Label-файлы не найдены: {source_labels}"
        )

    total_labels = len(label_paths)
    included_images = 0
    excluded_empty = 0
    missing_images = 0
    total_boxes = 0
    class_counts: dict[int, int] = {}

    for index, label_path in enumerate(
        label_paths,
        start=1,
    ):
        filtered_lines, local_counts = (
            filter_label_lines(label_path)
        )

        if not filtered_lines:
            excluded_empty += 1
            continue

        image_path = find_image(
            source_images,
            label_path.stem,
        )

        if image_path is None:
            missing_images += 1
            print(
                f"[WARN] Не найдено изображение для "
                f"{label_path.name}"
            )
            continue

        destination_image = (
            output_images
            / image_path.name
        )

        destination_label = (
            output_labels
            / label_path.name
        )

        link_or_copy_image(
            source=image_path,
            destination=destination_image,
            copy_images=copy_images,
        )

        destination_label.write_text(
            "\n".join(filtered_lines) + "\n",
            encoding="utf-8",
        )

        included_images += 1
        total_boxes += len(filtered_lines)

        for class_id, count in local_counts.items():
            class_counts[class_id] = (
                class_counts.get(class_id, 0)
                + count
            )

        if index % 1000 == 0:
            print(
                f"Обработано labels: "
                f"{index}/{total_labels}; "
                f"в subset: {included_images}"
            )

    yaml_path = write_yaml(
        output_root=output_root,
        dataset_name=config.name,
        split=config.split,
    )

    report_lines = [
        f"dataset={config.name}",
        f"source_root={config.root}",
        f"split={config.split}",
        f"source_label_files={total_labels}",
        f"included_images={included_images}",
        f"excluded_empty={excluded_empty}",
        f"missing_images={missing_images}",
        f"total_boxes={total_boxes}",
        f"classes={sorted(ROAD_CLASS_IDS)}",
        "",
        "class_counts:",
    ]

    for class_id in sorted(ROAD_CLASS_IDS):
        report_lines.append(
            f"{class_id} "
            f"{MODEL_NAMES[class_id]} "
            f"{class_counts.get(class_id, 0)}"
        )

    report_path = output_root / "subset_report.txt"

    report_path.write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("SUBSET CREATED")
    print("=" * 80)
    print(f"Dataset: {config.name}")
    print(f"Source labels: {total_labels}")
    print(f"Included images: {included_images}")
    print(f"Excluded empty: {excluded_empty}")
    print(f"Missing images: {missing_images}")
    print(f"Boxes retained: {total_boxes}")
    print(f"YAML: {yaml_path}")
    print(f"Report: {report_path}")

    print("\nClasses:")

    for class_id in sorted(ROAD_CLASS_IDS):
        print(
            f"{class_id:2d} "
            f"{MODEL_NAMES[class_id]:15s} "
            f"{class_counts.get(class_id, 0)}"
        )

    if included_images == 0:
        raise RuntimeError(
            "Subset получился пустым."
        )


def main() -> None:
    args = parse_args()

    create_subset(
        config=DATASETS[args.dataset],
        force=args.force,
        copy_images=args.copy_images,
    )


if __name__ == "__main__":
    main()