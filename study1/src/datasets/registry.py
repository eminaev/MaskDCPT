from pathlib import Path

from src.core.dataset import DetectionDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS = {
    "rtts": DetectionDataset(
        name="rtts",
        root=PROJECT_ROOT / "data" / "converted" / "rtts",
        yaml_path=(
            PROJECT_ROOT
            / "data"
            / "converted"
            / "rtts"
            / "rtts.yaml"
        ),
        split="test",
    ),
    "dawn": DetectionDataset(
        name="dawn",
        root=PROJECT_ROOT / "data" / "converted" / "dawn",
        yaml_path=(
            PROJECT_ROOT
            / "data"
            / "converted"
            / "dawn"
            / "dawn.yaml"
        ),
        split="test",
    ),
    "acdc": DetectionDataset(
        name="acdc",
        root=PROJECT_ROOT / "data" / "converted" / "acdc",
        yaml_path=(
            PROJECT_ROOT
            / "data"
            / "converted"
            / "acdc"
            / "acdc.yaml"
        ),
        split="val",
    ),
    "coco": DetectionDataset(
        name="coco",
        root=PROJECT_ROOT / "data" / "converted" / "coco_val2017",
        yaml_path=PROJECT_ROOT / "data" / "converted" / "coco_val2017" / "coco_val2017.yaml",
        split="val",
    ),
    "bdd100k": DetectionDataset(
        name="bdd100k",
        root=PROJECT_ROOT / "data" / "converted" / "bdd100k_coco",
        yaml_path=(
            PROJECT_ROOT
            / "data"
            / "converted"
            / "bdd100k_coco"
            / "bdd100k_coco.yaml"
        ),
        split="val",
    ),
    "coco_road8": DetectionDataset(
        name="coco_road8",
        root=(
            PROJECT_ROOT
            / "data"
            / "converted"
            / "road_subsets"
            / "coco_road8"
        ),
        yaml_path=(
            PROJECT_ROOT
            / "data"
            / "converted"
            / "road_subsets"
            / "coco_road8"
            / "coco_road8.yaml"
        ),
        split="val",
    ),
}


def get_dataset(name: str) -> DetectionDataset:
    if name not in DATASETS:
        raise ValueError(
            f"Unknown dataset: {name}. "
            f"Available: {list(DATASETS)}"
        )

    return DATASETS[name]