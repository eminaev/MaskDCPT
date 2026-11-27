from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DetectionDataset:
    name: str
    root: Path
    yaml_path: Path
    split: str = "test"

    @property
    def images_dir(self) -> Path:
        path1 = self.root / "images" / self.split
        path2 = self.root / self.split / "images"

        if path1.exists():
            return path1

        return path2

    @property
    def labels_dir(self) -> Path:
        path1 = self.root / "labels" / self.split
        path2 = self.root / self.split / "labels"

        if path1.exists():
            return path1

        return path2