from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetCacheKey:
    dataset_name: str
    preprocessor_name: str
    split: str
    version: str = "v1"

    def directory_name(self) -> str:
        return f"{self.dataset_name}_{self.preprocessor_name}_{self.split}_{self.version}"


class DatasetCache:
    def __init__(self, cache_root: Path):
        self.cache_root = cache_root

    def get_path(self, key: DatasetCacheKey) -> Path:
        return self.cache_root / key.directory_name()

    def exists(self, key: DatasetCacheKey) -> bool:
        path = self.get_path(key)
        return (
            path.exists()
            and (path / "images" / key.split).exists()
            and (path / "labels" / key.split).exists()
            and any((path / "images" / key.split).glob("*.*"))
        )