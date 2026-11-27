from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class CorruptionConfig:
    name: str
    severity: int

    def output_name(self) -> str:
        return f"{self.name}_{self.severity}"


class ImageCorruption(ABC):
    name: str

    def __init__(self, severity: int):
        if severity not in (1, 2, 3):
            raise ValueError(
                f"Severity must be 1, 2 or 3, got: {severity}"
            )
        self.severity = severity

    @abstractmethod
    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        pass

    @property
    def config(self) -> CorruptionConfig:
        return CorruptionConfig(
            name=self.name,
            severity=self.severity,
        )


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Failed to read image: {path}")

    return image


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    ok = cv2.imwrite(str(path), image)

    if not ok:
        raise ValueError(f"Failed to write image: {path}")


def clip_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)