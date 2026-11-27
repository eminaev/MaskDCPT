from abc import ABC, abstractmethod
import numpy as np


class ImagePreprocessor(ABC):
    name: str

    @abstractmethod
    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        pass