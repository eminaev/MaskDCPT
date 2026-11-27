import numpy as np
from src.core.preprocessor import ImagePreprocessor


class NoPreprocessor(ImagePreprocessor):
    name = "none"

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        return image_bgr