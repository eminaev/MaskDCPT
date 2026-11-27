import cv2
import numpy as np
from src.core.preprocessor import ImagePreprocessor


class GammaPreprocessor(ImagePreprocessor):
    name = "gamma"

    def __init__(self, gamma: float = 1.2):
        self.gamma = gamma

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        inv_gamma = 1.0 / self.gamma

        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in range(256)
        ]).astype("uint8")

        return cv2.LUT(image_bgr, table)