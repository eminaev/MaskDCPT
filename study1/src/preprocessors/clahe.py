import cv2
import numpy as np
from src.core.preprocessor import ImagePreprocessor


class ClahePreprocessor(ImagePreprocessor):
    name = "clahe"

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid_size,
        )

        l_clahe = clahe.apply(l)
        merged = cv2.merge((l_clahe, a, b))

        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)