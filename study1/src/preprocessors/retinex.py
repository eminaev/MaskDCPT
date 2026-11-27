import cv2
import numpy as np

from src.core.preprocessor import ImagePreprocessor


class RetinexPreprocessor(ImagePreprocessor):
    name = "retinex"

    def __init__(self, sigma: float = 30.0):
        self.sigma = sigma

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        image = image_bgr.astype(np.float32) + 1.0

        blur = cv2.GaussianBlur(
            image,
            ksize=(0, 0),
            sigmaX=self.sigma,
            sigmaY=self.sigma,
        ) + 1.0

        retinex = np.log(image) - np.log(blur)

        for c in range(3):
            channel = retinex[:, :, c]
            channel = cv2.normalize(
                channel,
                None,
                alpha=0,
                beta=255,
                norm_type=cv2.NORM_MINMAX,
            )
            retinex[:, :, c] = channel

        return np.clip(retinex, 0, 255).astype(np.uint8)