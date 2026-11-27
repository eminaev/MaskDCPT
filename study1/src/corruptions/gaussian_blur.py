import cv2
import numpy as np

from src.corruptions.base import ImageCorruption


class GaussianBlurCorruption(ImageCorruption):
    name = "gaussian_blur"

    KERNEL_BY_SEVERITY = {
        1: 3,
        2: 7,
        3: 11,
    }

    SIGMA_BY_SEVERITY = {
        1: 0.8,
        2: 1.5,
        3: 2.5,
    }

    def __init__(self, severity: int):
        super().__init__(severity)

        self.kernel = self.KERNEL_BY_SEVERITY[severity]
        self.sigma = self.SIGMA_BY_SEVERITY[severity]

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(
            image_bgr,
            (self.kernel, self.kernel),
            sigmaX=self.sigma,
            sigmaY=self.sigma,
        )