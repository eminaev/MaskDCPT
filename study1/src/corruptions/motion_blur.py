import cv2
import numpy as np

from src.corruptions.base import ImageCorruption


class MotionBlurCorruption(ImageCorruption):
    name = "motion_blur"

    KERNEL_BY_SEVERITY = {
        1: 7,
        2: 15,
        3: 25,
    }

    ANGLE_BY_SEVERITY = {
        1: 0.0,
        2: 15.0,
        3: 30.0,
    }

    def __init__(self, severity: int):
        super().__init__(severity)

        self.kernel_size = self.KERNEL_BY_SEVERITY[severity]
        self.angle = self.ANGLE_BY_SEVERITY[severity]

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        kernel = self._motion_kernel(
            size=self.kernel_size,
            angle=self.angle,
        )

        return cv2.filter2D(image_bgr, -1, kernel)

    @staticmethod
    def _motion_kernel(size: int, angle: float) -> np.ndarray:
        kernel = np.zeros((size, size), dtype=np.float32)
        kernel[size // 2, :] = 1.0

        center = (size / 2 - 0.5, size / 2 - 0.5)

        rotation_matrix = cv2.getRotationMatrix2D(
            center=center,
            angle=angle,
            scale=1.0,
        )

        kernel = cv2.warpAffine(
            kernel,
            rotation_matrix,
            (size, size),
        )

        kernel_sum = kernel.sum()

        if kernel_sum > 0:
            kernel /= kernel_sum

        return kernel