import cv2
import numpy as np
from src.core.preprocessor import ImagePreprocessor


class DcpPreprocessor(ImagePreprocessor):
    name = "dcp"

    def __init__(self, t0: float = 0.1, omega: float = 0.95, patch_size: int = 15):
        self.t0 = t0
        self.omega = omega
        self.patch_size = patch_size

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        image = image_bgr.astype(np.float32) / 255.0

        dark = self._dark_channel(image)
        atmospheric_light = self._estimate_atmospheric_light(image, dark)
        transmission = self._estimate_transmission(image, atmospheric_light)

        transmission = np.maximum(transmission, self.t0)

        recovered = np.empty_like(image)

        for channel in range(3):
            recovered[:, :, channel] = (
                (image[:, :, channel] - atmospheric_light[channel])
                / transmission
                + atmospheric_light[channel]
            )

        recovered = np.clip(recovered, 0, 1)

        return (recovered * 255).astype(np.uint8)

    def _dark_channel(self, image: np.ndarray) -> np.ndarray:
        min_channel = np.min(image, axis=2)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (self.patch_size, self.patch_size),
        )
        return cv2.erode(min_channel, kernel)

    @staticmethod
    def _estimate_atmospheric_light(
        image: np.ndarray,
        dark: np.ndarray,
        top_percent: float = 0.001,
    ) -> np.ndarray:
        h, w = dark.shape
        num_pixels = h * w
        num_top = max(int(num_pixels * top_percent), 1)

        flat_dark = dark.reshape(-1)
        flat_image = image.reshape(-1, 3)

        indices = np.argpartition(flat_dark, -num_top)[-num_top:]
        candidates = flat_image[indices]

        return candidates[np.argmax(np.sum(candidates, axis=1))]

    def _estimate_transmission(
        self,
        image: np.ndarray,
        atmospheric_light: np.ndarray,
    ) -> np.ndarray:
        normalized = image / atmospheric_light.reshape(1, 1, 3)
        dark = self._dark_channel(normalized)

        return 1.0 - self.omega * dark