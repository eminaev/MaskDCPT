import cv2
import numpy as np

from src.corruptions.base import ImageCorruption, clip_uint8


class RainCorruption(ImageCorruption):
    name = "rain"

    PARAMS_BY_SEVERITY = {
        1: {"drops": 350, "length": 12, "thickness": 1, "alpha": 0.25},
        2: {"drops": 700, "length": 18, "thickness": 1, "alpha": 0.35},
        3: {"drops": 1200, "length": 25, "thickness": 2, "alpha": 0.45},
    }

    def __init__(self, severity: int, seed: int = 42):
        super().__init__(severity)
        self.params = self.PARAMS_BY_SEVERITY[severity]
        self.rng = np.random.default_rng(seed)

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        h, w = image_bgr.shape[:2]

        rain_layer = np.zeros_like(image_bgr, dtype=np.uint8)

        drops = self.params["drops"]
        length = self.params["length"]
        thickness = self.params["thickness"]
        alpha = self.params["alpha"]

        angle = np.deg2rad(-20)
        dx = int(length * np.cos(angle))
        dy = int(length * np.sin(angle))

        for _ in range(drops):
            x = int(self.rng.integers(0, w))
            y = int(self.rng.integers(0, h))

            x2 = max(0, min(w - 1, x + dx))
            y2 = max(0, min(h - 1, y + dy))

            cv2.line(
                rain_layer,
                (x, y),
                (x2, y2),
                color=(200, 200, 200),
                thickness=thickness,
            )

        rain_layer = cv2.GaussianBlur(rain_layer, (3, 3), 0)

        darkened = image_bgr.astype(np.float32) * (1.0 - alpha * 0.25)
        corrupted = cv2.addWeighted(
            darkened.astype(np.uint8),
            1.0,
            rain_layer,
            alpha,
            0,
        )

        return clip_uint8(corrupted)