import cv2
import numpy as np

from src.corruptions.base import ImageCorruption, clip_uint8


class FogCorruption(ImageCorruption):
    name = "fog"

    # Коэффициент рассеяния атмосферы β
    BETA_BY_SEVERITY = {
        1: 0.008,
        2: 0.016,
        3: 0.032,
    }

    ATMOSPHERIC_LIGHT = 0.95

    def __init__(self, severity: int, seed: int = 42):
        super().__init__(severity)

        self.beta = self.BETA_BY_SEVERITY[severity]
        self.rng = np.random.default_rng(seed)

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:

        image = image_bgr.astype(np.float32) / 255.0

        h, w = image.shape[:2]

        # Псевдоглубина сцены
        depth = self._generate_depth(h, w)

        transmission = np.exp(-self.beta * depth)
        transmission = transmission[:, :, None]

        atmosphere = np.full_like(
            image,
            self.ATMOSPHERIC_LIGHT,
            dtype=np.float32,
        )

        fog = image * transmission + atmosphere * (1.0 - transmission)

        return clip_uint8(fog * 255.0)

    def _generate_depth(self, h: int, w: int) -> np.ndarray:

        y = np.linspace(0.0, 1.0, h)

        depth = np.tile(y[:, None], (1, w))

        noise = self.rng.normal(
            0.0,
            0.08,
            size=(h, w),
        )

        depth = depth + noise

        depth = cv2.GaussianBlur(
            depth.astype(np.float32),
            (0, 0),
            sigmaX=15,
        )

        depth -= depth.min()
        depth /= depth.max() + 1e-6

        depth *= 100.0

        return depth