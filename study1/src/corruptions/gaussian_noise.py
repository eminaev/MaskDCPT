import numpy as np

from src.corruptions.base import ImageCorruption, clip_uint8


class GaussianNoiseCorruption(ImageCorruption):
    name = "gaussian_noise"

    SIGMA_BY_SEVERITY = {
        1: 10.0,
        2: 25.0,
        3: 50.0,
    }

    def __init__(self, severity: int, seed: int = 42):
        super().__init__(severity)
        self.sigma = self.SIGMA_BY_SEVERITY[severity]
        self.rng = np.random.default_rng(seed)

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        image = image_bgr.astype(np.float32)

        noise = self.rng.normal(
            loc=0.0,
            scale=self.sigma,
            size=image.shape,
        ).astype(np.float32)

        corrupted = image + noise

        return clip_uint8(corrupted)