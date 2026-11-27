from src.corruptions.base import ImageCorruption
from src.corruptions.fog import FogCorruption
from src.corruptions.rain import RainCorruption
from src.corruptions.gaussian_noise import GaussianNoiseCorruption
from src.corruptions.gaussian_blur import GaussianBlurCorruption
from src.corruptions.motion_blur import MotionBlurCorruption


CORRUPTIONS = {
    "fog": FogCorruption,
    "rain": RainCorruption,
    "gaussian_noise": GaussianNoiseCorruption,
    "gaussian_blur": GaussianBlurCorruption,
    "motion_blur": MotionBlurCorruption,
}


def get_corruption(name: str, severity: int) -> ImageCorruption:
    if name not in CORRUPTIONS:
        raise ValueError(f"Unknown corruption: {name}. Available: {list(CORRUPTIONS)}")

    return CORRUPTIONS[name](severity)