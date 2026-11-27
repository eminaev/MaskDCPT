import cv2
import numpy as np

from src.core.preprocessor import ImagePreprocessor


class MsrcrPreprocessor(ImagePreprocessor):
    name = "msrcr"

    def __init__(
        self,
        sigmas: tuple[float, ...] = (15.0, 80.0, 250.0),
        alpha: float = 125.0,
        beta: float = 46.0,
        gain: float = 1.0,
        offset: float = 0.0,
    ):
        self.sigmas = sigmas
        self.alpha = alpha
        self.beta = beta
        self.gain = gain
        self.offset = offset

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        image = image_bgr.astype(np.float32) + 1.0

        msr = np.zeros_like(image, dtype=np.float32)

        for sigma in self.sigmas:
            blur = cv2.GaussianBlur(
                image,
                ksize=(0, 0),
                sigmaX=sigma,
                sigmaY=sigma,
            ) + 1.0

            msr += np.log(image) - np.log(blur)

        msr /= float(len(self.sigmas))

        intensity = np.sum(image, axis=2, keepdims=True)
        color_restoration = self.beta * (
            np.log(self.alpha * image) - np.log(intensity)
        )

        msrcr = self.gain * (msr * color_restoration + self.offset)

        for c in range(3):
            channel = msrcr[:, :, c]
            low, high = np.percentile(channel, (1, 99))

            if high - low < 1e-6:
                channel = np.zeros_like(channel)
            else:
                channel = (channel - low) * 255.0 / (high - low)

            msrcr[:, :, c] = channel

        return np.clip(msrcr, 0, 255).astype(np.uint8)