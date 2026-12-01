"""The example's display transform (`src/view.rs` does the same): radiance times `EXPOSURE`,
the fitted ACES curve (Narkowicz), sRGB."""
import numpy as np

EXPOSURE = 0.45


def aces(x):
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


def srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0.0), 1.0 / 2.4) - 0.055)


def display(radiance):
    return srgb(aces(np.maximum(radiance, 0.0) * EXPOSURE)).astype(np.float32)
