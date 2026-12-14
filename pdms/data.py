"""Test images for the examples and visualisations."""
from pathlib import Path

import numpy as np
from PIL import Image

TESTSET = Path(__file__).resolve().parents[1] / "testset"


def synthetic_image(n=128):
    """Piecewise-constant grayscale image in [0, 1]: a rectangle, a disk and a triangle."""
    yy, xx = np.mgrid[:n, :n] / n
    x = np.full((n, n), 0.15)
    x[(yy > 0.12) & (yy < 0.45) & (xx > 0.1) & (xx < 0.6)] = 0.85
    x[(yy - 0.7) ** 2 + (xx - 0.3) ** 2 < 0.17 ** 2] = 0.55
    x[(yy > 0.35) & (yy < 0.9) & (xx - 0.55 > 0.8 * (0.9 - yy)) & (xx < 0.92)] = 0.35
    return x


def add_noise(x, std, seed=0):
    """Add white Gaussian noise with a fixed seed."""
    return x + std * np.random.default_rng(seed).normal(size=np.shape(x))


def load_test_image(name="10081.jpg", gray=False, crop=None):
    """Image from testset/ as floats in [0, 1]; crop = (top, left, size)."""
    img = Image.open(TESTSET / name).convert("L" if gray else "RGB")
    x = np.asarray(img, dtype=float) / 255.0
    if crop is not None:
        top, left, size = crop
        x = x[top:top + size, left:left + size]
    return x
