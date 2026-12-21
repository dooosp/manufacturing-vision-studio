"""Identical synthetic lighting and rotation probes for paired experiments."""

import numpy as np

from .context_development import LIGHTS
from .illumination import perturb
from .screw_development import nuisance

MODES = ("original", "rotation_5_deg", "reflection", *LIGHTS, "vertical_band", "offset_band")


def change(image: np.ndarray, mode: str) -> np.ndarray:
    if mode == "original":
        return image
    if mode in ("rotation_5_deg", "reflection"):
        return nuisance(image, 3 if mode == "rotation_5_deg" else 2)[1]
    if mode in ("vertical_band", "offset_band"):
        # Two additional probes, fixed before running the new glare treatment.
        position = np.arange(len(image), dtype=np.float32) / len(image)
        if mode == "vertical_band":
            band = 19 * np.exp(-(((position - 0.56) / 0.08) ** 2))[None, :]
        else:
            band = 21 * np.exp(-(((position - 0.35) / 0.05) ** 2))[:, None]
        altered: np.ndarray = np.clip(image + band[:, :, None], 0, 255).astype(np.uint8)
        return altered
    return perturb(image, mode)
