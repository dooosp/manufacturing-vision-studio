"""Estimate gain from blank corners of a centered, grayscale product view."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import reject


def field(image: np.ndarray) -> tuple[float, float, float]:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise reject("Expected an 8-bit product image")
    h, w = image.shape[:2]
    if min(h, w) < 96 or h != w:
        raise reject("Expected square inspection input")
    edge = w // 8
    g = image[:, :, 0]
    boxes = (g[:edge, :edge], g[:edge, -edge:], g[-edge:, :edge], g[-edge:, -edge:])
    levels = np.median(np.stack(boxes), axis=(1, 2))
    if levels.min() <= 0 or levels.max() >= 255:
        raise reject("Clipped background reference")
    a, b, c, d = levels
    # The patch centers span seven eighths of the field of view.
    return (
        float(np.median(np.stack(boxes))),
        float((b + d - a - c) * 4 / 7),
        float((c + d - a - b) * 4 / 7),
    )


@dataclass(frozen=True)
class Illumination:
    low: float
    target: float
    high: float
    dx: float
    dy: float

    @classmethod
    def fit(cls, samples: list[tuple[float, float, float]]) -> Illumination:
        if len(samples) < 8 or not np.isfinite(samples).all():
            raise reject("Insufficient illumination references")
        level, x, y = np.asarray(samples).T
        if level.min() <= 0 or level.max() >= 255:
            raise reject("Invalid illumination reference")
        return cls(
            float(level.min()),
            float(np.median(level)),
            float(level.max()),
            float(np.max(np.abs(x))),
            float(np.max(np.abs(y))),
        )

    def prepare(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
        level, x, y = field(image)
        sx = x if abs(x) > self.dx else 0.0
        sy = y if abs(y) > self.dy else 0.0
        # Keep the trained legacy scale in its observed range. The texture
        # bank always sees fixed-background units, even within that range.
        radius = (abs(sx) + abs(sy)) / 2
        if level - radius < self.target / 1.35 or level + radius > self.target / 0.75:
            raise reject("Unreliable illumination correction")
        gain: float | np.ndarray
        if sx or sy:
            axis = np.linspace(-0.5, 0.5, len(image), dtype=np.float32)
            gain = (self.target / (level + sx * axis[None, :] + sy * axis[:, None]))[:, :, None]
        else:
            gain = self.target / level
        corrected: np.ndarray = np.clip(np.rint(image.astype(np.float32) * gain), 0, 255).astype(
            np.uint8
        )
        if not (sx or sy) and self.low <= level <= self.high:
            return image, (image if self.target == level else corrected), "unchanged"
        return corrected, corrected, "plane" if sx or sy else "gain"


def perturb(image: np.ndarray, mode: str) -> np.ndarray:
    """Sensitivity cases are generated before passing RGB to the detector."""
    if mode == "ramp":
        gain = np.linspace(0.9, 1.1, image.shape[1])[None, :, None]
    elif mode in ("85", "90", "95", "105", "110", "115"):
        return np.clip(image * (int(mode) / 100), 0, 255).astype(np.uint8)
    else:
        raise ValueError("Unknown lighting control")
    return np.clip(image * gain, 0, 255).astype(np.uint8)
