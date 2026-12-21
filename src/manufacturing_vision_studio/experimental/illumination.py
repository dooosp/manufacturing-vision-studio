"""Estimate gain from blank corners of a centered, grayscale product view."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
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


def _rise(gray: np.ndarray) -> np.ndarray:
    """Track bright background along one axis. Ignore a thin tail of dust and hot pixels."""
    lines = gray[:, ::4]
    n = max(1, round(lines.shape[1] * 0.025))
    bright = np.partition(lines, -n, axis=1)[:, -n].astype(np.float32)
    size = len(bright)
    span = max(1, size // 8)
    curve = cv.GaussianBlur(bright[None, :], (0, 1), max(1.0, size / 112))[0]
    low, high = np.median(curve[:span]), np.median(curve[-span:])
    linear = low + (high - low) * ((np.arange(size, dtype=np.float32) - span / 2) / (size - span))
    rise = np.maximum(curve - linear, 0)
    # Bridge a short occlusion where a part blocks the background along one line.
    width = 2 * (size // 32) + 1
    envelope = cv.morphologyEx(rise[None, :], cv.MORPH_CLOSE, np.ones((1, width), np.uint8))
    return np.asarray(cv.GaussianBlur(envelope, (0, 1), max(1.0, size / 96))[0])


def remove_band(image: np.ndarray, target: float) -> tuple[np.ndarray, str]:
    """Subtract only a coherent additive band, independently of part scores."""
    if (
        image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 96
        or image.dtype != np.uint8
    ):
        raise reject("Invalid illumination input")
    horizontal = _rise(image[:, :, 0])
    vertical = _rise(image[:, :, 0].T)
    # The outer eighths estimate the background trend. Peaks there can
    # be shadows at the end of a long part and cannot identify a band.
    pad = len(image) // 8
    h = float(horizontal[pad:-pad].max())
    v = float(vertical[pad:-pad].max())
    if max(h, v) <= target * 0.035:
        return image, ""
    if h >= v:
        delta = horizontal[:, None, None]
        axis = "horizontal"
    else:
        delta = vertical[None, :, None]
        axis = "vertical"
    delta = np.where(delta >= target * 0.01, delta, 0)
    corrected: np.ndarray = np.clip(np.rint(image.astype(np.float32) - delta), 0, 255).astype(
        np.uint8
    )
    return corrected, axis
