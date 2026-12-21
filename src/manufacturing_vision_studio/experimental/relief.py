"""Measure lost thread material and the loss of the dark line on each turn."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .geometry import reject
from .screw_frame import ScrewFrame
from .thread_detector import Point, maximum
from .thread_features import AXIAL, CYCLE, RADIAL, STEP, X0, Y0, H, ThreadBank, W, _align, profile

OUTER = (AXIAL >= 440) & (AXIAL <= 820) & (RADIAL >= 40) & (RADIAL <= 80)
INNER = (AXIAL >= 422) & (AXIAL <= 809) & (RADIAL <= 52)
TURN = round(CYCLE / STEP)
NAMES = ("crest", "groove", "adjacent_crest", "adjacent_groove")


def adjacent(plane: np.ndarray) -> np.ndarray:
    """Evidence must persist on one neighboring turn within registration slack."""
    neighbor = np.zeros_like(plane)
    neighbor[:, TURN:] = plane[:, :-TURN]
    neighbor[:, :-TURN] = np.maximum(neighbor[:, :-TURN], plane[:, TURN:])
    expanded = cv.dilate(neighbor, np.ones((5, 9), np.uint8))
    return np.asarray(np.minimum(plane, expanded), dtype=np.float32)


def surfaces(image: np.ndarray, bank: ThreadBank) -> np.ndarray:
    q = profile(image)
    # The first v2.5 profile channel stores intensity scaled by 0.40.
    observed = q.channels[:, :, 0] / 0.40
    matched = np.stack([r[:, :, 0] for r in _align(q, bank.references)]) / 0.40
    expected = matched.mean(axis=0)
    std = np.sqrt(np.maximum((matched**2).mean(axis=0) - expected**2, 0))
    delta = observed - expected
    drift = cv.blur(np.clip(delta, -25, 25), (97, 5))
    bright = np.maximum((delta - drift) / (10 + std), 0)
    shadow = np.clip((cv.blur(expected, (23, 3)) - expected) / 20, 0, 1)

    def local(values: np.ndarray, support: np.ndarray, window: tuple[int, int]) -> np.ndarray:
        pooled = cv.blur(values * support, window)
        smoothed = cv.GaussianBlur(pooled, (7, 7), 1.5)
        return np.asarray(np.maximum(smoothed, 0) * support, dtype=np.float32)

    crest = np.sqrt(local(bright**2, OUTER, (15, 13)))
    groove = local(bright * shadow, INNER, (15, 17))
    return np.stack((crest, groove, adjacent(crest), adjacent(groove)))


@dataclass(frozen=True)
class Evidence:
    ratios: np.ndarray
    field: np.ndarray

    @property
    def score(self) -> float:
        return float(self.ratios.max())

    def focus(self) -> tuple[float, float]:
        """Weighted center of one local response in normalized (x, y) coordinates."""
        if self.score <= 0:
            raise reject("No local relief evidence")
        y, x = maximum(self.field)
        i, j = np.ogrid[:H, :W]
        weights = np.maximum(self.field / self.score - 0.5, 0) ** 2
        weights = weights * np.exp(-((j - x) ** 2 + (i - y) ** 2) / (2 * 9**2))
        total = weights.sum()
        if total <= 0 or not np.isfinite(total):
            raise reject("Empty relief neighborhood")
        return (
            float(X0 + STEP * (j * weights).sum() / total),
            float(Y0 + STEP * (i * weights).sum() / total),
        )

    def point(self, view: ScrewFrame, valid: np.ndarray) -> Point:
        x, y = self.focus()
        px, py = cv.invertAffineTransform(view.transform) @ [x, y, 1.0]
        row, col = round(float(py)), round(float(px))
        if not (0 <= row < valid.shape[0] and 0 <= col < valid.shape[1] and valid[row, col]):
            raise reject("Relief peak outside the inspection domain")
        return row, col

    def displaced(self, view: ScrewFrame, old: Point) -> bool:
        """Protect nearby points and those with appreciable support of their own."""
        x, y = view.transform @ [old[1], old[0], 1.0]
        dx, dy = self.focus()
        if np.hypot(x - dx, y - dy) <= CYCLE / 2:
            return False
        row, col = int((y - Y0) // STEP), int((x - X0) // STEP)
        if not (0 <= row < H and 0 <= col < W):
            return True
        area = self.field[max(row - 3, 0) : row + 4, max(col - 3, 0) : col + 4]
        return bool(area.max() < self.score * 0.5)


def normalize(values: np.ndarray, limits: np.ndarray) -> Evidence:
    if (
        values.shape != (len(NAMES), H, W)
        or limits.shape != (len(NAMES),)
        or not np.isfinite(values).all()
        or not np.isfinite(limits).all()
        or values.min() < 0
        or limits.min() <= 0
    ):
        raise reject("Invalid relief response or calibration")
    scaled = values / limits[:, None, None]
    if not np.isfinite(scaled).all():
        raise reject("Nonfinite relief score")
    return Evidence(scaled.max(axis=(1, 2)), scaled.max(axis=0))
