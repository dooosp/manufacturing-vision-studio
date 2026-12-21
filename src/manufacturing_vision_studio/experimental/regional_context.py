"""Fine scratch continuity and normal patch distances on an aligned four-pixel grid."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .geometry import reject
from .scratch_detector import SELECTED
from .scratch_features import STEP, STOP, ScratchFeatures
from .screw_frame import HEIGHT, LEFT, MID, WIDTH, ScrewFrame

NAMES = ("head", "neck", "thread", "tip")
ARMS = ("compact", "broad")
GRID = (HEIGHT // STEP, WIDTH // STEP)
ROWS = slice((MID - 112) // STEP, (MID + 112) // STEP)
COLS = slice((LEFT + 320) // STEP, (LEFT + 960) // STEP)


def _appearance(view: ScrewFrame) -> np.ndarray:
    """Retain absolute tone, local relief and material occupancy."""
    g = cv.GaussianBlur(view.image.astype(np.float32), (9, 9), 1.5)[::STEP, ::STEP]
    patch = g[ROWS, COLS]
    detail = patch - cv.GaussianBlur(patch, (11, 11), 2.0)
    metal = np.clip(148.0 - patch, -16, 16)
    return np.stack([patch * 0.60, detail, metal], axis=2).astype(np.float32)


def _distances(features: np.ndarray, bank: np.ndarray, window: int) -> np.ndarray:
    # Match complete overlapping windows. Different normal references can
    # explain different thread phases, even in the first and last turns.
    gap = bank - features
    diffs = np.einsum("nijk,nijk->nij", gap, gap)
    for plane in diffs:
        cv.blur(plane, (window, window), dst=plane)
    closest = np.partition(diffs, 2, axis=0)[:3]
    return np.asarray(np.sqrt(closest.mean(axis=0)))


def zones(texture: ScratchFeatures) -> np.ndarray:
    result = np.zeros(GRID, np.uint8)
    result[:, : STOP // STEP] = texture.zones
    y, x = np.ogrid[:HEIGHT:STEP, :WIDTH:STEP]
    # Include the run-in, taper and a margin around the expected tip.
    body = (x >= LEFT + 355) & (x < LEFT + 755) & (np.abs(y - MID) <= 88)
    end = (x >= LEFT + 755) & (x <= LEFT + 936) & (np.abs(y - MID) <= 72)
    result[body] = 3
    result[end] = 4
    return result


@dataclass(frozen=True)
class ContextEvidence:
    peaks: np.ndarray
    grid: np.ndarray
    regions: np.ndarray

    def relative(self, cutoffs: np.ndarray) -> np.ndarray:
        if cutoffs.shape != (4,) or not np.isfinite(cutoffs).all() or np.any(cutoffs <= 0):
            raise reject("Invalid regional cutoffs")
        return np.asarray(self.grid / np.r_[np.float32(1), cutoffs][self.regions], dtype=np.float32)


@dataclass(frozen=True)
class ContextBank:
    texture: ScratchFeatures
    bank: np.ndarray
    centers: dict[str, np.ndarray]
    scales: dict[str, np.ndarray]
    regions: np.ndarray

    @classmethod
    def fit(cls, views: list[ScrewFrame]) -> ContextBank:
        texture = ScratchFeatures.fit(views)
        n = 3 * len(views) // 4
        bank = np.stack([_appearance(v) for v in views[:n]])
        centers = {}
        scales = {}
        for arm, k in zip(ARMS, (7, 13), strict=True):
            anchor = np.stack([_distances(_appearance(v), bank, k) for v in views[n:]])
            center = np.median(anchor, axis=0)
            mad = np.median(np.abs(anchor - center), axis=0)
            centers[arm] = center
            scales[arm] = np.maximum(1.4826 * mad, 2.5)
        return cls(texture, bank, centers, scales, zones(texture))

    def evidence(self, view: ScrewFrame, arm: str) -> ContextEvidence:
        if arm not in ARMS:
            raise ValueError("Unknown regional pooling")
        broad = arm == "broad"
        # Scratch energy must persist beyond a single high-contrast patch.
        raw = self.texture.responses(view)[SELECTED].response
        k = 9 if broad else 5
        energy = np.sqrt(np.maximum(cv.blur(np.maximum(raw - 0.2, 0) ** 2, (k, k)), 0))
        values = np.zeros(GRID, np.float32)
        values[:, : STOP // STEP] = energy
        distance = _distances(_appearance(view), self.bank, 13 if broad else 7)
        z = np.maximum(0, (distance - self.centers[arm]) / self.scales[arm])
        patch = values[ROWS, COLS]
        use = self.regions[ROWS, COLS] >= 3
        patch[use] = z[use]
        valid = cv.warpAffine(
            np.ones(view.shape, np.uint8), view.transform / STEP, GRID[::-1], flags=cv.INTER_NEAREST
        )
        regions = np.where(valid > 0, self.regions, 0).astype(np.uint8)
        values[regions == 0] = 0
        peaks = []
        for i in range(1, 5):
            area = values[regions == i]
            if len(area) < 64 or not np.isfinite(area).all():
                raise reject("Missing regional support")
            peaks.append(np.partition(area, -8)[-8:].mean())
        return ContextEvidence(np.array(peaks, dtype=np.float32), values, regions)
