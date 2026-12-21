"""Normal appearance of the head and smooth shank in an aligned screw view."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .geometry import reject
from .screw_frame import LEFT, WIDTH, ScrewFrame

# Work on a 4-pixel lattice. Texture is measured before subsampling.
STEP = 4
STOP = WIDTH // 2
PATCH = 19
ARMS = ("tone", "grain", "combined")
FLOORS = np.array([7.0, 0.65, 0.55, 0.45], np.float32)


def _support(views: list[ScrewFrame]) -> np.ndarray:
    """Use reference occupancy only. A bright abrasion can exceed the metal cutoff."""
    stable = np.mean([v.interior[:, :STOP] for v in views], axis=0) >= 0.8
    inner = cv.erode(stable.astype(np.uint8), np.ones((PATCH, PATCH), np.uint8))
    head, thread, _ = np.median([v.boundaries for v in views], axis=0)
    x = np.arange(STOP)
    # Exclude the drive recess, shoulder and thread run-in from texture statistics.
    zones = np.where((x >= LEFT + 28) & (x < head - 32), 1, 0)
    zones[(x > head + 36) & (x < thread - 36)] = 2
    support = (inner * zones)[::STEP, ::STEP].astype(np.uint8)
    _check(support)
    return support


def _check(zones: np.ndarray) -> None:
    if any(np.count_nonzero(zones == i) < 64 for i in (1, 2)):
        raise reject("Insufficient head or neck support")


def _measure(view: ScrewFrame, zones: np.ndarray) -> np.ndarray:
    """Surface tone and repeated changes across the normal direction of finish."""
    image = view.image[:, :STOP].astype(np.float32)
    g = cv.GaussianBlur(image, (9, 9), 1.3)

    def pool(raw: np.ndarray) -> np.ndarray:
        return np.asarray(cv.blur(raw, (PATCH, PATCH))[::STEP, ::STEP])

    # A broad axial reflection is normal on the shank. Remove its row level.
    tone = pool(g)
    shank = np.where(zones == 2, tone, 0)
    rows = shank.sum(axis=1, keepdims=True) / np.maximum((zones == 2).sum(axis=1, keepdims=True), 1)
    tone = np.where(zones == 2, tone - rows, tone)
    dx = cv.Sobel(g, cv.CV_32F, 1, 0, scale=1 / 8)
    dy = cv.Sobel(g, cv.CV_32F, 0, 1, scale=1 / 8)
    # Reversals separate striations from a single monotonic highlight edge.
    ax, ay = pool(np.abs(dx)), pool(np.abs(dy))
    rx, ry = ax - np.abs(pool(dx)), ay - np.abs(pool(dy))
    across = np.where(zones == 1, ay, ax)
    parallel = np.where(zones == 1, ax, ay)
    reversals = np.where(zones == 1, ry, rx)
    return np.stack([tone, across, reversals, across - parallel], axis=-1).astype(np.float32)


def _fields(z: np.ndarray) -> dict[str, np.ndarray]:
    tone = np.abs(z[..., 0])
    grain = np.maximum(z[..., 1:].mean(axis=-1), 0)
    return {"tone": tone, "grain": grain, "combined": grain + 0.5 * np.minimum(tone, grain)}


def _peaks(values: np.ndarray, zones: np.ndarray) -> np.ndarray:
    # Average the strongest eight overlapping patches in each region.
    return np.array([np.partition(values[zones == i], -8)[-8:].mean() for i in (1, 2)], np.float32)


@dataclass(frozen=True)
class ScratchEvidence:
    score: float
    response: np.ndarray
    peak: tuple[int, int]


@dataclass(frozen=True)
class ScratchFeatures:
    zones: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    anchors: dict[str, np.ndarray]

    @classmethod
    def fit(cls, views: list[ScrewFrame]) -> ScratchFeatures:
        if len(views) < 8:
            raise reject("Insufficient normal scratch references")
        n = 3 * len(views) // 4
        zones = _support(views[:n])
        rows = np.stack([_measure(v, zones) for v in views])
        center = np.median(rows[:n], axis=0)
        mad = np.median(np.abs(rows[:n] - center), axis=0)
        scale = np.maximum(1.4826 * mad, FLOORS)
        controls = [_fields((row - center) / scale) for row in rows[n:]]
        anchors = {}
        for arm in ARMS:
            peaks = np.stack([_peaks(c[arm], zones) for c in controls])
            anchors[arm] = np.maximum(np.quantile(peaks, 0.90, axis=0), 1.0).astype(np.float32)
        return cls(zones, center, scale, anchors)

    def responses(self, view: ScrewFrame) -> dict[str, ScratchEvidence]:
        zones = np.where(view.valid[::STEP, :STOP:STEP], self.zones, 0)
        _check(zones)
        values = _fields((_measure(view, self.zones) - self.center) / self.scale)
        results = {}
        for arm, raw in values.items():
            scale = self.anchors[arm]
            scaled = np.where(zones > 0, raw / scale[(zones.astype(int) - 1)], 0)
            score = float(_peaks(scaled, zones).max())
            peak = np.unravel_index(scaled.argmax(), scaled.shape)
            results[arm] = ScratchEvidence(
                score, scaled, (int(peak[0]) * STEP, int(peak[1]) * STEP)
            )
        return results
