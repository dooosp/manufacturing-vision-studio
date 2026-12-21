"""Pose normalization and region masks for side views of headed screws."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan, degrees

import cv2 as cv
import numpy as np

from .geometry import SCREW, Config, describe, gray, reject

# Analysis grid measured in pixels, after normalizing the field of view.
WIDTH, HEIGHT = 1024, 384
MID = HEIGHT // 2
LEFT = 40
REGIONS = ("head", "neck", "thread", "tip")


@dataclass(frozen=True)
class ScrewFrame:
    image: np.ndarray
    transform: np.ndarray
    shape: tuple[int, int]
    valid: np.ndarray
    interior: np.ndarray
    regions: np.ndarray
    top: np.ndarray
    bottom: np.ndarray
    boundaries: tuple[int, int, int]

    def restore(self, canvas: np.ndarray, *, labels: bool = False) -> np.ndarray:
        """Pull canonical measurements back into original inspection coordinates."""
        if canvas.shape != self.image.shape:
            raise ValueError("Canonical canvas has wrong shape")
        mode = cv.INTER_NEAREST if labels else cv.INTER_LINEAR
        return np.asarray(
            cv.warpAffine(
                canvas, self.transform, self.shape[::-1], flags=mode | cv.WARP_INVERSE_MAP
            )
        )

    def areas(self) -> dict[str, dict[str, int]]:
        native = self.restore(self.regions, labels=True)
        inside = self.restore(self.interior.astype(np.uint8), labels=True) > 0
        return {
            k: {
                "edge": int(((native == i) & ~inside).sum()),
                "interior": int(((native == i) & inside).sum()),
            }
            for i, k in enumerate(REGIONS, 1)
        }


def _edges(view: np.ndarray, axis: float, reach: int) -> tuple[np.ndarray, np.ndarray]:
    """Track opposite intensity transitions rather than the outer shadow."""
    lo = max(0, int(axis) - reach)
    hi = min(len(view), int(axis) + reach)
    gradient = cv.Sobel(cv.GaussianBlur(view, (7, 7), 1.7), cv.CV_32F, 0, 1)
    top = lo + np.argmin(gradient[lo : int(axis) - 19], axis=0)
    bottom = int(axis) + 19 + np.argmax(gradient[int(axis) + 19 : hi], axis=0)
    return top, bottom


def _rough(g: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray, int]:
    part = describe(cv.cvtColor(g, cv.COLOR_GRAY2RGB), SCREW, cfg)
    # An extended canvas prevents an off-centre head from clipping during rotation.
    matrix = cv.getRotationMatrix2D(tuple(part.center), part.angle, WIDTH / g.shape[1])
    matrix[:, 2] += np.array([650, 225]) - part.center
    binary = cv.warpAffine(part.mask, matrix, (1300, 450), flags=cv.INTER_NEAREST)
    spans = binary.sum(axis=0)
    xs = np.flatnonzero(spans > 20)
    if not xs.size or not 680 <= xs[-1] - xs[0] <= 1110:
        raise reject("Incomplete screw silhouette")
    left, right = xs[0], xs[-1]
    left_height = float(np.percentile(spans[left : left + 145], 85))
    right_height = float(np.percentile(spans[right - 145 : right], 85))
    if max(left_height, right_height) < 185 or max(left_height, right_height) < 1.2 * min(
        left_height, right_height
    ):
        raise reject("Indistinct screw head")
    if right_height > left_height:
        matrix = cv.getRotationMatrix2D(tuple(part.center), part.angle + 180, WIDTH / g.shape[1])
        matrix[:, 2] += np.array([650, 225]) - part.center
        left = 1300 - right
    view = cv.warpAffine(g, matrix, (1300, 450), borderValue=210)
    dark = (view < 142).sum(axis=0)
    peaks = np.flatnonzero(dark[left : left + 180] >= 175)
    if not peaks.size:
        raise reject("Unresolved head boundary")
    return view, matrix, int(left + peaks[0])


def _straighten(g: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    view, m, x0 = _rough(g, cfg)
    # Robustly refit the centerline on the smooth shank and central threads.
    x = np.arange(x0 + 185, x0 + 714)
    if x[-1] >= view.shape[1]:
        raise reject("Truncated centerline")
    top, bottom = _edges(view, 225, 126)
    mid = (top[x] + bottom[x]) / 2
    ok = (bottom[x] - top[x] > 78) & (bottom[x] - top[x] < 155)
    for _ in range(3):
        if int(ok.sum()) < 160:
            raise reject("Unstable centerline")
        slope, b = np.polyfit(x[ok], mid[ok], 1)
        ok &= np.abs(mid - (slope * x + b)) < 9
    if abs(slope) > 0.2:
        raise reject("Centerline correction too large")
    center = (float(x0), float(slope * x0 + b))
    fix = cv.getRotationMatrix2D(center, degrees(atan(slope)), 1.0)
    fix[:, 2] = fix[:, 2] + np.array([LEFT, MID], dtype=float) - center
    matrix = fix @ np.vstack([m, [0.0, 0.0, 1.0]])
    return cv.warpAffine(g, matrix, (WIDTH, HEIGHT), borderValue=210), matrix


def frame(image: np.ndarray, cfg: Config) -> ScrewFrame:
    g = gray(image)
    v, m = _straighten(g, cfg)
    valid = (
        cv.warpAffine(np.ones(g.shape, np.uint8), m, (WIDTH, HEIGHT), flags=cv.INTER_NEAREST) > 0
    )
    top, bottom = _edges(v, MID, 166)
    shaft_top, shaft_bottom = _edges(v, MID, 91)
    top[LEFT + 150 :] = shaft_top[LEFT + 150 :]
    bottom[LEFT + 150 :] = shaft_bottom[LEFT + 150 :]
    # In a smooth neck, long parallel edges persist across neighbouring
    # columns. A specular highlight inside the shank can be sharper.
    grad = cv.Sobel(cv.blur(v, (17, 5)), cv.CV_32F, 0, 1)
    neck = slice(LEFT + 165, LEFT + 345)
    top[neck] = MID - 72 + np.argmin(grad[MID - 72 : MID - 35, neck], axis=0)
    bottom[neck] = MID + 35 + np.argmax(grad[MID + 35 : MID + 72, neck], axis=0)
    width = bottom - top
    # Head ends as the countersink narrows. A smoothed width envelope
    # separates thread run-in and the tapered end from the straight shank.
    smooth = np.convolve(width, np.ones(19) / 19, mode="same")
    base = float(np.median(width[LEFT + 190 : LEFT + 345]))
    if not 85 < base < 125:
        raise reject("Unexpected shank diameter")

    def crossing(start: int, end: int, threshold: float, above: bool) -> int:
        cols = smooth[LEFT + start : LEFT + end]
        loc = np.flatnonzero(cols > threshold if above else cols < threshold)
        return LEFT + start + int(loc[0]) if len(loc) else LEFT + (start + end) // 2

    head = crossing(70, 200, base + 6, False)
    thread = crossing(330, 500, base + 6, True)
    tip = crossing(705, 850, base - 15, False)
    x = np.arange(WIDTH)
    y = np.arange(HEIGHT)[:, None]
    # Include the expected silhouette on both sides of a notch, even if
    # its physical edge has disappeared. Keep shadows outside the support.
    envelope = np.interp(
        x - LEFT,
        [-20, 0, 42, 100, 150, 360, 408, 710, 800, 908, 945],
        [110, 154, 155, 93, 65, 65, 83, 83, 70, 32, 20],
    )
    roi = (x >= LEFT - 18) & (x < LEFT + 945) & (np.abs(y - MID) <= envelope) & valid
    interior = roi & (y > top + 5) & (y < bottom - 5) & (v < 171)
    zones = np.digitize(x, [head, thread, tip]) + 1
    regions = np.where(roi, zones, 0).astype(np.uint8)
    if any((regions == i).sum() < 1024 for i in range(1, 5)):
        raise reject("Missing region support")
    return ScrewFrame(v, m, g.shape, roi, interior, regions, top, bottom, (head, thread, tip))
