"""Estimate lattice directions on a windowed spectrum and compare repeated patches."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .geometry import Config, gray, reject


@dataclass(frozen=True)
class Lattice:
    shifts: np.ndarray
    signature: np.ndarray
    strength: float


def lattice(image: np.ndarray, cfg: Config) -> Lattice:
    g = gray(image)
    h, w = g.shape
    if h != w or w < 128 or float(g.std()) < cfg.min_sharpness:
        raise reject("Insufficient lattice structure")
    size = min(w, 512)
    f = cv.resize(g.astype(np.float32), (size, size), interpolation=cv.INTER_AREA)
    win = np.hanning(size)
    high = (f - cv.GaussianBlur(f, (0, 0), size / 40)) * np.outer(win, win)
    power = np.abs(np.fft.fftshift(np.fft.fft2(high)))
    yy, xx = np.indices(power.shape) - size // 2
    radius = np.hypot(xx, yy)
    valid = ((xx > 0) | ((xx == 0) & (yy > 0))) & (radius >= 5) & (radius <= min(40, size // 6))
    peaks = valid & (power == cv.dilate(power, np.ones((5, 5))))
    ids = np.flatnonzero(peaks)
    ids = ids[np.argsort(-power.ravel()[ids], kind="stable")[:16]]
    if len(ids) < 2:
        raise reject("No pair of lattice peaks")

    def frequency(idx: int) -> np.ndarray:
        y, x = divmod(idx, size)
        loc = power[y - 1 : y + 2, x - 1 : x + 2] ** 2
        return np.array(
            [(loc * axis[y - 1 : y + 2, x - 1 : x + 2]).sum() / loc.sum() for axis in (xx, yy)]
        )

    first = frequency(int(ids[0]))
    for idx in ids[1:]:
        strength = float(power.flat[idx] / max(1.0, float(np.linalg.norm(power))))
        if strength < 0.06:
            break
        second = frequency(int(idx))
        l1, l2 = np.linalg.norm(first), np.linalg.norm(second)
        cosine = float(first @ second / (l1 * l2))
        if 0.75 < l1 / l2 < 1.33 and abs(cosine) < 0.72:
            # Rows in reciprocal space become columns of the direct lattice.
            shifts = np.linalg.inv(np.stack((first, second))).T * w
            direction = np.arctan2(first[1], first[0])
            signature = np.array(
                [
                    np.cos(2 * direction),
                    np.sin(2 * direction),
                    min(l1, l2) / 10,
                    max(l1, l2) / 10,
                    abs(cosine),
                ]
            )
            return Lattice(shifts, signature, strength)
    raise reject("No stable independent lattice directions")


def patch_residual(image: np.ndarray, pattern: Lattice) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel support requires at least two measured neighboring cells."""
    g = gray(image).astype(np.float32)
    h, w = g.shape
    a, b = pattern.shifts
    neighbors = [a, b, a - b if a @ b > 0 else a + b]
    # Estimate shading over two cells. A sub-cell blur would suppress broad
    # disruptions along with slow illumination changes.
    window = 2 * round(float(min(np.linalg.norm(a), np.linalg.norm(b)))) + 1
    centered = g - cv.blur(g, (window, window))
    # Estimate local phase drift at a coarse spacing. The small correction cap
    # prevents a missing intersection from moving an entire cell to fit.
    side = max(5, w // 32)
    coord = (np.arange(side, dtype=np.float32) + 0.5) * w / side - 0.5
    anchors = np.stack(np.meshgrid(coord, coord), axis=-1).reshape(-1, 1, 2)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    original = g.astype(np.uint8)
    losses = []
    for vector in neighbors:
        for dx, dy in (vector, -vector):
            expected = anchors + np.array([dx, dy], np.float32)
            points, found, _ = cv.calcOpticalFlowPyrLK(
                original,
                original,
                anchors,
                expected.copy(),
                winSize=(41, 41),
                maxLevel=1,
                flags=cv.OPTFLOW_USE_INITIAL_FLOW,
                criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 12, 0.05),
            )
            correction = (points - expected).reshape(-1, 2)
            too_far = np.linalg.norm(correction, axis=1) > 0.09 * np.linalg.norm(vector)
            correction[(found.ravel() == 0) | too_far | (~np.isfinite(correction).all(axis=1))] = 0
            local = cv.resize(correction.reshape(side, side, 2), (w, h))
            mx = xx + float(dx) + local[:, :, 0]
            my = yy + float(dy) + local[:, :, 1]
            other = cv.remap(centered, mx, my, cv.INTER_LINEAR)
            support = (mx >= 0) & (mx < w - 1) & (my >= 0) & (my < h - 1)
            support = (
                cv.erode(support.astype(np.uint8), np.ones((11, 11), np.uint8), borderValue=0) > 0
            )
            delta = np.abs(centered - other)
            # Pool patches to tolerate local weaving jitter and phase drift.
            loss = cv.blur(delta, (11, 11))
            loss[~support] = np.inf
            losses.append(loss)
    # Second-nearest keeps one bad neighboring cell from creating a ghost.
    residual = np.partition(np.stack(losses), 1, axis=0)[1]
    valid = np.isfinite(residual)
    residual[~valid] = 0
    return residual, valid
