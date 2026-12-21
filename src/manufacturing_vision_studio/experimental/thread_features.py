"""Match a complete thread profile in phase before checking individual turns."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2 as cv
import numpy as np

from .geometry import reject
from .screw_frame import LEFT, MID, ScrewFrame

STEP = 2
X0 = LEFT + 320
Y0 = MID - 112
H, W = 112, 276
MODES = ("phase", "repeat", "joint", "local", "area")
CYCLE = 66.0
Y, X = np.ogrid[:H, :W]
AXIAL = X * STEP + X0
RADIAL = abs(Y * STEP + Y0 - MID)
# Include the run-in and the turn bordering the taper. No cut at the v2.4 tip boundary.
SUPPORT = (
    (AXIAL >= LEFT + 372)
    & (AXIAL <= LEFT + 810)
    & (np.interp(AXIAL, [750, 850], [78, 56]) >= RADIAL)
)
AREA_SIZE = 13
# At a silhouette boundary a valid center can still pool non-thread material.
# This stricter domain only governs relocation, leaving partial turns detectable.
ANCHOR_SUPPORT = cv.erode(SUPPORT.astype(np.uint8), np.ones((AREA_SIZE, AREA_SIZE), np.uint8))
CORE = (slice(25, 87), slice(55, 211))


def supported(x: int, y: int) -> bool:
    """A point in the aligned canvas must also belong to the finer thread grid."""
    row, col = (y - Y0) // STEP, (x - X0) // STEP
    return 0 <= row < H and 0 <= col < W and bool(SUPPORT[row, col])


def anchor_supported(x: int, y: int) -> bool:
    """Require the entire area pooling window around a replacement center."""
    return supported(x, y) and bool(ANCHOR_SUPPORT[(y - Y0) // STEP, (x - X0) // STEP])


@lru_cache(maxsize=1)
def _harmonic() -> np.ndarray:
    # Coarse phase from the dark groove, accounting for the flank inclination.
    return np.asarray(
        np.exp((2j * np.pi / CYCLE) * (AXIAL - 630.0 - 0.26 * (Y * STEP + Y0 - MID)))[CORE],
        dtype=np.complex64,
    )


@dataclass(frozen=True)
class Profile:
    phase: float
    detail: np.ndarray
    channels: np.ndarray


def profile(gray: np.ndarray) -> Profile:
    roi = gray[Y0 : Y0 + H * STEP, X0 : X0 + W * STEP]
    if roi.shape != (H * STEP, W * STEP) or roi.dtype != np.uint8:
        raise reject("Wrong thread canvas")
    g = cv.GaussianBlur(roi.astype(np.float32), (9, 9), 1.3)[::STEP, ::STEP]
    high = g - cv.GaussianBlur(g, (21, 21), 3.8)
    detail = np.clip(high, -28, 28)
    phase = float(np.angle(np.sum(-detail[CORE] * _harmonic())) * CYCLE / (2 * np.pi))
    gx = cv.Sobel(g, cv.CV_32F, 1, 0, scale=1 / 8)
    gy = cv.Sobel(g, cv.CV_32F, 0, 1, scale=1 / 8)
    # Compare local tone, signed edge direction, texture and material occupancy.
    # A specular stripe on the inner surface is not an outer silhouette.
    edge = np.clip((RADIAL.astype(np.float32) - 35) / 12, 0, 1)
    metal = np.clip(145 - g, -15, 15) * edge
    # Suppress axial bands of shading without removing the sloped crest edge.
    relief = g - cv.blur(g, (21, 1))
    channels = np.stack((g * 0.40, 0.6 * high, gx, gy, metal, relief * 0.65), axis=2)
    return Profile(phase, detail, channels.astype(np.float32))


def _align(q: Profile, refs: list[Profile]) -> list[np.ndarray]:
    phases = np.asarray([r.phase for r in refs])
    distance = np.abs((phases - q.phase + CYCLE / 2) % CYCLE - CYCLE / 2)
    scores = []
    sy, sx = CORE
    for i in np.argsort(distance, kind="stable")[:28]:
        ref = refs[int(i)]
        search = ref.detail[sy.start - 3 : sy.stop + 3, sx.start - 9 : sx.stop + 9]
        sim = cv.matchTemplate(search, q.detail[CORE], cv.TM_CCOEFF_NORMED)
        _, peak, _, (x, y) = cv.minMaxLoc(sim)
        scores.append((-peak, int(i), y - 3, x - 9))
    # Each reference uses a single translation for the whole helix. A defect
    # cannot win a better fit by choosing its own unrelated local phase.
    return [np.roll(refs[i].channels, (-y, -x), axis=(0, 1)) for _, i, y, x in sorted(scores)[:12]]


def _loss(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    delta = a - b
    e = np.einsum("ijk,ijk->ij", delta, delta)
    # Subtract only broad tone drift, never structural disagreement.
    win = (9, 9)
    energy = cv.blur(e, win) - cv.blur(delta[:, :, 0], win) ** 2
    return np.asarray(np.maximum(energy, 0))


def _repeat(q: Profile) -> np.ndarray:
    # Look both ways, with a one-sided comparison at partial turns.
    best = np.full((H, W), np.inf, np.float32)
    for sign in (-1, 1):
        for lag in (32, 33, 34):
            dx = sign * lag
            err = _loss(q.channels, np.roll(q.channels, -dx, axis=1))
            available = (AXIAL + dx * STEP >= LEFT + 372) & (AXIAL + dx * STEP <= LEFT + 810)
            best = np.where(available, np.minimum(best, err), best)
    return np.where(SUPPORT, np.sqrt(best), 0).astype(np.float32)


def _raw(q: Profile, refs: list[Profile]) -> np.ndarray:
    stack = np.stack([_loss(q.channels, b) for b in _align(q, refs)])
    dist = np.sqrt(np.partition(stack, 2, axis=0)[:3].mean(axis=0))
    return np.stack((dist, _repeat(q)), axis=2)


@dataclass(frozen=True)
class ThreadSignal:
    score: float
    response: np.ndarray

    def original(self, view: ScrewFrame) -> np.ndarray:
        transform = view.transform.copy()
        transform[:, 2] -= np.array([X0, Y0])
        return np.asarray(
            cv.warpAffine(
                self.response,
                transform / STEP,
                view.shape[::-1],
                flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR,
            )
        )


@dataclass(frozen=True)
class ThreadBank:
    references: list[Profile]
    center: np.ndarray
    scale: np.ndarray
    envelope: np.ndarray

    @classmethod
    def fit(cls, images: list[np.ndarray]) -> ThreadBank:
        if len(images) < 16:
            raise reject("Insufficient normal thread references")
        n = 3 * len(images) // 4
        refs = [profile(g) for g in images[:n]]
        anchor = np.stack([_raw(profile(g), refs) for g in images[n:]])
        center = np.median(anchor, axis=0)
        mad = np.median(np.abs(anchor - center), axis=0)
        # Neighboring crest positions share the normal dispersion estimate.
        scale = cv.blur(np.maximum(1.4826 * mad, 3.0), (5, 5))
        # Estimate recurrent peaks from reference anchors, without consulting
        # the normal calibration group or any evaluation input.
        z = np.maximum((anchor - center) / scale, 0)
        peak = np.sqrt((z[..., 0] + 0.5) * (z[..., 1] + 0.5)) - 0.5
        pooled = np.stack([cv.dilate(a, np.ones((11, 11), np.uint8)) for a in peak])
        envelope = np.maximum(2, np.quantile(pooled, 0.90, axis=0)).astype(np.float32)
        return cls(refs, center, scale, envelope)

    def signals(self, image: np.ndarray) -> dict[str, ThreadSignal]:
        err = _raw(profile(image), self.references)
        z = np.maximum((err - self.center) / self.scale, 0)
        phase, repeat = z[:, :, 0], z[:, :, 1]
        joint = np.sqrt((phase + 0.5) * (repeat + 0.5)) - 0.5
        result = {}
        local = joint / self.envelope
        area = np.sqrt(np.maximum(cv.blur(local**2, (AREA_SIZE, AREA_SIZE)), 0) * local)
        for name, value in zip(MODES, (phase, repeat, joint, local, area), strict=True):
            grid = np.where(SUPPORT, cv.GaussianBlur(value, (9, 9), 2), 0).astype(np.float32)
            if not np.isfinite(grid).all():
                raise reject("Invalid thread response")
            score = float(np.partition(grid.ravel(), -12)[-12:].mean())
            result[name] = ThreadSignal(score, grid)
        return result
