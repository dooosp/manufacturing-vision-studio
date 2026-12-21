"""Normal patch memory, periodicity and contour deviations for a single screw profile."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .geometry import reject
from .screw_frame import HEIGHT, LEFT, MID, WIDTH, ScrewFrame

STRIDE = 4
CELL = 8
ROWS, COLS = HEIGHT // STRIDE, WIDTH // STRIDE


def pitch(image: np.ndarray) -> int:
    """Estimate the axial period on the straight portion of the threads."""
    profile = image[MID - 43 : MID + 44, LEFT + 410 : LEFT + 700].mean(axis=0)
    return min(
        range(50, 83), key=lambda t: float(np.abs(profile[:200] - profile[t : t + 200]).mean())
    )


def _channels(view: ScrewFrame) -> np.ndarray:
    """Fine contrast and signed gradients at several physical scales."""
    g = view.image.astype(np.float32)

    def down(x: np.ndarray) -> np.ndarray:
        return np.asarray(cv.resize(x, (COLS, ROWS), interpolation=cv.INTER_AREA))

    coarse = down(g)
    values = [coarse / 32]
    for sigma in (1.0, 3.0, 9.0):
        sm = cv.GaussianBlur(g, (0, 0), sigma)
        dx = cv.Sobel(sm, cv.CV_32F, 1, 0, scale=sigma / 8)
        dy = cv.Sobel(sm, cv.CV_32F, 0, 1, scale=sigma / 8)
        # Keep signed gradients as well as energy. The pose removes the
        # rotation nuisance, so a broken thread has an oriented residual.
        values.extend(
            [
                down(dx) / 7,
                down(dy) / 7,
                down(cv.magnitude(dx, dy)) / 7,
                down(np.abs(g - sm)) / (2 + sigma),
            ]
        )
    for k in (3, 7):
        mu = cv.blur(coarse, (k, k))
        std = np.sqrt(np.maximum(cv.blur(coarse * coarse, (k, k)) - mu * mu, 0))
        values.extend([(coarse - mu) / 12, std / 12, mu / 28])
    # Short range patch context helps distinguish thread crests from defects.
    for d in (-2, 2):
        for axis in (0, 1):
            values.append((coarse - np.roll(coarse, d, axis=axis)) / 20)
    return np.stack(values, axis=-1).astype(np.float32)


def _tiles() -> Iterator[tuple[int, int]]:
    for y in range(0, ROWS, CELL):
        for x in range(0, COLS, CELL):
            # Narrowing the search strip outside the head bounds memory.
            if x >= 56 and abs(y + CELL / 2 - ROWS / 2) > 28:
                continue
            yield y, x


def _contour(view: ScrewFrame) -> np.ndarray:
    g = view.image
    bg = float(np.median(g[:20]))
    binary = (cv.GaussianBlur(g, (5, 5), 1.2) < min(149.0, 0.72 * bg)).astype(np.uint8)
    binary = np.asarray(
        cv.morphologyEx(binary, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8)), dtype=np.uint8
    )
    # Signed distance from the stock boundary. Keep the expected part
    # envelope including background so a missing tip remains measurable.
    outer = cv.distanceTransform(1 - binary, cv.DIST_L2, 5)
    inner = cv.distanceTransform(binary, cv.DIST_L2, 5)
    return np.asarray(np.clip(inner - outer, -24, 24))


def _periodic(view: ScrewFrame) -> np.ndarray:
    """Match adjacent periods in axial intensity and both edge profiles."""
    g = cv.GaussianBlur(view.image.astype(np.float32), (7, 7), 1.6)
    lag = pitch(view.image)
    boundary = np.vstack((view.top, view.bottom)).astype(np.float32)
    boundary = np.asarray(cv.blur(boundary, (7, 1)), dtype=np.float32)
    errors = []
    for direction in (-1, 1):
        levels = []
        for delta in (-2, 0, 2):
            shift = direction * (lag + delta)
            levels.append(np.abs(g - np.roll(g, shift, axis=1)))
        difference = np.minimum.reduce(levels)
        drift = np.abs(boundary - np.roll(boundary, direction * lag, axis=1))
        yy = np.arange(HEIGHT)[:, None]
        edge = np.maximum.reduce(
            [
                np.where(np.abs(yy - edge) < 8, np.minimum(dev, 20) * 2, 0.0)
                for edge, dev in zip(boundary, drift, strict=True)
            ]
        )
        errors.append(np.maximum(difference, edge))
    both = np.minimum(*errors)
    x = np.arange(WIDTH)
    use = (x >= view.boundaries[1] + lag) & (x <= view.boundaries[2] - lag)
    return np.asarray(cv.blur(both.astype(np.float32), (9, 9)) * use)


@dataclass(frozen=True)
class PatchMemory:
    tiles: tuple[np.ndarray, ...]
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, views: list[ScrewFrame]) -> PatchMemory:
        if len(views) < 4:
            raise reject("Insufficient normal region profiles")
        # Fixed stratified subsampling. No approximate search or random state.
        cells = list(_tiles())
        banks: list[list[np.ndarray]] = [[] for _ in cells]
        total = np.zeros((HEIGHT, WIDTH), np.float64)
        squares = np.zeros_like(total)
        for i, view in enumerate(views):
            x = _channels(view)
            for bank, (y, col) in zip(banks, cells, strict=True):
                window = x[max(0, y - 2) : y + CELL + 2, max(0, col - 2) : col + CELL + 2].reshape(
                    -1, x.shape[-1]
                )
                bank.append(window[i % 12 :: 12].copy())
            contour = _contour(view)
            total += contour
            squares += contour**2
        mean = total / len(views)
        std = np.sqrt(np.maximum(squares / len(views) - mean**2, 0) + 2.5**2)
        return cls(
            tuple(np.vstack(bank) for bank in banks),
            mean.astype(np.float32),
            std.astype(np.float32),
        )

    def distances(self, view: ScrewFrame) -> np.ndarray:
        features = _channels(view)
        out = np.zeros((ROWS, COLS), np.float32)
        for bank, (y, x) in zip(self.tiles, _tiles(), strict=True):
            q = features[y : y + CELL, x : x + CELL].reshape(-1, features.shape[-1])
            dist, _ = cv.batchDistance(q, bank, cv.CV_32F, normType=cv.NORM_L2SQR, K=3)
            out[y : y + CELL, x : x + CELL] = np.sqrt(dist[:, -1]).reshape(CELL, CELL)
        return np.asarray(cv.resize(out, (WIDTH, HEIGHT)))

    def raw(self, view: ScrewFrame) -> tuple[np.ndarray, ...]:
        contour = np.abs(_contour(view) - self.mean) / self.std
        # The profile model applies at edges and on the taper. Normal distance
        # from a broad interior to a boundary saturates away from the contour.
        # Thin dark and light marks in the smooth metal can disappear in
        # downsampled patches. Measure their native resolution residual too.
        metal = view.image
        detail = np.zeros(metal.shape, np.float32)
        for radius in (2, 5):
            size = 2 * radius + 1
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
            fine = np.maximum(
                cv.morphologyEx(metal, cv.MORPH_TOPHAT, kernel),
                cv.morphologyEx(metal, cv.MORPH_BLACKHAT, kernel),
            )
            energy = cv.blur(fine.astype(np.float32) ** 2, (size, size))
            detail = np.maximum(detail, np.sqrt(energy))
        # Abrasions can have arbitrary orientation. Contrast reversal across a
        # groove raises curvature even when mean patch color barely changes.
        lap = cv.Laplacian(metal, cv.CV_32F)
        curvature = np.sqrt(cv.blur(lap * lap, (5, 5)))
        return self.distances(view), contour, _periodic(view), detail, curvature


def _bands(view: ScrewFrame) -> np.ndarray:
    return view.regions * 2 + view.interior.astype(np.uint8)


@dataclass(frozen=True)
class LocalFeatures:
    memory: PatchMemory
    scales: np.ndarray
    local: np.ndarray

    @classmethod
    def fit(cls, views: list[ScrewFrame]) -> LocalFeatures:
        # Reserve normal anchors from within the reference pool for estimating
        # channel scales. Neither the development nor calibration set is used.
        n = max(4, 3 * len(views) // 4)
        if n >= len(views):
            raise reject("Missing normal scale anchors")
        memory = PatchMemory.fit(views[:n])
        scales = []
        envelopes = []
        for v in views[n:]:
            maps = memory.raw(v)
            bands = _bands(v)
            pooled = cv.dilate(
                np.stack(maps, axis=-1) * v.valid[:, :, None], np.ones((25, 25), np.uint8)
            )
            envelopes.append(pooled[::8, ::8].copy())
            q = np.zeros((10, 5), np.float32)
            for j in range(2, 10):
                mask = bands == j
                if mask.any():
                    q[j] = [np.quantile(m[mask], 0.998) for m in maps]
            scales.append(q)
        table = np.maximum(
            np.median(np.stack(scales), axis=0), np.array([0.55, 2.5, 18.0, 6.0, 12.0], np.float32)
        )
        # A normal tolerance envelope at each location suppresses recurring
        # glare at the head rim without suppressing anomalies on smooth metal.
        envelope = np.quantile(np.stack(envelopes), 0.92, axis=0).astype(np.float32)
        local = cv.resize(envelope, (WIDTH, HEIGHT))
        return cls(memory, table, local)

    def residual(self, view: ScrewFrame) -> np.ndarray:
        groups = _bands(view)
        patch, outline, period, detail, curvature = self.memory.raw(view)
        norm = self.scales[groups] * 0.25 + 0.75 * self.local
        outline = np.where(view.regions == 4, outline, 0)
        detail = np.where((view.regions <= 2) & view.interior, detail, 0)
        result = np.maximum.reduce(
            [
                patch / norm[:, :, 0],
                outline / norm[:, :, 1],
                period / norm[:, :, 2],
                detail / norm[:, :, 3],
                curvature / norm[:, :, 4],
            ]
        )
        # Preserve broad changes but discount a local rise in noise or glare.
        neighborhood = cv.blur(result, (41, 41))
        compact = np.maximum(result - neighborhood, 0)
        fused = 0.55 * result + 0.95 * compact
        return np.where(view.valid, fused, 0.0).astype(np.float32)
