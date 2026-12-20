"""Normal patch statistics and narrow ridge response in the inspection frame."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .geometry import Part, gray, reject


def ridges(g: np.ndarray) -> np.ndarray:
    """Paired, opposite gradients along thin lines. Discount busy backgrounds."""
    image = g.astype(np.float32)
    response = np.zeros_like(image)
    for axis in range(4):
        view = image.T.copy() if axis == 1 else image
        if axis < 2:
            mean = cv.blur(view, (17, 1))
        else:
            line = np.eye(13, dtype=np.float32) / 13
            mean = cv.filter2D(view, -1, line if axis == 2 else line[::-1])
        t = np.pad(mean, ((6, 6), (0, 0)), mode="reflect")
        noise = cv.blur(np.abs(t[1:] - t[:-1]), (17, 19))[5:-6]
        signal = np.zeros_like(view)

        def offset(j: int, padded: np.ndarray = t, height: int = view.shape[0]) -> np.ndarray:
            return padded[6 + j : 6 + j + height]

        for a, b in ((1, 1), (0, 1), (1, 2), (2, 2)):
            left = offset(-a - 1) - offset(-a)
            right = offset(b + 1) - offset(b)
            # Zero for a monotonic edge. The weaker gradient limits the response.
            contrast = 0.5 * (np.abs(left + right) - np.abs(left - right))
            # Fill only the measured strip between opposing transitions. In
            # oblique views, its vertical projection may span more pixels.
            footprint = np.ones((a + b + 1, 1), np.uint8)
            band = cv.dilate(contrast / (1 + noise / 8), footprint, anchor=(0, b))
            signal = np.maximum(signal, np.asarray(band, dtype=np.float32))
        response = np.maximum(response, signal.T if axis == 1 else signal)
    return response


def _features(image: np.ndarray, part: Part | None) -> tuple[np.ndarray, np.ndarray]:
    """Local color, contrast and texture in patches. Condition on distance from an edge."""
    h, w = image.shape[:2]
    g = gray(image).astype(np.float32)
    small = (w // 4, h // 4)

    def reduce(arr: np.ndarray) -> np.ndarray:
        return np.asarray(cv.resize(arr, small, interpolation=cv.INTER_AREA))

    tone = reduce(g)
    color = reduce(image.astype(np.float32))
    fine = reduce(np.abs(cv.Laplacian(g, cv.CV_32F)))
    edge = reduce(np.abs(g - cv.blur(g, (7, 7))))
    mean = cv.blur(tone, (5, 5))
    deviation = np.sqrt(np.maximum(cv.blur(tone * tone, (5, 5)) - mean * mean, 0))
    features = [
        mean,
        cv.blur(tone, (13, 13)),
        deviation,
        cv.blur(edge, (3, 3)),
        cv.blur(fine, (3, 3)),
        cv.blur(fine, (11, 11)),
        cv.blur(edge, (11, 11)),
        cv.blur(color[:, :, 0] - color[:, :, 1], (5, 5)),
        cv.blur(color[:, :, 2] - color[:, :, 1], (5, 5)),
    ]
    region = np.zeros_like(tone, dtype=np.uint8)
    if part is not None:
        depth = cv.distanceTransform(reduce(part.mask), cv.DIST_L2, 5)
        region = np.digitize(depth, [0.5, 3, 9]).astype(np.uint8)
        region[depth < 0.5] = 255
    return np.stack(features, axis=-1), region


@dataclass(frozen=True)
class Appearance:
    """Regularized normal distributions learned exclusively from the reference pool."""

    centers: dict[int, np.ndarray]
    precision: dict[int, np.ndarray]

    @classmethod
    def fit(cls, rows: Iterable[tuple[np.ndarray, Part | None]]) -> Appearance:
        batches: dict[int, list[np.ndarray]] = {}
        for image, part in rows:
            features, region = _features(image, part)
            for group in np.unique(region):
                if group == 255:
                    continue
                vecs = features[region == group]
                batches.setdefault(int(group), []).append(vecs[:: max(1, len(vecs) // 1024)])
        centers = {}
        precision = {}
        for group, collection in batches.items():
            data = np.vstack(collection).astype(np.float64)
            if data.shape[0] < 32:
                continue
            # Absolute noise floors keep flat color channels well conditioned.
            noise = np.array([3, 3, 1.5, 1, 1, 1, 1, 2, 2])
            cov = np.cov(data, rowvar=False)
            regularized = cov + np.diag(noise**2 + 0.01 * np.diag(cov))
            centers[group] = data.mean(axis=0).astype(np.float32)
            precision[group] = np.linalg.inv(regularized).astype(np.float32)
        if not centers:
            raise reject("Insufficient normal patch support")
        return cls(centers, precision)

    def distance(self, image: np.ndarray, part: Part | None) -> np.ndarray:
        features, region = _features(image, part)
        dist = np.zeros(region.shape, np.float32)
        for group in self.centers:
            selected = region == group
            x = features[selected] - self.centers[group]
            dist[selected] = np.sqrt(np.maximum(((x @ self.precision[group]) * x).sum(axis=1), 0))
        return np.asarray(cv.resize(dist, image.shape[1::-1], interpolation=cv.INTER_LINEAR))
