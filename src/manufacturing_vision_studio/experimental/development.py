"""Factorial comparisons on the development split. No test split or thresholds required."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import cv2 as cv
import numpy as np

from ..adapters import MVTecADAdapter
from ..alignment import AlignmentTrace
from ..errors import UnsafeInputError
from ..mvtec_eval import REVIEW_CODES, Prediction, _image
from .detector import Attempt, Detector
from .geometry import GRID, NUT, gray
from .metrics import Row, describe_values, diagnostics, fraction, operating, thresholds
from .protocol import Samples

ARMS = {
    "v2_single": (False, False),
    "v2_multiple": (False, True),
    "pose_single": (True, False),
    "pose_multiple": (True, True),
}


@dataclass(frozen=True)
class Outcome:
    prediction: Prediction | None
    attempt: Attempt
    ms: float


def timed(model: Detector, image: np.ndarray, arm: str) -> Outcome:
    improved, multiple = ARMS[arm]
    attempt = Attempt(AlignmentTrace())
    start = time.perf_counter()
    try:
        p = model.infer(image, attempt, improved=improved, multiple=multiple)
    except UnsafeInputError as e:
        if e.code not in REVIEW_CODES:
            raise
        p = None
    return Outcome(p, attempt, 1000 * (time.perf_counter() - start))


def _controls(
    image: np.ndarray, profile: str, index: int
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Known translations, rotations and fixed-contrast scratches on held-out normals."""
    g = gray(image)
    h, w = g.shape
    angle, dx, dy = [(1.5, 15, 0), (-5.0, -12, 9), (5.0, 25, -18)][index % 3]
    m = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    m[:, 2] += (dx, dy)
    transformed = cv.warpAffine(image, m, (w, h), borderMode=cv.BORDER_REFLECT_101)
    truth = np.zeros_like(g, dtype=bool)
    yield "pose", transformed, truth.copy()
    # Place the mark using the source image only, independent of any prediction.
    new = gray(transformed)
    if profile == GRID:
        y, x = h // 2, w // 2
    else:
        _, obj = cv.threshold(
            new,
            0,
            1,
            cv.THRESH_OTSU | (cv.THRESH_BINARY if profile == NUT else cv.THRESH_BINARY_INV),
        )
        interior = cv.morphologyEx(obj, cv.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        distance = cv.distanceTransform(interior, cv.DIST_L2, 5)
        y, x = np.unravel_index(int(distance.argmax()), distance.shape)
    length = min(48, min(h, w) // 5)
    x, y = int(np.clip(x, length + 2, w - length - 2)), int(np.clip(y, length + 2, h - length - 2))
    # Four directions with a known 3 px strip in native coordinates.
    angle_rad = np.deg2rad((0, 45, 90, 135)[index % 4])
    yy, xx = np.ogrid[-length : length + 1, -length : length + 1]
    tangent = xx * np.cos(angle_rad) + yy * np.sin(angle_rad)
    normal = yy * np.cos(angle_rad) - xx * np.sin(angle_rad)
    truth[y - length : y + length + 1, x - length : x + length + 1] = (np.abs(normal) < 1.5) & (
        np.abs(tangent) < length
    )
    scratch = transformed.copy()
    pix = scratch[truth].astype(np.int16)
    scratch[truth] = np.where(pix >= 25, pix - 25, pix + 25).astype(np.uint8)
    yield "scratch", scratch, truth


def development(
    adapter: MVTecADAdapter, model: Detector, samples: Samples, arms: tuple[str, ...] = tuple(ARMS)
) -> dict[str, Any]:
    """Same inputs for every arm. Two-fold provisional rates, never deploy these thresholds."""
    output = {}
    for arm in arms:
        controls: dict[str, list[float]] = {
            k: []
            for k in (
                "pose_fpr",
                "scratch_recall",
                "scratch_fpr",
                "scratch_lost",
                "pose_ms",
                "scratch_ms",
            )
        }
        orientations: dict[str, list[float]] = {str(i): [] for i in (0, 45, 90, 135)}
        attempts = []
        latency = []
        scores: list[float | None] = []
        for i, s in enumerate(samples):
            image = _image(adapter, s)
            result = timed(model, image, arm)
            attempts.append(result.attempt)
            latency.append(result.ms)
            scores.append(None if result.prediction is None else result.prediction.score)
            if i >= 12:
                continue
            for name, augmented, truth in _controls(image, model.profile, i):
                control = timed(model, augmented, arm)
                controls[name + "_ms"].append(control.ms)
                p = control.prediction
                if p is None:
                    continue
                negatives = (~truth) & p.valid
                if negatives.any():
                    controls[name + "_fpr"].append(
                        float((negatives & p.mask).sum() / negatives.sum())
                    )
                if truth.any():
                    recall = float(p.mask[truth].mean())
                    controls["scratch_recall"].append(recall)
                    orientations[str((i % 4) * 45)].append(recall)
                    controls["scratch_lost"].append(float((truth & ~p.valid).sum() / truth.sum()))
        cuts = [
            thresholds([x for i, x in enumerate(scores) if i % 2 != fold and x is not None], 4)
            for fold in (0, 1)
        ]
        rows = [
            Row("good", score, latency[i], attempts[i], cuts[i % 2])
            for i, score in enumerate(scores)
        ]
        output[arm] = {
            "requested": len(rows),
            "scored": sum(s is not None for s in scores),
            "score_rate": fraction(sum(s is not None for s in scores), len(rows)),
            "latency_ms": describe_values(latency),
            "over_budget": sum(x > model.cfg.latency_budget_ms for x in latency),
            "diagnostics": diagnostics(attempts),
            "recall_by_angle": {k: describe_values(v) for k, v in orientations.items()},
            "provisional_q95": operating(rows, 10),
            "controls_per_type": min(12, len(rows)),
            "controls": {name: describe_values(v) for name, v in controls.items()},
        }
    return output
