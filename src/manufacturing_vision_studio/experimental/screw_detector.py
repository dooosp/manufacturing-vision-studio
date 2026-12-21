"""Opt-in v2.2 screw experiment. Scores and masks are always in the input frame."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2 as cv
import numpy as np

from ..adapters import MVTecADAdapter
from ..alignment import AlignmentTrace
from ..errors import UnsafeInputError
from ..mvtec_eval import REVIEW_CODES, Prediction, _image
from .detector import Attempt
from .development import Outcome
from .geometry import SCREW, Config, reject
from .protocol import Samples
from .screw_features import LocalFeatures
from .screw_frame import ScrewFrame, frame


def _component_score(values: np.ndarray, labels: np.ndarray, stats: np.ndarray) -> float:
    """Concentration above the local normal envelope, with bounded size weighting."""
    area = stats[:, cv.CC_STAT_AREA]
    energy = np.bincount(
        labels.ravel(), weights=np.maximum(values - 1, 0).ravel() ** 2, minlength=len(stats)
    )
    # Cap support so a widespread low-level lighting error cannot dominate.
    strength = np.sqrt(energy / area.clip(min=1)) * np.minimum(1.0, np.sqrt(area / 48))
    strength[0] = 0
    return float(strength.max())


def region_score(residual: np.ndarray, regions: np.ndarray) -> float:
    """Max of four component scores. One final threshold is fitted after fusion."""
    maxima = []
    for i in range(1, 5):
        mask = regions == i
        if not mask.any():
            raise reject("Missing regional score support")
        x, y, w, h = cv.boundingRect(mask.astype(np.uint8))
        values = residual[y : y + h, x : x + w]
        use = mask[y : y + h, x : x + w]
        _, labels, stats, _ = cv.connectedComponentsWithStats(((values > 1) & use).astype(np.uint8))
        maxima.append(_component_score(values, labels, stats))
    return max(maxima)


def _prediction(view: ScrewFrame, features: LocalFeatures, component: bool) -> Prediction:
    residual = view.restore(features.residual(view))
    regions = view.restore(view.regions, labels=True)
    valid = regions > 0
    residual[~valid] = 0
    _, labels, stats, _ = cv.connectedComponentsWithStats((residual > 1).astype(np.uint8))
    keep = stats[:, cv.CC_STAT_AREA] >= 8
    keep[0] = False
    if component:
        score = region_score(residual, regions)
    else:
        values = residual[valid]
        if not values.size:
            raise reject("No valid screw pixels")
        n = max(1, int(np.ceil(values.size * 0.001)))
        score = float(np.partition(values, -n)[-n:].mean())
    return Prediction(score, residual, valid, keep[labels])


@dataclass(frozen=True)
class ScrewDetector:
    features: LocalFeatures
    cfg: Config

    @classmethod
    def fit(cls, adapter: MVTecADAdapter, pool: Samples, cfg: Config) -> ScrewDetector:
        if (
            len(pool) < 8
            or len({x.pixel_sha256 for x in pool}) != len(pool)
            or any(
                x.category != SCREW or x.split != "train" or x.defect_type != "good" for x in pool
            )
        ):
            raise UnsafeInputError(
                "Expected distinct normal screw references", code="SCHEMA_INVALID"
            )
        return cls(LocalFeatures.fit([frame(_image(adapter, s), cfg) for s in pool]), cfg)

    def infer(self, image: np.ndarray, *, component: bool) -> tuple[Outcome, ScrewFrame | None]:
        start = perf_counter()
        attempt = Attempt(AlignmentTrace(), tried=1)
        view = None
        try:
            view = frame(image, self.cfg)
            pred = _prediction(view, self.features, component)
            attempt.trace.overlap = float(pred.valid.mean())
        except UnsafeInputError as e:
            if e.code not in REVIEW_CODES:
                raise
            attempt.failure = e.message
            pred = None
        return Outcome(pred, attempt, 1000 * (perf_counter() - start)), view
