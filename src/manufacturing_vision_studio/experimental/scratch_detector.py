"""Add a calibrated scratch alarm without lowering the v2.2 decision boundary."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from time import perf_counter

import cv2 as cv
import numpy as np

from ..adapters import MVTecADAdapter
from ..errors import UnsafeInputError
from ..mvtec_eval import REVIEW_CODES, Prediction, _image
from .development import Outcome
from .geometry import SCREW
from .metrics import Thresholds, thresholds
from .protocol import Partitions
from .scratch_features import STEP, ScratchEvidence, ScratchFeatures
from .screw_detector import ScrewDetector
from .screw_development import nuisance
from .screw_frame import ScrewFrame, frame

SELECTED = "combined"


@dataclass(frozen=True)
class Limits:
    primary: float
    calibration_max: float
    control_max: float

    def __post_init__(self) -> None:
        if not all(
            isfinite(v) and v > 0 for v in (self.primary, self.calibration_max, self.control_max)
        ):
            raise UnsafeInputError("Invalid scratch calibration", code="EVIDENCE_INCOMPLETE")

    @property
    def ceiling(self) -> float:
        return max(self.calibration_max, self.control_max)


def fuse(
    baseline: Prediction, view: ScrewFrame, evidence: ScratchEvidence, limits: Limits
) -> Prediction:
    """Preserve all original alerts. The extra branch has one joint ceiling."""
    ratio = evidence.score / limits.ceiling
    if not isfinite(ratio) or ratio < 0 or not np.isfinite(evidence.response).all():
        raise UnsafeInputError("Invalid scratch evidence", code="EVIDENCE_INCOMPLETE")
    # Sample centers are at (4*x, 4*y) in the aligned view. Compose the
    # transforms instead of resizing the grid and shifting centers by 1.5 px.
    raw = cv.warpAffine(
        evidence.response,
        view.transform / STEP,
        view.shape[::-1],
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
    )
    normalized = np.where(baseline.valid, raw / limits.ceiling, 0).astype(np.float32)
    return Prediction(
        max(baseline.score, limits.primary * ratio),
        np.maximum(baseline.residual, normalized),
        baseline.valid,
        baseline.mask | ((normalized > 1) & (ratio > 1)),
    )


def _validate(split: Partitions) -> None:
    pool = split.reference + split.development + split.calibration
    if len({s.pixel_sha256 for s in pool}) != len(pool) or any(
        s.split != "train" or s.category != SCREW or s.defect_type != "good" for s in pool
    ):
        raise UnsafeInputError("Expected disjoint normal screw splits", code="SCHEMA_INVALID")


@dataclass(frozen=True)
class ScratchDetector:
    base: ScrewDetector
    texture: ScratchFeatures

    @classmethod
    def fit(
        cls, adapter: MVTecADAdapter, split: Partitions, base: ScrewDetector
    ) -> ScratchDetector:
        _validate(split)
        views = [frame(_image(adapter, x), base.cfg) for x in split.reference]
        return cls(base, ScratchFeatures.fit(views))

    def calibrate(self, adapter: MVTecADAdapter, split: Partitions) -> tuple[Thresholds, Limits]:
        """All points are fixed before opening the test split. Reject incomplete calibration."""
        _validate(split)
        controls = []
        for i, s in enumerate(split.development):
            image = _image(adapter, s)
            for x in (image, nuisance(image, i)[1]):
                controls.append(self.texture.responses(frame(x, self.base.cfg))[SELECTED].score)
        old, scores = [], []
        for s in split.calibration:
            outcome, view = self.base.infer(_image(adapter, s), component=False)
            if outcome.prediction is None or view is None:
                raise UnsafeInputError("Missing calibration view", code="EVIDENCE_INCOMPLETE")
            old.append(outcome.prediction.score)
            scores.append(self.texture.responses(view)[SELECTED].score)
        cuts = thresholds(old, self.base.cfg.min_calibration)
        if cuts[10] is None or not controls:
            raise UnsafeInputError("Insufficient calibration", code="EVIDENCE_INCOMPLETE")
        return cuts, Limits(cuts[10], max(scores), max(controls))

    def infer(
        self, image: np.ndarray, limits: Limits
    ) -> tuple[Outcome, Outcome, ScrewFrame | None, ScratchEvidence | None]:
        start = perf_counter()
        old, view = self.base.infer(image, component=False)
        if old.prediction is None or view is None:
            return old, old, view, None
        try:
            evidence = self.texture.responses(view)[SELECTED]
            prediction = fuse(old.prediction, view, evidence, limits)
            new = Outcome(prediction, old.attempt, 1000 * (perf_counter() - start))
        except UnsafeInputError as exc:
            if exc.code not in REVIEW_CODES:
                raise
            new = Outcome(
                None, replace(old.attempt, failure=exc.message), 1000 * (perf_counter() - start)
            )
            evidence = None
        return old, new, view, evidence
