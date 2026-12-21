"""Offline v2.4. Fit only normal inputs and preserve the input coordinate system."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import cv2 as cv
import numpy as np

from ..adapters import MVTecADAdapter
from ..alignment import AlignmentTrace
from ..errors import UnsafeInputError
from ..mvtec_eval import REVIEW_CODES, Prediction, _image
from .context_development import LIGHTS
from .detector import Attempt
from .development import Outcome
from .geometry import Config, reject
from .illumination import Illumination, field, perturb, remove_band
from .metrics import Thresholds
from .protocol import Partitions
from .regional_context import ContextBank, ContextEvidence
from .scratch_detector import Limits, ScratchDetector, _validate
from .scratch_features import STEP
from .screw_detector import ScrewDetector
from .screw_development import nuisance
from .screw_frame import LEFT, MID, ScrewFrame, frame

SELECTED = "broad"


@dataclass(frozen=True)
class ContextLimits:
    legacy: Limits
    ceilings: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.ceilings.shape != (4,)
            or not np.isfinite(self.ceilings).all()
            or np.any(self.ceilings <= 0)
        ):
            raise UnsafeInputError("Incomplete context calibration", code="EVIDENCE_INCOMPLETE")


@dataclass(frozen=True)
class Result:
    outcome: Outcome
    correction: str
    base_score: float | None = None
    peak: tuple[int, int] | None = None
    ratios: tuple[float, ...] = ()


def drift(first: ScrewFrame, second: ScrewFrame) -> float:
    points = np.array([[LEFT, MID, 1], [LEFT + 900, MID, 1]], dtype=np.float64)
    native = points @ cv.invertAffineTransform(first.transform).T
    projected = native @ second.transform[:, :2].T + second.transform[:, 2]
    return float(np.linalg.norm(projected - points[:, :2], axis=1).max())


def combine(
    p: Prediction, view: ScrewFrame, context: ContextEvidence, limits: ContextLimits
) -> tuple[Prediction, tuple[int, int], tuple[float, ...]]:
    grid = context.relative(limits.ceilings)
    ratios = context.peaks.astype(np.float64) / limits.ceilings
    if not np.isfinite(grid).all() or not np.isfinite(ratios).all():
        raise reject("Invalid regional response")
    # Restore a continuous response and a discrete region label separately.
    transform = view.transform / STEP
    response = cv.warpAffine(
        grid, transform, view.shape[::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )
    labels = cv.warpAffine(
        context.regions, transform, view.shape[::-1], flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP
    )
    response[labels == 0] = 0
    top = int(ratios.argmax()) + 1
    row, col = np.unravel_index(np.argmax(np.where(labels == top, response, -1)), view.shape)
    if labels[row, col] != top:
        raise reject("Empty restored region")
    mask = (response > 1) & np.r_[False, ratios > 1][labels]
    combined = Prediction(
        max(p.score, limits.legacy.primary * float(ratios.max())),
        np.maximum(p.residual, response),
        p.valid | (labels > 0),
        p.mask | mask,
    )
    return combined, (int(row), int(col)), tuple(map(float, ratios))


@dataclass(frozen=True)
class ContextDetector:
    legacy: ScratchDetector
    light: Illumination
    bank: ContextBank

    @classmethod
    def fit(cls, adapter: MVTecADAdapter, split: Partitions, cfg: Config) -> ContextDetector:
        _validate(split)
        legacy = ScratchDetector.fit(
            adapter, split, ScrewDetector.fit(adapter, split.reference, cfg)
        )
        light = Illumination.fit([field(_image(adapter, s)) for s in split.reference])
        views = []
        for sample in split.reference:
            _, corrected, _ = light.prepare(_image(adapter, sample))
            views.append(frame(corrected, cfg))
        return cls(legacy, light, ContextBank.fit(views))

    def calibrate(
        self, adapter: MVTecADAdapter, split: Partitions
    ) -> tuple[Thresholds, ContextLimits, dict[str, Any]]:
        _validate(split)
        cuts, legacy = self.legacy.calibrate(adapter, split)

        def peaks(im: np.ndarray) -> np.ndarray:
            _, corrected, _ = self.light.prepare(im)
            view = frame(corrected, self.legacy.base.cfg)
            return self.bank.evidence(view, SELECTED).peaks

        controls = []
        skipped = 0
        for i, s in enumerate(split.development):
            img = _image(adapter, s)
            controls.append(peaks(img))
            for modified in (nuisance(img, i)[1], perturb(img, LIGHTS[i % len(LIGHTS)])):
                try:
                    controls.append(peaks(modified))
                except UnsafeInputError as exc:
                    if exc.code not in REVIEW_CODES:
                        raise
                    skipped += 1
        # Unscorable real calibration samples invalidate the operating point.
        cal = [peaks(_image(adapter, s)) for s in split.calibration]
        a, b = np.max(controls, axis=0), np.max(cal, axis=0)
        limits = ContextLimits(legacy, np.maximum(a, b))
        return (
            cuts,
            limits,
            {
                "development_max": a.tolist(),
                "calibration_max": b.tolist(),
                "development_scored": len(controls),
                "unusable_perturbations": skipped,
                "calibration_scored": len(cal),
                "ceilings": limits.ceilings.tolist(),
            },
        )

    def infer(self, image: np.ndarray, limits: ContextLimits) -> Result:
        start = perf_counter()
        mode = "unsupported"
        try:
            # The follow-up glare correction leaves the original calibration fixed.
            # Validate the camera field before any compensation can hide clipping.
            field(image)
            cleaned, stripe = remove_band(image, self.light.target)
            corrected, fixed, mode = self.light.prepare(cleaned)
            _, prepared, view, _ = self.legacy.infer(corrected, limits.legacy)
            p = prepared.prediction
            if p is None or view is None:
                return Result(
                    Outcome(None, prepared.attempt, 1000 * (perf_counter() - start)), mode
                )
            aligned = view if fixed is corrected else frame(fixed, self.legacy.base.cfg)
            # Under dim light a shadow can move the detected head by tens of pixels.
            # If either end moved by more than two grid cells, re-register the
            # original detector in the same photometric frame before fusion.
            if fixed is not corrected and drift(view, aligned) > 2 * STEP:
                mode = "realigned"
                _, prepared, _, _ = self.legacy.infer(fixed, limits.legacy)
                p = prepared.prediction
                if p is None:
                    return Result(
                        Outcome(None, prepared.attempt, 1000 * (perf_counter() - start)), mode
                    )
            if stripe:
                mode = stripe + "_" + mode
            context = self.bank.evidence(aligned, SELECTED)
            prediction, peak, ratios = combine(p, aligned, context, limits)
            attempt = Attempt(AlignmentTrace(), tried=1)
            attempt.trace.overlap = float(prediction.valid.mean())
            return Result(
                Outcome(prediction, attempt, 1000 * (perf_counter() - start)),
                mode,
                p.score,
                peak,
                ratios,
            )
        except UnsafeInputError as exc:
            if exc.code not in REVIEW_CODES:
                raise
            attempt = Attempt(AlignmentTrace(), tried=1, failure=exc.message)
            return Result(Outcome(None, attempt, 1000 * (perf_counter() - start)), mode)
