"""Additional evidence from the thread only. No annotation is available to inference."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from math import isfinite
from time import perf_counter
from typing import Any

import cv2 as cv
import numpy as np

from ..adapters import MVTecADAdapter, MVTecSample
from ..errors import UnsafeInputError
from ..mvtec_eval import REVIEW_CODES, Prediction, _image
from .context_detector import SELECTED as CONTEXT_MODE
from .context_detector import ContextDetector, ContextLimits, Result
from .development import Outcome
from .geometry import Config, reject
from .metrics import Thresholds
from .protocol import Partitions
from .scratch_detector import _validate
from .scratch_features import STEP as CONTEXT_STEP
from .screw_frame import ScrewFrame
from .sensitivity import MODES, change
from .thread_development import aligned
from .thread_features import CYCLE, ThreadBank, anchor_supported

SELECTED = "area"
Point = tuple[int, int]


@dataclass(frozen=True)
class ThreadLimits:
    legacy: ContextLimits
    locate: float
    alert: float
    typical: float

    def __post_init__(self) -> None:
        if not (
            isfinite(self.alert)
            and 0 <= self.typical <= self.locate <= self.alert
            and self.locate > 0
        ):
            raise UnsafeInputError("Invalid thread calibration", code="EVIDENCE_INCOMPLETE")


@dataclass(frozen=True)
class Comparison:
    before: Result
    after: Outcome
    old_point: Point | None
    point: Point | None
    thread_score: float | None
    source: str


def maximum(values: np.ndarray) -> Point:
    y, x = np.unravel_index(values.argmax(), values.shape)
    return int(y), int(x)


def baseline_point(before: Result, primary: float) -> Point | None:
    """Use the residual peak for carried alerts, the context peak for new v2.4 alerts."""
    p = before.outcome.prediction
    if p is None or p.score <= primary:
        return None
    if before.base_score is None or before.peak is None:
        raise reject("Missing baseline evidence")
    return maximum(p.residual) if before.base_score > primary else before.peak


def fuse(
    p: Prediction, prior: Point | None, score: float, response: np.ndarray, limits: ThreadLimits
) -> tuple[Prediction, Point | None, str]:
    if (
        not isfinite(score)
        or score < 0
        or response.shape != p.valid.shape
        or not np.isfinite(response).all()
    ):
        raise reject("Invalid thread evidence")
    primary = limits.legacy.legacy.primary
    if (prior is not None) != (p.score > primary):
        raise reject("Missing or inconsistent prior location")
    # Repointing an existing alert and issuing a new alert have different budgets.
    if score <= limits.locate or (prior is None and score <= limits.alert):
        return p, prior, "retained" if prior is not None else "clear"
    threshold = limits.locate if prior is not None else limits.alert
    relative = np.where(p.valid, response / threshold, 0).astype(np.float32)
    point = maximum(relative)
    if relative[point] <= 0:
        raise reject("No valid location for thread evidence")
    # Use the high threshold even for the score of a relocalized image.
    # A location-only event does not change the image decision.
    alarm = p.score if score <= limits.alert else max(p.score, primary * score / limits.alert)
    normalized = np.where(p.valid, response / limits.alert, 0).astype(np.float32)
    updated = Prediction(
        alarm, np.maximum(p.residual, normalized), p.valid, p.mask | (relative > 1)
    )
    return updated, point, "relocated" if prior is not None else "added"


def resolve_location(
    view: ScrewFrame, prior: Point, anchor: Point, phase: Point, score: float, limits: ThreadLimits
) -> tuple[Point, str]:
    """Localize an existing context alert only with agreement along the screw axis."""

    def axial(p: Point) -> float:
        if not (0 <= p[0] < view.shape[0] and 0 <= p[1] < view.shape[1]):
            raise reject("Projected point outside input")
        return float(view.transform[0] @ [p[1], p[0], 1.0])

    center = axial(anchor)
    if score <= limits.typical or abs(axial(phase) - center) > CYCLE:
        return prior, "retained"
    if score > limits.locate:
        return anchor, "confirmed"
    # A turn and the half width of the 13-cell v2.4 context window.
    if abs(axial(prior) - center) <= CYCLE + 6 * CONTEXT_STEP:
        return anchor, "adjacent"
    return prior, "retained"


@dataclass(frozen=True)
class ThreadDetector:
    base: ContextDetector
    bank: ThreadBank

    @classmethod
    def fit(cls, adapter: MVTecADAdapter, split: Partitions, cfg: Config) -> ThreadDetector:
        _validate(split)
        base = ContextDetector.fit(adapter, split, cfg)
        images = [aligned(_image(adapter, s), base.light, cfg).image for s in split.reference]
        return cls(base, ThreadBank.fit(images))

    def thread_anchor(self, view: ScrewFrame) -> Point | None:
        """Unproject the peak patch center within the v2.4 thread comparison."""
        evidence = self.base.bank.evidence(view, CONTEXT_MODE)
        active = evidence.regions == 3
        if not active.any() or evidence.grid[active].max() <= 0:
            raise reject("Missing thread anchor")
        row, col = maximum(np.where(active, evidence.grid, -1))
        # The broader v2.4 window can include smooth shank or background.
        # Never use such a center to replace an existing point.
        if not anchor_supported(col * CONTEXT_STEP, row * CONTEXT_STEP):
            return None
        x, y = cv.invertAffineTransform(view.transform) @ [
            col * CONTEXT_STEP,
            row * CONTEXT_STEP,
            1.0,
        ]
        return round(float(y)), round(float(x))

    def calibrate(
        self, adapter: MVTecADAdapter, split: Partitions
    ) -> tuple[Thresholds, ThreadLimits, dict[str, Any]]:
        _validate(split)
        cuts, old, context = self.base.calibrate(adapter, split)

        def score(img: np.ndarray) -> float:
            view = aligned(img, self.base.light, self.base.legacy.base.cfg)
            return self.bank.signals(view.image)[SELECTED].score

        def stress(sample: MVTecSample) -> dict[str, float | None]:
            image = _image(adapter, sample)
            values: dict[str, float | None] = {}
            for name in MODES:
                try:
                    values[name] = score(change(image, name))
                except UnsafeInputError as exc:
                    if name == "original" or exc.code not in REVIEW_CODES:
                        raise
                    values[name] = None
            return values

        skipped: Counter[str] = Counter()
        controls = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for row in pool.map(stress, split.development):
                for name, val in row.items():
                    if val is None:
                        skipped[name] += 1
                    else:
                        controls.append(val)
        if not controls or len(split.calibration) < self.base.legacy.base.cfg.min_calibration:
            raise UnsafeInputError("Insufficient calibration", code="EVIDENCE_INCOMPLETE")
        floor = max(controls)

        def check(sample: MVTecSample) -> tuple[float, bool, list[float], int, int]:
            # Only previous negatives can produce an additional false alarm.
            # Keep every control. Below the development floor a transformed
            # view cannot change the ceiling, so we can skip its legacy pass.
            original = _image(adapter, sample)
            native = score(original)
            prior = self.base.infer(original, old).outcome.prediction
            if prior is None:
                raise UnsafeInputError("Missing baseline control", code="EVIDENCE_INCOMPLETE")
            alarm = prior.score > old.legacy.primary
            relevant = [] if alarm else [native]
            held = 0
            inherited = 0
            for name in MODES[1:]:
                changed = change(original, name)
                try:
                    value = score(changed)
                except UnsafeInputError as exc:
                    if exc.code not in REVIEW_CODES:
                        raise
                    held += 1
                    continue
                if value <= floor:
                    continue
                pred = self.base.infer(changed, old).outcome.prediction
                if pred is None:
                    held += 1
                elif pred.score > old.legacy.primary:
                    inherited += 1
                else:
                    relevant.append(value)
            return native, alarm, relevant, held, inherited

        with ThreadPoolExecutor(max_workers=4) as pool:
            checked = list(pool.map(check, split.calibration))
        normal = [v[0] for v in checked]
        accepted = [v[0] for v in checked if not v[1]]
        if len(accepted) < self.base.legacy.base.cfg.min_calibration:
            raise UnsafeInputError("Too few accepted normals", code="EVIDENCE_INCOMPLETE")
        high = max(floor, max(t for row in checked for t in row[2]))
        limits = ThreadLimits(old, float(np.quantile(normal, 0.95)), high, float(np.median(normal)))
        return (
            cuts,
            limits,
            {
                "context": context,
                "development_groups": len(split.development),
                "modes": list(MODES),
                "unscorable_controls": dict(skipped),
                "controls": len(controls),
                "development_max": max(controls),
                "normal_count": len(normal),
                "normal_max": max(normal),
                "already_flagged": len(normal) - len(accepted),
                "previously_clear_max": max(accepted),
                "calibration_variants": len(normal) * (len(MODES) - 1),
                "unusable_variants": sum(row[3] for row in checked),
                "inherited_variants_above_floor": sum(row[4] for row in checked),
                "location_only_q95": limits.locate,
                "adjacent_median": limits.typical,
                "additional_alert_above": limits.alert,
            },
        )

    def infer(self, image: np.ndarray, limits: ThreadLimits) -> Comparison:
        start = perf_counter()
        old = self.base.infer(image, limits.legacy)
        p = old.outcome.prediction
        if p is None:
            return Comparison(old, old.outcome, None, None, None, "review")
        prior = baseline_point(old, limits.legacy.legacy.primary)
        try:
            view = aligned(image, self.base.light, self.base.legacy.base.cfg)
            signal = self.bank.signals(view.image)[SELECTED]
            response = signal.original(view)
            updated, point, source = fuse(p, prior, signal.score, response, limits)
            # Coordinates never feed back into scoring or the pixel mask.
            if prior is not None:
                point, source = prior, "retained"
                if (
                    old.base_score is not None
                    and old.base_score <= limits.legacy.legacy.primary
                    and signal.score > limits.typical
                ):
                    anchor = self.thread_anchor(view)
                    if anchor is not None:
                        phase = maximum(np.where(p.valid, response, 0))
                        point, source = resolve_location(
                            view, prior, anchor, phase, signal.score, limits
                        )
            outcome = Outcome(updated, old.outcome.attempt, 1000 * (perf_counter() - start))
            return Comparison(old, outcome, prior, point, signal.score, source)
        except UnsafeInputError as exc:
            if exc.code not in REVIEW_CODES:
                raise
            attempt = replace(old.outcome.attempt, failure=exc.message)
            held = Outcome(None, attempt, 1000 * (perf_counter() - start))
            return Comparison(old, held, prior, None, None, "review")
