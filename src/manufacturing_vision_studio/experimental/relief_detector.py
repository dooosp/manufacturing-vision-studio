"""Paired v2.5/v2.6 inference. No part type or truth is supplied per screw."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any

import numpy as np

from ..adapters import MVTecADAdapter, MVTecSample
from ..errors import UnsafeInputError
from ..mvtec_eval import REVIEW_CODES, Prediction, _image
from .development import Outcome
from .geometry import Config, reject
from .metrics import Thresholds
from .protocol import Partitions
from .relief import NAMES, Evidence, normalize, surfaces
from .screw_frame import ScrewFrame
from .sensitivity import MODES, change
from .thread_detector import Comparison, Point, ThreadDetector, ThreadLimits
from .thread_development import aligned
from .thread_features import ThreadSignal


@dataclass(frozen=True)
class ReliefLimits:
    previous: ThreadLimits
    ceilings: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.ceilings.shape != (len(NAMES),)
            or not np.isfinite(self.ceilings).all()
            or self.ceilings.min() <= 0
        ):
            raise UnsafeInputError("Invalid relief limits", code="EVIDENCE_INCOMPLETE")


@dataclass(frozen=True)
class Pair:
    previous: Comparison
    after: Outcome
    point: Point | None
    source: str
    ratios: tuple[float, ...] = ()


def combine(
    old: Comparison, view: ScrewFrame, ev: Evidence, limits: ThreadLimits
) -> tuple[Prediction, Point | None, str]:
    p, point = old.after.prediction, old.point
    cutoff = limits.legacy.legacy.primary
    if p is None or (point is not None) != (p.score > cutoff) or old.thread_score is None:
        raise reject("Incomplete v2.5 comparison")
    if ev.score <= 1:
        return p, point, "clear" if point is None else "retained"
    source = "retained"
    if point is None:
        point, source = ev.point(view, p.valid), "added"
    elif old.thread_score > limits.locate and ev.displaced(view, point):
        point, source = ev.point(view, p.valid), "relocated"
    signal = ThreadSignal(ev.score, ev.field).original(view)
    response = np.where(p.valid, signal, 0).astype(np.float32)
    return (
        Prediction(
            max(p.score, cutoff * ev.score),
            np.maximum(p.residual, response),
            p.valid,
            p.mask | (response > 1),
        ),
        point,
        source,
    )


@dataclass(frozen=True)
class ReliefDetector:
    base: ThreadDetector
    cfg: Config

    @classmethod
    def fit(cls, adapter: MVTecADAdapter, split: Partitions, cfg: Config) -> ReliefDetector:
        return cls(ThreadDetector.fit(adapter, split, cfg), cfg)

    def measure(self, image: np.ndarray) -> tuple[ScrewFrame, np.ndarray]:
        view = aligned(image, self.base.base.light, self.cfg)
        return view, surfaces(view.image, self.base.bank)

    def calibrate(
        self, adapter: MVTecADAdapter, split: Partitions
    ) -> tuple[Thresholds, ReliefLimits, dict[str, Any]]:
        thresholds, legacy, data = self.base.calibrate(adapter, split)
        limits, meta = self.calibrate_relief(adapter, split, legacy)
        return thresholds, limits, {"previous": data, "relief": meta}

    def calibrate_relief(
        self, adapter: MVTecADAdapter, split: Partitions, legacy: ThreadLimits
    ) -> tuple[ReliefLimits, dict[str, Any]]:
        # A control below all development ceilings cannot increase any of them.
        def controls(
            sample: MVTecSample, floor: np.ndarray | None = None
        ) -> tuple[np.ndarray, Counter[str]]:
            raw = _image(adapter, sample)
            peak = np.zeros(len(NAMES), np.float32)
            counts: Counter[str] = Counter()
            for name in MODES:
                image = change(raw, name)
                try:
                    values = self.measure(image)[1].max(axis=(1, 2))
                except UnsafeInputError as exc:
                    if name == "original" or exc.code not in REVIEW_CODES:
                        raise
                    counts["unscorable"] += 1
                    continue
                if not np.isfinite(values).all():
                    raise reject("Invalid normal control")
                if floor is not None and (name == "original" or np.any(values > floor)):
                    previous = self.base.infer(image, legacy)
                    if previous.after.prediction is None:
                        if name == "original":
                            raise reject("Unscorable calibration input")
                        counts["held_by_previous"] += 1
                        continue
                    if previous.point is not None:
                        counts[
                            "inherited_original" if name == "original" else "inherited_variant"
                        ] += 1
                        continue
                peak = np.maximum(peak, values)
                counts["included"] += 1
            return peak, counts

        if not split.development or len(split.calibration) < self.cfg.min_calibration:
            raise UnsafeInputError("Missing normal controls", code="EVIDENCE_INCOMPLETE")
        with ThreadPoolExecutor(max_workers=4) as pool:
            dev = list(pool.map(controls, split.development))
            floor = np.max([x for x, _ in dev], axis=0)
            cal = list(pool.map(lambda s: controls(s, floor), split.calibration))
        counts = sum((c for _, c in cal), Counter())
        if len(cal) - counts["inherited_original"] < self.cfg.min_calibration:
            raise UnsafeInputError("Too few accepted originals", code="EVIDENCE_INCOMPLETE")
        ceilings = np.maximum(floor, np.max([x for x, _ in cal], axis=0))
        return ReliefLimits(legacy, ceilings), {
            "features": list(NAMES),
            "modes": list(MODES),
            "development": dict(sum((c for _, c in dev), Counter())),
            "calibration": dict(counts),
            "development_floor": floor.tolist(),
            "ceilings": ceilings.tolist(),
        }

    def infer(self, image: np.ndarray, limits: ReliefLimits) -> Pair:
        start = perf_counter()
        previous = self.base.infer(image, limits.previous)
        old = previous.after
        if old.prediction is None:
            return Pair(previous, old, None, "review")
        try:
            view, values = self.measure(image)
            evidence = normalize(values, limits.ceilings)
            updated, point, source = combine(previous, view, evidence, limits.previous)
            outcome = Outcome(updated, old.attempt, 1000 * (perf_counter() - start))
            return Pair(previous, outcome, point, source, tuple(map(float, evidence.ratios)))
        except UnsafeInputError as exc:
            if exc.code not in REVIEW_CODES:
                raise
            attempt = replace(old.attempt, failure=exc.message)
            held = Outcome(None, attempt, 1000 * (perf_counter() - start))
            return Pair(previous, held, None, "review")
