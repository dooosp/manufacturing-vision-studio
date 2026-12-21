"""Post-inference, single-point image and position checks in native coordinates."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..mvtec_eval import Prediction
from .metrics import fraction
from .thread_detector import Comparison, Point, maximum

THREADS = ("thread_side", "thread_top")


def located(point: Point | None, truth: np.ndarray) -> bool:
    return point is not None and bool(truth[point])


def distance(point: Point, truth: np.ndarray) -> float:
    if not truth.any():
        raise ValueError("Missing annotation for distance measurement")
    if truth[point]:
        return 0.0
    y, x = np.nonzero(truth)
    return float(np.sqrt(((y - point[0]) ** 2 + (x - point[1]) ** 2).min()))


@dataclass
class PointAudit:
    counts: Counter[str] = field(default_factory=Counter)
    before_distance: list[float] = field(default_factory=list)
    after_distance: list[float] = field(default_factory=list)

    def add(self, result: Comparison, truth: np.ndarray) -> None:
        old = result.old_point
        if old is not None:
            c = self.counts
            c["context_peak_only"] += int(located(result.before.peak, truth))
            base = result.before.outcome.prediction
            if base is not None:
                c["residual_peak_only"] += int(located(maximum(base.residual), truth))
        self.compare(
            old, result.point, result.before.outcome.prediction, result.after.prediction, truth
        )

    def compare(
        self,
        old: Point | None,
        new: Point | None,
        before: Prediction | None,
        after: Prediction | None,
        truth: np.ndarray,
    ) -> None:
        c = self.counts
        c["defects"] += 1
        a, b = located(old, truth), located(new, truth)
        c["old_alerts"] += int(old is not None)
        c["alerts"] += int(new is not None)
        c["old_located"] += int(a)
        c["located"] += int(b)
        c["lost_locations"] += int(a and not b)
        c["gained_locations"] += int(b and not a)
        c["added_images"] += int(old is None and new is not None)
        c["added_on_target"] += int(old is None and b)
        c["misplaced_fixed"] += int(old is not None and not a and b)
        if old is not None:
            self.before_distance.append(distance(old, truth))
        if new is not None:
            self.after_distance.append(distance(new, truth))
        for tag, pred in (
            ("old", before),
            ("new", after),
        ):
            if pred is None:
                c[tag + "_fn"] += int(truth.sum())
            else:
                c[tag + "_tp"] += int((truth & pred.mask).sum())
                c[tag + "_fp"] += int((~truth & pred.mask).sum())
                c[tag + "_fn"] += int((truth & ~pred.mask).sum())

    def summary(self, versions: tuple[str, str] = ("v2.4", "v2.5")) -> dict[str, Any]:
        c = self.counts
        out: dict[str, Any] = {"counts": dict(c)}
        for tag, ver, hit, found, errors in (
            ("old", versions[0], "old_alerts", "old_located", self.before_distance),
            ("new", versions[1], "alerts", "located", self.after_distance),
        ):
            tp = c[tag + "_tp"]
            out[ver] = {
                "detected_per_defect": fraction(c[hit], c["defects"]),
                "located_per_defect": fraction(c[found], c["defects"]),
                "located_per_alert": fraction(c[found], c[hit]),
                "mask_f1": fraction(2 * tp, 2 * tp + c[tag + "_fp"] + c[tag + "_fn"]),
                "distance_px_on_alerts_median_p95": np.percentile(errors, [50, 95]).tolist()
                if errors
                else None,
            }
        return out
