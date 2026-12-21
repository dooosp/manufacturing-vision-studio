"""Aggregate selective risk. Abstentions and calibration holds stay in the denominator."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from ..alignment import AlignmentTrace
from ..mvtec_eval import Prediction, Scores
from .detector import Attempt

Thresholds = dict[int, float | None]
COSTS = ((10, 0.95), (100, 0.90))


def fraction(n: int, d: int) -> float | None:
    return n / d if d else None


def thresholds(values: list[float], minimum: int) -> Thresholds:
    return {k: float(np.quantile(values, q)) if len(values) >= minimum else None for k, q in COSTS}


def describe_values(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "p05": float(np.percentile(values, 5)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
    }


def diagnostics(attempts: list[Attempt]) -> dict[str, Any]:
    traces = [a.trace for a in attempts]
    numeric = {}
    for f in fields(AlignmentTrace):
        if f.name in ("orb_seed", "ecc_converged", "rejection"):
            continue
        nums = [getattr(t, f.name) for t in traces if getattr(t, f.name) is not None]
        if nums:
            numeric[f.name] = describe_values(nums)
    for key in ("iou", "margin", "lattice_strength", "tried"):
        nums = [getattr(a, key) for a in attempts if getattr(a, key) is not None]
        if nums:
            numeric[key] = describe_values(nums)
    return {
        "requests": len(attempts),
        "rejections": dict(Counter(a.failure for a in attempts if a.failure)),
        "orb_attempts": sum(t.orb_seed is not None for t in traces),
        "orb_seeds": sum(t.orb_seed is True for t in traces),
        "ecc_attempts": sum(t.ecc_converged is not None for t in traces),
        "ecc_converged": sum(t.ecc_converged is True for t in traces),
        "measurements": numeric,
    }


@dataclass(frozen=True)
class Row:
    kind: str
    score: float | None
    latency_ms: float
    attempt: Attempt
    cutoffs: Thresholds

    @property
    def defect(self) -> bool:
        return self.kind != "good"

    def outcome(self, cost: int) -> str:
        threshold = self.cutoffs[cost]
        if self.score is None or threshold is None:
            return "review_defect" if self.defect else "review_good"
        if self.score > threshold:
            return "tp" if self.defect else "fp"
        return "fn" if self.defect else "tn"


def operating(rows: list[Row], cost: int) -> dict[str, Any]:
    count = Counter(x.outcome(cost) for x in rows)
    defects = sum(r.defect for r in rows)
    good = len(rows) - defects
    flagged = count["tp"] + count["fn"]
    normals = count["tn"] + count["fp"]
    reviewed = count["review_good"] + count["review_defect"]
    return {
        **{k: count[k] for k in ("tp", "fp", "tn", "fn", "review_defect", "review_good")},
        "requested": len(rows),
        "defects": defects,
        "normal": good,
        "automatic": flagged + normals,
        "automatic_rate": fraction(flagged + normals, len(rows)),
        "review": reviewed,
        "review_rate": fraction(reviewed, len(rows)),
        "defect_review_rate": fraction(count["review_defect"], defects),
        "miss_rate_among_automatic_defects": fraction(count["fn"], flagged),
        "false_positive_rate_among_automatic_normals": fraction(count["fp"], normals),
        "auto_false_alarms_per_normal": fraction(count["fp"], good),
        "auto_detections_per_defect": fraction(count["tp"], defects),
        "cost_per_request_excluding_review": fraction(cost * count["fn"] + count["fp"], len(rows)),
        "missed_by_type": dict(Counter(r.kind for r in rows if r.outcome(cost) == "fn")),
    }


def compare_rows(before: list[Row], after: list[Row], cost: int) -> dict[str, Any]:
    if len(before) != len(after) or any(
        a.kind != b.kind for a, b in zip(before, after, strict=True)
    ):
        raise ValueError("Inconsistent paired samples")
    groups: dict[str, list[Row]] = {"retained": [], "new": [], "deferred": [], "both_review": []}
    changes: Counter[str] = Counter()
    for a, b in zip(before, after, strict=True):
        was = a.outcome(cost)
        now = b.outcome(cost)
        changes[f"{was}_to_{now}"] += 1
        if was.startswith("review"):
            groups["both_review" if now.startswith("review") else "new"].append(b)
        else:
            groups["deferred" if now.startswith("review") else "retained"].append(b)
    return {
        "transitions": dict(changes),
        "retained_baseline": operating(
            [
                r
                for r, b in zip(before, after, strict=True)
                if not r.outcome(cost).startswith("review")
                and not b.outcome(cost).startswith("review")
            ],
            cost,
        ),
        **{name: operating(group, cost) for name, group in groups.items()},
    }


@dataclass
class Run:
    rows: list[Row] = field(default_factory=list)
    all_scored: Scores = field(default_factory=Scores)
    common: Scores = field(default_factory=Scores)
    missed_pixels: int = 0
    reviewed_pixels: int = 0

    def add(
        self,
        p: Prediction | None,
        truth: np.ndarray,
        kind: str,
        elapsed: float,
        attempt: Attempt,
        cutoffs: Thresholds,
        shared: np.ndarray | None = None,
    ) -> None:
        self.rows.append(Row(kind, p.score if p is not None else None, elapsed, attempt, cutoffs))
        if p is not None:
            self.all_scored.add(p, truth, kind, p.valid)
            self.missed_pixels += int((truth & ~p.mask).sum())
            if shared is not None:
                self.common.add(p, truth, kind, shared)
        else:
            self.reviewed_pixels += int(truth.sum())

    def merge(self, other: Run) -> None:
        self.rows.extend(other.rows)
        self.all_scored.merge(other.all_scored)
        self.common.merge(other.common)
        self.missed_pixels += other.missed_pixels
        self.reviewed_pixels += other.reviewed_pixels

    def summary(self) -> dict[str, Any]:
        scored = self.all_scored.summary()
        return {
            "score_rate": fraction(scored["images"], len(self.rows)),
            "scored": scored,
            "common_scored": self.common.summary(),
            "unscored_defect_pixels": self.reviewed_pixels,
            "defect_pixels_missed_including_outside_support": self.missed_pixels,
            "scored_but_uncalibrated": sum(
                r.score is not None and r.cutoffs[10] is None for r in self.rows
            ),
            "latency_ms": describe_values([r.latency_ms for r in self.rows]),
            "diagnostics": diagnostics([r.attempt for r in self.rows]),
            "operating": {str(k): operating(self.rows, k) for k, _ in COSTS},
        }
