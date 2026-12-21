"""Post-prediction diagnostics. No test label or mask is an inference input."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import cv2 as cv
import numpy as np

from ..mvtec_eval import Prediction
from .scratch_detector import Limits
from .scratch_features import ScratchEvidence
from .screw_frame import ScrewFrame

KINDS = ("scratch_head", "scratch_neck")


@dataclass
class ScratchAudit:
    counts: Counter[str] = field(default_factory=Counter)
    scores: list[float] = field(default_factory=list)

    def add(
        self,
        before: Prediction | None,
        after: Prediction | None,
        view: ScrewFrame | None,
        evidence: ScratchEvidence | None,
        limits: Limits,
        truth: np.ndarray,
    ) -> None:
        c = self.counts
        c["requests"] += 1
        c["truth_pixels"] += int(truth.sum())
        if before is None or view is None:
            c["baseline_review"] += 1
            return
        self.scores.append(before.score)
        c["truth_in_support"] += int((truth & before.valid).sum())
        c["mask_overlap_images"] += int((before.mask & truth).any())
        c["mask_overlap_pixels"] += int((before.mask & truth).sum())
        c["truth_peak_above_image_cut"] += int(before.residual[truth].max() > limits.primary)
        values = before.residual[before.valid]
        n = int(np.ceil(len(values) * 0.001))
        selected = np.argpartition(values, -n)[-n:]
        hits = int(truth[before.valid][selected].sum())
        c["tail_pixels"] += n
        c["tail_on_truth"] += hits
        c["tail_touches_truth"] += int(hits > 0)
        c["baseline_alerts"] += int(before.score > limits.primary)
        if after is None or evidence is None:
            c["candidate_review"] += 1
            return
        c["candidate_alerts"] += int(after.score > limits.primary)
        c["candidate_mask_overlap_pixels"] += int((after.mask & truth).sum())
        if evidence.score > limits.ceiling:
            marked = cv.warpAffine(
                truth.astype(np.uint8),
                view.transform,
                view.image.shape[::-1],
                flags=cv.INTER_NEAREST,
            )
            c["extra_branch_alerts"] += 1
            c["peak_in_truth"] += int(marked[evidence.peak])
            c["new_mask_on_truth"] += int((after.mask & ~before.mask & truth).any())

    def summary(self) -> dict[str, Any]:
        return {
            "counts": dict(self.counts),
            "baseline_score": None
            if not self.scores
            else {
                "min": min(self.scores),
                "median": float(np.median(self.scores)),
                "max": max(self.scores),
            },
        }
