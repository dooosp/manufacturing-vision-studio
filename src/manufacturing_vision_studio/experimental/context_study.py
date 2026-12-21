"""Paired offline study of v2.3 and v2.4, with labels used after prediction only."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2 as cv
import numpy as np

from ..adapters import MVTEC_LICENSE_ID, MVTecADAdapter
from ..canonical import canonical_json_hash
from ..errors import UnsafeInputError
from ..mvtec_eval import Prediction, _image, _truth
from .benchmark import CANDIDATE, calibrate
from .context_detector import SELECTED, ContextDetector, Result
from .context_development import LIGHTS, develop
from .development import timed
from .geometry import PROFILES, SCREW
from .metrics import COSTS, Run, compare_rows
from .protocol import enroll, partition
from .regional_context import NAMES
from .registry import V21
from .scratch_features import ScratchEvidence
from .scratch_study import _gate
from .screw_features import pitch
from .screw_frame import ScrewFrame
from .screw_study import _by_kind


@dataclass
class MissAudit:
    counts: Counter[str] = field(default_factory=Counter)
    ratios: list[float] = field(default_factory=list)

    def add(
        self,
        p: Prediction,
        view: ScrewFrame,
        scratch: ScratchEvidence,
        surface: bool,
        current: Result,
        truth: np.ndarray,
        cut: float,
    ) -> None:
        """Explain the baseline miss in native coordinates before auditing its recovery."""
        c = self.counts
        c["missed"] += 1
        c["truth_pixels"] += int(truth.sum())
        c["supported_pixels"] += int((truth & p.valid).sum())
        c["old_mask_touches"] += int((truth & p.mask).any())
        self.ratios.append(p.score / cut)
        align = cv.warpAffine(
            truth.astype(np.uint8), view.transform, view.image.shape[::-1], flags=cv.INTER_NEAREST
        )
        if surface:
            c["old_peak_in_truth"] += int(align[scratch.peak])
        else:
            c["old_peak_in_truth"] += int(
                truth[np.unravel_index(p.residual.argmax(), p.residual.shape)]
            )
        cols = np.nonzero(align)[1]
        lag = pitch(view.image)
        active = (cols >= view.boundaries[1] + lag) & (cols <= view.boundaries[2] - lag)
        c["no_period_support"] += int(not active.any())
        c["under_half_period_support"] += int(2 * int(active.sum()) < len(cols))
        q = current.outcome.prediction
        if q is None:
            c["review"] += 1
        elif q.score > cut:
            c["recovered"] += 1
            c["mask_touches"] += int((truth & q.mask).any())
            if current.base_score is not None and current.base_score > cut:
                c["corrected_base_alert"] += 1
            if current.peak is not None and max(current.ratios) > 1:
                c["context_alert"] += 1
                c["context_peak_in_truth"] += int(truth[current.peak])

    def summary(self) -> dict[str, Any]:
        return {
            "counts": dict(self.counts),
            "score_fraction_of_cutoff": np.percentile(self.ratios, [0, 50, 100]).tolist()
            if self.ratios
            else None,
        }


def _pair(runs: tuple[Run, Run]) -> dict[str, Any]:
    a, b = runs
    return {
        "v2.3": a.summary(),
        "v2.4": b.summary(),
        "paired": {str(cost): compare_rows(a.rows, b.rows, cost) for cost, _ in COSTS},
    }


def study(adapter: MVTecADAdapter, categories: list[str], phase: str) -> dict[str, Any]:
    if not (
        (phase == "development" and categories == [SCREW])
        or (phase == "regression" and sorted(categories) == sorted(PROFILES))
    ):
        raise UnsafeInputError(
            "Develop on screw only. Regression requires three profiles.", code="SCHEMA_INVALID"
        )
    cfg = V21.config
    settings = {
        "protocol": "screw-context-2.4.1",
        "baseline": "screw-scratch-2.3.0",
        "glare": "Post hoc prefilter above 3.5% of target. Frozen 2.4.0 calibration.",
        "geometry": asdict(cfg),
        "arm": SELECTED,
        "regions": list(NAMES),
        "lighting_controls": list(LIGHTS),
        "control": "per-region normal maxima",
        "primary": "legacy q95 or additional region above its own ceiling",
    }
    report: dict[str, Any] = {
        "mode": phase,
        "license": MVTEC_LICENSE_ID,
        "experiment": settings,
        "config_sha256": canonical_json_hash(settings),
        "opencv": cv.__version__,
        "numpy": np.__version__,
        "opencv_threads": cv.getNumThreads(),
        "scope": "Repeated diagnostic benchmark after v2.3 error analysis. No independent test.",
        "notes": [
            "10 is primary. 100 uses legacy q90 on fused scores for sensitivity only.",
            "Scored support can expand at the tip. See common_scored for like-for-like pixels.",
            "Prediction timing excludes training, decoding, masks and post-prediction audit.",
            "Non-screw predictions are shared. Manual review has no assigned cost.",
        ],
        "categories": [],
    }
    pooled = Run(), Run()
    for category in categories:
        train = adapter.scan(category, split="train", max_samples=10000)
        split = partition(train)
        entry: dict[str, Any] = {
            "category": category,
            "train_sha256": train.dataset_sha256,
            "splits": split.summary(),
        }
        report["categories"].append(entry)
        model = None
        limits = None
        if category == SCREW:
            model = ContextDetector.fit(adapter, split, cfg)
            entry["lighting"] = asdict(model.light)
            if phase == "development":
                entry["development"] = develop(
                    adapter, model.bank, model.light, split.development, cfg
                )
                continue
            cuts, limits, meta = model.calibrate(adapter, split)
            entry["calibration"] = {
                "thresholds": {str(k): v for k, v in cuts.items()},
                "scratch": asdict(limits.legacy),
                "context": meta,
            }
        else:
            shared_model, entry["rejected_references"] = enroll(adapter, split.reference, cfg)
            cuts, entry["calibration"] = calibrate(
                adapter, shared_model, CANDIDATE, split.calibration, cfg.min_calibration
            )
            entry["binding"] = shared_model.binding()
        entry["operating_point_sha256"] = canonical_json_hash(
            {
                "config": report["config_sha256"],
                "split": entry["splits"],
                "lighting": entry.get("lighting"),
                "calibration": entry["calibration"],
            }
        )
        test = adapter.scan(category, split="test", max_samples=10000)
        split.check_test(test)
        if not test.samples or len({s.pixel_sha256 for s in test.samples}) != len(test.samples):
            raise UnsafeInputError("Empty or duplicate test data", code="SCHEMA_INVALID")
        entry["test_sha256"] = test.dataset_sha256
        entry["requested"] = len(test.samples)
        runs = Run(), Run()
        changes: Counter[str] = Counter()
        audit: dict[str, MissAudit] = {}
        for sample in test.samples:
            image = _image(adapter, sample)
            result = None
            if model is not None and limits is not None:
                _, old, view, ev = model.legacy.infer(image, limits.legacy)
                result = model.infer(image, limits)
                changes[result.correction] += 1
                new = result.outcome
            else:
                old = new = timed(shared_model, image, CANDIDATE)
            truth = _truth(adapter, sample, image.shape)
            kind = sample.defect_type
            p, q = old.prediction, new.prediction
            common = p.valid & q.valid if p is not None and q is not None else None
            for run, out in zip(runs, (old, new), strict=True):
                run.add(out.prediction, truth, kind, out.ms, out.attempt, cuts, common)
            if (
                result is not None
                and limits is not None
                and view is not None
                and ev is not None
                and p is not None
                and kind != "good"
                and p.score <= limits.legacy.primary
            ):
                audit.setdefault(kind, MissAudit()).add(
                    p,
                    view,
                    ev,
                    kind in ("scratch_head", "scratch_neck"),
                    result,
                    truth,
                    limits.legacy.primary,
                )
        entry.update(_pair(runs))
        entry["by_kind"] = _by_kind(runs)
        if category == SCREW:
            entry["audit"] = {k: v.summary() for k, v in audit.items()}
            entry["corrections"] = dict(changes)
            entry["primary_gate"] = _gate(runs)
        for total, run in zip(pooled, runs, strict=True):
            total.merge(run)
    if phase == "regression":
        report["pooled"] = _pair(pooled)
        report["primary_gate"] = _gate(pooled)
    return report
