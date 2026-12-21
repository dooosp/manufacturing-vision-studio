"""Reproducible local experiment, intentionally separate from the evidence API."""

from __future__ import annotations

from typing import Any

import cv2 as cv
import numpy as np

from ..adapters import MVTEC_LICENSE_ID, MVTecADAdapter
from ..canonical import canonical_json_hash
from ..errors import UnsafeInputError
from ..model import AlignedPhotometricAnomalyModel
from ..mvtec_eval import _image, _truth
from ..pipelines import configuration
from .detector import Detector
from .development import development, timed
from .geometry import PROFILES
from .metrics import COSTS, Row, Run, Thresholds, compare_rows, diagnostics, operating, thresholds
from .protocol import Partitions, Samples, enroll, partition
from .registry import V21

BASELINE = "v2_single"
CANDIDATE = "pose_multiple"


def calibrate(
    adapter: MVTecADAdapter, model: Detector, arm: str, samples: Samples, minimum: int
) -> tuple[Thresholds, dict[str, Any]]:
    scores = []
    attempts = []
    for sample in samples:
        result = timed(model, _image(adapter, sample), arm)
        attempts.append(result.attempt)
        if result.prediction is not None:
            scores.append(result.prediction.score)
    cutoffs = thresholds(scores, minimum)
    return cutoffs, {
        "requested": len(samples),
        "scored": len(scores),
        "required": minimum,
        "thresholds": {str(k): v for k, v in cutoffs.items()},
        "diagnostics": diagnostics(attempts),
    }


def _pair(runs: dict[str, Run]) -> dict[str, Any]:
    before, after = runs[BASELINE], runs[CANDIDATE]
    return {
        "v2": before.summary(),
        "v2.1": after.summary(),
        "paired": {str(k): compare_rows(before.rows, after.rows, k) for k, _ in COSTS},
    }


def _regression(
    adapter: MVTecADAdapter, model: Detector, split: Partitions, totals: dict[str, Run]
) -> dict[str, Any]:
    # Recover the original B5 calibration exactly, including its 20-item cap.
    all_good = split.reference + split.development + split.calibration
    if model.refs[0].key != all_good[0].pixel_sha256:
        raise UnsafeInputError("First v2 reference unavailable", code="EVIDENCE_INCOMPLETE")
    old, old_stats = calibrate(adapter, model, BASELINE, all_good[1:21], 1)
    new, new_stats = calibrate(
        adapter, model, CANDIDATE, split.calibration, model.cfg.min_calibration
    )
    # Measure the selected model on development normals using the now fixed
    # calibration. This is a diagnostic only. No further selection is made.
    dev = []
    for sample in split.development:
        out = timed(model, _image(adapter, sample), CANDIDATE)
        score = None if out.prediction is None else out.prediction.score
        dev.append(Row("good", score, out.ms, out.attempt, new))
    test = adapter.scan(model.profile, split="test", max_samples=10000)
    split.check_test(test)
    runs = {k: Run() for k in totals}
    cutoffs = {BASELINE: old, CANDIDATE: new}
    for sample in test.samples:
        image = _image(adapter, sample)
        predictions = {k: timed(model, image, k) for k in runs}
        # Neither labels nor benchmark masks are inputs to candidate selection.
        truth = _truth(adapter, sample, image.shape)
        before, after = predictions[BASELINE].prediction, predictions[CANDIDATE].prediction
        shared = before.valid & after.valid if before is not None and after is not None else None
        for k, result in predictions.items():
            runs[k].add(
                result.prediction,
                truth,
                sample.defect_type,
                result.ms,
                result.attempt,
                cutoffs[k],
                shared,
            )
    for key, run in runs.items():
        totals[key].merge(run)
    return {
        "test_sha256": test.dataset_sha256,
        "requested": len(test.samples),
        "calibration": {"v2": old_stats, "v2.1": new_stats},
        "development_at_frozen_thresholds": {str(k): operating(dev, k) for k, _ in COSTS},
        "operating_point_sha256": canonical_json_hash(
            {
                "binding": model.binding(),
                "calibration_set": split.summary()["calibration"],
                "thresholds": new_stats["thresholds"],
            }
        ),
        **_pair(runs),
    }


def experiment(adapter: MVTecADAdapter, categories: list[str], phase: str) -> dict[str, Any]:
    if (
        not categories
        or len(set(categories)) != len(categories)
        or not set(categories) <= set(PROFILES)
        or phase not in ("development", "regression")
    ):
        raise UnsafeInputError("Invalid experiment request", code="SCHEMA_INVALID")
    cfg = V21.config
    entries = []
    totals = {BASELINE: Run(), CANDIDATE: Run()}
    for category in categories:
        train = adapter.scan(category, split="train", max_samples=10000)
        split = partition(train)
        model, rejected = enroll(adapter, split.reference, cfg)
        entry: dict[str, Any] = {
            "category": category,
            "train_sha256": train.dataset_sha256,
            "train_samples": train.sample_count,
            "splits": split.summary(),
            "fit_rejections": rejected,
            "binding": model.binding(),
        }
        if phase == "development":
            entry["arms"] = development(adapter, model, split.development)
        else:
            entry.update(_regression(adapter, model, split, totals))
        entries.append(entry)
    output: dict[str, Any] = {
        "mode": phase,
        "license": MVTEC_LICENSE_ID,
        "scope": "Local experiment only. No independent generalization or field claim.",
        "numpy": np.__version__,
        "opencv": cv.__version__,
        "opencv_threads": cv.getNumThreads(),
        "baseline": configuration(AlignedPhotometricAnomalyModel()),
        "candidate": V21.describe(),
        "protocol": {
            "partition": "Unique training pixels sorted by file SHA-256. Cuts at "
            "floor(0.4N), floor(0.7N).",
            "selection": "Six diverse normal references. Top three by geometry. No "
            "anomaly-based reranking.",
            "development": "Two-fold provisional q95 only. First twelve per category "
            "get extra paired controls.",
            "regression": "Previously seen test set. Baseline first 20 normals after "
            "reference. Candidate uses final partition.",
            "decision": "Scores above normal q95 or q90 flag anomalies (10x or 100x). "
            "Missing threshold routes all to review.",
            "cost": "Automatic errors only. Review labor is excluded.",
            "pixels": "Common scores use common image decisions before calibration "
            "and shared valid pixels.",
            "latency": "Prediction only, including abstentions. Excludes decoding, "
            "fitting and evaluation.",
            "missing": "Null for undefined denominators or too few calibration decisions.",
        },
        "categories": entries,
    }
    if phase == "regression":
        output["pooled"] = _pair(totals)
    return output
