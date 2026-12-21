"""Paired offline v2.2/v2.3 study on the same requests, including abstentions."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import cv2 as cv
import numpy as np

from ..adapters import MVTEC_LICENSE_ID, MVTecADAdapter
from ..canonical import canonical_json_hash
from ..errors import UnsafeInputError
from ..mvtec_eval import _image, _truth
from .benchmark import CANDIDATE, calibrate
from .development import timed
from .geometry import PROFILES, SCREW
from .metrics import COSTS, Run, compare_rows
from .protocol import enroll, partition
from .registry import V21
from .scratch_audit import KINDS, ScratchAudit
from .scratch_detector import SELECTED, ScratchDetector
from .scratch_development import develop
from .scratch_features import PATCH, STEP
from .screw_detector import ScrewDetector
from .screw_study import _by_kind


def _pair(runs: tuple[Run, Run]) -> dict[str, Any]:
    old, new = runs
    return {
        "v2.2": old.summary(),
        "v2.3": new.summary(),
        "paired": {str(cost): compare_rows(old.rows, new.rows, cost) for cost, _ in COSTS},
    }


def _gate(runs: tuple[Run, Run]) -> dict[str, Any]:
    before, after = runs
    paired = compare_rows(before.rows, after.rows, 10)
    tp = paired["retained"]["tp"]
    old_tp = paired["retained_baseline"]["tp"]
    conditions = {
        "same_reviews": not paired["new"]["requested"] and not paired["deferred"]["requested"],
        "no_new_false_alarms": not paired["transitions"].get("tn_to_fp"),
        "no_lost_detections": not paired["transitions"].get("tp_to_fn"),
        "more_detections": tp > old_tp,
    }
    return {"criteria": conditions, "met": all(conditions.values())}


def study(adapter: MVTecADAdapter, categories: list[str], phase: str) -> dict[str, Any]:
    if not (
        (phase == "development" and categories == [SCREW])
        or (phase == "regression" and sorted(categories) == sorted(PROFILES))
    ):
        raise UnsafeInputError(
            "Develop on screw only. Regression requires all three categories.",
            code="SCHEMA_INVALID",
        )
    cfg = V21.config
    settings = {
        "protocol": "screw-scratch-2.3.0",
        "baseline": "screw-regions-2.2.0/local_tail",
        "geometry": asdict(cfg),
        "patch": PATCH,
        "stride": STEP,
        "arm": SELECTED,
        "control": "maximum of clean development, nuisance and calibration scores",
        "primary": "max(v2.2, v2.2_q95 * scratch_score / control_max) > v2.2_q95",
    }
    report: dict[str, Any] = {
        "mode": phase,
        "license": MVTEC_LICENSE_ID,
        "experiment": settings,
        "config_sha256": canonical_json_hash(settings),
        "opencv": cv.__version__,
        "numpy": np.__version__,
        "opencv_threads": cv.getNumThreads(),
        "scope": "Repeated diagnostic benchmark. No generalization claim.",
        "notes": [
            "10 is primary. 100 uses legacy q90 on fused scores for sensitivity only.",
            "Non-screw predictions are shared. Manual review is excluded from costs.",
            "Timing includes abstentions. It excludes training, decoding and audit.",
            "Null means undefined. Localization tests the peak center against the mask.",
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
        detector = None
        limits = None
        if category == SCREW:
            base = ScrewDetector.fit(adapter, split.reference, cfg)
            detector = ScratchDetector.fit(adapter, split, base)
            if phase == "development":
                entry["development"] = develop(adapter, detector.texture, split.development, cfg)
                continue
            cuts, limits = detector.calibrate(adapter, split)
            entry["calibration"] = {
                "requested": len(split.calibration),
                "scored": len(split.calibration),
                "thresholds": {str(k): v for k, v in cuts.items()},
                "scratch": asdict(limits),
                "ceiling": limits.ceiling,
            }
        else:
            shared_model, rejected = enroll(adapter, split.reference, cfg)
            cuts, entry["calibration"] = calibrate(
                adapter, shared_model, CANDIDATE, split.calibration, cfg.min_calibration
            )
            entry["binding"] = shared_model.binding()
            entry["rejected_references"] = rejected
        entry["operating_point_sha256"] = canonical_json_hash(
            {
                "config": report["config_sha256"],
                "split": entry["splits"],
                "calibration": entry["calibration"],
            }
        )
        test = adapter.scan(category, split="test", max_samples=10000)
        split.check_test(test)
        if len({s.pixel_sha256 for s in test.samples}) != len(test.samples) or not test.samples:
            raise UnsafeInputError("Empty or duplicate test data", code="SCHEMA_INVALID")
        entry["test_sha256"] = test.dataset_sha256
        entry["requested"] = len(test.samples)
        runs = Run(), Run()
        audit = {k: ScratchAudit() for k in KINDS}
        for sample in test.samples:
            image = _image(adapter, sample)
            if detector is not None and limits is not None:
                old, new, view, evidence = detector.infer(image, limits)
            else:
                old = new = timed(shared_model, image, CANDIDATE)
                view = evidence = None
            truth = _truth(adapter, sample, image.shape)
            kind = sample.defect_type
            p, q = old.prediction, new.prediction
            shared = None if p is None or q is None else p.valid & q.valid
            for run, out in zip(runs, (old, new), strict=True):
                run.add(out.prediction, truth, kind, out.ms, out.attempt, cuts, shared)
            if limits is not None and kind in audit:
                audit[kind].add(p, q, view, evidence, limits, truth)
        entry.update(_pair(runs))
        entry["by_kind"] = _by_kind(runs)
        if category == SCREW:
            entry["audit"] = {k: v.summary() for k, v in audit.items()}
            entry["primary_gate"] = _gate(runs)
        for total, run in zip(pooled, runs, strict=True):
            total.merge(run)
    if phase == "regression":
        report["pooled"] = _pair(pooled)
        report["primary_gate"] = _gate(pooled)
    return report
