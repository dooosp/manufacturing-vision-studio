"""Paired thread study. The previous decision stays available for every input."""

from __future__ import annotations

from collections import Counter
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
from .relief import NAMES
from .relief_detector import ReliefDetector
from .relief_development import develop
from .scratch_study import _gate
from .screw_study import _by_kind
from .thread_audit import THREADS, PointAudit
from .thread_features import CYCLE, STEP


def _pair(runs: tuple[Run, Run]) -> dict[str, Any]:
    old, new = runs
    return {
        "v2.5": old.summary(),
        "v2.6": new.summary(),
        "paired": {str(cost): compare_rows(old.rows, new.rows, cost) for cost, _ in COSTS},
    }


def study(adapter: MVTecADAdapter, categories: list[str], phase: str) -> dict[str, Any]:
    if not (
        (phase == "development" and categories == [SCREW])
        or (phase == "regression" and sorted(categories) == sorted(PROFILES))
    ):
        raise UnsafeInputError(
            "Develop on screw only. Regression requires all profiles.", code="SCHEMA_INVALID"
        )
    cfg = V21.config
    settings = {
        "protocol": "thread-relief-2.6.0",
        "baseline": "thread-phase-2.5.3",
        "geometry": asdict(cfg),
        "features": list(NAMES),
        "period_px": CYCLE,
        "step": STEP,
        "position_guard_px": CYCLE / 2,
        "min_relative_support": 0.5,
        "position_scope": "Post hoc half-pitch guard and adjacent turn evidence.",
        "primary": "Preserve previous alerts and estimate incremental risk on normal controls.",
    }
    report: dict[str, Any] = {
        "mode": phase,
        "license": MVTEC_LICENSE_ID,
        "experiment": settings,
        "config_sha256": canonical_json_hash(settings),
        "opencv": cv.__version__,
        "numpy": np.__version__,
        "opencv_threads": cv.getNumThreads(),
        "scope": "Reused diagnostic benchmark. No independent generalization claim.",
        "notes": [
            "Primary cost key 10. Location requires an alert and a single point in truth.",
            "Compare actual v2.5 points. Count lost positions separately.",
            "Image masks and single-point localization are evaluated separately.",
            "Non-screw decisions are shared. Latency excludes decoding, training and audit.",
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
            model = ReliefDetector.fit(adapter, split, cfg)
            entry["lighting"] = asdict(model.base.base.light)
            if phase == "development":
                entry["development"] = develop(adapter, model, split)
                continue
            cuts, limits, meta = model.calibrate(adapter, split)
            entry["calibration"] = {
                "thresholds": {str(k): v for k, v in cuts.items()},
                "scratch": asdict(limits.previous.legacy.legacy),
                "thread": meta["previous"],
                "relief": meta["relief"],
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
        sources: Counter[str] = Counter()
        audit: dict[str, PointAudit] = {}
        for sample in test.samples:
            image = _image(adapter, sample)
            result = None
            if model is not None and limits is not None:
                result = model.infer(image, limits)
                old, new = result.previous.after, result.after
                sources[result.source] += 1
            else:
                old = new = timed(shared_model, image, CANDIDATE)
            truth = _truth(adapter, sample, image.shape)
            kind = sample.defect_type
            p, q = old.prediction, new.prediction
            common = p.valid & q.valid if p is not None and q is not None else None
            for run, out in zip(runs, (old, new), strict=True):
                run.add(out.prediction, truth, kind, out.ms, out.attempt, cuts, common)
            if result is None or limits is None or kind == "good":
                continue
            old_point = result.previous.point
            labels = [kind, "thread_all" if kind in THREADS else "other_defects"]
            if kind in THREADS:
                if old_point is None:
                    labels.append("previous_misses")
                elif truth[old_point]:
                    labels.append("previous_correct")
                else:
                    labels.extend(["previous_wrong", "wrong_" + result.previous.source])
            for label in labels:
                audit.setdefault(label, PointAudit()).compare(old_point, result.point, p, q, truth)
        entry.update(_pair(runs))
        entry["by_kind"] = _by_kind(runs)
        if category == SCREW:
            entry["locations"] = {k: v.summary(("v2.5", "v2.6")) for k, v in audit.items()}
            entry["sources"] = dict(sources)
            entry["primary_gate"] = _gate(runs)
            c = audit["thread_all"].counts
            entry["thread_improved"] = (
                c["alerts"] > c["old_alerts"] and c["located"] > c["old_located"]
            )
        for total, run in zip(pooled, runs, strict=True):
            total.merge(run)
    if phase == "regression":
        report["pooled"] = _pair(pooled)
        report["primary_gate"] = _gate(pooled)
    return report
