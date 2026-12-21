"""Locked screw experiment with paired decisions and unchanged non-screw profiles."""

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
from .metrics import COSTS, Run, compare_rows, fraction, thresholds
from .protocol import enroll, partition
from .registry import V21
from .screw_detector import ScrewDetector
from .screw_development import develop
from .screw_frame import REGIONS

# Selected only on grouped training controls, before final calibration.
SELECTED = "local_tail"


def _summary(pair: tuple[Run, Run]) -> dict[str, Any]:
    old, new = pair
    return {
        "v2.1": old.summary(),
        "v2.2": new.summary(),
        "paired": {str(cost): compare_rows(old.rows, new.rows, cost) for cost, _ in COSTS},
    }


def _by_kind(pair: tuple[Run, Run]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for cost, _ in COSTS:
        table = {}
        for kind in sorted({x.kind for x in pair[0].rows}):
            counts = Counter(
                (a.outcome(cost), b.outcome(cost))
                for a, b in zip(pair[0].rows, pair[1].rows, strict=True)
                if a.kind == kind
            )
            n = sum(counts.values())
            hit = "fp" if kind == "good" else "tp"
            before = sum(v for (a, _), v in counts.items() if a == hit)
            after = sum(v for (_, b), v in counts.items() if b == hit)
            table[kind] = {
                "requested": n,
                "old_alerts": before,
                "alerts": after,
                "review": sum(v for (_, b), v in counts.items() if b.startswith("review")),
                "alert_rate": fraction(after, n),
                "lost_true_positives": counts["tp", "fn"],
                "prior_detections_deferred": counts["tp", "review_defect"],
            }
        output[str(cost)] = table
    return output


def study(adapter: MVTecADAdapter, categories: list[str], phase: str) -> dict[str, Any]:
    if (
        phase not in ("development", "regression")
        or (phase == "development" and categories != [SCREW])
        or (
            phase == "regression"
            and (len(categories) != len(PROFILES) or set(categories) != set(PROFILES))
        )
    ):
        raise UnsafeInputError(
            "Develop on screw only. Regression requires metal_nut, screw and grid.",
            code="SCHEMA_INVALID",
        )
    cfg = V21.config
    settings = {
        "profile": SCREW,
        "arm": SELECTED if phase == "regression" else "cross_validation",
        "geometry": asdict(cfg),
        "protocol": "screw-regions-2.2.0",
    }
    report: dict[str, Any] = {
        "mode": phase,
        "license": MVTEC_LICENSE_ID,
        "scope": "Local regression on previously seen data. No independent generalization claim.",
        "baseline": V21.describe(),
        "experiment": settings,
        "config_sha256": canonical_json_hash(settings),
        "opencv": cv.__version__,
        "numpy": np.__version__,
        "opencv_threads": cv.getNumThreads(),
        "protocol": {
            "controls": "Four source-grouped folds. Normal q95 for development only.",
            "costs": "FN costs 10 or 100, FP costs 1. Manual review cost excluded.",
            "time": "Prediction only. Includes abstentions, excludes training and decoding.",
            "comparison": "Common scores share pixel support. Null represents an undefined metric.",
            "non_screw": "Unchanged v2.1. One prediction is shared between both arms.",
        },
        "categories": [],
    }
    pooled = Run(), Run()
    for category in categories:
        train = adapter.scan(category, split="train", max_samples=10000)
        split = partition(train)
        original, rejected = enroll(adapter, split.reference, cfg)
        entry: dict[str, Any] = {
            "category": category,
            "train_sha256": train.dataset_sha256,
            "splits": split.summary(),
            "binding": original.binding(),
            "rejected_references": rejected,
        }
        report["categories"].append(entry)
        new = ScrewDetector.fit(adapter, split.reference, cfg) if category == SCREW else None
        if phase == "development":
            if new is None:
                raise ValueError("Expected a screw model")
            entry["development"] = develop(adapter, original, new, split.development)
            continue
        old_t, old_meta = calibrate(
            adapter, original, CANDIDATE, split.calibration, cfg.min_calibration
        )
        new_t, new_meta = old_t, old_meta
        if new is not None:
            values = []
            for sample in split.calibration:
                outcome, _ = new.infer(
                    _image(adapter, sample), component=SELECTED == "local_components"
                )
                if outcome.prediction is not None:
                    values.append(outcome.prediction.score)
            new_t = thresholds(values, cfg.min_calibration)
            new_meta = {
                "requested": len(split.calibration),
                "scored": len(values),
                "required": cfg.min_calibration,
                "thresholds": {str(k): v for k, v in new_t.items()},
            }
        entry["calibration"] = {"v2.1": old_meta, "v2.2": new_meta}
        entry["operating_point_sha256"] = canonical_json_hash(
            {
                "config": report["config_sha256"],
                "splits": entry["splits"],
                "thresholds": new_meta["thresholds"],
            }
        )
        test = adapter.scan(category, split="test", max_samples=10000)
        split.check_test(test)
        entry["test_sha256"] = test.dataset_sha256
        entry["requested"] = len(test.samples)
        runs = Run(), Run()
        area: Counter[str] = Counter()
        for sample in test.samples:
            image = _image(adapter, sample)
            before = timed(original, image, CANDIDATE)
            after, view = (
                (before, None)
                if new is None
                else new.infer(image, component=SELECTED == "local_components")
            )
            # Labels and masks are consumed only after scoring both models.
            truth = _truth(adapter, sample, image.shape)
            first, last = before.prediction, after.prediction
            shared = None if first is None or last is None else first.valid & last.valid
            for run, result, t in zip(runs, (before, after), (old_t, new_t), strict=True):
                run.add(
                    result.prediction,
                    truth,
                    sample.defect_type,
                    result.ms,
                    result.attempt,
                    t,
                    shared,
                )
            if view is not None and last is not None:
                parts = view.restore(view.regions, labels=True)
                inside = view.restore(view.interior.astype(np.uint8), labels=True) > 0
                for idx, name in enumerate(REGIONS, 1):
                    for label, mask in (("interior", inside), ("edge", ~inside)):
                        valid = (parts == idx) & mask & last.valid
                        prefix = name + "_" + label
                        area[prefix + "_pixels"] += int(valid.sum())
                        area[prefix + "_truth"] += int((valid & truth).sum())
                        area[prefix + "_hits"] += int((valid & truth & last.mask).sum())
        entry.update(_summary(runs))
        entry["by_kind"] = _by_kind(runs)
        entry["region_pixels"] = dict(area)
        for all_rows, run in zip(pooled, runs, strict=True):
            all_rows.merge(run)
    if phase == "regression":
        report["pooled"] = _summary(pooled)
    return report
