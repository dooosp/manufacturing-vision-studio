"""Reproduce the v2.5 failure groups and a finer sweep near the focus boundary."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from manufacturing_vision_studio import MVTecADAdapter
from manufacturing_vision_studio.adapters import MVTEC_LICENSE_ID, MVTecSample
from manufacturing_vision_studio.errors import MVSError
from manufacturing_vision_studio.experimental.protocol import partition
from manufacturing_vision_studio.experimental.registry import V21
from manufacturing_vision_studio.experimental.relief_detector import Pair, ReliefDetector
from manufacturing_vision_studio.experimental.thread_audit import THREADS, distance, located
from manufacturing_vision_studio.experimental.thread_detector import maximum
from manufacturing_vision_studio.experimental.thread_features import CYCLE
from manufacturing_vision_studio.mvtec_eval import _image, _truth

MODES = (
    "original",
    "0.35",
    "0.45",
    "0.55",
    "0.65",
    "defocus_0.8",
    "defocus_1.6",
    "low_focus",
    "motion_3",
    "motion_5",
)


def perturb(image: np.ndarray, mode: str) -> np.ndarray:
    if mode not in MODES:
        raise ValueError("Invalid focus mode")
    if mode == "original":
        return image
    if mode.startswith("motion_"):
        return np.asarray(cv.blur(image, (int(mode.split("_")[1]), 1)))
    sigma = 1.6 if mode == "low_focus" else float(mode.removeprefix("defocus_"))
    output = cv.GaussianBlur(image, (11, 11), sigma)
    if mode == "low_focus":
        return np.asarray(np.clip(output * 0.9, 0, 255), dtype=np.uint8)
    return np.asarray(output)


def error_group(
    model: ReliefDetector, image: np.ndarray, pair: Pair, truth: np.ndarray
) -> dict[str, Any] | None:
    row = pair.previous
    if located(row.point, truth):
        return None
    pred = row.after.prediction
    if pred is None or row.thread_score is None:
        raise ValueError("No v2.5 decision for the original")
    view, _ = model.measure(image)
    signal = model.base.bank.signals(view.image)["area"].original(view)
    return {
        "group": "miss" if row.point is None else "wrong",
        "score": round(row.thread_score, 3),
        "distance": round(distance(row.point, truth), 2) if row.point is not None else None,
        "source": row.source,
        "peak": located(maximum(signal), truth),
        "overlap": int((truth & pred.mask).sum()),
        "pixels": int(truth.sum()),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    scores = [r["score"] for r in rows]
    result: dict[str, Any] = {
        "count": len(rows),
        "mask_touch": sum(r["overlap"] > 0 for r in rows),
        "pixel_recall": sum(r["overlap"] for r in rows) / sum(r["pixels"] for r in rows),
        "raw_peak_on_target": sum(r["peak"] for r in rows),
        "score_range": [min(scores), max(scores)],
    }
    if rows[0]["group"] == "wrong":
        errors = [r["distance"] for r in rows]
        result.update(
            {
                "retained": sum(r["source"] == "retained" for r in rows),
                "v25_added": sum(r["source"] == "added" for r in rows),
                "distance_0_6px": sum(d <= 6 for d in errors),
                "distance_6_33px": sum(6 < d <= CYCLE / 2 for d in errors),
                "distance_over_33px": sum(d > CYCLE / 2 for d in errors),
                "distance_px_min_max": [min(errors), max(errors)],
            }
        )
    return result


def study(adapter: MVTecADAdapter) -> dict[str, Any]:
    split = partition(adapter.scan("screw", split="train", max_samples=10000))
    model = ReliefDetector.fit(adapter, split, V21.config)
    _, limits, _ = model.calibrate(adapter, split)
    test = adapter.scan("screw", split="test", max_samples=10000)
    split.check_test(test)
    if not test.samples or len({s.pixel_sha256 for s in test.samples}) != len(test.samples):
        raise ValueError("Expected distinct test images")

    def probe(sample: MVTecSample) -> tuple[dict[str, Any], dict[str, Any] | None]:
        original = _image(adapter, sample)
        trace = {}
        error = None
        truth = None
        for mode in MODES:
            image = perturb(original, mode)
            pair = model.infer(image, limits)
            old = pair.previous
            if truth is None:
                truth = _truth(adapter, sample, image.shape)
            kind = sample.defect_type
            if mode == "original" and kind in THREADS:
                error = error_group(model, image, pair, truth)
                if error is not None:
                    error["part"] = kind
            sharp = float(cv.Laplacian(cv.cvtColor(image, cv.COLOR_RGB2GRAY), cv.CV_32F).std())
            if (old.after.prediction is None) != (pair.after.prediction is None):
                raise ValueError("Review set changed")
            trace[mode] = (
                sharp,
                pair.after.attempt.failure,
                kind != "good",
                kind in THREADS,
                old.point is not None,
                pair.point is not None,
                located(old.point, truth),
                located(pair.point, truth),
            )
        return trace, error

    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(probe, test.samples))
    errors = [r for _, r in runs if r is not None]
    diagnosis = {
        group: {
            part: summarize(
                [r for r in errors if r["group"] == group and (part == "all" or r["part"] == part)]
            )
            for part in (*THREADS, "all")
        }
        for group in ("miss", "wrong")
    }
    focus: dict[str, Any] = {}
    for mode in MODES:
        rows = [x[mode] for x, _ in runs]
        focus[mode] = {
            "focus_p0_p50_p100": np.percentile([r[0] for r in rows], [0, 50, 100]).tolist(),
            "held": dict(Counter(r[1] for r in rows if r[1])),
            "automatic": sum(r[1] is None for r in rows),
        }
        for i, version in enumerate(("v2.5", "v2.6")):
            focus[mode][version] = {
                "tp": sum(1 for r in rows if r[2] and r[4 + i]),
                "fp": sum(1 for r in rows if not r[2] and r[4 + i]),
                "alerts": sum(1 for r in rows if r[3] and r[4 + i]),
                "located": sum(1 for r in rows if r[3] and r[6 + i]),
            }
    return {
        "license": MVTEC_LICENSE_ID,
        "test_sha256": test.dataset_sha256,
        "diagnosis": diagnosis,
        "focus": focus,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--acknowledge-noncommercial-license", action="store_true", required=True)
    args = parser.parse_args()
    if args.root.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Use data outside the repository")
    try:
        adapter = MVTecADAdapter(
            args.root, noncommercial_license_acknowledged=args.acknowledge_noncommercial_license
        )
        print(json.dumps(study(adapter), indent=2, allow_nan=False))
    except (OSError, ValueError, MVSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
