"""Paired sensitivity checks on exactly the v2.4 probes, including the rotated annotations."""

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
from manufacturing_vision_studio.experimental.sensitivity import MODES, change
from manufacturing_vision_studio.experimental.thread_audit import THREADS, located
from manufacturing_vision_studio.experimental.thread_detector import ThreadDetector
from manufacturing_vision_studio.mvtec_eval import Prediction, _image, _truth


def annotation(mask: np.ndarray, mode: str) -> np.ndarray:
    if mode not in MODES:
        raise ValueError("Unknown probe")
    if mode != "rotation_5_deg":
        return mask
    h, w = mask.shape
    transform = cv.getRotationMatrix2D((w / 2, h / 2), -5, 1)
    return np.asarray(
        cv.warpAffine(
            mask.astype(np.uint8),
            transform,
            (w, h),
            flags=cv.INTER_NEAREST,
            borderMode=cv.BORDER_REPLICATE,
        )
        > 0
    )


def status(p: Prediction | None, kind: str, cutoff: float) -> str:
    if p is None:
        return "review"
    if p.score > cutoff:
        return "fp" if kind == "good" else "tp"
    return "tn" if kind == "good" else "fn"


def stress(adapter: MVTecADAdapter, workers: int) -> dict[str, Any]:
    split = partition(adapter.scan("screw", split="train", max_samples=10000))
    model = ThreadDetector.fit(adapter, split, V21.config)
    cuts, limits, meta = model.calibrate(adapter, split)
    test = adapter.scan("screw", split="test", max_samples=10000)
    split.check_test(test)
    if not test.samples or len({s.pixel_sha256 for s in test.samples}) != len(test.samples):
        raise ValueError("Expected distinct test images")
    cut = limits.legacy.legacy.primary

    def paired(sample: MVTecSample) -> list[tuple[str, str, str, str, bool, bool]]:
        image = _image(adapter, sample)
        rows = []
        truth = None
        for mode in MODES:
            result = model.infer(change(image, mode), limits)
            kind = sample.defect_type
            if truth is None:
                truth = _truth(adapter, sample, image.shape)
            mask = annotation(truth, mode)
            old = status(result.before.outcome.prediction, kind, cut)
            new = status(result.after.prediction, kind, cut)
            rows.append(
                (mode, kind, old, new, located(result.old_point, mask), located(result.point, mask))
            )
        return rows

    tags = ("v2.4", "v2.5", "paired", "vs_original", "thread", "other_defects")
    report: dict[str, dict[str, Counter[str]]] = {
        k: {tag: Counter() for tag in tags} for k in MODES
    }
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for results in pool.map(paired, test.samples):
            for mode, kind, old, new, a, b in results:
                row = report[mode]
                for version, value in (("v2.4", old), ("v2.5", new)):
                    row[version][value] += 1
                    if value == "tp":
                        row[version][kind] += 1
                row["paired"][old + "_to_" + new] += 1
                row["vs_original"][results[0][3] + "_to_" + new] += 1
                if kind != "good":
                    sub = row["thread" if kind in THREADS else "other_defects"]
                    sub["defects"] += 1
                    sub["old_alerts"] += int(old == "tp")
                    sub["alerts"] += int(new == "tp")
                    sub["old_located"] += int(a)
                    sub["located"] += int(b)
                    sub["lost_locations"] += int(a and not b)
                    sub["gained_locations"] += int(b and not a)
    return {
        "scope": "Paired views of the same inputs. A miss earns no location credit.",
        "license": MVTEC_LICENSE_ID,
        "test_sha256": test.dataset_sha256,
        "requested_per_mode": len(test.samples),
        "calibration": meta,
        "primary": cuts[10],
        "views": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--acknowledge-noncommercial-license", action="store_true", required=True)
    args = parser.parse_args()
    try:
        adapter = MVTecADAdapter(
            args.root, noncommercial_license_acknowledged=args.acknowledge_noncommercial_license
        )
        if adapter.root.is_relative_to(Path(__file__).resolve().parents[1]):
            parser.error("Use a dataset outside this repository")
        print(json.dumps(stress(adapter, args.workers), indent=2, allow_nan=False))
    except (MVSError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
