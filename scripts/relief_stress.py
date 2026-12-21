"""Test v2.6 on the eighteen prior probes and six new simulated camera conditions."""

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
from manufacturing_vision_studio.experimental.relief_detector import ReliefDetector, ReliefLimits
from manufacturing_vision_studio.experimental.sensitivity import MODES as BASE_MODES
from manufacturing_vision_studio.experimental.sensitivity import change as base_change
from manufacturing_vision_studio.experimental.thread_audit import THREADS, located
from manufacturing_vision_studio.mvtec_eval import Prediction, _image, _truth

EXTRA = ("gain_92", "gain_108", "gamma_0.9", "gamma_1.1", "reverse", "diagonal")
CAMERA = ("defocus_0.8", "defocus_1.6", "motion_5", "vignette", "noise_3", "low_focus")
MODES = (*BASE_MODES, *EXTRA, *CAMERA)


def change(image: np.ndarray, mode: str) -> np.ndarray:
    if mode in BASE_MODES:
        return base_change(image, mode)
    if mode in ("defocus_0.8", "defocus_1.6"):
        return np.asarray(cv.GaussianBlur(image, (11, 11), float(mode.split("_")[1])))
    if mode == "motion_5":
        return np.asarray(cv.blur(image, (5, 1)))
    h, w = image.shape[:2]
    x = np.linspace(0.0, 1.0, w)[None, :, None]
    y = np.linspace(0.0, 1.0, h)[:, None, None]
    out: np.ndarray
    if mode in ("gain_92", "gain_108"):
        out = image * (int(mode.split("_")[1]) / 100)
    elif mode in ("gamma_0.9", "gamma_1.1"):
        out = (image / 255) ** float(mode.split("_")[1]) * 255
    elif mode == "reverse":
        out = image * (1.1 - 0.2 * x)
    elif mode == "diagonal":
        out = image * (0.9 + 0.1 * (x + y))
    elif mode == "vignette":
        out = image * (1 - 0.2 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))
    elif mode == "noise_3":
        # Fixed monochrome sensor noise across all comparisons.
        out = image + np.random.default_rng(26).normal(0, 3, (h, w, 1))
    elif mode == "low_focus":
        out = cv.GaussianBlur(image, (11, 11), 1.6) * 0.90
    else:
        raise ValueError("Unknown camera mode")
    return np.clip(out, 0, 255).astype(np.uint8)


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
    model = ReliefDetector.fit(adapter, split, V21.config)
    cuts, limits, meta = model.calibrate(adapter, split)
    test = adapter.scan("screw", split="test", max_samples=10000)
    split.check_test(test)
    if not test.samples or len({s.pixel_sha256 for s in test.samples}) != len(test.samples):
        raise ValueError("Expected distinct test images")
    views = compare(adapter, model, limits, test.samples, workers)
    return {
        "scope": "One set of screws, 18 previously used views and 6 new simulations.",
        "license": MVTEC_LICENSE_ID,
        "test_sha256": test.dataset_sha256,
        "requested_per_mode": len(test.samples),
        "calibration": meta,
        "primary": cuts[10],
        "views": views,
    }


def compare(
    adapter: MVTecADAdapter,
    model: ReliefDetector,
    limits: ReliefLimits,
    samples: tuple[MVTecSample, ...],
    workers: int,
) -> dict[str, dict[str, Counter[str]]]:
    cut = limits.previous.legacy.legacy.primary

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
            old = status(result.previous.after.prediction, kind, cut)
            new = status(result.after.prediction, kind, cut)
            rows.append(
                (
                    mode,
                    kind,
                    old,
                    new,
                    located(result.previous.point, mask),
                    located(result.point, mask),
                )
            )
        return rows

    tags = ("v2.5", "v2.6", "paired", "vs_original", "thread", "other_defects")
    report: dict[str, dict[str, Counter[str]]] = {
        k: {tag: Counter() for tag in tags} for k in MODES
    }
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for results in pool.map(paired, samples):
            for mode, kind, old, new, a, b in results:
                row = report[mode]
                for version, value in (("v2.5", old), ("v2.6", new)):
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
    return report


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
