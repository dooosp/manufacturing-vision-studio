"""Reproduce the v2.4 thread failure analysis without fitting the v2.5 detector."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from manufacturing_vision_studio import MVTecADAdapter
from manufacturing_vision_studio.adapters import MVTEC_LICENSE_ID
from manufacturing_vision_studio.errors import MVSError
from manufacturing_vision_studio.experimental.context_detector import SELECTED, ContextDetector
from manufacturing_vision_studio.experimental.protocol import partition
from manufacturing_vision_studio.experimental.regional_context import NAMES
from manufacturing_vision_studio.experimental.registry import V21
from manufacturing_vision_studio.experimental.scratch_features import STEP
from manufacturing_vision_studio.experimental.screw_features import pitch
from manufacturing_vision_studio.experimental.thread_audit import THREADS
from manufacturing_vision_studio.experimental.thread_detector import maximum
from manufacturing_vision_studio.experimental.thread_development import aligned
from manufacturing_vision_studio.mvtec_eval import _image, _truth


@dataclass(frozen=True)
class Finding:
    fraction: float
    support: float
    context_inside: bool
    thread_inside: bool
    overlap: int
    pixels: int
    winner: str


def summarize(rows: list[Finding]) -> dict[str, Any]:
    if not rows or any(r.pixels <= 0 or not 0 <= r.overlap <= r.pixels for r in rows):
        raise ValueError("Incomplete diagnostic evidence")
    return {
        "count": len(rows),
        "v24_thread_fraction_min_median_max": np.percentile(
            [r.fraction for r in rows], [0, 50, 100]
        ).tolist(),
        "under_half_period_support": sum(r.support < 0.5 for r in rows),
        "no_period_support": sum(r.support == 0 for r in rows),
        "old_context_peak_inside_truth": sum(r.context_inside for r in rows),
        "thread_only_peak_inside_truth": sum(r.thread_inside for r in rows),
        "old_mask_touch": sum(r.overlap > 0 for r in rows),
        "old_mask_pixel_recall": sum(r.overlap for r in rows) / sum(r.pixels for r in rows),
        "highest_region_ratio": dict(Counter(r.winner for r in rows)),
    }


def diagnose(adapter: MVTecADAdapter) -> dict[str, Any]:
    split = partition(adapter.scan("screw", split="train", max_samples=10000))
    model = ContextDetector.fit(adapter, split, V21.config)
    _, limits, _ = model.calibrate(adapter, split)
    test = adapter.scan("screw", split="test", max_samples=10000)
    split.check_test(test)
    if not test.samples or len({s.pixel_sha256 for s in test.samples}) != len(test.samples):
        raise ValueError("Expected distinct test images")
    cases: dict[str, list[Finding]] = defaultdict(list)
    totals: Counter[str] = Counter()
    for sample in test.samples:
        if sample.defect_type not in THREADS:
            continue
        image = _image(adapter, sample)
        result = model.infer(image, limits)
        pred = result.outcome.prediction
        if pred is None or result.base_score is None or result.peak is None:
            raise ValueError("Unscored v2.4 thread image")
        truth = _truth(adapter, sample, image.shape)
        if result.base_score > limits.legacy.primary:
            totals["carried"] += 1
            continue
        if pred.score <= limits.legacy.primary:
            group = "miss"
        elif not truth[result.peak]:
            group = "wrong"
        else:
            totals["new_on_target"] += 1
            continue
        totals[group] += 1
        view = aligned(image, model.light, V21.config)
        target = cv.warpAffine(
            truth.astype(np.uint8), view.transform, view.image.shape[::-1], flags=cv.INTER_NEAREST
        )
        x = np.nonzero(target)[1]
        lag = pitch(view.image)
        # This is the two-neighbor component's domain, not the union of all detectors.
        active = (x >= view.boundaries[1] + lag) & (x <= view.boundaries[2] - lag)
        evidence = model.bank.evidence(view, SELECTED)
        region = evidence.regions == 3
        if not x.size or not region.any():
            raise ValueError("Missing thread domain")
        row, col = maximum(np.where(region, evidence.grid, -1))
        side = sample.defect_type.removeprefix("thread_")
        cases[f"{side}_{group}"].append(
            Finding(
                float(result.ratios[2]),
                float(active.mean()),
                bool(truth[result.peak]),
                bool(target[row * STEP, col * STEP]),
                int((truth & pred.mask).sum()),
                int(truth.sum()),
                NAMES[int(np.argmax(result.ratios))],
            )
        )
    if not totals:
        raise ValueError("Expected annotated thread cases")
    return {
        "license": MVTEC_LICENSE_ID,
        "test_sha256": test.dataset_sha256,
        "totals": dict(totals),
        "baseline_diagnosis": {k: summarize(v) for k, v in cases.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--acknowledge-noncommercial-license", action="store_true", required=True)
    args = parser.parse_args()
    try:
        adapter = MVTecADAdapter(
            args.root, noncommercial_license_acknowledged=args.acknowledge_noncommercial_license
        )
        if adapter.root.is_relative_to(Path(__file__).resolve().parents[1]):
            parser.error("Use a dataset outside this repository")
        print(json.dumps(diagnose(adapter), indent=2, allow_nan=False))
    except (MVSError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
