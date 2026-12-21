"""Compare v2.3 and v2.4 on paired perturbations. Emit aggregates, never input media."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from manufacturing_vision_studio import MVTecADAdapter
from manufacturing_vision_studio.adapters import MVTEC_LICENSE_ID, MVTecSample
from manufacturing_vision_studio.errors import MVSError
from manufacturing_vision_studio.experimental.context_detector import ContextDetector
from manufacturing_vision_studio.experimental.context_development import LIGHTS
from manufacturing_vision_studio.experimental.illumination import perturb
from manufacturing_vision_studio.experimental.protocol import partition
from manufacturing_vision_studio.experimental.registry import V21
from manufacturing_vision_studio.experimental.screw_development import nuisance
from manufacturing_vision_studio.mvtec_eval import Prediction, _image

MODES = ("original", "rotation_5_deg", "reflection", *LIGHTS, "vertical_band", "offset_band")


def change(image: np.ndarray, mode: str) -> np.ndarray:
    if mode == "original":
        return image
    if mode in ("rotation_5_deg", "reflection"):
        return nuisance(image, 3 if mode == "rotation_5_deg" else 2)[1]
    if mode in ("vertical_band", "offset_band"):
        # Two additional probes, fixed before running the new glare treatment.
        position = np.arange(len(image), dtype=np.float32) / len(image)
        if mode == "vertical_band":
            band = 19 * np.exp(-(((position - 0.56) / 0.08) ** 2))[None, :]
        else:
            band = 21 * np.exp(-(((position - 0.35) / 0.05) ** 2))[:, None]
        altered: np.ndarray = np.clip(image + band[:, :, None], 0, 255).astype(np.uint8)
        return altered
    return perturb(image, mode)


def status(p: Prediction | None, kind: str, cutoff: float) -> str:
    if p is None:
        return "review"
    if p.score > cutoff:
        return "fp" if kind == "good" else "tp"
    return "tn" if kind == "good" else "fn"


def stress(adapter: MVTecADAdapter, workers: int) -> dict[str, Any]:
    split = partition(adapter.scan("screw", split="train", max_samples=10000))
    model = ContextDetector.fit(adapter, split, V21.config)
    _, limits, meta = model.calibrate(adapter, split)
    test = adapter.scan("screw", split="test", max_samples=10000)
    split.check_test(test)
    if not test.samples or len({s.pixel_sha256 for s in test.samples}) != len(test.samples):
        raise ValueError("Expected distinct test images")

    def paired(sample: MVTecSample) -> list[tuple[str, str, str, str, str]]:
        src = _image(adapter, sample)
        rows = []
        for mode in MODES:
            image = change(src, mode)
            _, old, _, _ = model.legacy.infer(image, limits.legacy)
            result = model.infer(image, limits)
            kind = sample.defect_type
            rows.append(
                (
                    mode,
                    kind,
                    status(old.prediction, kind, limits.legacy.primary),
                    status(result.outcome.prediction, kind, limits.legacy.primary),
                    result.correction,
                )
            )
        return rows

    tags = ("v2.3", "v2.4", "paired", "v24_vs_own_original", "v24_vs_v23_original", "correction")
    report: dict[str, dict[str, Counter[str]]] = {
        k: {tag: Counter() for tag in tags} for k in MODES
    }
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for results in pool.map(paired, test.samples):
            for mode, kind, old, new, how in results:
                row = report[mode]
                for version, value in (("v2.3", old), ("v2.4", new)):
                    row[version][value] += 1
                    if value == "tp":
                        row[version][kind] += 1
                row["correction"][how] += 1
                row["paired"][old + "_to_" + new] += 1
                row["v24_vs_own_original"][results[0][3] + "_to_" + new] += 1
                row["v24_vs_v23_original"][results[0][2] + "_to_" + new] += 1
    return {
        "scope": "Paired sensitivity on repeated views of the same test images.",
        "license": MVTEC_LICENSE_ID,
        "test_sha256": test.dataset_sha256,
        "requested_per_mode": len(test.samples),
        "calibration": meta,
        "primary": limits.legacy.primary,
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
            parser.error("Use a dataset outside the repository")
        print(json.dumps(stress(adapter, args.workers), indent=2, allow_nan=False))
    except (MVSError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
