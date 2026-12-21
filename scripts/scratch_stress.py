"""Paired sensitivity check for the frozen v2.3 experiment. Prints aggregates only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from manufacturing_vision_studio import MVTecADAdapter
from manufacturing_vision_studio.errors import UnsafeInputError
from manufacturing_vision_studio.experimental.protocol import partition
from manufacturing_vision_studio.experimental.registry import V21
from manufacturing_vision_studio.experimental.scratch_detector import ScratchDetector
from manufacturing_vision_studio.experimental.screw_detector import ScrewDetector
from manufacturing_vision_studio.experimental.screw_development import nuisance
from manufacturing_vision_studio.mvtec_eval import Prediction, _image


def background(image: np.ndarray) -> float:
    """Reference field in the four corners of a centered grayscale part view."""
    side = min(image.shape[:2]) // 8
    if side == 0:
        raise ValueError("Empty corner support")
    plane = image[:, :, 0]
    corners = (
        plane[:side, :side],
        plane[-side:, :side],
        plane[:side, -side:],
        plane[-side:, -side:],
    )
    return float(np.median(np.stack(corners)))


@dataclass(frozen=True)
class Background:
    low: float
    target: float
    high: float

    @classmethod
    def fit(cls, levels: list[float]) -> Background:
        if not levels or not all(0 < level < 255 for level in levels):
            raise ValueError("Invalid background reference")
        return cls(min(levels), float(np.median(levels)), max(levels))

    def adjust(self, image: np.ndarray) -> np.ndarray | None:
        level = background(image)
        if self.low <= level <= self.high:
            return image
        if level <= 0 or level >= 255:
            return None
        gain = self.target / level
        if not 0.8 <= gain <= 1.25:
            return None
        corrected: np.ndarray = np.clip(np.rint(image.astype(np.float32) * gain), 0, 255).astype(
            np.uint8
        )
        return corrected


def _decision(p: Prediction | None, kind: str, cutoff: float) -> str:
    if p is None:
        return "review"
    if p.score > cutoff:
        return "fp" if kind == "good" else "tp"
    return "tn" if kind == "good" else "fn"


def stress(adapter: MVTecADAdapter) -> dict[str, Any]:
    split = partition(adapter.scan("screw", split="train"))
    base = ScrewDetector.fit(adapter, split.reference, V21.config)
    model = ScratchDetector.fit(adapter, split, base)
    _, limits = model.calibrate(adapter, split)
    light = Background.fit([background(_image(adapter, s)) for s in split.reference])
    test = adapter.scan("screw", split="test")
    split.check_test(test)
    arms = {
        "original": None,
        "rotation_5_deg": 3,
        "exposure_90_pct": 4,
        "exposure_110_pct": 1,
        "reflection": 2,
    }
    report: dict[str, dict[str, Counter[str]]] = {
        key: {tag: Counter() for tag in ("v2.2", "v2.3", "corrected", "paired", "correction")}
        for key in arms
    }
    for item in test.samples:
        image = _image(adapter, item)
        original = None
        for name, index in arms.items():
            mod = image if index is None else nuisance(image, index)[1]
            before, after, _, _ = model.infer(mod, limits)
            adjusted = light.adjust(mod)
            if adjusted is mod:
                prediction = after.prediction
            elif adjusted is None:
                prediction = None
            else:
                prediction = model.infer(adjusted, limits)[1].prediction
            kind = item.defect_type
            out = report[name]
            results = {}
            for tag, p in [
                ("v2.2", before.prediction),
                ("v2.3", after.prediction),
                ("corrected", prediction),
            ]:
                status = _decision(p, kind, limits.primary)
                out[tag][status] += 1
                if status == "tp":
                    out[tag][kind] += 1
                results[tag] = status
            new = results["v2.3"]
            out["paired"][results["v2.2"] + "_to_" + new] += 1
            out["correction"][new + "_to_" + results["corrected"]] += 1
            if adjusted is not mod:
                out["correction"]["out_of_range"] += 1
            if original is None:
                original = new
            else:
                out["paired"]["vs_original_v23_" + original + "_to_" + new] += 1
    return {
        "scope": "Repeated views, not independent. Correction explored after stress testing.",
        "test_sha256": test.dataset_sha256,
        "baseline_q95": limits.primary,
        "scratch_cutoff": limits.ceiling,
        "reference_background": [light.low, light.target, light.high],
        "views": report,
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
            parser.error("Use an external dataset")
        print(json.dumps(stress(adapter), indent=2, allow_nan=False))
    except (UnsafeInputError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
