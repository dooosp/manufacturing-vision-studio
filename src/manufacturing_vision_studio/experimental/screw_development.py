"""Grouped 4-fold selection on normal training views and independent synthetic marks."""

from __future__ import annotations

from collections import Counter
from typing import Any

import cv2 as cv
import numpy as np

from ..adapters import MVTecADAdapter
from ..mvtec_eval import _image
from .detector import Detector
from .development import timed
from .metrics import fraction
from .protocol import Samples
from .screw_detector import ScrewDetector, region_score
from .screw_frame import MID, ScrewFrame, frame

ARMS = ("original_tail", "original_components", "local_tail", "local_components")
KINDS = ("head_scratch", "neck_scratch", "thread_break", "tip_loss")


def inject(image: np.ndarray, view: ScrewFrame, index: int) -> tuple[str, np.ndarray, np.ndarray]:
    """Make a labelled perturbation in source coordinates. Never read a prediction."""
    rng = np.random.default_rng(index)
    kind = KINDS[index % 4]
    area = np.zeros_like(view.image)
    if kind.endswith("scratch"):
        x = int(rng.integers(87, 136) if kind == "head_scratch" else rng.integers(255, 335))
        y = MID + int(rng.integers(-17, 18))
        theta = rng.uniform(0, np.pi)
        dx, dy = int(30 * np.cos(theta)), int(30 * np.sin(theta))
        cv.line(area, (x - dx, y - dy), (x + dx, y + dy), 255, int(rng.integers(1, 4)))
    elif kind == "tip_loss":
        # Remove a short section at the small end of the tapered silhouette.
        x0 = int(rng.integers(912, 932))
        area[MID - 24 : MID + 25, x0:975] = 255
    else:
        # Interrupt one crest at either silhouette edge.
        top = bool(rng.integers(0, 2))
        y0 = MID - 64 if top else MID + 64
        start = int(rng.integers(510, 680))
        profile = view.image[y0 - 2 : y0 + 3, start : start + 80].mean(axis=0)
        x0 = start + int(profile.argmin())
        cv.ellipse(area, (x0, y0), (10, 17), 0, 0, 360, 255, -1)
    support = view.restore(area, labels=True) > 0
    altered = image.copy()
    if kind.endswith("scratch"):
        delta = int(rng.integers(25, 66)) * int(rng.choice([-1, 1]))
        altered[support] = np.clip(image[support].astype(np.int16) + delta, 0, 255)
    else:
        support &= image[:, :, 0] < 151
        altered[support] = int(np.median(image[:20]))
    truth = np.any(image != altered, axis=2)
    if not truth.any():
        raise ValueError("Empty synthetic mark")
    return kind, altered, truth


def nuisance(image: np.ndarray, index: int) -> tuple[str, np.ndarray]:
    h, w = image.shape[:2]
    if index % 3 == 0:
        m = cv.getRotationMatrix2D((w / 2, h / 2), (-1 if index % 2 else 1) * 5, 1)
        return "rotation", cv.warpAffine(image, m, (w, h), borderMode=cv.BORDER_REPLICATE)
    if index % 3 == 1:
        return "exposure", np.clip(image * (1.1 if index % 2 else 0.9), 0, 255).astype(np.uint8)
    reflection = np.exp(-(((np.arange(h) - h * 0.5) / (h * 0.07)) ** 2))
    return "reflection", np.clip(image + reflection[:, None, None] * 23, 0, 255).astype(np.uint8)


def scores(old: Detector, new: ScrewDetector, image: np.ndarray) -> dict[str, float | None]:
    before = timed(old, image, "pose_multiple").prediction
    out, view = new.infer(image, component=False)
    after = out.prediction
    results: dict[str, float | None] = dict.fromkeys(ARMS)
    if before is not None:
        results[ARMS[0]] = before.score
    if view is None or after is None:
        return results
    zones = view.restore(view.regions, labels=True)
    if before is not None:
        # Old feature units are scaled to the legacy pixel floor.
        results[ARMS[1]] = region_score(before.residual / old.cfg.pixel_floor, zones)
    results[ARMS[2]] = after.score
    results[ARMS[3]] = region_score(after.residual, zones)
    return results


def develop(
    adapter: MVTecADAdapter, old: Detector, new: ScrewDetector, samples: Samples
) -> dict[str, Any]:
    rows = []
    for i, s in enumerate(samples):
        image = _image(adapter, s)
        view = frame(image, new.cfg)
        kind, changed, _ = inject(image, view, i)
        mode, control = nuisance(image, i)
        fold = (i // 4) % 4
        for label, x in [("good", image), (kind, changed), (mode, control)]:
            rows.append((fold, label, scores(old, new, x)))
    arms: dict[str, dict[str, Any]] = {}
    for name in ARMS:
        tally: Counter[str] = Counter()
        per_kind: Counter[str] = Counter()
        per_control: Counter[str] = Counter()
        for k in range(4):
            fit = [
                r[name]
                for f, label, r in rows
                if f != k and label == "good" and r[name] is not None
            ]
            if not fit:
                raise ValueError("Missing development support")
            cutoff = float(np.quantile(np.asarray(fit, dtype=float), 0.95))
            for fold, label, r in rows:
                if fold != k:
                    continue
                val = r[name]
                marked = label in KINDS
                if val is None:
                    tally["review"] += 1
                    continue
                if marked:
                    tally["tp"] += int(val > cutoff)
                    per_kind[label] += int(val > cutoff)
                else:
                    tally["fp" if label == "good" else "control_fp"] += int(val > cutoff)
                    per_control[label] += int(val > cutoff)
        # Higher is better. A review does not earn a correct decision.
        utility = tally["tp"] - tally["fp"] - tally["control_fp"] - tally["review"]
        arms[name] = {
            "detected": tally["tp"],
            "detection_rate": fraction(tally["tp"], len(samples)),
            "false_alarms": tally["fp"],
            "nuisance_alarms": tally["control_fp"],
            "reviews": tally["review"],
            "by_defect": dict(per_kind),
            "by_control": dict(per_control),
            "utility": utility,
        }
    return {
        "groups": len(samples),
        "folds": 4,
        "arms": arms,
        "counts_by_kind": dict(Counter(kind for _, kind, _ in rows)),
        "selected": max(ARMS, key=lambda name: arms[name]["utility"]),
    }
