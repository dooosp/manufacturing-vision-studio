"""Choose spatial context on grouped, synthetic training controls only."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import cv2 as cv
import numpy as np

from ..adapters import MVTecADAdapter
from ..errors import UnsafeInputError
from ..mvtec_eval import REVIEW_CODES, _image
from .geometry import Config
from .illumination import Illumination, perturb
from .protocol import Samples
from .regional_context import ARMS, NAMES, ContextBank
from .scratch_development import controls
from .screw_frame import LEFT, MID, ScrewFrame, frame

LIGHTS = ("85", "90", "95", "105", "110", "115", "ramp")
NEGATIVES = ("normal", "nuisance", "light")


def geometry_control(
    image: np.ndarray, view: ScrewFrame, index: int, tip: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Bend a tip, flatten one crest or simulate rubbed plating on a turn."""
    rng = np.random.default_rng([24, index, int(tip)])
    h, w = image.shape[:2]
    if tip:
        x = LEFT + int(rng.integers(775, 855))
        pivot = cv.invertAffineTransform(view.transform) @ [x, MID, 1.0]
        angle = float(rng.choice([-1, 1]) * rng.uniform(10.0, 38.0))
        move = cv.getRotationMatrix2D(tuple(pivot), angle, 1.0)
        shifted = cv.warpAffine(image, move, (w, h), borderMode=cv.BORDER_REPLICATE)
        select = (
            view.restore((np.indices(view.image.shape)[1] > x).astype(np.uint8), labels=True) > 0
        )
        changed = np.where(select[:, :, None], shifted, image)
    else:
        area = np.zeros_like(view.image)
        x = int(rng.integers(LEFT + 410, LEFT + 734))
        side = 1 if index % 4 < 2 else -1
        if index % 2:
            cv.ellipse(area, (x, MID + side * 23), (32, 36), 0, 0, 360, 255, -1)
            fill = int(rng.integers(100, 155))
        else:
            cv.ellipse(area, (x, MID + side * 68), (39, 24), 0, 0, 360, 255, -1)
            fill = int(np.median(image[:20]))
        support = view.restore(area, labels=True) > 0
        changed = image.copy()
        changed[support] = fill
    truth = np.abs(changed[:, :, 0].astype(np.int16) - image[:, :, 0]) >= 10
    if not truth.any():
        raise ValueError("Empty geometric control")
    return changed, truth


def cases(
    image: np.ndarray, view: ScrewFrame, index: int
) -> list[tuple[str, np.ndarray, np.ndarray | None]]:
    rows = controls(image, view, index)
    rows.append(("light", perturb(image, LIGHTS[index % len(LIGHTS)]), None))
    for label in ("thread", "tip"):
        altered, truth = geometry_control(image, view, index, label == "tip")
        rows.append((label, altered, truth))
    return rows


@dataclass(frozen=True)
class Trial:
    fold: int
    label: str
    scores: np.ndarray | None


def evaluate(rows: list[Trial]) -> dict[str, Any]:
    count: Counter[str] = Counter()
    for k in range(4):
        negative = [
            r.scores for r in rows if r.fold != k and r.label in NEGATIVES and r.scores is not None
        ]
        if not negative:
            raise ValueError("No normal development support")
        cutoff = np.max(negative, axis=0)
        for row in rows:
            if row.fold != k:
                continue
            if row.scores is None:
                count["review"] += 1
            elif row.label in NEGATIVES:
                count[row.label] += int(np.any(row.scores > cutoff))
            else:
                idx = NAMES.index(row.label)
                count[row.label] += int(row.scores[idx] > cutoff[idx])
    found = sum(count[k] for k in NAMES)
    false = sum(count[k] for k in NEGATIVES)
    return {
        "detected_in_region": found,
        "false_alarms": false,
        "reviews": count["review"],
        "counts": {name: count[name] for name in NAMES + NEGATIVES},
        "utility": found - 4 * false - count["review"],
    }


def develop(
    adapter: MVTecADAdapter,
    bank: ContextBank,
    light: Illumination,
    samples: Samples,
    cfg: Config,
) -> dict[str, Any]:
    trials: dict[str, list[Trial]] = {a: [] for a in ARMS}
    for i, sample in enumerate(samples):
        image = _image(adapter, sample)
        for label, changed, _ in cases(image, frame(image, cfg), i):
            scores = {}
            try:
                _, corrected, _ = light.prepare(changed)
                view = frame(corrected, cfg)
                scores = {arm: bank.evidence(view, arm).peaks for arm in ARMS}
            except UnsafeInputError as exc:
                if exc.code not in REVIEW_CODES:
                    raise
            for arm in ARMS:
                trials[arm].append(Trial((i // 4) % 4, label, scores.get(arm)))
    results = {arm: evaluate(rows) for arm, rows in trials.items()}
    return {
        "groups": len(samples),
        "folds": 4,
        "arms": results,
        "selected": max(ARMS, key=lambda a: results[a]["utility"]),
    }
