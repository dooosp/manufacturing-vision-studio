"""Grouped scratch controls made from normal development images only."""

from __future__ import annotations

from collections import Counter
from typing import Any

import cv2 as cv
import numpy as np

from ..adapters import MVTecADAdapter
from ..errors import UnsafeInputError
from ..mvtec_eval import REVIEW_CODES, _image
from .geometry import Config
from .protocol import Samples
from .scratch_features import ARMS, ScratchFeatures
from .screw_development import nuisance
from .screw_frame import ScrewFrame, frame


def abrasion(view: ScrewFrame, index: int, region: int) -> tuple[np.ndarray, np.ndarray]:
    """A diffuse rubbed patch with irregular fine streaks, in the input frame."""
    if region not in (1, 2):
        raise ValueError("Expected head or neck")
    rng = np.random.default_rng([index, region, 23])
    # Sample the metal surface independently of the fitted response/support.
    sites = (view.regions == region) & view.interior
    sites &= cv.blur(sites.astype(np.float32), (31, 31)) >= 0.85
    sites &= np.arange(sites.shape[1]) > 56
    points = np.argwhere(sites)
    if not len(points):
        raise ValueError("Missing synthetic surface")
    cy, cx = points[rng.integers(len(points))]
    theta = (region - 1) * np.pi / 2 + rng.uniform(-0.55, 0.55)
    if index % 4 == 0:
        theta = rng.uniform(0, np.pi)
    yy, xx = np.ogrid[: view.image.shape[0], : view.image.shape[1]]
    u = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
    v = (yy - cy) * np.cos(theta) - (xx - cx) * np.sin(theta)
    distance = (u / rng.uniform(17, 43)) ** 2 + (v / rng.uniform(10, 35)) ** 2
    fade = np.clip((1 - distance) * 4, 0, 1)
    fade *= (view.regions == region) & view.interior
    # A mix of bright, dark and near-zero mean surfaces, including oblique strokes.
    lines = np.interp(v / rng.uniform(1.5, 4.5), np.arange(-64, 65), rng.normal(size=129))
    contrast = rng.uniform(9, 31)
    shift = rng.uniform(8, 50) * rng.choice([-1, 0, 1])
    delta = (fade * (shift + contrast * lines)).astype(np.float32)
    return view.restore(delta), view.restore(fade.astype(np.float32)) > 0.25


def controls(
    image: np.ndarray, view: ScrewFrame, index: int
) -> list[tuple[str, np.ndarray, np.ndarray | None]]:
    _, control = nuisance(image, index)
    rows: list[tuple[str, np.ndarray, np.ndarray | None]] = [
        ("normal", image, None),
        ("nuisance", control, None),
    ]
    for region, name in enumerate(("head", "neck"), 1):
        delta, truth = abrasion(view, index, region)
        altered = np.clip(image.astype(np.float32) + delta[:, :, None], 0, 255).astype(np.uint8)
        if not truth.any() or not np.any(image[truth] != altered[truth]):
            raise ValueError("Empty simulated abrasion")
        rows.append((name, altered, truth))
    return rows


def develop(
    adapter: MVTecADAdapter, model: ScratchFeatures, samples: Samples, cfg: Config
) -> dict[str, Any]:
    rows: list[tuple[int, str, dict[str, tuple[float, bool]]]] = []
    for i, sample in enumerate(samples):
        image = _image(adapter, sample)
        for label, altered, truth in controls(image, frame(image, cfg), i):
            values: dict[str, tuple[float, bool]] = {}
            try:
                view = frame(altered, cfg)
                evidence = model.responses(view)
                marked = (
                    None
                    if truth is None
                    else cv.warpAffine(
                        truth.astype(np.uint8),
                        view.transform,
                        view.image.shape[::-1],
                        flags=cv.INTER_NEAREST,
                    )
                )
                for arm, ev in evidence.items():
                    values[arm] = (ev.score, marked is not None and bool(marked[ev.peak]))
            except UnsafeInputError as exc:
                if exc.code not in REVIEW_CODES:
                    raise
            rows.append(((i // 4) % 4, label, values))
    arms: dict[str, Any] = {}
    for arm in ARMS:
        count: Counter[str] = Counter()
        for k in range(4):
            fit = [r[arm][0] for f, label, r in rows if f != k and label == "normal" and arm in r]
            if not fit:
                raise ValueError("No calibration controls")
            cutoff = max(fit)
            for fold, label, row in rows:
                if fold != k:
                    continue
                if arm not in row:
                    count["review"] += 1
                    continue
                val, located = row[arm]
                if val > cutoff:
                    count[label] += 1
                    if located:
                        count[label + "_localized"] += 1
        utility = (
            count["head_localized"]
            + count["neck_localized"]
            - 4 * (count["normal"] + count["nuisance"])
            - count["review"]
        )
        arms[arm] = {
            name: count[name]
            for name in (
                "normal",
                "nuisance",
                "head",
                "neck",
                "head_localized",
                "neck_localized",
                "review",
            )
        }
        arms[arm]["utility"] = utility
    return {
        "groups": len(samples),
        "folds": 4,
        "arms": arms,
        "selected": max(ARMS, key=lambda name: arms[name]["utility"]),
    }
