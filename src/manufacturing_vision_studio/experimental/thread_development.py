"""Group all variants from one normal source in the same development fold."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..adapters import MVTecADAdapter
from ..errors import UnsafeInputError
from ..mvtec_eval import REVIEW_CODES, _image
from .context_development import LIGHTS
from .geometry import Config
from .illumination import Illumination, field, perturb, remove_band
from .protocol import Samples
from .screw_development import nuisance
from .screw_frame import LEFT, MID, ScrewFrame, frame
from .thread_features import MODES, ThreadBank

CONTROLS = ("normal", "geometry", "light")
DAMAGE = ("flank", "face")


def aligned(image: np.ndarray, light: Illumination, cfg: Config) -> ScrewFrame:
    field(image)
    clean, _ = remove_band(image, light.target)
    _, fixed, _ = light.prepare(clean)
    return frame(fixed, cfg)


def controls(image: np.ndarray, index: int) -> tuple[np.ndarray, ...]:
    return image, nuisance(image, index)[1], perturb(image, LIGHTS[index % len(LIGHTS)])


def wear(
    image: np.ndarray, view: ScrewFrame, index: int, kind: str
) -> tuple[np.ndarray, np.ndarray]:
    """Shape loss on the side or rubbed plating across one turn in native coordinates."""
    if kind not in DAMAGE:
        raise ValueError("Unknown simulated wear")
    rng = np.random.default_rng([25, index, DAMAGE.index(kind)])
    sign = 1 if index % 2 else -1
    center = LEFT + int(rng.integers(420, 755))
    y, x = np.ogrid[: view.image.shape[0], : view.image.shape[1]]
    metal = view.image.astype(np.float32)
    if kind == "flank":
        # Locate a crest with enough material to make a visible notch.
        strip = metal[MID + sign * 60 - 3 : MID + sign * 60 + 4, center - 31 : center + 32]
        center += int(strip.mean(axis=0).argmin()) - 31
        width = rng.uniform(23, 63)
        cut = rng.uniform(34, 53) + rng.uniform(10, 26) * ((x - center) / width) ** 2
        fade = np.clip(((y - MID) * sign - cut) / 4, 0, 1)
        fade *= (np.abs(x - center) < width) & (np.abs(y - MID) < 85) & (metal < 160)
        target = np.median(metal[MID - 104 : MID - 85, center - 40 : center + 40]) - rng.uniform(
            0, 18
        )
    else:
        cy = MID + sign * rng.integers(2, 36)
        distance = ((x - center) / rng.uniform(22, 49)) ** 2 + ((y - cy) / rng.uniform(17, 44)) ** 2
        fade = np.clip((1 - distance) * 6, 0, 1) * (metal < 165)
        wave = np.interp((x + 0.13 * (y - cy)) / 3, np.arange(500), rng.normal(0, 9, 500))
        target = rng.uniform(85, 165) + wave
    delta = view.restore((fade * (target - metal)).astype(np.float32))
    changed = np.clip(np.rint(image.astype(np.float32) + delta[:, :, None]), 0, 255).astype(
        np.uint8
    )
    truth = np.abs(image[:, :, 0].astype(np.int16) - changed[:, :, 0]) >= 5
    if not truth.any():
        raise ValueError("Empty simulated defect")
    return changed, truth


@dataclass(frozen=True)
class Trial:
    fold: int
    kind: str
    score: float | None
    localized: bool


def evaluate(trials: list[Trial]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for fold in range(4):
        clean = [
            t.score for t in trials if t.fold != fold and t.kind in CONTROLS and t.score is not None
        ]
        if not clean:
            raise ValueError("Missing training controls")
        limit = max(clean)
        for trial in trials:
            if trial.fold != fold:
                continue
            label = trial.kind
            if trial.score is None:
                counts["review"] += 1
            elif trial.score > limit:
                counts[label] += 1
                if trial.localized:
                    counts[label + "_located"] += 1
    hits = sum(counts[k] for k in DAMAGE)
    located = sum(counts[k + "_located"] for k in DAMAGE)
    fp = sum(counts[k] for k in CONTROLS)
    return {
        "hits": hits,
        "located": located,
        "false_alarms": fp,
        "reviews": counts["review"],
        "counts": dict(counts),
        "utility": 2 * located + hits - 5 * fp - counts["review"],
    }


def develop(
    adapter: MVTecADAdapter, model: ThreadBank, light: Illumination, cfg: Config, samples: Samples
) -> dict[str, Any]:
    groups: dict[str, list[Trial]] = {name: [] for name in MODES}
    for i, sample in enumerate(samples):
        im = _image(adapter, sample)
        view = frame(im, cfg)
        cases: list[tuple[str, np.ndarray, np.ndarray | None]] = [
            (k, img, None) for k, img in zip(CONTROLS, controls(im, i), strict=True)
        ]
        cases.extend((k, *wear(im, view, i, k)) for k in DAMAGE)
        for k, img, truth in cases:
            lines = {}
            try:
                current = aligned(img, light, cfg)
                lines = model.signals(current.image)
            except UnsafeInputError as exc:
                if exc.code not in REVIEW_CODES:
                    raise
            for arm in MODES:
                hit = False
                signal = lines.get(arm)
                if signal is not None and truth is not None:
                    response = signal.original(current)
                    hit = bool(truth[np.unravel_index(response.argmax(), response.shape)])
                groups[arm].append(
                    Trial((i // 4) % 4, k, None if signal is None else signal.score, hit)
                )
    results = {k: evaluate(v) for k, v in groups.items()}
    return {
        "groups": len(samples),
        "folds": 4,
        "arms": results,
        "selected": max(MODES, key=lambda k: results[k]["utility"]),
    }
