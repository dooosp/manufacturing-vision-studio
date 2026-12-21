"""Select the primary features in four folds grouped by source screw.

The later half-pitch guard and two-turn corroboration are post hoc changes.
Their results are reported separately from this development comparison.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2 as cv
import numpy as np

from ..adapters import MVTecADAdapter, MVTecSample
from ..errors import UnsafeInputError
from ..mvtec_eval import REVIEW_CODES, _image
from .protocol import Partitions
from .relief import INNER, OUTER, surfaces
from .relief_detector import ReliefDetector
from .screw_frame import frame
from .sensitivity import MODES, change
from .thread_development import DAMAGE, aligned, wear
from .thread_features import STEP, X0, Y0, H, W, _align, profile

# Alternatives compare a silhouette deficit, a bright crest, the disappearance
# of a dark groove, positive face deviation and unsigned face deviation.
# Indices 5..9 use spatial normalization estimated on the 32 reference anchors.
ARMS = {
    "crest_groove": (1, 2),
    "crest_energy": (1, 9),
    "outline_energy": (0, 9),
    "positive_local": (3, 6),
    "joint": (1, 2, 9),
    "outline_joint": (0, 1, 2, 9),
    "spatial": (6, 9, 7),
}


def _planes(model: ReliefDetector, image: np.ndarray) -> np.ndarray:
    bank = model.base.bank
    primary = surfaces(image, bank)
    q = profile(image)
    refs = np.stack([a[:, :, 0] for a in _align(q, bank.references)]) / 0.40
    g = q.channels[:, :, 0] / 0.40
    expected = refs.mean(axis=0)
    std = np.sqrt(np.maximum((refs**2).mean(axis=0) - expected**2, 0))
    delta = g - expected
    z = (delta - cv.blur(np.clip(delta, -25, 25), (97, 5))) / (10 + std)
    occupancy = np.clip((g - 115) / 36, 0, 1)
    usual = np.clip((refs - 115) / 36, 0, 1).mean(axis=0)

    def smooth(v: np.ndarray, mask: np.ndarray, w: int, h: int) -> np.ndarray:
        a = cv.GaussianBlur(cv.blur(v * mask, (w, h)), (7, 7), 1.5)
        return np.asarray(np.maximum(a, 0) * mask)

    return np.stack(
        (
            smooth(np.maximum(occupancy - usual, 0), OUTER, 13, 11),
            primary[0],
            primary[1],
            np.sqrt(smooth(np.maximum(z, 0) ** 2, INNER, 15, 21)),
            np.sqrt(smooth(z**2, INNER, 25, 21)),
        )
    )


def evaluate(controls: np.ndarray, scores: np.ndarray, inside: np.ndarray) -> dict[str, Any]:
    n = len(controls)
    if (
        n < 16
        or controls.shape != (n, len(MODES), 10)
        or scores.shape != (n, 2, 10)
        or inside.shape != scores.shape
    ):
        raise ValueError("Incomplete development panel")
    groups = (np.arange(n) // 4) % 4
    results = {}
    for name, columns in ARMS.items():
        hits = located = fp = 0
        for fold in range(4):
            val = groups == fold
            ceiling = controls[~val].max(axis=(0, 1))[list(columns)]
            if np.any(ceiling <= 0) or not np.isfinite(ceiling).all():
                raise ValueError("Invalid training controls")
            fp += int(((controls[val][..., columns] / ceiling).max(axis=2) > 1).sum())
            ratio = scores[val][..., columns] / ceiling
            chosen = ratio.argmax(axis=2)
            on_target = np.take_along_axis(inside[val][..., columns], chosen[..., None], axis=2)[
                ..., 0
            ]
            alarms = ratio.max(axis=2) > 1
            hits += int(alarms.sum())
            located += int((alarms & on_target).sum())
        results[name] = {
            "alerts": hits,
            "located": located,
            "false_alarms": fp,
            "utility": 2 * located + hits - 5 * fp,
        }
    return {
        "groups": n,
        "folds": 4,
        "synthetic": 2 * n,
        "arms": results,
        "selected": max(results, key=lambda k: results[k]["utility"]),
    }


def develop(adapter: MVTecADAdapter, model: ReliefDetector, split: Partitions) -> dict[str, Any]:
    def prepare(img: np.ndarray) -> np.ndarray:
        return aligned(img, model.base.base.light, model.cfg).image

    # The bank already owns the same fixed 96 profiles. Only the other 32
    # normal references are used to estimate the local scale.
    samples = split.development
    anchors = split.reference[len(model.base.bank.references) :]
    maps = np.stack([_planes(model, prepare(_image(adapter, s))) for s in anchors])
    expanded = np.stack(
        [
            cv.dilate(m.transpose(1, 2, 0), np.ones((11, 11), np.uint8)).transpose(2, 0, 1)
            for m in maps
        ]
    )
    scale = np.maximum(
        np.quantile(expanded, 0.90, axis=0),
        np.median(expanded.max(axis=(2, 3)), axis=0)[:, None, None] * 0.65,
    )

    def features(image: np.ndarray) -> np.ndarray:
        raw = _planes(model, image)
        return np.concatenate([raw, raw / np.maximum(scale, 1e-6)])

    def run(row: tuple[int, MVTecSample]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        idx, sample = row
        image = _image(adapter, sample)
        clean = np.zeros((len(MODES), 10))
        skipped = 0
        for j, mode in enumerate(MODES):
            try:
                clean[j] = features(prepare(change(image, mode))).max(axis=(1, 2))
            except UnsafeInputError as exc:
                if j == 0 or exc.code not in REVIEW_CODES:
                    raise
                skipped += 1
        scores = np.zeros((2, 10))
        inside = np.zeros((2, 10), bool)
        pose = frame(image, model.cfg)
        for j, kind in enumerate(DAMAGE):
            modified, mask = wear(image, pose, idx, kind)
            view = aligned(modified, model.base.base.light, model.cfg)
            fields = features(view.image)
            truth = cv.warpAffine(
                mask.astype(np.uint8),
                view.transform,
                view.image.shape[::-1],
                flags=cv.INTER_NEAREST,
            )
            y, x = np.unravel_index(fields.reshape(10, -1).argmax(axis=1), (H, W))
            inside[j] = truth[Y0 + y * STEP, X0 + x * STEP] > 0
            scores[j] = fields.max(axis=(1, 2))
        return clean, scores, inside, skipped

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run, enumerate(samples)))
    a, b, c, held = zip(*rows, strict=True)
    report = evaluate(np.stack(a), np.stack(b), np.stack(c))
    report["control_views"] = len(rows) * len(MODES)
    report["unscorable_controls"] = sum(held)
    return report
