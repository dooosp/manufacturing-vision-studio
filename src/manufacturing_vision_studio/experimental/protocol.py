"""Stable train-only partitions and enrollment. Test data is inaccessible here."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..adapters import MVTecADAdapter, MVTecSample, MVTecSummary
from ..canonical import canonical_json_hash
from ..errors import UnsafeInputError
from ..mvtec_eval import REVIEW_CODES, _image
from .appearance import Appearance
from .detector import Detector, Reference, farthest, geometry
from .geometry import PROFILES, Config, Part
from .grid import Lattice, patch_residual

Samples = tuple[MVTecSample, ...]


@dataclass(frozen=True)
class Partitions:
    reference: Samples
    development: Samples
    calibration: Samples

    def summary(self) -> dict[str, Any]:
        return {
            key: {
                "images": len(group),
                "pixel_set_sha256": canonical_json_hash([s.pixel_sha256 for s in group]),
            }
            for key, group in (
                ("reference", self.reference),
                ("development", self.development),
                ("calibration", self.calibration),
            )
        }

    def check_test(self, test: MVTecSummary) -> None:
        seen = {
            s.pixel_sha256
            for group in (self.reference, self.development, self.calibration)
            for s in group
        }
        if (
            test.split != "test"
            or test.category != self.reference[0].category
            or any(s.pixel_sha256 in seen for s in test.samples)
        ):
            raise UnsafeInputError("Test partition conflicts with training", code="SCHEMA_INVALID")


def partition(train: MVTecSummary) -> Partitions:
    if (
        train.category not in PROFILES
        or train.split != "train"
        or any(
            s.defect_type != "good" or s.split != "train" or s.category != train.category
            for s in train.samples
        )
    ):
        raise UnsafeInputError("Expected train/good samples for one profile", code="SCHEMA_INVALID")
    by_pixels: dict[str, MVTecSample] = {}
    for s in sorted(train.samples, key=lambda s: s.image_sha256):
        by_pixels.setdefault(s.pixel_sha256, s)
    samples = tuple(by_pixels.values())
    n = len(samples)
    if n < 15:
        raise UnsafeInputError("Insufficient unique normal images", code="EVIDENCE_INCOMPLETE")
    return Partitions(
        samples[: 4 * n // 10], samples[4 * n // 10 : 7 * n // 10], samples[7 * n // 10 :]
    )


def enroll(adapter: MVTecADAdapter, pool: Samples, cfg: Config) -> tuple[Detector, dict[str, int]]:
    if (
        not pool
        or len({s.pixel_sha256 for s in pool}) != len(pool)
        or any(
            s.category != pool[0].category or s.split != "train" or s.defect_type != "good"
            for s in pool
        )
    ):
        raise UnsafeInputError("Invalid reference pool", code="SCHEMA_INVALID")
    profile = pool[0].category
    signatures = []
    eligible = []
    rejected: Counter[str] = Counter()
    for sample in pool:
        try:
            g = geometry(_image(adapter, sample), profile, cfg)
        except UnsafeInputError as exc:
            if exc.code not in REVIEW_CODES:
                raise
            rejected[exc.message] += 1
            continue
        signatures.append(g.signature)
        eligible.append(sample)
    refs = []
    for i in farthest(signatures, cfg.references):
        sample = eligible[i]
        image = _image(adapter, sample)
        refs.append(Reference(sample.pixel_sha256, image, geometry(image, profile, cfg)))

    def normals() -> Iterator[tuple[np.ndarray, Part | None]]:
        for sample in eligible:
            img = _image(adapter, sample)
            geo = geometry(img, profile, cfg)
            yield img, geo if isinstance(geo, Part) else None

    normal = Appearance.fit(normals())
    # The lattice's normal phase jitter sets the scale of the repeated-patch
    # channel. Learn from reference images only. Never normalize on a defect.
    limits = []
    for ref in refs:
        if isinstance(ref.geometry, Lattice):
            residual, valid = patch_residual(ref.image, ref.geometry)
            if not valid.any():
                raise UnsafeInputError("Empty grid reference support", code="EVIDENCE_INCOMPLETE")
            limits.append(float(np.quantile(residual[valid], cfg.reference_quantile)))
    weight = cfg.pixel_floor / max(1.0, float(np.quantile(limits, 0.95))) if limits else None
    return Detector(
        profile,
        tuple(refs),
        cfg,
        normal,
        canonical_json_hash([s.pixel_sha256 for s in eligible]),
        weight,
    ), dict(rejected)
