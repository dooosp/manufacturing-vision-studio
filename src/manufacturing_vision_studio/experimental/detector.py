"""Category-specific, opt-in anomaly detection in native inspection coordinates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2 as cv
import numpy as np

from ..alignment import AlignmentTrace
from ..canonical import canonical_json_hash
from ..errors import UnsafeInputError
from ..model import AlignedPhotometricAnomalyModel
from ..mvtec_eval import REVIEW_CODES, Prediction, predict
from .appearance import Appearance, ridges
from .geometry import GRID, NUT, Config, Part, Pose, describe, gray, register, reject
from .grid import Lattice, lattice, patch_residual


@dataclass(frozen=True)
class Reference:
    key: str
    image: np.ndarray
    geometry: Part | Lattice


@dataclass
class Attempt:
    """One image, possibly with several reference candidates."""

    trace: AlignmentTrace
    tried: int = 0
    iou: float | None = None
    margin: float | None = None
    lattice_strength: float | None = None
    reference_index: int | None = None
    failure: str | None = None


def geometry(image: np.ndarray, profile: str, cfg: Config) -> Part | Lattice:
    if profile == GRID:
        # Resolve the two periodic directions independently of the optical
        # focus check. A smooth sinusoid has a pitch but is unsafe to inspect.
        if float(cv.Laplacian(gray(image), cv.CV_32F).std()) < cfg.min_sharpness:
            raise reject("Insufficient focus")
        return lattice(image, cfg)
    return describe(image, profile, cfg)


def farthest(signatures: list[np.ndarray], count: int) -> list[int]:
    """Diversify a bank without using test images or anomaly predictions."""
    if count < 1 or len(signatures) < count:
        raise reject("Insufficient distinct reference images")
    features = np.stack(signatures)
    selected = [0]
    distances = np.full(len(features), np.inf)
    while len(selected) < count:
        distances = np.minimum(distances, np.sum((features - features[selected[-1]]) ** 2, axis=1))
        distances[selected] = -1
        selected.append(int(distances.argmax()))
    return selected


def _score_map(residual: np.ndarray, valid: np.ndarray, cfg: Config, floor: float) -> Prediction:
    values = residual[valid]
    if not values.size or not np.isfinite(values).all():
        raise reject("No finite residual support")
    center = float(np.median(values))
    mad = float(np.median(np.abs(values - center)))
    threshold = max(floor, center + 5.0 * 1.4826 * mad)
    _, labels, stats, _ = cv.connectedComponentsWithStats(
        ((residual >= threshold) & valid).astype(np.uint8)
    )
    keep = stats[:, cv.CC_STAT_AREA] >= 8
    keep[0] = False
    n = max(1, int(np.ceil(values.size * cfg.top_fraction)))
    score = float(np.partition(values, -n)[-n:].mean())
    return Prediction(score, residual, valid, keep[labels])


def _part_residual(
    ref: Reference,
    image: np.ndarray,
    part: Part,
    fit: Pose,
    cfg: Config,
    attempt: Attempt,
    profile: str,
    normal: Appearance,
) -> Prediction:
    h, w = part.mask.shape

    def warp(arr: np.ndarray) -> np.ndarray:
        return np.asarray(cv.warpAffine(arr, fit.matrix, (w, h)))

    if not isinstance(ref.geometry, Part):
        raise reject("Part model requires a contour")
    common = warp(np.ones((h, w), np.float32)) == 1
    common = cv.erode(common.astype(np.uint8), np.ones((7, 7), np.uint8), borderValue=0) > 0
    attempt.trace.overlap = float(common.mean())
    if attempt.trace.overlap < cfg.min_overlap:
        raise reject("Not enough shared area")
    aligned = warp(ref.geometry.mask.astype(np.float32)) >= 0.5
    union = aligned | (part.mask > 0)
    valid = common & (cv.dilate(union.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0)
    interior = (
        cv.erode((aligned & (part.mask > 0)).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    )
    if not interior.any() or valid.sum() < 0.85 * union.sum():
        raise reject("Incomplete part coverage")
    a = warp(gray(ref.image)).astype(np.float32)
    b = gray(image).astype(np.float32)

    # Detect local defects on metal without treating shading as a scratch.
    def highpass(g: np.ndarray) -> np.ndarray:
        return g - cv.GaussianBlur(g, (0, 0), 4)

    fine = np.abs(highpass(b) - highpass(a))
    contrast = cv.blur(fine, (3, 3))
    residual = np.where(interior, contrast, 0.0)
    # Signed silhouette disagreement is tolerant of small segmentation errors.
    missing = (~(part.mask > 0)) & aligned
    extra = (~aligned) & (part.mask > 0)
    discrepancy = np.maximum(
        cv.distanceTransform(missing.astype(np.uint8), cv.DIST_L2, 5),
        cv.distanceTransform(extra.astype(np.uint8), cv.DIST_L2, 5),
    )
    multiplier = 3.0 if profile == NUT else 1.5
    # Shape, surface novelty and paired edges use different physical scales.
    # Put them in comparable units before top-tail pooling.
    residual = np.maximum(residual * 0.14, discrepancy * multiplier * 0.25)
    residual = np.maximum(residual, normal.distance(image, part))
    residual = np.maximum(residual, ridges(b) * interior)
    residual[~valid] = 0
    return _score_map(residual, valid, cfg, cfg.pixel_floor)


@dataclass(frozen=True)
class Detector:
    profile: str
    refs: tuple[Reference, ...]
    cfg: Config
    normal: Appearance
    pool_hash: str
    lattice_weight: float | None

    def binding(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "normal_pool_sha256": self.pool_hash,
            "lattice_weight": self.lattice_weight,
            "fit_sha256": canonical_json_hash(
                {
                    "centers": {str(k): x.tolist() for k, x in self.normal.centers.items()},
                    "precision": {str(k): x.tolist() for k, x in self.normal.precision.items()},
                    "lattice_weight": self.lattice_weight,
                }
            ),
            "config_sha256": canonical_json_hash(asdict(self.cfg)),
            "reference_set_sha256": canonical_json_hash([r.key for r in self.refs]),
        }

    def infer(
        self, image: np.ndarray, attempt: Attempt, *, improved: bool, multiple: bool
    ) -> Prediction:
        """Use the same shortlist for the legacy and proposed registration arms."""
        try:
            return self._infer(image, attempt, improved, multiple)
        except UnsafeInputError as exc:
            if exc.code in REVIEW_CODES:
                attempt.failure = exc.message
            raise

    def _infer(
        self, image: np.ndarray, attempt: Attempt, improved: bool, multiple: bool
    ) -> Prediction:
        cfg = self.cfg
        if not self.refs or image.shape != self.refs[0].image.shape:
            raise UnsafeInputError("Inconsistent view size", code="IMAGE_DIMENSION_MISMATCH")
        target = geometry(image, self.profile, cfg) if (multiple or improved) else None
        indices = [0]
        if multiple and target is not None:
            query = target.signature
            indices = sorted(
                range(len(self.refs)),
                key=lambda i: float(np.linalg.norm(self.refs[i].geometry.signature - query)),
            )[: cfg.shortlist]
        if not improved:
            if not multiple:
                attempt.tried = 1
                attempt.reference_index = 0
                return predict(
                    AlignedPhotometricAnomalyModel(), self.refs[0].image, image, trace=attempt.trace
                )
            return self._legacy_multiple(image, indices, attempt)
        if isinstance(target, Lattice):
            attempt.lattice_strength = target.strength
            for i in indices:
                attempt.tried += 1
                refgrid = self.refs[i].geometry
                if not isinstance(refgrid, Lattice):
                    raise reject("Lattice model requires repeating patches")
                ratio = target.signature[2:4] / refgrid.signature[2:4]
                if (
                    np.max(np.abs(ratio - 1)) <= cfg.max_scale_delta
                    and abs(target.signature[4] - refgrid.signature[4]) < 0.15
                ):
                    attempt.reference_index = i
                    residual, valid = patch_residual(image, target)
                    attempt.trace.overlap = float(valid.mean())
                    if attempt.trace.overlap < cfg.min_overlap:
                        raise reject("Not enough local patch support")
                    if self.lattice_weight is None:
                        raise reject("Missing normal lattice scale")
                    residual = np.maximum(
                        residual * self.lattice_weight, self.normal.distance(image, None)
                    )
                    residual = np.maximum(residual, ridges(gray(image)))
                    residual[~valid] = 0
                    return _score_map(residual, valid, cfg, cfg.pixel_floor)
            raise reject("Lattice spacing or angle outside profile")
        if not isinstance(target, Part):
            raise reject("Missing pose")
        choices = []
        for i in indices:
            attempt.tried += 1
            geom = self.refs[i].geometry
            if not isinstance(geom, Part):
                raise reject("Part model requires a contour")
            try:
                pose = register(geom, target, cfg)
            except UnsafeInputError as exc:
                if exc.code not in REVIEW_CODES:
                    raise
                continue
            choices.append((i, pose))
        if not choices:
            raise reject("Scale outside profile")
        accepted = [x for x in choices if x[1].iou >= cfg.min_iou and x[1].margin >= cfg.min_margin]
        idx, fit = max(accepted or choices, key=lambda x: x[1].iou)
        attempt.iou, attempt.margin = fit.iou, fit.margin
        attempt.trace.scale, attempt.trace.angle = fit.scale, fit.angle
        if fit.iou < cfg.min_iou:
            raise reject("Insufficient contour agreement")
        if fit.margin < cfg.min_margin:
            raise reject("Ambiguous part orientation")
        attempt.reference_index = idx
        return _part_residual(
            self.refs[idx], image, target, fit, cfg, attempt, self.profile, self.normal
        )

    def _legacy_multiple(
        self, image: np.ndarray, indices: list[int], attempt: Attempt
    ) -> Prediction:
        best: Prediction | None = None
        best_correlation = -1.0
        for i in indices:
            attempt.tried += 1
            trace = AlignmentTrace()
            try:
                p = predict(
                    AlignedPhotometricAnomalyModel(), self.refs[i].image, image, trace=trace
                )
            except UnsafeInputError as exc:
                if exc.code not in REVIEW_CODES:
                    raise
                if best is None:
                    attempt.trace = trace
                continue
            quality = trace.correlation
            if quality is not None and quality > best_correlation:
                best, best_correlation = p, quality
                attempt.trace, attempt.reference_index = trace, i
        if best is None:
            raise reject("All shortlisted legacy alignments failed")
        return best
