"""Rigid registration from part geometry, independent of defect scores."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians, sin, sqrt

import cv2 as cv
import numpy as np

from ..errors import UnsafeInputError

NUT = "metal_nut"
SCREW = "screw"
GRID = "grid"
PROFILES = (NUT, SCREW, GRID)


@dataclass(frozen=True)
class Config:
    references: int = 6
    shortlist: int = 3
    min_calibration: int = 40
    max_scale_delta: float = 0.12
    min_overlap: float = 0.65
    min_iou: float = 0.78
    min_margin: float = 0.002
    min_sharpness: float = 2.5
    pose_size: int = 224
    top_fraction: float = 0.001
    pixel_floor: float = 9.0
    reference_quantile: float = 0.998
    latency_budget_ms: float = 2000.0


def reject(reason: str) -> UnsafeInputError:
    return UnsafeInputError(reason, code="MODEL_ABSTAINED", details={"route": "needs_review"})


def gray(image: np.ndarray) -> np.ndarray:
    return np.asarray(cv.cvtColor(image, cv.COLOR_RGB2GRAY))


@dataclass(frozen=True)
class Part:
    mask: np.ndarray
    small: np.ndarray
    center: np.ndarray
    angle: float
    size: float
    signature: np.ndarray
    symmetry: int


@dataclass(frozen=True)
class Pose:
    """Transform from the reference into inspection coordinates."""

    matrix: np.ndarray
    iou: float
    margin: float
    scale: float
    angle: float
    refined: bool


def _axis(contour: np.ndarray) -> tuple[np.ndarray, float]:
    m = cv.moments(contour)
    center = np.array([m["m10"], m["m01"]]) / m["m00"]
    angle = degrees(atan2(2 * m["mu11"], m["mu20"] - m["mu02"])) / 2
    return center, angle


def describe(image: np.ndarray, profile: str, cfg: Config) -> Part:
    """Separate the stock from its background. Keep the central bore for a nut."""
    h, w = image.shape[:2]
    if min(h, w) < 96 or w != h:
        raise reject("Expected a square, high-resolution part view")
    if profile not in (NUT, SCREW):
        raise UnsafeInputError("Unknown part profile", code="SCHEMA_INVALID")
    g = gray(image)
    if float(cv.Laplacian(g, cv.CV_32F).std()) < cfg.min_sharpness:
        raise reject("Insufficient focus")
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    background = float(np.median(border))
    nut = profile == NUT
    threshold, _ = cv.threshold(g, 0, 255, cv.THRESH_OTSU)
    if nut:
        binary = g > max(background + 15, min(background + 32, threshold))
    else:
        binary = g < min(background - 20, threshold + 10)
    k = 2 * max(1, round(w * 0.007)) + 1
    filled = cv.morphologyEx(
        binary.astype(np.uint8), cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    )
    contours, hierarchy = cv.findContours(filled, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        raise reject("No foreground contour")
    idx = max(range(len(contours)), key=lambda j: cv.contourArea(contours[j]))
    main = contours[idx]
    area = cv.contourArea(main)
    frac = area / (w * h)
    if not (0.04 < frac < 0.83):
        raise reject("Implausible foreground size")
    mask = cv.drawContours(np.zeros_like(g), [main], 0, 1, cv.FILLED)
    center, angle = _axis(main)
    _, sides, box_angle = cv.minAreaRect(main)
    ratio = max(sides) / max(1, min(sides))
    if nut:
        holes = [c for i, c in enumerate(contours) if hierarchy[0, i, 3] == idx]
        if not holes or ratio > 1.45:
            raise reject("Missing central bore or nut outline")
        bore = max(holes, key=cv.contourArea)
        if not 0.02 < cv.contourArea(bore) / area < 0.35:
            raise reject("Implausible bore area")
        bore_center, _ = _axis(bore)
        if np.linalg.norm(bore_center - center) > 0.10 * w:
            raise reject("Off-center bore")
        cv.drawContours(mask, [bore], 0, 0, cv.FILLED)
        center = (bore_center + center) * 0.5
        angle = float(box_angle)
    elif not 1.75 < ratio < 9:
        raise reject("Missing elongated axis")
    # A cheaply measured heading, not a class label, controls retrieval.
    order = 4 if nut else 2
    theta = radians(angle * order)
    sig = np.array([cos(theta), sin(theta), 4 * frac, 0.25 * ratio])
    small = cv.resize(
        mask.astype(np.float32), (cfg.pose_size, cfg.pose_size), interpolation=cv.INTER_AREA
    )
    return Part(mask, small, center, angle, sqrt(area) if nut else max(sides), sig, order)


def _iou(reference: np.ndarray, target: np.ndarray, m: np.ndarray) -> float:
    h, w = target.shape
    warp = cv.warpAffine(reference, m, (w, h), flags=cv.INTER_LINEAR)
    return float(np.minimum(warp, target).sum() / max(1.0, float(np.maximum(warp, target).sum())))


def register(ref: Part, img: Part, cfg: Config) -> Pose:
    if ref.mask.shape != img.mask.shape:
        raise UnsafeInputError("Part views differ in size", code="IMAGE_DIMENSION_MISMATCH")
    factor = cfg.pose_size / ref.mask.shape[1]
    scale = img.size / ref.size
    if abs(scale - 1) > cfg.max_scale_delta:
        raise reject("Scale outside profile")
    center = (ref.center + 0.5) * factor - 0.5
    target = (img.center + 0.5) * factor - 0.5
    options = []
    for k in range(ref.symmetry):
        angle = ref.angle - img.angle + 360 * k / ref.symmetry
        initial = cv.getRotationMatrix2D(tuple(center), angle, scale)
        initial[:, 2] += target - center
        # Native masks avoid an artificial orientation preference caused by
        # interpolating an already downsampled symmetric contour twice.
        native = cv.getRotationMatrix2D(tuple(ref.center), angle, scale)
        native[:, 2] += img.center - ref.center
        score_native = _iou(ref.mask, img.mask, native)
        options.append((score_native, initial))
    options.sort(key=lambda pair: pair[0], reverse=True)
    best, m = options[0]
    margin = best - options[1][0]
    score = _iou(ref.small, img.small, m)
    # ECC estimates a rigid correction in the already scaled inspection frame.
    # It cannot introduce shear, anisotropy or a new reflection.
    h, w = img.small.shape
    prewarped = cv.warpAffine(ref.small, m, (w, h))
    refined = False
    try:
        _, delta = cv.findTransformECC(
            prewarped,
            img.small,
            np.eye(2, 3, dtype=np.float32),
            cv.MOTION_EUCLIDEAN,
            (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 12, 1e-5),
            np.ones_like(img.small, dtype=np.uint8),
            3,
        )
        if (
            np.isfinite(delta).all()
            and abs(delta[0, 1]) < 0.10
            and np.linalg.norm(delta[:, 2]) < w * 0.09
        ):
            proposal = delta @ np.vstack([m, [0.0, 0.0, 1.0]])
            quality = _iou(ref.small, img.small, proposal)
            if quality > score:
                m, score, refined = proposal, quality, True
    except cv.error:
        # Only an independently accepted contour fit can survive a failed refinement.
        pass
    m[:, 2] = (m[:, 2] + 0.5 - m[:, :2] @ np.array([0.5, 0.5])) / factor
    # Convert pixel-center coordinates between the reduced and native frame.
    m[:, 2] += m[:, :2] @ np.array([0.5, 0.5]) - 0.5
    return Pose(
        m, score, margin, hypot(m[0, 0], m[0, 1]), degrees(atan2(m[0, 1], m[0, 0])), refined
    )
