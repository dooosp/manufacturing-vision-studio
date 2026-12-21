"""Similarity registration and noise-aware residuals in reference coordinates."""

from dataclasses import dataclass
from math import atan2, degrees, hypot
from threading import Lock

import cv2 as cv
import numpy as np

from .errors import UnsafeInputError
from .model import AlignedConfig, AlignedRegistration

# One CPU thread keeps reductions stable across runs on the same build.
cv.setNumThreads(1)
_rng_lock = Lock()


@dataclass
class AlignmentTrace:
    """Optional diagnostics for one attempt. Never serialized in inspection evidence."""

    reference_keypoints: int | None = None
    input_keypoints: int | None = None
    matches: int | None = None
    inliers: int | None = None
    inlier_ratio: float | None = None
    spread_x: float | None = None
    spread_y: float | None = None
    orb_seed: bool | None = None
    ecc_converged: bool | None = None
    distortion: float | None = None
    angle: float | None = None
    scale: float | None = None
    overlap: float | None = None
    correlation: float | None = None
    rejection: str | None = None


@dataclass(frozen=True)
class Measurement:
    registered: np.ndarray
    valid: np.ndarray
    residual: np.ndarray
    mask: np.ndarray
    transform: np.ndarray
    registration: AlignedRegistration


def _abstain(message: str) -> UnsafeInputError:
    return UnsafeInputError(message, code="ALIGNMENT_FAILED", details={"route": "needs_review"})


def _match(
    ref: np.ndarray, img: np.ndarray, cfg: AlignedConfig, trace: AlignmentTrace | None = None
) -> tuple[np.ndarray | None, float]:
    # ORB and RANSAC both use OpenCV's RNG. Re-seed on every invocation.
    with _rng_lock:
        cv.setRNGSeed(cfg.seed)
        detector = cv.ORB.create(nfeatures=1800, edgeThreshold=12, fastThreshold=8)
        a, desc_a = detector.detectAndCompute(ref, None)
        b, desc_b = detector.detectAndCompute(img, None)
        if trace is not None:
            trace.reference_keypoints, trace.input_keypoints = len(a), len(b)
            trace.orb_seed = False
        if desc_a is None or desc_b is None:
            return None, 0.0
        pairs = sorted(
            cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True).match(desc_a, desc_b),
            key=lambda m: (m.distance, m.queryIdx, m.trainIdx),
        )
        if trace is not None:
            trace.matches = len(pairs)
        if len(pairs) < cfg.min_inliers:
            return None, 0.0
        src = np.asarray([a[m.queryIdx].pt for m in pairs], dtype=np.float32)
        dst = np.asarray([b[m.trainIdx].pt for m in pairs], dtype=np.float32)
        affine, hits = cv.estimateAffinePartial2D(
            src, dst, method=cv.RANSAC, ransacReprojThreshold=2.5, maxIters=1500
        )
    if affine is None or hits is None:
        return None, 0.0
    ratio = float(hits.mean())
    spread = np.ptp(src[hits.ravel() > 0], axis=0) if hits.any() else np.zeros(2)
    if trace is not None:
        trace.inliers, trace.inlier_ratio = int(hits.sum()), ratio
        trace.spread_x, trace.spread_y = (float(x) for x in spread)
    if (
        hits.sum() < cfg.min_inliers
        or ratio < cfg.min_inlier_ratio
        or min(spread) < min(ref.shape) * 0.08
    ):
        return None, ratio
    if trace is not None:
        trace.orb_seed = True
    return affine.astype(np.float32), ratio


def _pose(
    ref: np.ndarray, img: np.ndarray, cfg: AlignedConfig, trace: AlignmentTrace | None = None
) -> tuple[np.ndarray, str, float]:
    if min(ref.shape) < 48 or min(ref.std(), img.std()) < 3:
        raise _abstain("Insufficient image structure")
    seed, ratio = _match(ref, img, cfg, trace)
    method = "orb-ransac"
    if seed is None:
        # ECC can recover small, highly correlated motions on low-keypoint parts.
        method = "ecc"
        seed = np.eye(2, 3, dtype=np.float32)
    # Fit affine at reduced resolution then project back to a similarity, discarding shear.
    factor = min(1.0, 640 / max(ref.shape))
    small = [
        cv.resize(im, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA) for im in (ref, img)
    ]
    initial = seed.copy()
    initial[:, 2] *= factor
    # Exclude the frame perimeter and the reference footprint boundary from ECC.
    # Otherwise crop/padding gradients can pull the fit away from the part edges.
    h, w = small[1].shape
    margin = max(4, round(0.05 * min(h, w)))
    interior = np.zeros((h, w), dtype=np.uint8)
    interior[margin:-margin, margin:-margin] = 1
    fit_mask = interior & cv.warpAffine(interior, initial, (w, h), flags=cv.INTER_NEAREST)
    try:
        _, warped = cv.findTransformECC(
            small[0],
            small[1],
            initial,
            cv.MOTION_AFFINE,
            (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 60, 1e-6),
            fit_mask,
            5,
        )
    except cv.error:
        if trace is not None:
            trace.ecc_converged = False
        if method == "ecc":
            raise _abstain("No stable geometric alignment") from None
        return seed, method, ratio
    a = (warped[0, 0] + warped[1, 1]) / 2
    b = (warped[0, 1] - warped[1, 0]) / 2
    linear = np.array([[a, b], [-b, a]], dtype=np.float32)
    if trace is not None:
        trace.ecc_converged = True
        if np.isfinite(warped).all():
            trace.distortion = float(np.max(np.abs(linear - warped[:, :2])))
    if not np.isfinite(warped).all() or np.max(np.abs(linear - warped[:, :2])) > 0.035:
        raise _abstain("Affine distortion exceeds similarity model")
    center = np.asarray(small[0].shape[::-1], dtype=np.float32) / 2
    shift = (warped[:, 2] + (warped[:, :2] - linear) @ center) / factor
    matrix = np.column_stack((linear, shift)).astype(np.float32)
    return matrix, ("orb-ransac+ecc" if method != "ecc" else method), ratio


def _photometry(ref: np.ndarray, img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    # Fit ref = gain * img + offset, trimming outliers and saturated samples.
    keep = valid & (img > 3) & (img < 252) & (ref > 3) & (ref < 252)
    x = img[keep].astype(np.float64)
    y = ref[keep].astype(np.float64)
    step = max(1, x.size // 50000)
    x, y = x[::step], y[::step]
    gain, offset = 1.0, float(np.median((ref - img)[valid]))
    for _ in range(3):
        if x.size < 64 or x.std() < 4:
            break
        gain = float(np.clip(((x - x.mean()) * (y - y.mean())).mean() / x.var(), 0.5, 2.0))
        offset = float(np.median(y - gain * x))
        diff = np.abs(y - (gain * x + offset))
        good = diff <= max(4, 4 * float(np.median(diff)))
        x, y = x[good], y[good]
    normalized = img * gain + offset
    # Match clipped highlights/shadows without generating artificial edges.
    target = np.clip(ref, offset, 255 * gain + offset)
    delta = np.clip(normalized - target, -16, 16) * valid
    weights = cv.GaussianBlur(valid.astype(np.float32), (0, 0), 14)
    shading = cv.GaussianBlur(delta, (0, 0), 14) / np.maximum(weights, 0.1)
    return np.where(valid, np.clip(normalized + ref - target - shading, 0, 255), ref).astype(
        np.float32
    )


def measure(
    reference: np.ndarray,
    inspection: np.ndarray,
    cfg: AlignedConfig,
    *,
    trace: AlignmentTrace | None = None,
) -> Measurement:
    try:
        return _measure(reference, inspection, cfg, trace)
    except UnsafeInputError as exc:
        if trace is not None:
            trace.rejection = exc.message
        raise


def _measure(
    reference: np.ndarray, inspection: np.ndarray, cfg: AlignedConfig, trace: AlignmentTrace | None
) -> Measurement:
    if reference.shape != inspection.shape:
        raise UnsafeInputError("Image sizes differ", code="IMAGE_DIMENSION_MISMATCH")
    h, w = reference.shape[:2]
    ref = cv.cvtColor(reference, cv.COLOR_RGB2GRAY)
    img = cv.cvtColor(inspection, cv.COLOR_RGB2GRAY)
    m, method, ratio = _pose(ref, img, cfg, trace)
    scale = hypot(m[0, 0], m[0, 1])
    angle = degrees(atan2(m[0, 1], m[0, 0]))
    if trace is not None:
        trace.angle, trace.scale = angle, scale
    if abs(angle) > cfg.max_angle or abs(scale - 1) > cfg.max_scale_delta:
        raise _abstain("Rotation or scale is out of range")
    flags = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    registered = cv.warpAffine(inspection, m, (w, h), flags=flags)
    valid = cv.warpAffine(np.ones((h, w), np.uint8) * 255, m, (w, h), flags=flags) == 255
    valid = cv.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8), borderValue=0) > 0
    overlap = float(valid.mean())
    if trace is not None:
        trace.overlap = overlap
    if overlap < cfg.min_overlap:
        raise _abstain("Not enough shared area")
    r = ref.astype(np.float32)
    y = cv.cvtColor(registered, cv.COLOR_RGB2GRAY).astype(np.float32)
    a = r[valid].astype(np.float64)
    b = y[valid].astype(np.float64)
    if min(a.std(), b.std()) < 3:
        raise _abstain("No shared texture")
    corr = float(np.corrcoef(a, b)[0, 1])
    if trace is not None and np.isfinite(corr):
        trace.correlation = corr
    if not np.isfinite(corr) or corr < max(cfg.min_correlation, 0.90 if method == "ecc" else 0):
        raise _abstain("Low post-registration correlation")
    norm = _photometry(r, y, valid)
    smooth = [cv.bilateralFilter(cv.medianBlur(x, 3), 5, 24, 2) for x in (r, norm)]

    def gradient(x: np.ndarray) -> np.ndarray:
        # Some optimized magnitude kernels round their scalar prefix differently
        # from the vector body. Give both passes the same destination alignment,
        # independent of allocations made by tracing or another inspection.
        gx = cv.Sobel(x, cv.CV_32F, 1, 0)
        gy = cv.Sobel(x, cv.CV_32F, 0, 1)
        storage = np.empty(x.size + 15, dtype=np.float32)
        start = (-storage.ctypes.data % 64) // storage.itemsize
        output = storage[start : start + x.size].reshape(x.shape)
        return np.asarray(cv.magnitude(gx, gy, output)) / 4

    grad = gradient(smooth[0])
    # Suppress interpolation halos on existing edges while keeping newly added lines.
    edges = cv.dilate(grad, np.ones((3, 3), np.uint8))
    residual = (np.abs(smooth[0] - smooth[1]) + 0.35 * np.abs(gradient(smooth[1]) - grad)) / (
        1 + edges / 28
    )
    residual[~valid] = 0
    values = residual[valid]
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    threshold = max(cfg.min_residual, median + cfg.noise_factor * 1.4826 * mad)
    _, labels, stats, _ = cv.connectedComponentsWithStats((residual >= threshold).astype(np.uint8))
    accepted = stats[:, cv.CC_STAT_AREA] >= cfg.min_area
    accepted[0] = False
    mask = accepted[labels]
    center = np.array([w / 2, h / 2])
    dx, dy = m[:, :2] @ center + m[:, 2] - center
    registration = AlignedRegistration(
        round(float(dx), 6),
        round(float(dy), 6),
        round(float(np.mean(np.abs(norm[valid] - a))), 8),
        round(angle, 6),
        round(scale, 8),
        method,
        round(ratio, 8),
        round(corr, 8),
        round(overlap, 8),
    )
    return Measurement(registered, valid, residual, mask, m, registration)
