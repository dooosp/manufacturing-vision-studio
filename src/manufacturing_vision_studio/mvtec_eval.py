"""Local paired evaluation. No external media, sample paths or individual scores are exported."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import cv2 as cv
import numpy as np

from .adapters import MVTEC_LICENSE_ID, MVTecADAdapter, MVTecSample, MVTecSummary
from .alignment import AlignmentTrace, measure
from .errors import UnsafeInputError
from .model import AlignedPhotometricAnomalyModel, DeterministicDifferenceModel
from .pipelines import Model, configuration

BINS = 65536
REVIEW_CODES = {"MODEL_ABSTAINED", "ALIGNMENT_FAILED"}


def roc(pos: np.ndarray, neg: np.ndarray) -> dict[str, Any]:
    """Histograms ascend by score. Group ties and give tied pairs half credit."""
    p, n = int(pos.sum()), int(neg.sum())
    if not p or not n:
        return {"auroc": None, "fpr_at_95_tpr": None, "reason": "both classes required"}
    below = np.cumsum(neg, dtype=np.float64) - neg
    auc = float(np.sum(pos * (below + 0.5 * neg)) / (p * n))
    idx = np.flatnonzero(np.cumsum(pos[::-1]) >= 0.95 * p)[0]
    return {"auroc": auc, "fpr_at_95_tpr": float(np.cumsum(neg[::-1])[idx] / n)}


@dataclass
class Prediction:
    score: float
    residual: np.ndarray
    valid: np.ndarray
    mask: np.ndarray


def predict(
    model: Model, ref: np.ndarray, img: np.ndarray, *, trace: AlignmentTrace | None = None
) -> Prediction:
    """Map model outputs back to original inspection pixels before scoring."""
    h, w = img.shape[:2]
    if ref.shape != img.shape:
        raise UnsafeInputError("Image dimensions differ", code="IMAGE_DIMENSION_MISMATCH")
    if isinstance(model, DeterministicDifferenceModel):
        dx, dy, _ = model._register(ref, img)
        transform = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
        aligned = cv.warpAffine(
            img, transform, (w, h), flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP
        )
        valid = (
            cv.warpAffine(
                np.ones((h, w), np.uint8),
                transform,
                (w, h),
                flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP,
            )
            > 0
        )
        residual = np.max(cv.absdiff(ref, aligned), axis=2).astype(np.float32)
        mask = residual >= model.config.difference_threshold
    else:
        m = measure(ref, img, model.config, trace=trace)
        transform, valid, residual, mask = m.transform, m.valid, m.residual, m.mask
    values = residual[valid]
    if not values.size:
        raise UnsafeInputError("No valid pixels", code="MODEL_ABSTAINED")
    k = max(1, int(np.ceil(values.size * 0.001)))
    score = float(np.partition(values, -k)[-k:].mean())

    def to_input(arr: np.ndarray) -> np.ndarray:
        return np.asarray(cv.warpAffine(arr, transform, (w, h), flags=cv.INTER_NEAREST))

    return Prediction(
        score,
        to_input(residual),
        to_input(valid.astype(np.uint8)) > 0,
        to_input(mask.astype(np.uint8)) > 0,
    )


def operating_point(
    rows: list[tuple[bool, float, str]], threshold: float | None, total: int, review: int, cost: int
) -> dict[str, Any]:
    if threshold is None:
        return {
            "threshold": None,
            "needs_review": total,
            "needs_review_rate": 1.0,
            "automatic_cost_per_request": 0.0,
            "fn": 0,
            "fp": 0,
            "reason": "no usable normal calibration",
        }
    fp = Counter(kind for truth, s, kind in rows if not truth and s > threshold)
    fn = Counter(kind for truth, s, kind in rows if truth and s <= threshold)
    return {
        "threshold": threshold,
        "fp": sum(fp.values()),
        "fn": sum(fn.values()),
        "missed_by_type": dict(fn),
        "false_alerts_by_type": dict(fp),
        "automatic_cost_per_request": (cost * sum(fn.values()) + sum(fp.values())) / total,
        "needs_review": review,
        "needs_review_rate": review / total,
    }


@dataclass
class Scores:
    rows: list[tuple[bool, float, str]] = field(default_factory=list)
    bins: np.ndarray = field(default_factory=lambda: np.zeros((2, BINS), dtype=np.int64))
    tp: int = 0
    fp: int = 0
    fn: int = 0
    total: int = 0
    excluded_defect_pixels: int = 0

    def add(self, p: Prediction, truth: np.ndarray, kind: str, valid: np.ndarray) -> None:
        self.rows.append((kind != "good", p.score, kind))
        self.total += truth.size
        self.excluded_defect_pixels += int((truth & ~valid).sum())
        self.tp += int((truth & valid & p.mask).sum())
        self.fp += int((~truth & valid & p.mask).sum())
        self.fn += int((truth & valid & ~p.mask).sum())
        # Streaming quantized residuals keep memory independent of test-set size.
        idx = np.clip(np.rint(p.residual[valid] * 128), 0, BINS - 1).astype(np.int64)
        ids = idx + truth[valid].astype(np.int64) * BINS
        self.bins += np.bincount(ids, minlength=2 * BINS).reshape(2, BINS)

    def merge(self, other: Scores) -> None:
        self.rows.extend(other.rows)
        self.bins += other.bins
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.total += other.total
        self.excluded_defect_pixels += other.excluded_defect_pixels

    def summary(self) -> dict[str, Any]:
        scores = np.asarray([x[1] for x in self.rows])
        labels = np.asarray([x[0] for x in self.rows], dtype=bool)
        _, groups = np.unique(scores, return_inverse=True)
        size = int(groups.max() + 1) if groups.size else 0
        image = roc(
            np.bincount(groups[labels], minlength=size),
            np.bincount(groups[~labels], minlength=size),
        )
        denominator = 2 * self.tp + self.fp + self.fn
        return {
            "images": len(self.rows),
            "positive_images": int(labels.sum()),
            "negative_images": int((~labels).sum()),
            "image": image,
            "pixel": {
                **roc(self.bins[1], self.bins[0]),
                "f1": 2 * self.tp / denominator if denominator else None,
                "tp": self.tp,
                "fp": self.fp,
                "fn": self.fn,
                "valid_fraction": int(self.bins.sum()) / self.total if self.total else None,
                "excluded_defect_pixels": self.excluded_defect_pixels,
            },
        }


def _image(adapter: MVTecADAdapter, sample: MVTecSample) -> np.ndarray:
    return adapter.read_verified(sample.image_relative_path, sample.image_sha256)


def _truth(adapter: MVTecADAdapter, sample: MVTecSample, shape: tuple[int, ...]) -> np.ndarray:
    if sample.defect_type == "good":
        return np.zeros(shape[:2], dtype=bool)
    if not sample.mask_relative_path or not sample.mask_sha256:
        raise UnsafeInputError("Missing ground truth", code="EVIDENCE_INCOMPLETE")
    mask = adapter.read_verified(sample.mask_relative_path, sample.mask_sha256)
    if (
        mask.shape != shape
        or not np.array_equal(mask, np.repeat(mask[:, :, :1], 3, axis=2))
        or not np.isin(mask, [0, 1, 255]).all()
        or not mask.any()
    ):
        raise UnsafeInputError("Invalid defect mask", code="SCHEMA_INVALID")
    return mask[:, :, 0] > 0


def _split(
    adapter: MVTecADAdapter, category: str
) -> tuple[MVTecSummary, MVTecSummary, list[MVTecSample]]:
    train = adapter.scan(category, split="train", max_samples=10000)
    test = adapter.scan(category, split="test", max_samples=10000)
    if any(s.defect_type != "good" for s in train.samples):
        raise UnsafeInputError("Training requires only good images", code="SCHEMA_INVALID")
    # Re-encoding a PNG must not allow the same pixels into multiple partitions.
    by_pixels: dict[str, MVTecSample] = {}
    for sample in sorted(train.samples, key=lambda s: s.image_sha256):
        by_pixels.setdefault(sample.pixel_sha256, sample)
    if len(by_pixels) < 2 or any(s.pixel_sha256 in by_pixels for s in test.samples):
        raise UnsafeInputError(
            "Need independent reference, calibration and test inputs", code="SCHEMA_INVALID"
        )
    return train, test, list(by_pixels.values())[:21]


def evaluate_category(
    adapter: MVTecADAdapter,
    category: str,
    *,
    check_only: bool = False,
    pooled: dict[str, dict[str, Scores]] | None = None,
) -> dict[str, Any]:
    train, test, normal = _split(adapter, category)
    report: dict[str, Any] = {
        "category": category,
        "train_sha256": train.dataset_sha256,
        "test_sha256": test.dataset_sha256,
        "reference_sha256": normal[0].image_sha256,
        "train_good": len(train.samples),
        "calibration_size": len(normal) - 1,
        "requested": len(test.samples),
        "test_normal": sum(s.defect_type == "good" for s in test.samples),
        "test_defects": sum(s.defect_type != "good" for s in test.samples),
    }
    ref = _image(adapter, normal[0])
    models: dict[str, Model] = {
        "v1": DeterministicDifferenceModel(),
        "v2": AlignedPhotometricAnomalyModel(),
    }
    calibration: dict[str, list[float]] = {k: [] for k in models}
    for sample in normal[1:]:
        img = _image(adapter, sample)
        if img.shape != ref.shape:
            raise UnsafeInputError(
                "Calibration image size mismatch", code="IMAGE_DIMENSION_MISMATCH"
            )
        if check_only:
            continue
        for key, model in models.items():
            try:
                calibration[key].append(predict(model, ref, img).score)
            except UnsafeInputError as exc:
                if exc.code not in REVIEW_CODES:
                    raise
    # Normal-only thresholds fixed before any test predictions or labels.
    thresholds = {
        key: {
            cost: float(np.quantile(vals, q)) if vals else None
            for cost, q in [(10, 0.95), (100, 0.90)]
        }
        for key, vals in calibration.items()
    }
    all_scores = {k: Scores() for k in models}
    paired = {k: Scores() for k in models}
    reviews: dict[str, Counter[str]] = {k: Counter() for k in models}
    errors: dict[str, Counter[str]] = {k: Counter() for k in models}
    timings: dict[str, list[float]] = {k: [] for k in models}
    for sample in test.samples:
        img = _image(adapter, sample)
        if img.shape != ref.shape:
            raise UnsafeInputError("Test image size mismatch", code="IMAGE_DIMENSION_MISMATCH")
        if check_only:
            _truth(adapter, sample, img.shape)
            continue
        predictions = {}
        for key, model in models.items():
            start = time.perf_counter()
            try:
                predictions[key] = predict(model, ref, img)
            except UnsafeInputError as exc:
                if exc.code not in REVIEW_CODES:
                    raise
                reviews[key][sample.defect_type] += 1
            except cv.error:
                # A library failure is distinct from an alignment abstention.
                errors[key][sample.defect_type] += 1
            timings[key].append((time.perf_counter() - start) * 1000)
        truth = _truth(adapter, sample, img.shape)
        for key, prediction in predictions.items():
            all_scores[key].add(prediction, truth, sample.defect_type, prediction.valid)
            if len(predictions) == 2:
                shared = predictions["v1"].valid & predictions["v2"].valid
                paired[key].add(prediction, truth, sample.defect_type, shared)
    if check_only:
        return report
    n = len(test.samples)
    for key, model in models.items():
        scores = all_scores[key]
        abstained = sum(reviews[key].values())
        failed = sum(errors[key].values())
        review = abstained + failed
        if pooled is not None:
            pooled[key]["decided"].merge(scores)
            pooled[key]["common_decisions"].merge(paired[key])
        report[key] = {
            **configuration(model),
            "decided": scores.summary(),
            "decision_rate": len(scores.rows) / n,
            "abstentions": abstained,
            "abstained_normal": reviews[key]["good"],
            "abstained_defects": abstained - reviews[key]["good"],
            "processing_errors": failed,
            "errors_normal": errors[key]["good"],
            "errors_defects": failed - errors[key]["good"],
            "errors_by_type": dict(errors[key]),
            "abstained_by_type": dict(reviews[key]),
            "common_decisions": paired[key].summary(),
            "calibration_decisions": len(calibration[key]),
            "latency_ms": {
                "mean": float(np.mean(timings[key])),
                "median": float(np.median(timings[key])),
                "p95": float(np.percentile(timings[key], 95)),
            },
            "cost_scenarios": {
                str(cost): operating_point(scores.rows, t, n, review, cost)
                for cost, t in thresholds[key].items()
            },
        }
    return report


def evaluate(
    adapter: MVTecADAdapter, categories: list[str], *, check_only: bool = False
) -> dict[str, Any]:
    if len(set(categories)) != len(categories) or not categories:
        raise UnsafeInputError("Unique categories required", code="SCHEMA_INVALID")
    pooled = {key: {"decided": Scores(), "common_decisions": Scores()} for key in ("v1", "v2")}
    results = [
        evaluate_category(adapter, c, check_only=check_only, pooled=pooled) for c in categories
    ]
    output: dict[str, Any] = {
        "mode": "check-only" if check_only else "evaluation",
        "scope": "Caller-supplied MVTec AD layout. Local use only. Publication requires review.",
        "categories": results,
        "license": MVTEC_LICENSE_ID,
        "opencv": cv.__version__,
        "opencv_threads": cv.getNumThreads(),
        "numpy": np.__version__,
    }
    if check_only:
        return output
    output["protocol"] = {
        "split": "Train/good by file hash, unique pixels. First reference, next 20 calibration.",
        "input": "Native RGB. v1 max channel difference. v2 normalized grayscale and gradient.",
        "aggregation": "Macro requires all categories. Pooled ROC ranks raw scores jointly.",
        "score": "Mean of highest 0.1% valid residuals. Larger indicates anomaly.",
        "pixels": "Input frame. Shared pixels for pairs. ROC bins 1/128. Native F1 masks.",
        "latency": "All test predictions after calibration, excluding disk, decoding and scoring.",
        "cost": "FP=1. FN=10 or 100. Normal q95 or q90 respectively. Review cost excluded.",
        "coverage": "Review on error, abstention or missing threshold. ROC uses scored images.",
        "comparison": "Common images use each model's own score. Pixel metrics use shared area.",
        "undefined": "Null for missing classes, empty support or missing calibration.",
    }
    output["macro"] = {}
    total = sum(row["requested"] for row in results)
    output["pooled"] = {"requested": total}
    for key in ("v1", "v2"):
        combined: dict[str, Any] = {name: scores.summary() for name, scores in pooled[key].items()}
        combined["decision_rate"] = len(pooled[key]["decided"].rows) / total
        for count in ("abstentions", "abstained_defects", "processing_errors", "errors_defects"):
            combined[count] = sum(row[key][count] for row in results)
        combined["cost_scenarios"] = {}
        for cost in (10, 100):
            points = [row[key]["cost_scenarios"][str(cost)] for row in results]
            fp, fn, review = (sum(p[k] for p in points) for k in ("fp", "fn", "needs_review"))
            combined["cost_scenarios"][str(cost)] = {
                "fp": fp,
                "fn": fn,
                "automatic_cost_per_request": (fp + cost * fn) / total,
                "needs_review": review,
                "needs_review_rate": review / total,
            }
        output["pooled"][key] = combined
        metrics = {
            "image_auroc": [row[key]["decided"]["image"]["auroc"] for row in results],
            "pixel_auroc": [row[key]["decided"]["pixel"]["auroc"] for row in results],
            "pixel_f1": [row[key]["decided"]["pixel"]["f1"] for row in results],
            "fpr95": [row[key]["decided"]["image"]["fpr_at_95_tpr"] for row in results],
        }
        output["macro"][key] = {
            k: float(np.mean(values)) if None not in values else None
            for k, values in metrics.items()
        }
    return output
