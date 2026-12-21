"""Run pytest -s to display paired v1/v2 synthetic metrics. No external data required."""

import io
import json

import cv2 as cv
import numpy as np
import pytest
from PIL import Image

from manufacturing_vision_studio.alignment import measure
from manufacturing_vision_studio.errors import UnsafeInputError
from manufacturing_vision_studio.images import ImageIngestor, IngestedImage
from manufacturing_vision_studio.model import (
    AlignedPhotometricAnomalyModel,
    DeterministicDifferenceModel,
)
from manufacturing_vision_studio.synthetic import generate_synthetic_part


def ingest(arr: np.ndarray) -> IngestedImage:
    data = io.BytesIO()
    Image.fromarray(arr).save(data, format="PNG")
    return ImageIngestor().ingest_bytes(data.getvalue(), filename="sample.png")


@pytest.mark.parametrize("seed", [7, 19, 41])
@pytest.mark.parametrize(
    "name",
    [
        "bright",
        "dark",
        "rotate1.5",
        "rotate5",
        "move15",
        "move25",
        "noise",
        "scratch",
        "thin_scratch",
        "different",
        "blur60",
        "scale",
        "combined",
        "clean",
        "hot_pixel",
    ],
)
def test_perturbation(name: str, seed: int) -> None:
    reference = ImageIngestor().ingest_bytes(
        generate_synthetic_part(seed=seed), filename="part.png"
    )
    arr = reference.as_array()
    rng = np.random.default_rng(seed)
    h, w = arr.shape[:2]
    angle = {"rotate1.5": 1.5, "rotate5": 5, "blur60": 60, "combined": -3}.get(name, 0)
    dx, dy = {"move15": (15, 0), "move25": (25, -18), "combined": (-9, 12)}.get(name, (0, 0))
    scale = 1.025 if name == "scale" else 1
    m = cv.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[:, 2] += [dx, dy]
    arr = cv.warpAffine(arr, m, (w, h)).astype(float)
    arr *= {"bright": 1.18, "dark": 0.85, "combined": 1.1}.get(name, 1)
    truth = np.zeros((h, w), bool)
    if name in ("scratch", "thin_scratch"):
        width, delta = (3, 25) if name == "scratch" else (2, 20)
        truth[118 : 118 + width, 200:312] = True
        arr[truth] -= delta
    if name == "noise":
        arr += rng.normal(0, 12, arr.shape)
    if name == "blur60":
        arr = cv.GaussianBlur(arr, (41, 41), 10)
    if name == "different":
        arr = rng.integers(0, 256, arr.shape)
    if name == "hot_pixel":
        arr[123, 240] = 0
    sample = ingest(np.clip(arr, 0, 255).astype(np.uint8))
    row: dict[str, object] = {"name": name, "seed": seed}
    for label, model in [
        ("v1", DeterministicDifferenceModel()),
        ("v2", AlignedPhotometricAnomalyModel()),
    ]:
        try:
            result = model.inspect(reference, sample)
        except UnsafeInputError as exc:
            row[label] = {"abstained": exc.code, "reason": exc.message}
            print(json.dumps(row))
            assert label == "v2" and name in ("different", "blur60")
            assert exc.code in ("ALIGNMENT_FAILED", "MODEL_ABSTAINED")
            assert exc.details["route"] == "needs_review"
            return
        mask = np.array(Image.open(io.BytesIO(result.mask_bytes))) > 0
        reg = result.registration
        support = result.total_pixels
        excluded = 0
        if isinstance(model, DeterministicDifferenceModel):
            # v1 retains its historic score denominator. Omit padded pixels for this comparison.
            support = (h - abs(reg.dy)) * (w - abs(reg.dx))
        elif truth.any():
            valid = measure(reference.as_array(), sample.as_array(), model.config).valid
            excluded = int((truth & ~valid).sum())
            assert excluded == 0
            assert result.anomaly_score >= model.config.image_threshold
        fpr = float((mask & ~truth).sum()) / (support - int(truth.sum()))
        recall = float(mask[truth].mean()) if truth.any() else None
        row[label] = {
            "fpr": fpr,
            "recall": recall,
            "angle": getattr(reg, "angle_deg", 0),
            "dx": reg.dx,
            "dy": reg.dy,
            "overlap": support / (h * w),
            "excluded_defect_pixels": excluded,
            "angle_error": abs(getattr(reg, "angle_deg", 0) - angle),
            "dx_error": abs(reg.dx - dx),
            "dy_error": abs(reg.dy - dy),
        }
    print(json.dumps(row))
    assert name not in ("different", "blur60")
    assert result.total_pixels >= 0.75 * h * w
    assert fpr < 0.005
    assert abs(reg.angle_deg - angle) < 0.5
    assert abs(reg.dx - dx) < 1 and abs(reg.dy - dy) < 1
    assert abs(reg.scale - scale) < 0.01
    if truth.any():
        assert recall is not None and recall >= 0.50
    else:
        assert result.anomaly_score < model.config.image_threshold
    if name == "hot_pixel":
        assert not mask.any()


def test_determinism_across_processes() -> None:
    import subprocess
    import sys

    code = """
from manufacturing_vision_studio.model import AlignedPhotometricAnomalyModel
from manufacturing_vision_studio.canonical import canonical_json_hash
from manufacturing_vision_studio.images import ImageIngestor
from manufacturing_vision_studio.synthetic import generate_demo_images
d=generate_demo_images()
a,b=[ImageIngestor().ingest_bytes(s,filename="img.png") for s in (d.reference,d.defect)]
r=AlignedPhotometricAnomalyModel().inspect(a,b)
print(canonical_json_hash(r.as_record()),r.mask_sha256,r.registered_sha256,r.anomaly_score)
"""
    assert (
        len({subprocess.check_output([sys.executable, "-c", code], timeout=45) for _ in range(3)})
        == 1
    )
