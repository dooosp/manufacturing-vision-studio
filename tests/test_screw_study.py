"""Image-independent controls for the opt-in screw experiment."""

from __future__ import annotations

import cv2 as cv
import numpy as np
import pytest

from manufacturing_vision_studio.errors import UnsafeInputError
from manufacturing_vision_studio.experimental.geometry import Config
from manufacturing_vision_studio.experimental.screw_detector import region_score
from manufacturing_vision_studio.experimental.screw_development import inject, nuisance
from manufacturing_vision_studio.experimental.screw_features import LocalFeatures, pitch
from manufacturing_vision_studio.experimental.screw_frame import HEIGHT, WIDTH, frame


def specimen(seed: int = 7, angle: float = 0.0, *, headed: bool = True) -> np.ndarray:
    view = np.full((1024, 1024), 205, np.uint8)
    cv.rectangle(view, (61, 461), (831, 563), 110, -1)
    if headed:
        cv.fillConvexPoly(
            view, np.array([[60, 369], [88, 369], [201, 461], [201, 563], [88, 655], [60, 655]]), 71
        )
    cv.fillConvexPoly(view, np.array([[800, 461], [965, 512], [800, 563]]), 98)
    for x in range(468, 820, 66):
        cv.line(view, (x, 448), (x + 29, 576), 64, 11)
    view = np.clip(
        view.astype(float) + np.random.default_rng(seed).normal(0, 2, view.shape), 0, 255
    ).astype(np.uint8)
    m = cv.getRotationMatrix2D((512, 512), angle, 1.0)
    return cv.cvtColor(
        cv.warpAffine(view, m, (1024, 1024), borderMode=cv.BORDER_REPLICATE), cv.COLOR_GRAY2RGB
    )


@pytest.mark.parametrize("angle", [0.0, 47.0, 91.0, -136.0, 180.0])
def test_pose_and_inverse_mapping(angle):
    img = specimen(angle=angle)
    view = frame(img, Config())
    assert view.image.shape == (HEIGHT, WIDTH)
    assert view.image[190, 90] < 100
    assert all(x["interior"] > 0 and x["edge"] > 0 for x in view.areas().values())
    a, b, c = view.boundaries
    assert a < b < c
    assert abs(pitch(view.image) - 66) <= 2
    native = view.restore(view.regions, labels=True)
    rotation = cv.getRotationMatrix2D((512, 512), angle, 1)
    for zone, x in enumerate([90, 300, 600, 909], 1):
        col, row = np.rint(rotation @ [x, 512, 1]).astype(int)
        assert native[row, col] == zone


def test_uncertain_views_and_size_are_rejected():
    images = [
        specimen(headed=False),
        np.zeros((1024, 1024, 3), np.uint8),
        cv.GaussianBlur(specimen(angle=60), (51, 51), 12),
    ]
    for img in images:
        with pytest.raises(UnsafeInputError) as err:
            frame(img, Config())
        assert err.value.details["route"] == "needs_review"
    with pytest.raises(ValueError):
        frame(specimen(), Config()).restore(np.zeros((2, 2)))


def test_controls_and_fit():
    img = specimen()
    view = frame(img, Config())
    fit = LocalFeatures.fit([frame(specimen(i), Config()) for i in range(8)])
    baseline = fit.residual(view)
    assert np.isfinite(baseline).all() and not baseline[~view.valid].any()
    for i in range(4):
        name, changed, truth = inject(img, view, i)
        assert name and truth.any()
        np.testing.assert_array_equal(truth, np.any(img != changed, axis=2))
        transformed = frame(changed, Config())
        region = transformed.restore(transformed.regions, labels=True)
        assert (region[truth] == i + 1).mean() > 0.7
        response = transformed.restore(fit.residual(transformed))
        assert response[truth].mean() > view.restore(baseline)[truth].mean()
        assert nuisance(img, i)[1].shape == img.shape


def test_connected_aggregation_respects_support():
    zones = np.repeat(np.arange(1, 5, dtype=np.uint8), 30).reshape(1, -1).repeat(30, 0)
    residual = np.zeros_like(zones, dtype=np.float32)
    residual[5, 3] = 4
    single = region_score(residual, zones)
    residual[3:11, 3:11] = 4
    assert region_score(residual, zones) > single
    with pytest.raises(UnsafeInputError):
        region_score(residual, np.zeros_like(zones))


def test_three_independent_processes():
    import subprocess
    import sys

    code = """
import runpy
from manufacturing_vision_studio.canonical import sha256_bytes
from manufacturing_vision_studio.experimental.screw_detector import ScrewDetector
from manufacturing_vision_studio.experimental.screw_features import LocalFeatures
from manufacturing_vision_studio.experimental.screw_frame import frame
from manufacturing_vision_studio.experimental.geometry import Config
make=runpy.run_path("tests/test_screw_study.py")["specimen"]
cfg=Config()
model=ScrewDetector(LocalFeatures.fit([frame(make(i),cfg) for i in range(8)]),cfg)
for component in (False,True):
 result,view=model.infer(make(94,angle=37.),component=component)
 p=result.prediction
 assert p is not None
 print(p.score,sha256_bytes(p.residual.tobytes()),sha256_bytes(p.mask.tobytes()),
       sha256_bytes(p.valid.tobytes()),view.boundaries)
"""
    runs = [subprocess.check_output([sys.executable, "-c", code], timeout=60) for _ in range(3)]
    assert len(set(runs)) == 1


def test_no_test_access_without_regression_and_no_unlicensed_run(tmp_path, monkeypatch):
    import sys

    from manufacturing_vision_studio import MVTecADAdapter
    from manufacturing_vision_studio.cli import mvtec
    from manufacturing_vision_studio.experimental.screw_study import study

    data = tmp_path / "external"
    data.mkdir()
    args = [
        "mvs-mvtec",
        "experiment",
        str(data),
        "--candidate",
        "v2.2",
        "--phase",
        "development",
        "--categories",
        "screw",
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        mvtec()
    adapter = MVTecADAdapter(data, noncommercial_license_acknowledged=True)
    with pytest.raises(UnsafeInputError):
        study(adapter, ["screw"], "regression")
    with pytest.raises(UnsafeInputError):
        study(adapter, ["grid"], "development")

    def guarded_scan(category, *, split, max_samples):
        assert split == "train"
        raise ValueError("training only")

    monkeypatch.setattr(adapter, "scan", guarded_scan)
    with pytest.raises(ValueError, match="training only"):
        study(adapter, ["screw"], "development")


def test_missing_region_and_foreground_support():
    from manufacturing_vision_studio.experimental.screw_detector import ScrewDetector

    sample = specimen()
    view = frame(sample, Config())
    model = ScrewDetector(
        LocalFeatures.fit([frame(specimen(i), Config()) for i in range(8)]), Config()
    )
    outcome, _ = model.infer(specimen(headed=False), component=True)
    assert outcome.prediction is None and outcome.attempt.failure
    valid, canonical = model.infer(sample, component=True)
    assert valid.prediction is not None and canonical is not None
    assert not valid.prediction.mask[~valid.prediction.valid].any()
    assert valid.prediction.valid.sum() == sum(sum(v.values()) for v in view.areas().values())
