"""Data-free checks for the experimental screw scratch branch."""

from __future__ import annotations

import sys
from dataclasses import replace

import cv2 as cv
import numpy as np
import pytest
from test_screw_study import specimen

from manufacturing_vision_studio.adapters import MVTecADAdapter, MVTecSample
from manufacturing_vision_studio.alignment import AlignmentTrace
from manufacturing_vision_studio.cli import mvtec
from manufacturing_vision_studio.errors import UnsafeInputError
from manufacturing_vision_studio.experimental.detector import Attempt
from manufacturing_vision_studio.experimental.geometry import Config
from manufacturing_vision_studio.experimental.metrics import Row, Run
from manufacturing_vision_studio.experimental.protocol import Partitions
from manufacturing_vision_studio.experimental.scratch_audit import ScratchAudit
from manufacturing_vision_studio.experimental.scratch_detector import (
    SELECTED,
    Limits,
    ScratchDetector,
    fuse,
)
from manufacturing_vision_studio.experimental.scratch_development import controls
from manufacturing_vision_studio.experimental.scratch_features import (
    ARMS,
    STEP,
    ScratchEvidence,
    ScratchFeatures,
)
from manufacturing_vision_studio.experimental.scratch_study import _gate, study
from manufacturing_vision_studio.experimental.screw_detector import ScrewDetector
from manufacturing_vision_studio.experimental.screw_features import LocalFeatures
from manufacturing_vision_studio.experimental.screw_frame import HEIGHT, WIDTH, frame
from manufacturing_vision_studio.mvtec_eval import Prediction


@pytest.fixture(scope="module")
def detector():
    views = [frame(specimen(i), Config()) for i in range(8)]
    return ScratchDetector(
        ScrewDetector(LocalFeatures.fit(views), Config()), ScratchFeatures.fit(views)
    )


@pytest.mark.parametrize(("x", "y", "vertical"), [(100, 192, False), (300, 192, True)])
def test_directional_wear_beats_clean_surface(detector, x, y, vertical):
    v = frame(specimen(150, angle=41), Config())
    altered = v.image.copy()
    for offset in range(-18, 19, 5):
        if vertical:
            cv.line(altered, (x + offset, y - 15), (x + offset, y + 15), 210, 2)
        else:
            cv.line(altered, (x - 15, y + offset), (x + 15, y + offset), 210, 2)
    before = detector.texture.responses(v)
    after = detector.texture.responses(replace(v, image=altered))
    assert set(before) == set(ARMS)
    assert after[SELECTED].score > before[SELECTED].score
    py, px = after[SELECTED].peak
    assert abs(px - x) < 25 and abs(py - y) < 25


def test_controls_are_deterministic_and_change_only_the_source():
    image = specimen()
    view = frame(image, Config())
    first = controls(image, view, 3)
    second = controls(image, view, 3)
    assert [name for name, _, _ in first] == ["normal", "nuisance", "head", "neck"]
    for (_, a, t), (_, b, u) in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)
        if t is not None:
            assert t.any() and np.any(a[t] != image[t])
            np.testing.assert_array_equal(t, u)
    np.testing.assert_array_equal(image, specimen())


@pytest.mark.parametrize("angle", [0, 57, -123])
def test_joint_cutoff_and_exact_inverse_mapping(angle):
    view = frame(specimen(angle=angle), Config())
    valid = view.restore(view.regions, labels=True) > 0
    baseline = Prediction(0.75, np.zeros(valid.shape, np.float32), valid, np.zeros_like(valid))
    response = np.zeros((HEIGHT // STEP, WIDTH // (2 * STEP)), np.float32)
    response[48, 75] = 3
    limits = Limits(3.5, 1.2, 2)
    ev = ScratchEvidence(2, response, (192, 300))
    # Equality never triggers an extra alarm, even with a single bright point.
    tied = fuse(baseline, view, ev, limits)
    assert tied.score == limits.primary and not tied.mask.any()
    extra = replace(ev, score=3)
    alert = fuse(baseline, view, extra, limits)
    assert alert.score > limits.primary
    assert not alert.mask[~valid].any() and not alert.residual[~valid].any()
    yy, xx = np.unravel_index(alert.residual.argmax(), valid.shape)
    np.testing.assert_allclose(view.transform @ [xx, yy, 1], [300, 192], atol=1)
    assert alert.mask[yy, xx]
    truth = np.zeros_like(valid)
    truth[yy - 2 : yy + 3, xx - 2 : xx + 3] = True
    audit = ScratchAudit()
    audit.add(baseline, alert, view, extra, limits, truth)
    assert audit.counts["peak_in_truth"] == audit.counts["new_mask_on_truth"] == 1
    assert not baseline.mask.any() and not baseline.residual.any()
    retained = fuse(replace(baseline, score=7, mask=truth), view, ev, limits)
    assert retained.score == 7 and np.all(retained.mask[truth])
    with pytest.raises(UnsafeInputError):
        fuse(baseline, view, replace(ev, score=float("nan")), limits)


def test_rejection_is_not_a_negative(detector):
    old, new, view, extra = detector.infer(specimen(headed=False), Limits(1, 2, 3))
    assert old.prediction is new.prediction is view is extra is None
    no_support = replace(detector.texture, zones=np.zeros_like(detector.texture.zones))
    old, new, _, _ = replace(detector, texture=no_support).infer(specimen(), Limits(1, 2, 3))
    assert old.prediction is not None and not old.attempt.failure
    assert new.prediction is None and new.attempt.failure


def test_invalid_pools_and_calibration_fail_closed(detector):
    sample = MVTecSample("screw", "train", "good", "sample", "a", None, None, "b")
    for pool in [
        Partitions((sample,), (sample,), ()),
        Partitions((replace(sample, split="test"),), (), ()),
        Partitions((), (), ()),
    ]:
        with pytest.raises(UnsafeInputError):
            detector.calibrate(None, pool)
    for bad in [0, -1, float("nan"), float("inf")]:
        with pytest.raises(UnsafeInputError):
            Limits(1, 2, bad)
    with pytest.raises(UnsafeInputError):
        ScratchFeatures.fit([])


def test_gate_compares_same_requests_and_rejects_offsetting_changes():
    def make(scores):
        return Run(
            rows=[
                Row(k, s, 0, Attempt(AlignmentTrace()), {10: 1, 100: 0.5})
                for k, s in zip(
                    ["good", "good", "head", "neck", "tip", "thread"], scores, strict=True
                )
            ]
        )

    original = make([2, 0, 0, 0, 2, None])
    assert _gate((original, make([2, 0, 2, 2, 2, None])))["met"]
    for other in [
        [0, 2, 2, 2, 2, None],
        [2, 0, 2, 2, 0, None],
        [2, 0, 2, 2, None, 2],
        [2, 0, 0, 0, 2, None],
    ]:
        assert not _gate((original, make(other)))["met"]


def test_cli_requires_ack_and_development_never_scans_test(tmp_path, monkeypatch):
    root = tmp_path / "external"
    root.mkdir()
    adapter = MVTecADAdapter(root, noncommercial_license_acknowledged=True)
    for profiles, mode in [
        (["screw"], "regression"),
        (["grid"], "development"),
        (["screw", "grid", "grid"], "regression"),
        (["screw"], "invalid"),
    ]:
        with pytest.raises(UnsafeInputError):
            study(adapter, profiles, mode)
    args = [
        "mvs-mvtec",
        "experiment",
        str(root),
        "--candidate",
        "v2.3",
        "--phase",
        "development",
        "--categories",
        "screw",
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        mvtec()

    def guarded(self, category, *, split, max_samples):
        assert split == "train" and category == "screw"
        raise ValueError("stopped at training")

    monkeypatch.setattr(MVTecADAdapter, "scan", guarded)
    monkeypatch.setattr(sys, "argv", [*args, "--acknowledge-noncommercial-license"])
    with pytest.raises(ValueError, match="stopped at training"):
        mvtec()
