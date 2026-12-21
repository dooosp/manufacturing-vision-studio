"""Synthetic checks for the paired relief experiment and its input boundary."""

import runpy
import sys
from dataclasses import replace

import cv2 as cv
import numpy as np
import pytest
from test_screw_study import specimen
from test_thread_study import LIMITS, prediction, result

from manufacturing_vision_studio import MVTecADAdapter
from manufacturing_vision_studio.cli import mvtec
from manufacturing_vision_studio.errors import UnsafeInputError
from manufacturing_vision_studio.experimental.geometry import Config
from manufacturing_vision_studio.experimental.relief import TURN, adjacent, normalize, surfaces
from manufacturing_vision_studio.experimental.relief_detector import (
    ReliefDetector,
    ReliefLimits,
    combine,
)
from manufacturing_vision_studio.experimental.relief_development import evaluate
from manufacturing_vision_studio.experimental.relief_study import study
from manufacturing_vision_studio.experimental.screw_frame import frame
from manufacturing_vision_studio.experimental.sensitivity import MODES
from manufacturing_vision_studio.experimental.thread_audit import PointAudit
from manufacturing_vision_studio.experimental.thread_detector import Comparison
from manufacturing_vision_studio.experimental.thread_features import STEP, X0, Y0, H, ThreadBank, W


def planes(peak: float = 2.0):
    arr = np.zeros((4, H, W), np.float32)
    arr[0, 50, 120] = peak
    return arr


def comparison(positive=True, strength=3.0, point=(150, 470)):
    p = prediction(4 if positive else 2)
    p = replace(
        p,
        valid=np.ones((384, 1024), bool),
        mask=np.zeros((384, 1024), bool),
        residual=np.zeros((384, 1024), np.float32),
    )
    r = result(p, 1.0)
    return Comparison(r, r.outcome, None, point if positive else None, strength, "retained")


def test_two_peaks_must_be_separated_by_a_turn_without_wraparound():
    raw = np.zeros((H, W), np.float32)
    raw[2, 0] = 4
    raw[2, -TURN] = 4
    assert not adjacent(raw).any()
    raw[2, TURN + 2] = 2.1
    assert adjacent(raw)[2, 0] == pytest.approx(2.1)
    raw[2, TURN + 2] = 0
    raw[12, TURN] = 8
    assert not adjacent(raw).any()


@pytest.mark.parametrize("angle", [0, -70, 125])
def test_weighted_point_returns_to_the_camera_frame(angle):
    view = frame(specimen(angle=angle), Config())
    arr = planes()
    arr[0, 50, 124] = 2
    e = normalize(arr, np.ones(4))
    y, x = e.point(view, view.restore(view.valid.astype(np.uint8), labels=True).astype(bool))
    np.testing.assert_allclose(
        view.transform @ [x, y, 1], [X0 + 122 * STEP, Y0 + 50 * STEP], atol=1.0
    )
    with pytest.raises(UnsafeInputError):
        e.point(view, np.zeros(view.shape, bool))


def test_existing_alarm_and_position_have_separate_checks():
    view = replace(frame(specimen(), Config()), transform=np.eye(2, 3), shape=(384, 1024))
    for status in [True, False]:
        old = comparison(status)
        p, pt, _ = combine(old, view, normalize(planes(1), np.ones(4)), LIMITS)
        assert old.after.prediction is p and pt == old.point
    signal = normalize(planes(), np.ones(4))
    p, point, source = combine(comparison(False), view, signal, LIMITS)
    assert p.score > LIMITS.legacy.legacy.primary and source == "added" and point == (180, 600)
    assert p.mask[point]
    for q in [comparison(True, 2), comparison(point=(180, 633))]:
        p, pt, source = combine(q, view, signal, LIMITS)
        assert source == "retained" and pt == q.point
    old = comparison()
    assert combine(old, view, signal, LIMITS)[1:] == ((180, 600), "relocated")
    arr = planes()
    arr[0, 35, 55] = 1.0
    assert combine(old, view, normalize(arr, np.ones(4)), LIMITS)[1:] == (old.point, "retained")
    assert not old.after.prediction.mask.any()
    with pytest.raises(UnsafeInputError):
        combine(replace(old, point=None), view, signal, LIMITS)


def test_evidence_invalid_or_unscored():
    for cut in (np.ones(3), np.zeros(4), np.array([1, 1, np.nan, 2]), np.full(4, np.inf)):
        with pytest.raises(UnsafeInputError):
            ReliefLimits(LIMITS, cut)
        with pytest.raises(UnsafeInputError):
            normalize(planes(), cut)
    for value in [-1, np.inf, np.nan]:
        with pytest.raises(UnsafeInputError):
            normalize(planes(value), np.ones(4))
    with pytest.raises(UnsafeInputError):
        normalize(planes(0), np.ones(4)).focus()


def test_review_is_never_converted_to_a_pass(monkeypatch):
    row = comparison()
    held = replace(row, after=replace(row.after, prediction=None), point=None)

    class Prior:
        def infer(self, *args):
            return held

    model = ReliefDetector(Prior(), Config())

    def fail(*_):
        pytest.fail("Cannot run after a prior review")

    monkeypatch.setattr(ReliefDetector, "measure", fail)
    out = model.infer(np.zeros((5, 5)), ReliefLimits(LIMITS, np.ones(4)))
    assert out.source == "review" and out.after is held.after and out.point is None


def test_nested_fold_ceiling_is_out_of_group():
    controls = np.ones((16, len(MODES), 10))
    controls[1, 0, :] = 10
    result = evaluate(controls, np.full((16, 2, 10), 2.0), np.ones((16, 2, 10), bool))
    assert all(v["alerts"] == 8 and v["false_alarms"] == 1 for v in result["arms"].values())
    with pytest.raises(ValueError):
        evaluate(controls[:4], np.ones(1), np.ones(1))


def test_an_extra_alert_is_not_an_automatic_location_hit():
    t = np.zeros((24, 24), bool)
    t[9, 8] = 1
    q = PointAudit()
    q.compare(None, (8, 8), None, prediction(4), t)
    q.compare((9, 8), None, prediction(4), None, t)
    summary = q.summary(("v2.5", "v2.6"))
    assert summary["counts"]["lost_locations"] == 1
    assert summary["v2.6"]["located_per_defect"] == 0
    assert summary["v2.5"]["located_per_alert"] == 1


def test_camera_controls_are_distinct_and_have_the_correct_masks():
    script = runpy.run_path("scripts/relief_stress.py")
    modes = script["MODES"]
    img = specimen(angle=12)
    assert len(modes) == len(set(modes)) == 24
    assert len({script["change"](img, k).tobytes() for k in modes}) == 24
    mask = np.zeros(img.shape[:2], np.uint8)
    cv.circle(mask, (100, 100), 24, 255, -1)
    for mode in modes:
        if mode != "rotation_5_deg":
            assert script["annotation"](mask, mode) is mask
    with pytest.raises(ValueError):
        script["change"](img, "sun")


def test_real_surface_features_are_finite_repeatable_and_bounded():
    v = frame(specimen(43), Config())
    bank = ThreadBank.fit([frame(specimen(i), Config()).image for i in range(16)])
    scores = surfaces(v.image, bank)
    assert scores.shape == (4, H, W) and np.isfinite(scores).all()
    assert np.all(scores[2:] <= scores[:2]) and scores.min() == 0
    np.testing.assert_array_equal(scores, surfaces(v.image, bank))


def test_licence_and_training_boundary(tmp_path, monkeypatch):
    adapter = MVTecADAdapter(tmp_path, noncommercial_license_acknowledged=True)
    for cats, mode in [(["screw"], "regression"), (["grid"], "development"), (["screw"], "bad")]:
        with pytest.raises(UnsafeInputError):
            study(adapter, cats, mode)
    argv = [
        "mvs-mvtec",
        "experiment",
        str(tmp_path),
        "--categories",
        "screw",
        "--candidate",
        "v2.6",
        "--phase",
        "development",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        mvtec()

    def guard(self, category, *, split, max_samples):
        assert category == "screw" and split == "train"
        raise ValueError("Train only")

    monkeypatch.setattr(MVTecADAdapter, "scan", guard)
    monkeypatch.setattr(sys, "argv", [*argv, "--acknowledge-noncommercial-license"])
    with pytest.raises(ValueError, match="Train only"):
        mvtec()
    for flags in ([], ["--acknowledge-noncommercial-license"]):
        monkeypatch.setattr(sys, "argv", ["relief_stress.py", ".", *flags])
        with pytest.raises(SystemExit):
            runpy.run_path("scripts/relief_stress.py")["main"]()


def test_focus_sweep_reuses_the_original_camera_probes(monkeypatch):
    followup = runpy.run_path("scripts/relief_followup.py")
    prior = runpy.run_path("scripts/relief_stress.py")
    photo = specimen(7)
    for key in set(followup["MODES"]) & set(prior["MODES"]):
        np.testing.assert_array_equal(followup["perturb"](photo, key), prior["change"](photo, key))
    with pytest.raises(ValueError):
        followup["perturb"](photo, "unknown")
    for flags in ([], ["--acknowledge-noncommercial-license"]):
        monkeypatch.setattr(sys, "argv", ["relief_followup.py", ".", *flags])
        with pytest.raises(SystemExit):
            followup["main"]()
