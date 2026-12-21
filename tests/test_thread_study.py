"""Synthetic-only tests for the thread detector and its original-coordinate audit."""

from __future__ import annotations

import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import cv2 as cv
import numpy as np
import pytest
from test_screw_study import specimen

from manufacturing_vision_studio import MVTecADAdapter
from manufacturing_vision_studio.alignment import AlignmentTrace
from manufacturing_vision_studio.cli import mvtec
from manufacturing_vision_studio.errors import UnsafeInputError
from manufacturing_vision_studio.experimental.context_detector import ContextLimits, Result
from manufacturing_vision_studio.experimental.detector import Attempt
from manufacturing_vision_studio.experimental.development import Outcome
from manufacturing_vision_studio.experimental.geometry import Config
from manufacturing_vision_studio.experimental.protocol import Partitions
from manufacturing_vision_studio.experimental.scratch_detector import Limits
from manufacturing_vision_studio.experimental.screw_frame import frame
from manufacturing_vision_studio.experimental.sensitivity import MODES, change
from manufacturing_vision_studio.experimental.thread_audit import PointAudit, distance
from manufacturing_vision_studio.experimental.thread_detector import (
    SELECTED,
    Comparison,
    ThreadDetector,
    ThreadLimits,
    baseline_point,
    fuse,
    maximum,
)
from manufacturing_vision_studio.experimental.thread_development import Trial, evaluate, wear
from manufacturing_vision_studio.experimental.thread_features import (
    STEP,
    SUPPORT,
    X0,
    Y0,
    H,
    ThreadBank,
    ThreadSignal,
    W,
    profile,
)
from manufacturing_vision_studio.experimental.thread_study import study
from manufacturing_vision_studio.mvtec_eval import Prediction

LIMITS = ThreadLimits(ContextLimits(Limits(3.0, 1.0, 2.0), np.ones(4, np.float32)), 2.0, 4.0, 1.0)


def prediction(score):
    values = np.zeros((24, 24), np.float32)
    values[8, 8] = 3
    return Prediction(score, values, np.ones_like(values, bool), values > 1)


def result(p, base):
    return Result(
        Outcome(p, Attempt(AlignmentTrace()), 0.0),
        "unchanged",
        base,
        (15, 15),
        (0.2, 1.3, 0.4, 0.6),
    )


def test_locked_baseline_priority_without_labels():
    assert baseline_point(result(prediction(4), 4), 3) == (8, 8)
    assert baseline_point(result(prediction(4), 1), 3) == (15, 15)
    assert baseline_point(result(prediction(3), 3), 3) is None


@pytest.mark.parametrize("strength", [0.0, 2.0, 2.01, 3.99, 4.0])
def test_location_only_never_emits_a_new_alarm(strength):
    response = np.zeros((24, 24), np.float32)
    response[15, 15] = 6
    p = prediction(1.0)
    after, point, mode = fuse(p, None, strength, response, LIMITS)
    assert after is p and point is None and mode == "clear"
    alert = prediction(5.0)
    after, point, _ = fuse(alert, (8, 8), strength, response, LIMITS)
    assert after.score == alert.score
    assert point == ((15, 15) if strength > 2 else (8, 8))


def test_recovery_and_valid_support():
    p = prediction(0.5)
    p.valid[:, 0] = False
    response = np.zeros((24, 24), np.float32)
    response[0, 0] = 30
    response[15, 15] = 6
    q, point, mode = fuse(p, None, 5, response, LIMITS)
    assert point == (15, 15) and mode == "added" and q.score > 3
    assert q.mask[15, 15] and not q.mask[0, 0]
    assert not p.mask[15, 15] and not q.residual[0, 0]
    for x in (np.nan, -1):
        with pytest.raises(UnsafeInputError):
            fuse(p, None, x, response, LIMITS)
    with pytest.raises(UnsafeInputError):
        fuse(p, (1, 1), 5, response, LIMITS)
    with pytest.raises(UnsafeInputError):
        fuse(p, None, 5, np.zeros_like(response), LIMITS)
    with pytest.raises(UnsafeInputError):
        fuse(p, None, 5, np.full_like(response, np.nan), LIMITS)


@pytest.mark.parametrize("angle", [0, 53, -122, 179])
def test_projection_back_to_camera(angle):
    view = frame(specimen(angle=angle), Config())
    grid = np.zeros((H, W), np.float32)
    grid[52, 121] = 2
    projected = ThreadSignal(2, grid).original(view)
    row, col = maximum(projected)
    np.testing.assert_allclose(
        view.transform @ [col, row, 1], [X0 + 121 * STEP, Y0 + 52 * STEP], atol=1
    )
    assert projected.shape == view.shape


def test_one_point_no_credit_for_abstention_or_mask_only():
    t = np.zeros((24, 24), bool)
    t[15, 15] = True
    p = prediction(4)
    p.mask[15, 15] = True
    old = result(p, 4)
    audit = PointAudit()
    for a, b in [(None, None), ((8, 8), (15, 15)), ((15, 15), (8, 8)), (None, (15, 15))]:
        audit.add(Comparison(old, old.outcome, a, b, 2.0, "test"), t)
    r = audit.summary()
    assert r["counts"]["misplaced_fixed"] == 1 and r["counts"]["lost_locations"] == 1
    assert r["v2.4"]["located_per_defect"] == 0.25 and r["v2.5"]["located_per_defect"] == 0.5
    assert r["v2.5"]["located_per_alert"] == 2 / 3
    assert distance((12, 11), t) == 5


def test_group_selection_does_not_use_held_out_sources():
    trials = []
    for k in range(4):
        trials.extend(
            [
                Trial(k, "normal", 4 if k == 2 else 1, False),
                Trial(k, "flank", 3, True),
                Trial(k, "face", 3, False),
                Trial(k, "light", None, False),
            ]
        )
    counts = evaluate(trials)
    assert [counts[k] for k in ("hits", "located", "false_alarms", "reviews")] == [2, 1, 1, 4]
    with pytest.raises(ValueError):
        evaluate([])


def test_regions_and_repeatability():
    bank = ThreadBank.fit([frame(specimen(i), Config()).image for i in range(16)])
    im = specimen(101, angle=24.0)
    view = frame(im, Config())

    def run(_):
        sig = bank.signals(view.image)[SELECTED]
        assert not sig.response[~SUPPORT].any()
        return sig.score, sig.response.tobytes()

    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(run, range(3)))
    assert len(set(outputs)) == 1
    for kind in ("flank", "face"):
        changed, truth = wear(im, view, 6, kind)
        marked = frame(changed, Config())
        signal = bank.signals(marked.image)[SELECTED]
        assert signal.score > outputs[0][0] and truth.any()
        assert signal.original(marked)[truth].max() > 0
    with pytest.raises(ValueError):
        wear(im, view, 3, "unknown")


def test_reject_invalid_pools_and_limits():
    with pytest.raises(UnsafeInputError):
        ThreadDetector.fit(None, Partitions((), (), ()), Config())
    with pytest.raises(UnsafeInputError):
        ThreadBank.fit([])
    with pytest.raises(UnsafeInputError):
        profile(np.zeros((2, 2), np.uint8))
    for locate, alert in [(0, 5), (3, 1), (1, np.inf), (np.nan, 3)]:
        with pytest.raises(UnsafeInputError):
            replace(LIMITS, locate=locate, alert=alert)


def test_rotation_uses_the_same_camera_transform():
    fn = runpy.run_path("scripts/thread_stress.py")["annotation"]
    t = np.zeros((320, 320), np.uint8)
    cv.circle(t, (250, 110), 8, 255, -1)
    for mode in MODES:
        image = change(np.repeat(t[:, :, None], 3, axis=2), mode)
        label = fn(t > 0, mode)
        assert np.mean((image[:, :, 0] > 128) == label) > 0.999
    with pytest.raises(ValueError):
        fn(t, "invalid")


def test_license_and_development_boundary(tmp_path, monkeypatch):
    adapter = MVTecADAdapter(tmp_path, noncommercial_license_acknowledged=True)
    for mode, profiles in [
        ("regression", ["screw"]),
        ("development", ["grid"]),
        ("regression", ["grid", "screw", "screw"]),
    ]:
        with pytest.raises(UnsafeInputError):
            study(adapter, profiles, mode)
    argv = [
        "mvs-mvtec",
        "experiment",
        str(tmp_path),
        "--candidate",
        "v2.5",
        "--phase",
        "development",
        "--categories",
        "screw",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        mvtec()

    def guard(self, category, *, split, max_samples):
        assert split == "train" and category == "screw"
        raise ValueError("training only")

    monkeypatch.setattr(MVTecADAdapter, "scan", guard)
    monkeypatch.setattr(sys, "argv", [*argv, "--acknowledge-noncommercial-license"])
    with pytest.raises(ValueError, match="training only"):
        mvtec()
    for additional in ([], ["--acknowledge-noncommercial-license"]):
        monkeypatch.setattr(sys, "argv", ["thread_stress.py", ".", *additional])
        with pytest.raises(SystemExit):
            runpy.run_path("scripts/thread_stress.py")["main"]()


def test_context_corroboration_has_independent_strength_and_distance_limits():
    from manufacturing_vision_studio.experimental.thread_detector import resolve_location

    view = replace(frame(specimen(), Config()), transform=np.eye(2, 3))
    old = (160, 330)
    anchor = (180, 615)
    assert resolve_location(view, old, anchor, (172, 649), 3.0, LIMITS) == (anchor, "confirmed")
    assert resolve_location(view, old, anchor, (183, 682), 3.0, LIMITS) == (old, "retained")
    assert resolve_location(view, old, anchor, (183, 650), 1.5, LIMITS) == (old, "retained")
    nearby = (174, 705)
    assert resolve_location(view, nearby, anchor, (183, 650), 1.5, LIMITS) == (anchor, "adjacent")
    assert resolve_location(view, nearby, anchor, (183, 650), 1.0, LIMITS) == (nearby, "retained")
    with pytest.raises(UnsafeInputError):
        resolve_location(view, old, (-1, 20), anchor, 5.0, LIMITS)


@pytest.mark.parametrize("angle", [0.0, 49.0, -93.0])
def test_consensus_uses_part_axis_instead_of_image_axis(angle):
    from manufacturing_vision_studio.experimental.thread_detector import resolve_location

    view = frame(specimen(angle=angle), Config())
    back = cv.invertAffineTransform(view.transform)

    def native(x, y):
        a, b = back @ [x, y, 1.0]
        return round(float(b)), round(float(a))

    old = native(855, 180)
    center = native(782, 177)
    flank = native(736, 238)
    assert resolve_location(view, old, center, flank, 1.5, LIMITS) == (center, "adjacent")
    assert resolve_location(view, old, center, native(575, 177), 4.0, LIMITS) == (old, "retained")


def test_anchor_cannot_leave_thread_support():
    from manufacturing_vision_studio.experimental.thread_features import supported

    assert not supported(0, 0)
    assert not supported(1023, 383)
    # Coarse grid includes both the smooth shank and outside of the silhouette.
    assert not supported(X0 + 40, 192)
    assert not supported(640, 108)
    assert supported(640, 192)
    assert supported(740, 156)
    for row in range(0, H, 3):
        for col in range(0, W, 3):
            assert supported(X0 + STEP * col, Y0 + STEP * row) == SUPPORT[row, col]


def test_repointing_needs_a_complete_area_window_even_at_taper():
    from manufacturing_vision_studio.experimental.thread_features import (
        AREA_SIZE,
        anchor_supported,
    )

    assert not anchor_supported(-1, -1)
    assert not anchor_supported(2048, 384)
    half = AREA_SIZE // 2
    for r, c in np.argwhere(SUPPORT):
        full = SUPPORT[r - half : r + half + 1, c - half : c + half + 1]
        assert anchor_supported(X0 + c * STEP, Y0 + r * STEP) == full.all()
