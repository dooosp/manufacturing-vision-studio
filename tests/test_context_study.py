"""Synthetic checks for v2.4. No external dataset, network or fitted artifact is needed."""

from __future__ import annotations

import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from test_screw_study import specimen

from manufacturing_vision_studio import MVTecADAdapter
from manufacturing_vision_studio.cli import mvtec
from manufacturing_vision_studio.errors import UnsafeInputError
from manufacturing_vision_studio.experimental.context_detector import (
    ContextDetector,
    ContextLimits,
    combine,
    drift,
)
from manufacturing_vision_studio.experimental.context_development import Trial, cases, evaluate
from manufacturing_vision_studio.experimental.context_study import study
from manufacturing_vision_studio.experimental.geometry import Config
from manufacturing_vision_studio.experimental.illumination import Illumination, field, perturb
from manufacturing_vision_studio.experimental.protocol import Partitions
from manufacturing_vision_studio.experimental.regional_context import (
    GRID,
    ContextBank,
    ContextEvidence,
)
from manufacturing_vision_studio.experimental.scratch_detector import Limits, ScratchDetector
from manufacturing_vision_studio.experimental.screw_detector import ScrewDetector
from manufacturing_vision_studio.experimental.screw_development import nuisance
from manufacturing_vision_studio.experimental.screw_features import LocalFeatures
from manufacturing_vision_studio.experimental.screw_frame import frame
from manufacturing_vision_studio.mvtec_eval import Prediction

LIGHT = Illumination(190, 200, 210, 5, 5)
LIMITS = ContextLimits(Limits(3, 1, 2), np.ones(4, np.float32))


def test_background_estimation_and_moderate_gain():
    image = np.full((128, 128, 3), 200, np.uint8)
    image[28:110, 32:96] = 25
    assert field(image) == (200, 0, 0)
    model = Illumination.fit([(k, 0, 0) for k in range(196, 205)])
    assert model.target == 200
    same, normalized, mode = model.prepare(image)
    assert same is normalized is image and mode == "unchanged"
    ramp = perturb(image, "ramp")
    corrected, _, mode = model.prepare(ramp)
    assert mode == "plane"
    assert max(abs(x) for x in field(corrected)[1:]) <= 2
    expected = image.copy()
    changed, _, mode = LIGHT.prepare(perturb(image, "90"))
    assert mode == "gain"
    np.testing.assert_allclose(changed, expected, atol=1)
    np.testing.assert_array_equal(image, expected)
    with pytest.raises(UnsafeInputError):
        Illumination.fit([(100, 0, 0)] * 7)
    with pytest.raises(ValueError):
        perturb(image, "unregistered")


@pytest.mark.parametrize("value", [0, 1, 95, 255])
def test_extreme_lighting_abstains(value):
    with pytest.raises(UnsafeInputError) as error:
        LIGHT.prepare(np.full((128, 128, 3), value, np.uint8))
    assert error.value.code == "MODEL_ABSTAINED"


def test_legacy_exposure_definitions_and_untrusted_controls():
    methods = runpy.run_path("scripts/lighting_stress.py")
    img = specimen()
    for name, i in (("90", 4), ("110", 1), ("rotation_5_deg", 3), ("reflection", 2)):
        np.testing.assert_array_equal(methods["change"](img, name), nuisance(img, i)[1])
    assert methods["status"](None, "good", 1) == "review"
    assert methods["status"](None, "scratch_head", 1) == "review"


def test_lighting_controls_require_ack_and_external_root(monkeypatch):
    script = runpy.run_path("scripts/lighting_stress.py")
    for extra in ([], ["--acknowledge-noncommercial-license"]):
        monkeypatch.setattr(sys, "argv", ["check", ".", *extra])
        with pytest.raises(SystemExit):
            script["main"]()


@pytest.mark.parametrize("angle", [0, 41, -127])
def test_drift_and_extended_support(angle):
    view = frame(specimen(angle=angle), Config())
    moved = view.transform.copy()
    moved[0, 2] += 29
    assert drift(view, view) < 1e-6
    assert drift(view, replace(view, transform=moved)) == pytest.approx(29)
    raw = view.restore(view.regions, labels=True) > 0
    before = Prediction(2, np.zeros(raw.shape, np.float32), raw, np.zeros_like(raw))
    zones = np.zeros(GRID, np.uint8)
    response = np.zeros(GRID, np.float32)
    zones[54:65, 223:234] = 4
    response[60, 230] = 3
    ev = ContextEvidence(np.array([0, 0, 0, 1]), response, zones)
    tied, peak, _ = combine(before, view, ev, LIMITS)
    assert tied.score == 3 and not tied.mask.any()
    above = replace(ev, peaks=np.array([0, 0, 0, 2]))
    after, peak, ratios = combine(before, view, above, LIMITS)
    assert after.score == 6 and ratios[3] == 2
    y, x = peak
    np.testing.assert_allclose(view.transform @ [x, y, 1], [920, 240], atol=1)
    assert after.mask[peak] and after.valid[peak] and not raw[peak]
    assert not np.any(after.residual[~after.valid])
    assert not before.mask.any()
    assert combine(replace(before, score=8), view, above, LIMITS)[0].score == 8


def test_controls_are_grouped_and_frozen():
    image = specimen(2)
    view = frame(image, Config())
    rows = cases(image, view, 2)
    assert [x[0] for x in rows] == ["normal", "nuisance", "head", "neck", "light", "thread", "tip"]
    for _, changed, mask in rows:
        if mask is not None:
            assert mask.any() and (image[mask] != changed[mask]).any()
    scores = np.ones(4)
    records = []
    for fold in range(4):
        records.append(Trial(fold, "normal", scores * (3 if fold == 1 else 1)))
        records.append(Trial(fold, "tip", scores * 2))
        records.append(Trial(fold, "light", None))
    summary = evaluate(records)
    assert summary["detected_in_region"] == 1
    assert summary["false_alarms"] == 1
    assert summary["reviews"] == 4


def test_invalid_anchors_and_pools():
    with pytest.raises(UnsafeInputError):
        ContextBank.fit([])
    for val in (np.ones(3), np.zeros(4), np.full(4, np.nan)):
        with pytest.raises(UnsafeInputError):
            ContextLimits(LIMITS.legacy, val)
    with pytest.raises(UnsafeInputError):
        ContextDetector.fit(None, Partitions((), (), ()), Config())


def test_shared_detector_is_repeatable_and_fails_closed():
    views = [frame(specimen(i), Config()) for i in range(8)]
    bank = ContextBank.fit(views)
    base = ScrewDetector(LocalFeatures.fit(views), Config())
    model = ContextDetector(ScratchDetector(base, bank.texture), LIGHT, bank)

    def run(_):
        result = model.infer(specimen(44, angle=23), LIMITS)
        p = result.outcome.prediction
        assert p is not None
        assert np.isfinite(p.residual).all() and not p.mask[~p.valid].any()
        return (p.score, result.ratios, p.mask.tobytes(), p.residual.tobytes())

    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(run, range(3)))
    assert len(set(runs)) == 1
    for image in [specimen(headed=False), np.zeros((300, 300, 3), np.uint8)]:
        outcome = model.infer(image, LIMITS).outcome
        assert outcome.prediction is None and outcome.attempt.failure


def test_cli_boundary(monkeypatch, tmp_path):
    adapter = MVTecADAdapter(tmp_path, noncommercial_license_acknowledged=True)
    for phase, categories in [
        ("regression", ["screw"]),
        ("development", ["grid"]),
        ("regression", ["grid", "screw", "screw"]),
    ]:
        with pytest.raises(UnsafeInputError):
            study(adapter, categories, phase)
    args = [
        "mvs-mvtec",
        "experiment",
        str(tmp_path),
        "--candidate",
        "v2.4",
        "--phase",
        "development",
        "--categories",
        "screw",
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        mvtec()

    def guard(self, category, *, split, max_samples):
        assert split == "train" and category == "screw"
        raise ValueError("train only")

    monkeypatch.setattr(MVTecADAdapter, "scan", guard)
    monkeypatch.setattr(sys, "argv", [*args, "--acknowledge-noncommercial-license"])
    with pytest.raises(ValueError, match="train only"):
        mvtec()


@pytest.mark.parametrize(
    ("name", "axis"),
    [("reflection", "horizontal"), ("vertical_band", "vertical"), ("offset_band", "horizontal")],
)
def test_band_on_blank_field_and_unchanged_gradient(name, axis):
    from manufacturing_vision_studio.experimental.illumination import remove_band

    source = np.full((512, 512, 3), 200, np.uint8)
    change = runpy.run_path("scripts/lighting_stress.py")["change"]
    glare = change(source, name)
    fixed, how = remove_band(glare, 200)
    assert how == axis
    assert (
        np.mean(np.abs(fixed.astype(float) - 200)) < np.mean(np.abs(glare.astype(float) - 200)) / 4
    )
    for image in (source, change(source, "ramp")):
        out, how = remove_band(image, 200)
        assert out is image and not how
    with pytest.raises(UnsafeInputError):
        remove_band(np.zeros((96, 96)), 200)
