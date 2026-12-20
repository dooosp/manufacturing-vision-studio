"""Synthetic and analytic checks. No downloaded data is read by these tests."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest
from PIL import Image

from manufacturing_vision_studio import AlignedConfig, MVTecADAdapter
from manufacturing_vision_studio.alignment import AlignmentTrace, measure
from manufacturing_vision_studio.cli import mvtec
from manufacturing_vision_studio.errors import UnsafeInputError
from manufacturing_vision_studio.experimental.appearance import ridges
from manufacturing_vision_studio.experimental.benchmark import experiment
from manufacturing_vision_studio.experimental.detector import Attempt, farthest
from manufacturing_vision_studio.experimental.development import timed
from manufacturing_vision_studio.experimental.geometry import Config, describe, register
from manufacturing_vision_studio.experimental.grid import lattice, patch_residual
from manufacturing_vision_studio.experimental.metrics import (
    Row,
    compare_rows,
    operating,
    thresholds,
)
from manufacturing_vision_studio.experimental.protocol import enroll, partition
from manufacturing_vision_studio.pipelines import select


def part(profile: str, seed: int = 0, *, angle: float = 0.0, symmetric: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    screw = profile == "screw"
    g = np.full((320, 320), 205 if screw else 23, np.uint8)
    if screw:
        cv.rectangle(g, (35, 138), (289, 182), 100, -1)
        cv.rectangle(g, (30, 117), (78, 203), 85, -1)
        for x in range(100, 285, 12):
            cv.line(g, (x, 142), (x + 3, 178), 115, 2)
    else:
        cv.rectangle(g, (50, 50), (270, 270), 110, -1)
        cv.circle(g, (160, 160), 34, 23, -1)
        if not symmetric:
            cv.rectangle(g, (52, 45), (108, 98), 23, -1)
    g = np.clip(g.astype(float) + rng.normal(0, 2, g.shape), 0, 255).astype(np.uint8)
    tr = cv.getRotationMatrix2D((160, 160), angle, 1.0)
    return cv.cvtColor(
        cv.warpAffine(g, tr, (320, 320), borderMode=cv.BORDER_REPLICATE), cv.COLOR_GRAY2RGB
    )


def mesh(phase: float = 0, broken: bool = False) -> np.ndarray:
    y, x = np.indices((320, 320))
    # Smooth repeating lattice with a 32 px period and independent phase.
    g = 120.0 + 48 * np.cos(2 * np.pi * x / 32 + phase) + 44 * np.cos(2 * np.pi * y / 32 - phase)
    if broken:
        g[130:158, 145:172] = 240
    return cv.cvtColor(g.astype(np.uint8), cv.COLOR_GRAY2RGB)


def fixture(root: Path) -> MVTecADAdapter:
    for i in range(18):
        path = root / "screw" / "train/good" / f"{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(part("screw", i, angle=i * 10)).save(path)
    for key, i in [("good", 83), ("nick", 84)]:
        test = root / "screw" / "test" / key / "input.png"
        test.parent.mkdir(parents=True, exist_ok=True)
        arr = part("screw", i)
        if key == "nick":
            gt = root / "screw/ground_truth/nick/input_mask.png"
            gt.parent.mkdir(parents=True)
            mask = np.zeros((320, 320), np.uint8)
            mask[150:153, 36:74] = 255
            arr[mask > 0] -= 25
            Image.fromarray(mask).save(gt)
        Image.fromarray(arr).save(test)
    return MVTecADAdapter(root, noncommercial_license_acknowledged=True)


def test_no_legacy_evidence_change():
    a = part("screw", 5)
    b = part("screw", 5, angle=2)
    before = measure(a, b, AlignedConfig())
    trace = AlignmentTrace()
    after = measure(a, b, AlignedConfig(), trace=trace)
    for attr in ("mask", "residual", "valid", "registered", "transform"):
        np.testing.assert_array_equal(getattr(before, attr), getattr(after, attr))
    assert before.registration == after.registration
    assert trace.reference_keypoints and trace.input_keypoints and trace.matches
    assert trace.ecc_converged is not None
    assert trace.correlation == pytest.approx(after.registration.correlation)
    bad = AlignmentTrace()
    with pytest.raises(UnsafeInputError):
        measure(a, np.zeros_like(b), AlignedConfig(), trace=bad)
    assert bad.rejection == "Insufficient image structure"
    with pytest.raises(UnsafeInputError):
        select(pipeline_id="pose-patch-anomaly")


@pytest.mark.parametrize("profile", ["screw", "metal_nut"])
@pytest.mark.parametrize("angle", [-153, 5, 87, 175])
def test_known_rotations(profile, angle):
    cfg = Config()
    a = describe(part(profile), profile, cfg)
    b = describe(part(profile, angle=angle), profile, cfg)
    pose = register(a, b, cfg)
    assert abs((pose.angle - angle + 180) % 360 - 180) < 1.1
    assert pose.iou > 0.92 and pose.margin > cfg.min_margin
    assert abs(pose.scale - 1) < 0.025
    m = pose.matrix[:, :2]
    np.testing.assert_allclose(m.T @ m, np.eye(2) * pose.scale**2, atol=1e-5)
    assert np.linalg.det(m) > 0


def test_symmetry_and_controls(tmp_path):
    cfg = Config()
    ring = describe(part("metal_nut", symmetric=True), "metal_nut", cfg)
    assert register(ring, ring, cfg).margin < cfg.min_margin
    adapter = fixture(tmp_path)
    split = partition(adapter.scan("screw", split="train"))
    detector, _ = enroll(adapter, split.reference, cfg)
    for image in (
        part("metal_nut"),
        np.random.default_rng(42).integers(0, 256, (320, 320, 3), dtype=np.uint8),
        cv.GaussianBlur(part("screw", angle=60), (41, 41), 10),
    ):
        out = timed(detector, image, "pose_multiple")
        assert out.prediction is None and out.attempt.failure
    with pytest.raises(UnsafeInputError) as err:
        timed(detector, np.zeros((80, 80, 3), np.uint8), "pose_multiple")
    assert err.value.code == "IMAGE_DIMENSION_MISMATCH"


@pytest.mark.parametrize("axis", [0, 45, 90, 135])
def test_ridge_support(axis):
    y, x = np.indices((240, 240)) - 120
    a = math.radians(axis)
    truth = (np.abs(y * np.cos(a) - x * np.sin(a)) < 1.5) & (
        np.abs(x * np.cos(a) + y * np.sin(a)) < 50
    )
    g = np.full(truth.shape, 120, np.uint8)
    g[truth] -= 25
    response = ridges(g) > 9
    assert response[truth].mean() > 0.90
    assert response[~truth].mean() < 0.005
    g[:] = 120
    g[110, 110] = 10
    assert not (ridges(g) > 9).any()


def test_lattice_phase_and_disruption():
    cfg = Config()
    for phase in (0, 0.75, 2.2):
        im = mesh(phase)
        pattern = lattice(im, cfg)
        residual, valid = patch_residual(im, pattern)
        assert valid.mean() > 0.8
        assert np.mean(residual[valid]) < 1
        changed = mesh(phase, True)
        defect, _ = patch_residual(changed, lattice(changed, cfg))
        assert defect[133:155, 149:168].mean() > 40
    with pytest.raises(UnsafeInputError):
        lattice(np.zeros_like(im), cfg)


def test_partition_dedup_and_disjointness(tmp_path):
    a = fixture(tmp_path)
    train = a.scan("screw", split="train")
    duplicate = replace(train.samples[0], image_sha256="f" * 64)
    groups = partition(train)
    assert groups == partition(replace(train, samples=(*reversed(train.samples), duplicate)))
    assert [len(x) for x in (groups.reference, groups.development, groups.calibration)] == [7, 5, 6]
    test = a.scan("screw")
    for sample in [groups.reference[0], groups.development[0], groups.calibration[0]]:
        leaked = replace(test.samples[0], pixel_sha256=sample.pixel_sha256)
        with pytest.raises(UnsafeInputError):
            groups.check_test(replace(test, samples=(leaked,)))
    with pytest.raises(UnsafeInputError):
        partition(test)
    with pytest.raises(UnsafeInputError):
        enroll(a, test.samples, Config())
    assert farthest([np.array([i]) for i in (0, 1, -1)], 3) == [0, 1, 2]


def test_review_denominators_and_transitions():
    cut = thresholds([float(i) for i in range(40)], 40)
    assert cut == pytest.approx({10: 37.05, 100: 35.1})
    held = thresholds([1.0] * 39, 40)
    assert held == {10: None, 100: None}

    def row(x, kind="nick"):
        return Row(kind, x, 1.0, Attempt(AlignmentTrace()), cut)

    old = [row(1), row(50), row(1, "good"), row(None), row(None, "good")]
    now = [row(50), row(1), row(None, "good"), row(10), row(40, "good")]
    rates = operating(now, 10)
    assert rates["automatic"] == 4 and rates["review"] == 1
    assert rates["auto_detections_per_defect"] == 1 / 3
    assert rates["false_positive_rate_among_automatic_normals"] == 1
    assert rates["cost_per_request_excluding_review"] == 21 / 5
    pairs = compare_rows(old, now, 10)
    assert pairs["retained_baseline"]["fn"] == 1
    assert pairs["transitions"]["tp_to_fn"] == 1
    assert pairs["new"]["fn"] == 1 and pairs["new"]["fp"] == 1
    assert pairs["deferred"]["review"] == 1
    assert operating([replace(old[1], cutoffs=held)], 10)["automatic"] == 0
    assert operating([], 10)["automatic_rate"] is None


def test_training_only_development(tmp_path, monkeypatch):
    a = fixture(tmp_path)
    original = a.scan

    def training(*args, **kwargs):
        assert kwargs["split"] == "train"
        return original(*args, **kwargs)

    monkeypatch.setattr(a, "scan", training)
    report = experiment(a, ["screw"], "development")
    arms = report["categories"][0]["arms"]
    assert len(arms) == 4
    assert all(z["requested"] == 5 for z in arms.values())
    for key in ("invalid", "../grid"):
        with pytest.raises(UnsafeInputError):
            experiment(a, [key], "development")


def test_cli_license_and_no_unintended_decisions(tmp_path, monkeypatch):
    a = fixture(tmp_path / "data")
    out = tmp_path / "report.json"
    argv = [
        "mvs-mvtec",
        "experiment",
        str(a.root),
        "--phase",
        "regression",
        "--categories",
        "screw",
        "--output",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        mvtec()
    assert not out.exists()
    argv.append("--acknowledge-noncommercial-license")
    mvtec()
    result = json.loads(out.read_text())
    assert str(a.root) not in out.read_text()
    assert ".png" not in out.read_text()
    new = result["pooled"]["v2.1"]
    assert new["operating"]["10"]["review"] == 2
    assert new["scored_but_uncalibrated"] == 2
    assert new["operating"]["10"]["automatic"] == 0
    assert result["categories"][0]["calibration"]["v2.1"]["required"] == 40
    with pytest.raises(SystemExit):
        mvtec()


def test_three_process_repeatability(tmp_path):
    a = fixture(tmp_path)
    code = """
import sys
from pathlib import Path
from manufacturing_vision_studio import MVTecADAdapter
from manufacturing_vision_studio.canonical import canonical_json_hash,sha256_bytes
from manufacturing_vision_studio.experimental.protocol import partition,enroll,Config
from manufacturing_vision_studio.experimental.development import timed
from manufacturing_vision_studio.mvtec_eval import _image
adapter=MVTecADAdapter(Path(sys.argv[1]),noncommercial_license_acknowledged=True)
sp=partition(adapter.scan("screw",split="train"))
m,_=enroll(adapter,sp.reference,Config())
p=timed(m,_image(adapter,sp.development[0]),'pose_multiple').prediction
assert p is not None
print(canonical_json_hash(m.binding()),p.score,sha256_bytes(p.mask.tobytes()),
      sha256_bytes(p.valid.tobytes()),sha256_bytes(p.residual.tobytes()))
"""
    assert (
        len(
            {
                subprocess.check_output([sys.executable, "-c", code, str(a.root)], timeout=45)
                for _ in range(3)
            }
        )
        == 1
    )


def test_registration_rejects_ambiguous_orientation_for_whole_request(tmp_path):
    from manufacturing_vision_studio.experimental.detector import Reference

    root = tmp_path / "data"
    for i in range(16):
        path = root / "metal_nut" / "train" / "good" / f"{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(part("metal_nut", seed=i, symmetric=True)).save(path)
    adapter = MVTecADAdapter(root, noncommercial_license_acknowledged=True)
    pool = partition(adapter.scan("metal_nut", split="train")).reference
    model, _ = enroll(adapter, pool, Config())
    result = timed(model, part("metal_nut", seed=70, symmetric=True), "pose_multiple")
    assert result.prediction is None
    assert result.attempt.failure == "Ambiguous part orientation"
    assert result.attempt.reference_index is None
    assert result.attempt.tried == 3
    assert all(isinstance(r, Reference) for r in model.refs)


def test_grid_model_rejects_blur_and_nonperiodic_views(tmp_path):
    for i in range(16):
        path = tmp_path / "grid" / "train" / "good" / f"{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        clean = mesh(phase=i / 9)
        rng = np.random.default_rng(i)
        noise = rng.integers(-3, 4, (320, 320, 1), dtype=np.int16)
        im = (clean.astype(np.int16) + noise).astype(np.uint8)
        Image.fromarray(im).save(path)
    adapter = MVTecADAdapter(tmp_path, noncommercial_license_acknowledged=True)
    split = partition(adapter.scan("grid", split="train"))
    model, _ = enroll(adapter, split.reference, Config())
    assert model.lattice_weight and model.lattice_weight > 0
    assert timed(model, im, "pose_multiple").prediction is not None
    rot = cv.warpAffine(im, cv.getRotationMatrix2D((160, 160), 60, 1.0), (320, 320))
    for other in [
        cv.GaussianBlur(rot, (41, 41), 10),
        np.zeros_like(im),
        np.random.default_rng(7).integers(0, 256, im.shape, dtype=np.uint8),
    ]:
        out = timed(model, other, "pose_multiple")
        assert out.prediction is None and out.attempt.failure


def test_untrusted_category_and_invalid_inputs(tmp_path):
    a = fixture(tmp_path)
    for categories, phase in [
        ([], "development"),
        (["screw"] * 2, "regression"),
        (["screw"], "train"),
        (["unknown"], "regression"),
    ]:
        with pytest.raises(UnsafeInputError):
            experiment(a, categories, phase)
    with pytest.raises(UnsafeInputError):
        MVTecADAdapter(tmp_path, noncommercial_license_acknowledged=False)
    with pytest.raises(UnsafeInputError):
        describe(part("screw"), "unknown", Config())


def test_metrics_do_not_consume_ground_truth_to_select_reference(tmp_path):
    from manufacturing_vision_studio.mvtec_eval import _image

    adapter = fixture(tmp_path)
    split = partition(adapter.scan("screw", split="train"))
    detector, _ = enroll(adapter, split.reference, Config())
    s = _image(adapter, split.development[0])
    original = timed(detector, s, "pose_multiple")
    assert original.prediction is not None
    # Vary only the illuminated surface within the same silhouette.
    changed = s.copy()
    mask = cv.erode(describe(s, "screw", Config()).mask, np.ones((15, 15), np.uint8))
    changed[mask > 0] -= 20
    new = timed(detector, changed, "pose_multiple")
    assert new.prediction is not None
    assert new.attempt.reference_index == original.attempt.reference_index
    assert new.prediction.score != original.prediction.score


def test_experiment_binding_is_separate_from_case_whitelist():
    from manufacturing_vision_studio.canonical import canonical_json_hash
    from manufacturing_vision_studio.experimental.registry import V21, resolve

    original = V21.describe()
    assert resolve(original) is V21
    for field, value in [("version", "2.0.0"), ("config_sha256", "0" * 64), ("pipeline_id", [])]:
        with pytest.raises(UnsafeInputError):
            resolve({**original, field: value})
    forged = V21.describe()
    forged["config"]["min_calibration"] = 0
    forged["config_sha256"] = canonical_json_hash(forged["config"])
    with pytest.raises(UnsafeInputError):
        resolve(forged)
