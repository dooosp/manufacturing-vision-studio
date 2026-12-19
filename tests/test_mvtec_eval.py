"""Evaluator contract on generated images only. No third-party samples are required."""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from manufacturing_vision_studio import mvtec_eval as bench
from manufacturing_vision_studio.adapters import MVTecADAdapter
from manufacturing_vision_studio.cli import mvtec
from manufacturing_vision_studio.errors import EvidenceError, UnsafeInputError
from manufacturing_vision_studio.synthetic import generate_synthetic_part


def make_fixture(root: Path, category: str = "mock", seed: int = 7) -> Path:
    paths = ["train/good/z", "train/good/a", "test/good/x", "test/scratch/y"]
    for offset, name in enumerate(paths):
        path = root / category / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(generate_synthetic_part(seed=seed + offset))
    # Independent, known truth in the coordinate system of the inspected part.
    image = Image.open(io.BytesIO(path.read_bytes())).convert("RGB")
    mask = Image.new("L", image.size)
    for target, value in [(image, (60, 60, 60)), (mask, 255)]:
        ImageDraw.Draw(target).rectangle((150, 150, 249, 152), fill=value)
    image.save(path)
    gt = root / category / "ground_truth/scratch/y_mask.png"
    gt.parent.mkdir(parents=True)
    mask.save(gt)
    return root


@pytest.fixture
def adapter(tmp_path):
    return MVTecADAdapter(
        make_fixture(tmp_path / "external"), noncommercial_license_acknowledged=True
    )


def test_roc_and_operating_points():
    low, high = np.array([1, 0]), np.array([0, 1])
    assert bench.roc(high, low) == {"auroc": 1, "fpr_at_95_tpr": 0}
    assert bench.roc(low, high)["auroc"] == 0
    assert bench.roc(high, high) == {"auroc": 0.5, "fpr_at_95_tpr": 1}
    assert bench.roc(np.array([1, 19]), np.array([3, 1]))["fpr_at_95_tpr"] == 0.25
    assert bench.roc(high, low * 0)["auroc"] is None
    rows = [(True, 0.5, "scratch"), (False, 0.8, "good")]
    for cost in (10, 100):
        point = bench.operating_point(rows, 0.5, 3, 1, cost)
        assert point["automatic_cost_per_request"] == (cost + 1) / 3
        assert point["needs_review_rate"] == 1 / 3
        assert point["missed_by_type"] == {"scratch": 1}
    assert bench.operating_point(rows, None, 3, 1, 10)["needs_review_rate"] == 1


def test_valid_support_and_native_mask_f1():
    truth = np.array([[True, True, False, True]])
    valid = np.array([[True, True, True, False]])
    p = bench.Prediction(
        0.9, np.array([[5.0, 3.0, 1.0, 0.0]]), valid, np.array([[True, False, True, True]])
    )
    scores = bench.Scores()
    scores.add(p, truth, "dent", valid)
    result = scores.summary()
    assert result["image"]["auroc"] is None
    assert result["pixel"]["f1"] == 0.5
    assert result["pixel"]["auroc"] == 1
    assert result["pixel"]["excluded_defect_pixels"] == 1
    assert result["pixel"]["valid_fraction"] == 0.75


def test_cli_on_generated_data(adapter, tmp_path, monkeypatch, capsys):
    args = ["mvs-mvtec", "eval", str(adapter.root), "--categories", "mock"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        mvtec()
    args.append("--acknowledge-noncommercial-license")
    monkeypatch.setattr(sys, "argv", [*args, "--check-only"])
    mvtec()
    check = json.loads(capsys.readouterr().out)
    assert check["mode"] == "check-only"
    item = check["categories"][0]
    assert "v1" not in item
    assert item["requested"] == 2 and item["calibration_size"] == 1
    train = adapter.scan("mock", split="train")
    assert item["reference_sha256"] == min(s.image_sha256 for s in train.samples)
    assert [s.image_relative_path.split("/")[-1] for s in train.samples] == ["a.png", "z.png"]
    out = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", [*args, "--output", str(out)])
    mvtec()
    report = json.loads(out.read_bytes())
    assert str(adapter.root) not in out.read_text()
    assert report["mode"] == "evaluation"
    row = report["categories"][0]
    assert row["test_sha256"] == item["test_sha256"]
    for key in ("v1", "v2"):
        assert row[key]["common_decisions"]["images"] == 2
        assert row[key]["decided"]["pixel"]["tp"] > 0
        assert row[key]["calibration_decisions"] == 1
        assert row[key]["abstentions"] == 0
        assert report["macro"][key]["image_auroc"] == row[key]["decided"]["image"]["auroc"]
    with pytest.raises(SystemExit):
        mvtec()
    monkeypatch.setattr(sys, "argv", [*args, "--output", str(adapter.root / "out.json")])
    with pytest.raises(SystemExit):
        mvtec()


def test_all_review(adapter, monkeypatch):
    def abstain(*args):
        raise UnsafeInputError("Ambiguous", code="MODEL_ABSTAINED")

    monkeypatch.setattr(bench, "predict", abstain)
    report = bench.evaluate(adapter, ["mock"])
    for key in ("v1", "v2"):
        result = report["categories"][0][key]
        assert report["macro"][key]["image_auroc"] is None
        assert result["abstained_defects"] == 1
        assert result["abstentions"] == 2
        assert result["common_decisions"]["images"] == 0
        assert result["cost_scenarios"]["100"]["needs_review_rate"] == 1


def test_bad_inputs(adapter):
    with pytest.raises(UnsafeInputError):
        bench.evaluate(adapter, ["../mock"])
    with pytest.raises(UnsafeInputError):
        bench.evaluate(adapter, ["mock", "mock"])
    gt = adapter.root / "mock/ground_truth/scratch/y_mask.png"
    gt.unlink()
    with pytest.raises(EvidenceError, match="missing"):
        bench.evaluate(adapter, ["mock"], check_only=True)
    Image.new("L", (512, 384), 128).save(gt)
    with pytest.raises(UnsafeInputError, match="mask"):
        bench.evaluate(adapter, ["mock"], check_only=True)


def test_hash_recheck_leakage_and_symlink(adapter):
    sample = adapter.scan("mock").samples[0]
    path = adapter.root / sample.image_relative_path
    train = adapter.root / "mock/train/good/a.png"
    path.write_bytes(train.read_bytes())
    with pytest.raises(EvidenceError, match="changed"):
        adapter.read_verified(sample.image_relative_path, sample.image_sha256)
    with pytest.raises(UnsafeInputError, match="independent"):
        bench.evaluate(adapter, ["mock"])
    path.unlink()
    path.symlink_to(train)
    with pytest.raises(UnsafeInputError):
        adapter.scan("mock")


def test_pooled_denominators_and_library_failure(adapter, monkeypatch):
    import cv2 as cv

    make_fixture(adapter.root, "other", 42)
    original = bench.predict
    calls = 0

    def fail_one(*args):
        nonlocal calls
        calls += 1
        if calls == 3:  # v1 on the first test normal, following two calibrations
            raise cv.error("simulated failure")
        return original(*args)

    monkeypatch.setattr(bench, "predict", fail_one)
    report = bench.evaluate(adapter, ["mock", "other"])
    pool = report["pooled"]
    assert pool["requested"] == 4
    assert pool["v1"]["decision_rate"] == 0.75
    assert pool["v1"]["processing_errors"] == 1
    assert pool["v1"]["abstentions"] == 0
    assert pool["v1"]["cost_scenarios"]["10"]["needs_review_rate"] == 0.25
    assert pool["v2"]["common_decisions"]["images"] == 3
    assert pool["v2"]["decided"]["images"] == 4
    assert report["macro"]["v1"]["image_auroc"] is None


def test_reencoded_training_pixels_are_rejected(adapter):
    with Image.open(adapter.root / "mock/train/good/a.png") as image:
        image.save(adapter.root / "mock/test/good/x.png", compress_level=0)
    with pytest.raises(UnsafeInputError, match="independent"):
        bench.evaluate(adapter, ["mock"], check_only=True)


def test_dataset_reader_keeps_png_and_container_checks(adapter):
    path = adapter.root / "mock/test/good/x.png"
    original = path.read_bytes()
    path.write_bytes(original + b"trailing-data")
    with pytest.raises(UnsafeInputError):
        adapter.scan("mock")
    Image.new("RGB", (512, 384)).save(path, format="JPEG")
    with pytest.raises(UnsafeInputError):
        adapter.scan("mock")
