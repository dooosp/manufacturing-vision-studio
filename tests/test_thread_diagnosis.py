"""Independent checks for the aggregate-only v2.4 failure report."""

import runpy
import sys

import pytest


def test_weighted_pixel_recall_and_support_boundaries():
    helpers = runpy.run_path("scripts/thread_diagnosis.py")
    finding = helpers["Finding"]
    summarize = helpers["summarize"]
    summary = summarize(
        [
            finding(0.2, 0, False, True, 1, 10, "neck"),
            finding(0.8, 0.5, True, False, 54, 90, "thread"),
        ]
    )
    assert summary["old_mask_pixel_recall"] == 0.55
    assert summary["under_half_period_support"] == summary["no_period_support"] == 1
    assert summary["v24_thread_fraction_min_median_max"] == [0.2, 0.5, 0.8]
    assert summary["highest_region_ratio"] == {"neck": 1, "thread": 1}
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        summarize([finding(0.9, 0.1, False, False, 1, 0, "tip")])


def test_diagnosis_requires_acknowledgment_and_external_root(monkeypatch):
    for flags in ([], ["--acknowledge-noncommercial-license"]):
        monkeypatch.setattr(sys, "argv", ["thread_diagnosis.py", ".", *flags])
        with pytest.raises(SystemExit) as info:
            runpy.run_path("scripts/thread_diagnosis.py")["main"]()
        assert info.value.code == 2
