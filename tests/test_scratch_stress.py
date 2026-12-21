"""Synthetic tests for the separate post hoc lighting check."""

import runpy
import sys

import numpy as np
import pytest

script = runpy.run_path("scripts/scratch_stress.py")
Background = script["Background"]


def test_corners_adjustment_and_unsupported_exposure():
    profile = Background.fit([190.0, 200.0, 210.0])
    for level in (190, 200, 210):
        v = np.full((256, 256, 3), level, np.uint8)
        v[64:192, 64:192] = 0
        assert profile.adjust(v) is v
    for level in (175, 225):
        v = np.full((256, 256, 3), level, np.uint8)
        assert (profile.adjust(v) == 200).all()
        assert (v == level).all()
    for level in (0, 100, 255):
        assert profile.adjust(np.full((256, 256, 3), level, np.uint8)) is None
    for invalid in ([], [0], [float("nan")]):
        with pytest.raises(ValueError):
            Background.fit(invalid)


def test_stress_is_opt_in_and_keeps_data_external(monkeypatch):
    args = ["scratch_stress.py", "."]
    for values in (args, [*args, "--acknowledge-noncommercial-license"]):
        monkeypatch.setattr(sys, "argv", values)
        with pytest.raises(SystemExit) as error:
            script["main"]()
        assert error.value.code == 2
