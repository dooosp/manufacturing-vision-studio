"""Keep optional tracing from changing the exact legacy residual map."""

import cv2 as cv
import numpy as np
from test_vision_experiment import part

from manufacturing_vision_studio import AlignedConfig
from manufacturing_vision_studio.alignment import AlignmentTrace, measure


def test_gradient_destination_is_stable_across_heap_layouts(monkeypatch):
    reference = part("screw", 5)
    inspected = part("screw", 5, angle=2)
    native = cv.magnitude
    addresses = []

    def magnitude(x, y, dst=None):
        # Emulate different addresses from the default output allocator. On
        # x86 a scalar prefix can round differently from the vector body.
        if dst is None:
            storage = np.empty(x.size + 16, np.float32)
            start = (-storage.ctypes.data // storage.itemsize + _offset) % 16
            dst = storage[start : start + x.size].reshape(x.shape)
        addresses.append(dst.ctypes.data % 64)
        return native(x, y, dst)

    monkeypatch.setattr(cv, "magnitude", magnitude)
    _offset = 0
    base = measure(reference, inspected, AlignedConfig())
    for _offset in (1, 2, 4, 8, 12, 15):
        observed = measure(reference, inspected, AlignedConfig(), trace=AlignmentTrace())
        for attr in ("mask", "residual", "valid", "registered", "transform"):
            np.testing.assert_array_equal(getattr(base, attr), getattr(observed, attr))
        assert base.registration == observed.registration
    assert addresses and set(addresses) == {0}
