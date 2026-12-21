#!/usr/bin/env python3
"""Host tests for igfx_check.py's stride normalization, using the ThinkBook 16 G6+ IMH eDP plane as the tiled case."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import igfx_check as C  # noqa: E402

LINEAR = 0x84000000
X_TILED = 0x84000400
Y_TILED = 0x84001000
FOUR_TILED = 0x84001400


def test_linear_stride_is_already_64b_units():
    assert C.stride_64b(LINEAR, 0x50) == 0x50


def test_tiled_stride_is_converted_from_tile_widths():
    assert C.stride_64b(FOUR_TILED, 0x50) == 0xA0   # 4-tiled and Yf: 128-byte tiles
    assert C.stride_64b(Y_TILED, 0x50) == 0xA0
    assert C.stride_64b(X_TILED, 0x14) == 0xA0      # X-tiled: 512-byte tiles


def test_missing_plane_ctl_or_stride_passes_through():
    assert C.stride_64b(None, 0x50) == 0x50
    assert C.stride_64b(FOUR_TILED, None) is None


def test_unknown_tiling_passes_through():
    for bits in (2, 3, 6, 7):
        assert C.stride_64b(bits << 10, 0x50) == 0x50


def test_tile_width_scales_any_stride():
    assert C.stride_64b(FOUR_TILED, 0x100) == 0x200
    assert C.stride_64b(X_TILED, 0x10) == 0x80
    assert C.stride_64b(LINEAR, 0x77) == 0x77


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  " + name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL %s: %r" % (name, e))
    print("%d failure(s)" % fails)
    sys.exit(1 if fails else 0)
