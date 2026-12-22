#!/usr/bin/env python3
"""Host tests for EDID handling: probe uploads carry untrusted EDIDs, so a truncated or partial one must raise
ValueError, never IndexError, a trailing partial 128-byte block must be ignored, and igfx_check must report it."""
import lzma
import os
import random
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import igfx_check as C  # noqa: E402
import igfx_plan as P  # noqa: E402

# issue #21: the reporter's 2880x1800 eDP panel EDID (256 bytes on the machine; only the first block was pasted).
# DTD0 is 2880x1800@60.001: pixel clock bytes 54-55 = 17 88 = 34839 in 10 kHz units -> 348390 kHz.
EDID_ISSUE_21 = bytes.fromhex(
    "00ffffffffffff000e77311400000000"
    "00210104b51e1378032f55a6544c9b24"
    "0d505400000001010101010101010101"
    "010101010101178840a0b0086e703020"
    "36002dbc10000018000000fd001e78e6"
    "e646010a202020202020000000fe0043"
    "534f542054330a2020202020000000fc"
    "004d4e453030375a41332d320a2001fc"
)

SHORT_LENGTHS = (0, 1, 54, 55, 56, 127)
PARSERS = (("preferred_timing", P.preferred_timing), ("edid_modes", P.edid_modes), ("edid_bpp", P.edid_bpp))

TRACE = "probe/trace/i915-0000_00_02.0.mmio.xz"
EDID_MEMBER = "probe/gpu/drm/card0-eDP-1.edid"
TRACE_TEXT = ("PCIDEV 0000:00:02.0 80867d55 11 f0000000 0 0 0 i915\n"
              "W 4 1000 0 f0000000 00000000 0 0\n")


def _patterns(n):
    """A truncated EDID can hold anything: zeros, erased flash and random bytes all occur."""
    yield bytes(n)
    yield b"\xff" * n
    rnd = random.Random(21)
    yield bytes(rnd.randrange(256) for _ in range(n))


def test_short_edids_raise_valueerror():
    for n in SHORT_LENGTHS:
        for data in _patterns(n):
            for name, fn in PARSERS:
                try:
                    fn(data)
                except ValueError:
                    pass
                except Exception as e:  # noqa: BLE001
                    raise AssertionError("%s(%d bytes) raised %r, want ValueError" % (name, n, e))
                else:
                    raise AssertionError("%s(%d bytes) did not raise" % (name, n))


def test_base_block_lengths_never_indexerror():
    # 128 is a complete base block; 129 and 200 carry a trailing partial block that must stay unindexed.
    for n in (128, 129, 200):
        for data in _patterns(n):
            for name, fn in PARSERS:
                try:
                    fn(data)
                except ValueError:
                    pass
                except Exception as e:  # noqa: BLE001
                    raise AssertionError("%s(%d bytes) raised %r, want a result or ValueError" % (name, n, e))


def test_valid_128_byte_edid_still_parses():
    t = P.preferred_timing(EDID_ISSUE_21)
    assert t["pclk_khz"] == 348390 and t["hactive"] == 2880 and t["vactive"] == 1800, t
    assert P.edid_modes(EDID_ISSUE_21) == [(348390, 2880)]
    assert P.edid_bpp(EDID_ISSUE_21) == 30


def test_trailing_partial_block_is_ignored():
    # a DisplayID extension whose type I timing is preferred, larger and faster than the base DTD: if the 72 bytes
    # left after truncating to 200 were indexed, it would win preferred_timing and add a mode.
    ext = bytearray(128)
    ext[0], ext[1], ext[2] = 0x70, 0x03, 20
    ext[5], ext[6], ext[7] = 0x03, 0x00, 20
    q = bytearray(20)
    q[0:3] = (60000 - 1).to_bytes(3, "little")   # 600000 kHz in 10 kHz units
    q[3] = 0x80                                 # preferred
    q[4:6] = (5120 - 1).to_bytes(2, "little")     # hactive
    q[6:8] = (640 - 1).to_bytes(2, "little")      # hblank
    q[12:14] = (2880 - 1).to_bytes(2, "little")   # vactive
    q[14:16] = (100 - 1).to_bytes(2, "little")    # vblank
    ext[8:28] = q
    truncated = EDID_ISSUE_21 + bytes(ext)[:72]
    assert len(truncated) == 200
    assert P.preferred_timing(truncated) == P.preferred_timing(EDID_ISSUE_21)
    assert P.edid_modes(truncated) == P.edid_modes(EDID_ISSUE_21)
    assert P.edid_bpp(truncated) == P.edid_bpp(EDID_ISSUE_21)
    # sanity: the same extension completed to 256 bytes is parsed, so the fixture really exercises the loop.
    full = EDID_ISSUE_21 + bytes(ext)
    assert P.preferred_timing(full)["hactive"] == 5120
    assert (600000, 5120) in P.edid_modes(full)


def _upload(folder, edid):
    """A probe zip with an mmiotrace and an EDID member (no VBT), like the 1401 probe uploads."""
    path = os.path.join(folder, "probe.zip")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(TRACE, lzma.compress(TRACE_TEXT.encode()))
        z.writestr(EDID_MEMBER, edid)
    return path


def test_truncated_edid_is_no_timing_not_a_crash():
    with tempfile.TemporaryDirectory() as d:
        _upload(d, bytes(20))
        uploads = list(C.machines(d))
        assert len(uploads) == 1, uploads
        _, f, tr, ed, vb = uploads[0]
        try:
            assert C.check(f, tr, ed, vb) == ("no-timing", None, None)
        finally:
            f.close()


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
