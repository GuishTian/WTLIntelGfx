#!/usr/bin/env python3
"""Host tests for igfx_check.py: stride normalization (the ThinkBook 16 G6+ IMH eDP plane as the tiled case) and
end-to-end checks on synthetic probe-upload zips (mmiotrace + EDID) driven through machines() and check()."""
import lzma
import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import igfx_check as C  # noqa: E402
import igfx_plan as P  # noqa: E402

LINEAR = 0x84000000
X_TILED = 0x84000400
Y_TILED = 0x84001000
FOUR_TILED = 0x84001400

# 128-byte EDID of the MTL 125H 2880x1800 eDP panel from upstream issue #21 (watchthelight-labs/WTLIntelGfx); its base
# DTD is 348.39 MHz 2880x1800 with 3040x1910 totals.
EDID = bytes.fromhex(
    "00ffffffffffff000e77311400000000"
    "00210104b51e1378032f55a6544c9b24"
    "0d505400000001010101010101010101"
    "010101010101178840a0b0086e703020"
    "36002dbc10000018000000fd001e78e6"
    "e646010a202020202020000000fe0043"
    "534f542054330a2020202020000000fc"
    "004d4e453030375a41332d320a2001fc"
)

DEVICE = 0x7D55                     # MTL iGPU, display version 14
BAR0 = 0xF0000000
TRACE = "probe/trace/i915-0000_00_02.0.mmio.xz"
EDID_MEMBER = "probe/gpu/drm/card0-eDP-1.edid"
VBT_MEMBER = "probe/sys/kernel/debug/dri/0/i915_vbt.bin"

# transcoder register offsets inside the pipe block; B repeats them one block (+0x1000) later, planes too
TIMING = {"HTOTAL": 0x00, "HBLANK": 0x04, "HSYNC": 0x08, "VTOTAL": 0x0C, "VBLANK": 0x10, "VSYNC": 0x14, "PIPESRC": 0x1C}
PLANE = {"PLANE_CTL_1": 0x00, "PLANE_STRIDE_1": 0x08, "PLANE_SIZE_1": 0x10}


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


def _recorded(t="A", over=None):
    """(offset, value) pairs for every register the checker compares, planned from EDID; over maps a name to the value
    the trace should record instead (the offset stays the planned one)."""
    plan = P.plan(P.preferred_timing(EDID), P.display_version(DEVICE))
    shift = 0x1000 if t == "B" else 0
    regs = {k: (0x60000 + shift + o, plan[k]) for k, o in TIMING.items()}
    regs.update({k: (0x70180 + shift + o, 0 if k == "PLANE_CTL_1" else plan[k]) for k, o in PLANE.items()})
    for k, v in (over or {}).items():
        regs[k] = (regs[k][0], v)
    return sorted(regs.values())


def _trace(regs, device=DEVICE):
    """An xz-compressed mmiotrace of the iGPU writing regs, in igfx_trace's PCIDEV/W line format."""
    lines = ["PCIDEV 0000:00:02.0 8086%04x 11 %08x 0 0 0 i915" % (device, BAR0)]
    for n, (off, val) in enumerate(regs):
        lines.append("W 4 %d 0 %08x %08x 0 0" % (1000 + 4 * n, BAR0 + off, val))
    return lzma.compress(("\n".join(lines) + "\n").encode())


def _upload(folder, name="probe.zip", members=None):
    path = os.path.join(folder, name)
    with zipfile.ZipFile(path, "w") as z:
        for member, data in (members or {TRACE: _trace(_recorded()), EDID_MEMBER: EDID}).items():
            z.writestr(member, data)
    return path


def _check(folder):
    """Run check() on the single upload machines() finds in folder."""
    uploads = list(C.machines(folder))
    assert len(uploads) == 1, uploads
    _, f, tr, ed, vb = uploads[0]
    try:
        return C.check(f, tr, ed, vb)
    finally:
        f.close()


def test_machines_yields_the_probe_upload():
    with tempfile.TemporaryDirectory() as d:
        path = _upload(d)
        uploads = list(C.machines(d))
        assert len(uploads) == 1, uploads
        z, f, tr, ed, vb = uploads[0]
        f.close()
        assert z == path
        assert tr == TRACE and ed == EDID_MEMBER and vb is None


def test_machines_skips_a_zip_without_an_edid_and_a_non_zip():
    with tempfile.TemporaryDirectory() as d:
        _upload(d, "trace-only.zip", {TRACE: _trace(_recorded())})
        with open(os.path.join(d, "junk.zip"), "wb") as out:
            out.write(b"not a zip")
        assert list(C.machines(d)) == []


def test_check_matches_the_good_upload():
    with tempfile.TemporaryDirectory() as d:
        _upload(d)
        assert _check(d) == ("A", {}, [])


def test_check_diffs_a_corrupted_htotal():
    want = 0x0BDF0B3F                  # pack(2880, 3040): the issue #21 DTD's active size and totals
    got = want + 0x10000               # corrupt the totals half so the active size still identifies transcoder A
    with tempfile.TemporaryDirectory() as d:
        _upload(d, members={TRACE: _trace(_recorded(over={"HTOTAL": got})), EDID_MEMBER: EDID})
        assert _check(d) == ("A", {"HTOTAL": (want, got)}, [])


def test_check_reports_an_unknown_device_id():
    with tempfile.TemporaryDirectory() as d:
        _upload(d, members={TRACE: _trace(_recorded(), device=0x1234), EDID_MEMBER: EDID})
        assert _check(d) == ("unknown-device", None, None)


def test_check_finds_the_registers_on_transcoder_b():
    with tempfile.TemporaryDirectory() as d:
        _upload(d, members={TRACE: _trace(_recorded("B")), EDID_MEMBER: EDID})
        assert _check(d) == ("B", {}, [])


def test_check_skips_a_trace_that_is_not_xz():
    with tempfile.TemporaryDirectory() as d:
        _upload(d, members={TRACE: b"garbage", EDID_MEMBER: EDID})
        assert _check(d) == ("bad-trace", None, None)


def test_check_reports_a_trace_without_a_pcidev_header():
    with tempfile.TemporaryDirectory() as d:
        _upload(d, members={TRACE: lzma.compress(b"no device here\n"), EDID_MEMBER: EDID})
        assert _check(d) == ("unknown-device", None, None)


def test_check_skips_a_short_vbt():
    with tempfile.TemporaryDirectory() as d:
        _upload(d, members={TRACE: _trace(_recorded()), EDID_MEMBER: EDID, VBT_MEMBER: b"$VBT" + b"\0" * 20})
        assert _check(d) == ("bad-vbt", None, None)


def test_check_reports_a_short_edid_as_no_timing():
    with tempfile.TemporaryDirectory() as d:
        _upload(d, members={TRACE: _trace(_recorded()), EDID_MEMBER: EDID[:20]})
        assert _check(d) == ("no-timing", None, None)


def _run(folder):
    import io
    from contextlib import redirect_stderr, redirect_stdout

    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = C.main(["igfx_check.py", folder])
    return rc, out.getvalue(), err.getvalue()


def test_cli_bad_vbt_counts_as_failure():
    # plan failure (bad-vbt) is a failure, not a skip: two uploads => 1/2, nonzero exit
    with tempfile.TemporaryDirectory() as d:
        _upload(d, "good.zip", {TRACE: _trace(_recorded()), EDID_MEMBER: EDID})
        _upload(d, "bad.zip", {TRACE: _trace(_recorded()), EDID_MEMBER: EDID, VBT_MEMBER: b"$VBT" + b"\0" * 20})
        rc, out, _ = _run(d)
        assert rc == 1
        assert "FAIL " in out and " bad-vbt" in out
        assert "1/2 recorded panels match the plan" in out


def test_cli_bad_link_counts_as_failure():
    # plan failure (bad-link) is a failure, not a skip (the reported two-upload case)
    real = C.X.decode
    calls = []

    def boom(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            return real(*a, **k)
        raise ValueError("boom")

    with tempfile.TemporaryDirectory() as d:
        _upload(d, "a_good.zip", {TRACE: _trace(_recorded()), EDID_MEMBER: EDID})
        _upload(d, "b_link.zip", {TRACE: _trace(_recorded()), EDID_MEMBER: EDID})
        C.X.decode = boom
        try:
            rc, out, _ = _run(d)
        finally:
            C.X.decode = real
        assert rc == 1
        assert "FAIL " in out and " bad-link" in out
        assert "1/2 recorded panels match the plan" in out


def test_cli_unreadable_upload_stays_skip():
    # an upload that cannot be read (bad trace) stays a skip, so a good one still passes as 1/1
    with tempfile.TemporaryDirectory() as d:
        _upload(d, "good.zip", {TRACE: _trace(_recorded()), EDID_MEMBER: EDID})
        _upload(d, "broken.zip", {TRACE: b"garbage", EDID_MEMBER: EDID})
        rc, out, _ = _run(d)
        assert rc == 0
        assert "SKIP " in out and " bad-trace" in out
        assert "1/1 recorded panels match the plan" in out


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
