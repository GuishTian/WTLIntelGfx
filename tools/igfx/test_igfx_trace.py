#!/usr/bin/env python3
"""Host tests for igfx_trace.py: no recorded machine needed, so they run anywhere with python3.

The fixture is a synthetic mmiotrace in the shape a probe upload carries: a PCIDEV header for the Intel display
function and its BAR0, then R/W lines with physical addresses and values. It covers the register name map
(transcoder, pipe, plane, DDI and PCH blocks), last-write state, the write sequence and the mode decode.
"""
import lzma
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import igfx_trace as T  # noqa: E402

BAR0 = 0xD0000000


def _trace(lines, header="PCIDEV 0000:00:02.0 80867d55 0 %08x 0 0 0 i915\n" % (BAR0 | 4)):
    path = os.path.join(tempfile.mkdtemp(), "t.mmio.xz")
    with lzma.open(path, "wt") as f:
        f.write(header + "".join(lines))
    return path


def _w(off, val):
    return "W 4 0.000000 0 %016x %08x 0 1\n" % (BAR0 + off, val)


def _r(off, val):
    return "R 4 0.000000 0 %016x %08x 0 1\n" % (BAR0 + off, val)


def test_decode_collects_the_last_value_of_each_named_register():
    path = _trace([_w(0x60000, 0x0A9F09FF), _w(0x6000C, 0x069F063F), _w(0x6001C, 0x09FF063F),
                   _w(0x60000, 0x0A9F09FF)])          # the later write wins
    bar0, last, seq = T.decode(path)
    assert bar0 == BAR0
    assert last["_DEVICE"] == 0x7D55
    assert last["HTOTAL_A"] == 0x0A9F09FF
    assert last["VTOTAL_A"] == 0x069F063F
    assert last["PIPESRC_A"] == 0x09FF063F
    assert seq == [("HTOTAL_A", 0x0A9F09FF), ("VTOTAL_A", 0x069F063F), ("PIPESRC_A", 0x09FF063F),
                   ("HTOTAL_A", 0x0A9F09FF)]


def test_writes_outside_the_bar_or_to_unnamed_offsets_are_ignored():
    path = _trace([_w(0x200000, 1), _w(0x1234, 2), _w(0x64010, 3)])   # past the 2 MiB BAR, unmapped, AUX_CTL
    bar0, last, seq = T.decode(path)
    assert bar0 == BAR0
    assert seq == []
    assert set(last) == {"_DEVICE"}


def test_a_non_intel_pci_header_is_skipped_until_the_intel_one():
    nvidia = "PCIDEV 0000:01:00.0 10de:2684 0 00000000e0000000 0 0 0 nvidia\n"
    intel = "PCIDEV 0000:00:02.0 80867d55 0 %08x 0 0 0 i915\n" % (BAR0 | 4)
    path = _trace(["W 4 0 0 00000000e0000000 00000001 0 1\n", _w(0x60000, 0x0A9F09FF)], header=nvidia + intel)
    # the Intel header is not first: decode keeps looking, and drops writes seen before it
    assert T.decode(path)[2] == [("HTOTAL_A", 0x0A9F09FF)]


def test_register_names_cover_instances_and_blocks():
    assert T.name(0x60000) == "HTOTAL_A"
    assert T.name(0x6101C) == "PIPESRC_B"
    assert T.name(0x60400) == "TRANS_DDI_FUNC_CTL_A"
    assert T.name(0x71008) == "TRANSCONF_B"
    assert T.name(0x70180) == "PLANE_CTL_1_A"
    assert T.name(0x70188) == "PLANE_STRIDE_1_A"
    assert T.name(0x70290) == "PLANE_SIZE_2_A"
    assert T.name(0x72190) == "PLANE_SIZE_1_C"
    assert T.name(0x64000) == "DDI_BUF_CTL_A"
    assert T.name(0x64100) == "DDI_BUF_CTL_B"
    assert T.name(0xC7204) == "PP_CONTROL"
    assert T.name(0x164288) == "DPLL0_CFGCR1"
    assert T.name(0x1234) is None


def test_mode_reads_totals_and_pipe_source():
    path = _trace([_w(0x60000, 0x0A9F09FF), _w(0x6000C, 0x069F063F), _w(0x6001C, 0x09FF063F)])
    _, last, _ = T.decode(path)
    assert T.mode(last, "A") == {"hactive": 2560, "htotal": 2720, "vactive": 1600, "vtotal": 1696,
                                "pipesrc": (2560, 1600)}
    assert T.mode(last, "B") is None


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
