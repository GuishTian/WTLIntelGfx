#!/usr/bin/env python3
"""Host tests for the mmiotrace decoders' input guards: a malformed PCIDEV/W/R line from a probe upload is skipped,
never raising, while a valid trace still decodes the registers it records."""
import lzma
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import igfx_aux as X  # noqa: E402
import igfx_trace as T  # noqa: E402

DEVICE = 0x7D55
BAR0 = 0xF0000000
PCIDEV = "PCIDEV 0000:00:02.0 80867d55 11 f0000000 0 0 0 i915"
EMPTY_TRACE = (None, {}, [])
EMPTY_AUX = ({}, [], None)


def _decode(lines):
    """(igfx_trace.decode, igfx_aux.decode) on the given lines as an xz-compressed mmiotrace."""
    fd, path = tempfile.mkstemp(suffix=".mmio.xz")
    os.close(fd)
    try:
        with lzma.open(path, "wt") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        return T.decode(path), X.decode(path)
    finally:
        os.unlink(path)


def test_bare_or_truncated_w_lines_are_skipped():
    for lines in (["W"], ["W 4"], ["W 4 0 0 f0000000"]):
        assert _decode(lines) == (EMPTY_TRACE, EMPTY_AUX), lines


def test_non_hex_w_fields_are_skipped():
    trace, aux = _decode([PCIDEV, "W 4 0 1 f0060000 zz 0 1", "W 4 0 1 f006zzzz 1 0 1"])
    assert trace == (BAR0, {"_DEVICE": DEVICE}, [])
    assert aux == EMPTY_AUX


def test_bare_or_truncated_pcidev_lines_are_skipped():
    for lines in (["PCIDEV"], ["PCIDEV 0000:00:02.0"]):
        assert _decode(lines) == (EMPTY_TRACE, EMPTY_AUX), lines


def test_truncated_w_lines_after_a_header_are_skipped():
    assert _decode([PCIDEV, "W 4 0 1 f0060000", "W"]) == ((BAR0, {"_DEVICE": DEVICE}, []), EMPTY_AUX)


def test_very_long_line_does_not_crash():
    line = "W 4 0 1 f0060000 " + "a" * (1024 * 1024) + " 0 1"
    trace, aux = _decode([PCIDEV, line])   # the value is valid hex, just enormous
    assert trace[0] == BAR0 and len(trace[2]) == 1
    assert aux == EMPTY_AUX


def test_empty_file_decodes_to_nothing():
    assert _decode([]) == (EMPTY_TRACE, EMPTY_AUX)


def test_valid_trace_still_decodes_registers():
    trace, _ = _decode([PCIDEV,
                        "W 4 0 1 f0060000 08981897 0 1",   # HTOTAL_A
                        "W 4 0 1 f006000c 07060679 0 1"])  # VTOTAL_A
    bar0, last, seq = trace
    assert bar0 == BAR0
    assert last["HTOTAL_A"] == 0x08981897 and last["VTOTAL_A"] == 0x07060679
    assert seq == [("HTOTAL_A", 0x08981897), ("VTOTAL_A", 0x07060679)]


def test_sink_rate_table_without_the_low_byte():
    # DPCD 0x11 answered but 0x10 did not: the low byte is 0, not a None the table cannot OR
    assert X.sink_rate_table({0x11: 0x55}) == [(0x55 << 8) * 200 // 1000]


def test_out_of_range_aux_data_word_is_ignored():
    # 0x100000000 does not fit the 32-bit AUX data register; it is skipped instead of overflowing _bytes()
    trace, aux = _decode([PCIDEV,
                          "W 4 0 1 f0064014 100000000 0 1",
                          "W 4 0 1 f0064010 80300000 0 1"])   # CTL: busy, size 3
    assert trace == (BAR0, {"_DEVICE": DEVICE}, [])
    assert aux == EMPTY_AUX


def test_valid_aux_trace_still_decodes_refclk_and_dpcd_read():
    _, aux = _decode([PCIDEV,
                      "R 4 0 1 f0051004 40000000 0 1",       # DSSM: refclk strap 2 -> 38400 kHz
                      "W 4 0 1 f0064014 90000100 0 1",       # AUX request: native read, addr 1
                      "W 4 0 1 f0064010 80300000 0 1",       # CTL: busy, size 3
                      "R 4 0 1 f0064010 40200000 0 1",       # CTL: done, reply size 2
                      "R 4 0 1 f0064014 00000000 0 1"])      # reply byte 0 ACK 0, then one DPCD byte
    reads, writes, refclk = aux
    assert refclk == 38400
    assert reads == {1: 0} and writes == []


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
