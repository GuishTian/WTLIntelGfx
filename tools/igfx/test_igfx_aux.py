#!/usr/bin/env python3
"""Host tests for igfx_aux.py: no recorded machine needed, so they run anywhere with python3.

The fixtures are synthetic mmiotraces of the DP AUX channel A handshake (request words, the CTL start, the CTL done
read with the reply size, then reply words) plus the DSSM reference-clock strap, in the shape a probe upload carries.
They cover native reads (acknowledged and failed), native writes, the reference clock and the link Linux chose.
"""
import lzma
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import igfx_aux as X  # noqa: E402

BAR0 = 0xD0000000
DSSM = 0x51004
AUX_CTL, AUX_DATA = 0x64010, 0x64014


def _trace(lines):
    path = os.path.join(tempfile.mkdtemp(), "t.mmio.xz")
    with lzma.open(path, "wt") as f:
        f.write("PCIDEV 0000:00:02.0 8086:7d55 0 %08x 0 0 0 i915\n" % (BAR0 | 4) + "".join(lines))
    return path


def _w(off, val):
    return "W 4 0.000000 0 %016x %08x 0 1\n" % (BAR0 + off, val)


def _r(off, val):
    return "R 4 0.000000 0 %016x %08x 0 1\n" % (BAR0 + off, val)


def _words(msg):
    msg += b"\0" * (-len(msg) % 4)
    return [int.from_bytes(msg[i:i + 4], "big") for i in range(0, len(msg), 4)]


def _read_msg(addr, reply):
    msg = bytes([0x90 | (addr >> 16) & 0xF, addr >> 8 & 0xFF, addr & 0xFF, 0])
    out = [_w(AUX_DATA + 4 * i, w) for i, w in enumerate(_words(msg))]
    out.append(_w(AUX_CTL, len(msg) << 20 | 1 << 31))              # SEND_BUSY, message size
    out.append(_r(AUX_CTL, len(reply) << 20 | 1 << 30))            # not busy, DONE, reply size
    out += [_r(AUX_DATA + 4 * i, w) for i, w in enumerate(_words(reply))]
    return out


def _write_msg(addr, payload=b""):
    msg = bytes([0x80 | (addr >> 16) & 0xF, addr >> 8 & 0xFF, addr & 0xFF, 0]) + payload
    out = [_w(AUX_DATA + 4 * i, w) for i, w in enumerate(_words(msg))]
    out.append(_w(AUX_CTL, len(msg) << 20 | 1 << 31))
    return out


def test_native_read_collects_the_reply_bytes():
    reads, writes, refclk = X.decode(_trace(_read_msg(0x000, b"\x00\x04\x80")))
    assert reads == {0: 4, 1: 0x80}
    assert writes == []
    assert refclk is None


def test_a_failed_native_read_is_dropped():
    reads, _, _ = X.decode(_trace(_read_msg(0x100, b"\x10\x04")))    # ACK code 0x10: the panel refused
    assert reads == {}


def test_native_write_is_recorded_with_its_payload():
    _, writes, _ = X.decode(_trace(_write_msg(0x100, b"\x0a\x04")))
    assert writes == [(0x100, b"\x0a\x04")]


def test_reference_clock_comes_from_the_dssm_strap():
    assert X.decode(_trace([_r(DSSM, 0)]))[2] == 24000
    assert X.decode(_trace([_r(DSSM, 1 << 29)]))[2] == 19200
    assert X.decode(_trace([_r(DSSM, 2 << 29)]))[2] == 38400


def test_chosen_link_follows_the_dpcd_writes():
    reads, writes, _ = X.decode(_trace(_write_msg(0x100, b"\x0a\x04")))
    assert X.chosen_link(reads, writes) == (2700, 4, False)          # 10 x 270 Mbps, 4 lanes


def test_chosen_link_reads_the_edp_rate_table():
    reads = {0x10: 0x78, 0x11: 0x69, 0x12: 0x90, 0x13: 0x7E}         # 5400 and 6480 Mbps
    assert X.sink_rate_table(reads) == [5400, 6480]
    assert X.chosen_link(reads, [(0x115, b"\x01")]) == (6480, None, False)


def test_chosen_link_sees_dsc():
    assert X.chosen_link({}, [(0x160, b"\x01")]) == (None, None, True)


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
