#!/usr/bin/env python3
"""Host tests for the eDP link path: igfx_plan.link_plan's corner cases, and igfx_check.check()'s VBT and link
branches on synthetic probe uploads (mmiotrace with display, AUX and panel writes, EDID and VBT)."""
import lzma
import os
import struct
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import igfx_aux as X  # noqa: E402
import igfx_check as C  # noqa: E402
import igfx_plan as P  # noqa: E402

# 128-byte EDID of the MTL 125H 2880x1800 eDP panel from upstream issue #21: base DTD 348.39 MHz, 3040x1910 totals.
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

# 2560x1600@120 Hz eDP panel of the ThinkBook 16 G6+ IMH (8086:7D55, display 14): the machine whose
# literal register values below were recorded (PR #36).
THINKBOOK_EDID = bytes.fromhex(
    "00ffffffffffff0009e5c10a00000000"
    "271f0104b522157803f2f1a3544d9926"
    "10515500000001010101010101010101"
    "0101010101011f6c00a0a04060603020"
    "360058d710000018000000fd003078cc"
    "cc37010a202020202020000000fe0042"
    "4f452043510a202020202020000000fe"
    "004e4531363051444d2d4e59320a019b"
    "70137900000301143dd80085ff099f00"
    "2f001f003f065f000200050000000000"
    "00000000000000000000000000000000"
    "00000000000000000000000000000000"
    "00000000000000000000000000000000"
    "00000000000000000000000000000000"
    "00000000000000000000000000000000"
    "00000000000000000000000000002290"
)

MTL = 0x7D55                       # display version 14
ADLP = 0x4626                      # display version 13: also plans the combo-PHY DPLL
BAR0 = 0xF0000000
TRACE = "probe/trace/i915-0000_00_02.0.mmio.xz"
EDID_MEMBER = "probe/gpu/drm/card0-eDP-1.edid"
VBT_MEMBER = "probe/sys/kernel/debug/dri/0/i915_vbt.bin"

TIMING = {"HTOTAL": 0x00, "HBLANK": 0x04, "HSYNC": 0x08, "VTOTAL": 0x0C, "VBLANK": 0x10, "VSYNC": 0x14, "PIPESRC": 0x1C}
PLANE = {"PLANE_CTL_1": 0x00, "PLANE_STRIDE_1": 0x08, "PLANE_SIZE_1": 0x10}
TRANS_DDI_FUNC_CTL_A = 0x60400
DDI_BUF_CTL_A = 0x64000
AUX_CTL, AUX_DATA = 0x64010, 0x64014
DSSM = 0x51004
PP_CONTROL, PP_ON_DELAYS, PP_OFF_DELAYS, BLC_PWM_PCH_CTL2 = 0xC7204, 0xC7208, 0xC720C, 0xC8254


def _w(off, val):
    return "W 4 0.000000 0 %016x %08x 0 1\n" % (BAR0 + off, val)


def _r(off, val):
    return "R 4 0.000000 0 %016x %08x 0 1\n" % (BAR0 + off, val)


def _words(msg):
    msg += b"\0" * (-len(msg) % 4)
    return [int.from_bytes(msg[i:i + 4], "big") for i in range(0, len(msg), 4)]


def _write_msg(addr, payload=b"", size=None):
    """An AUX native write: the request words, then the CTL start with the message size."""
    msg = bytes([0x80 | (addr >> 16) & 0xF, addr >> 8 & 0xFF, addr & 0xFF, 0]) + payload
    out = [_w(AUX_DATA + 4 * i, w) for i, w in enumerate(_words(msg))]
    out.append(_w(AUX_CTL, (len(msg) if size is None else size) << 20 | 1 << 31))
    return out


def _vbt(blocks, version=244):
    body = b"".join(bytes([bid]) + struct.pack("<H", len(p)) + p for bid, p in blocks)
    bdb = b"BIOS_DATA_BLOCK\0" + struct.pack("<HHH", version, 22, 22 + len(body)) + body
    hdr = b"$VBT" + bytes(16) + struct.pack("<HHHBB", 0x100, 48, 48 + len(bdb), 0, 0) + struct.pack("<I", 48) + bytes(16)
    return hdr + bdb


def _edp(seq, rate=None):
    """BDB_EDP: 16 power sequences of 5 u16, edp_max_port_link_rate[panel_type] at byte 780."""
    b = bytearray(812)
    for i, s in enumerate(seq):
        struct.pack_into("<5H", b, i * 10, *s)
    if rate is not None:
        struct.pack_into("<H", b, 780 + 2 * 2, rate)     # panel type 2 (block 40 below)
    return bytes(b)


def _backlight(hz):
    return bytes([6]) + b"".join(bytes([0]) + struct.pack("<H", h) + bytes(3) for h in hz)


def _trace(lines):
    return lzma.compress(("PCIDEV 0000:00:02.0 8086%04x 11 %08x 0 0 0 i915\n" % (MTL, BAR0) + "".join(lines)).encode())


def _recorded(ver, over=None):
    """(offset, value) pairs for the timing and plane registers the checker compares, planned from EDID."""
    plan = P.plan(P.preferred_timing(EDID), ver)
    regs = {k: (0x60000 + o, plan[k]) for k, o in TIMING.items()}
    regs.update({k: (0x70180 + o, 0 if k == "PLANE_CTL_1" else plan[k]) for k, o in PLANE.items()})
    for k, v in (over or {}).items():
        regs[k] = (regs[k][0], v)
    return sorted(regs.values())


def _lines(regs):
    return [_w(off, val) for off, val in regs]


def _upload(folder, members):
    path = os.path.join(folder, "probe.zip")
    with zipfile.ZipFile(path, "w") as z:
        for member, data in members.items():
            z.writestr(member, data)
    return path


def _check(folder):
    uploads = list(C.machines(folder))
    assert len(uploads) == 1, uploads
    _, f, tr, ed, vb = uploads[0]
    try:
        return C.check(f, tr, ed, vb)
    finally:
        f.close()


# ---- link_plan corners -------------------------------------------------------------------------------------------

def test_link_plan_falls_back_to_the_max_rate_byte():
    # no SUPPORTED_LINK_RATES: DPCD 0x01 max rate (0x0A = 2.7 Gbps) selects the PHY's rates up to it
    assert P.link_plan({}, EDID) == (2700, 4)
    assert P.link_plan({1: 0x1E}, EDID) == (8100, 4)      # 8.1 Gbps


def test_link_plan_reads_the_sink_rate_table():
    # 2.7 Gbps in 200 kHz units = 13500 = 0x34BC
    assert P.link_plan({0x10: 0xBC, 0x11: 0x34}, EDID) == (2700, 4)


def test_an_aux_request_shorter_than_a_header_is_ignored():
    # message size 2: the request has no address, so the transaction is dropped
    data = _trace([_w(AUX_DATA, 0x90000000), _w(AUX_CTL, 2 << 20 | 1 << 31)])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.mmio.xz")
        with open(path, "wb") as out:
            out.write(data)
        assert X.decode(path) == ({}, [], None)


def test_lane_count_set_write_sets_the_lanes():
    assert X.chosen_link({}, [(0x101, b"\x02")]) == (None, 2, False)


def test_preferred_timing_ignores_non_displayid_extensions():
    t = P.preferred_timing(EDID + bytes([0x02]) + bytes(127))     # a CTA extension block
    assert (t["hactive"], t["vactive"]) == (2880, 1800)


def test_link_plan_caps_the_rate_from_the_vbt():
    assert P.link_plan({1: 0x1E}, EDID, vbt_max_rate=3000) == (2700, 4)


def test_link_plan_rejects_no_common_rate():
    try:
        P.link_plan({1: 0x1E}, EDID, vbt_max_rate=1000)
    except ValueError:
        pass
    else:
        raise AssertionError("no ValueError")


def test_link_plan_rejects_a_panel_no_mode_fits():
    # eDP 1.4, one lane, 1.62 Gbps: 1296 Mbps carries no 348.39 MHz mode at 30 bpp
    try:
        P.link_plan({2: 1, 0x700: 3}, EDID)
    except ValueError:
        pass
    else:
        raise AssertionError("no ValueError")


# ---- igfx_check integration --------------------------------------------------------------------------------------

def test_check_plans_the_vbt_panel():
    ver = P.display_version(MTL)
    panel = P.vbt_panel(_vbt([(27, _edp([(100 + i, 20, 5, 300 + i, 5000) for i in range(16)], rate=27000)),
                              (40, b"\x02"), (43, _backlight(range(200, 216)))]), EDID)
    regs = _recorded(ver)
    pp = P.panel_plan(panel, ver)
    regs += [(PP_ON_DELAYS, pp["PP_ON_DELAYS"]), (PP_OFF_DELAYS, pp["PP_OFF_DELAYS"]),
             (BLC_PWM_PCH_CTL2, pp["BLC_PWM_PCH_CTL2"]), (PP_CONTROL, pp["PP_CYCLE"] << 4)]
    with tempfile.TemporaryDirectory() as d:
        _upload(d, {TRACE: _trace(_lines(regs)), EDID_MEMBER: EDID,
                    VBT_MEMBER: _vbt([(27, _edp([(100 + i, 20, 5, 300 + i, 5000) for i in range(16)], rate=27000)),
                                      (40, b"\x02"), (43, _backlight(range(200, 216)))])})
        assert _check(d) == ("A", {}, [])


def test_check_plans_the_link_and_the_ddi():
    ver = P.display_version(MTL)
    bpp = P.edid_bpp(EDID)
    ddi = P.ddi_plan(P.preferred_timing(EDID), bpp, 4)
    regs = _recorded(ver) + [(TRANS_DDI_FUNC_CTL_A, ddi["TRANS_DDI_FUNC_CTL"]), (DDI_BUF_CTL_A, ddi["DDI_BUF_CTL"])]
    with tempfile.TemporaryDirectory() as d:
        _upload(d, {TRACE: _trace(_lines(regs) + _write_msg(0x100, b"\x0a\x04")), EDID_MEMBER: EDID})
        assert _check(d) == ("A", {}, [])


def test_check_plans_the_combo_phy_dpll():
    ver = P.display_version(ADLP)
    assert ver == 13
    bpp = P.edid_bpp(EDID)
    ddi = P.ddi_plan(P.preferred_timing(EDID), bpp, 4)
    pll = P.dpll_plan(2700, 38400, ver)
    regs = _recorded(ver) + [(TRANS_DDI_FUNC_CTL_A, ddi["TRANS_DDI_FUNC_CTL"]), (DDI_BUF_CTL_A, ddi["DDI_BUF_CTL"]),
                            (0x46010, 1 << 31), (0x164284, pll["DPLL_CFGCR0"]), (0x164288, pll["DPLL_CFGCR1"])]
    lines = _lines(regs) + _write_msg(0x100, b"\x0a\x04") + [_r(DSSM, 2 << 29)]
    trace = lzma.compress(("PCIDEV 0000:00:02.0 8086%04x 11 %08x 0 0 0 i915\n" % (ADLP, BAR0) + "".join(lines)).encode())
    with tempfile.TemporaryDirectory() as d:
        _upload(d, {TRACE: trace, EDID_MEMBER: EDID})
        assert _check(d) == ("A", {}, [])


def test_check_returns_nothing_without_the_panel_transcoder():
    regs = _recorded(P.display_version(MTL), over={"HTOTAL": 0x0BDF0B3F + 1})
    with tempfile.TemporaryDirectory() as d:
        _upload(d, {TRACE: _trace(_lines(regs)), EDID_MEMBER: EDID})
        assert _check(d) == (None, None, None)


def test_check_matches_measured_register_literals():
    # Literal values recorded on the ThinkBook 16 G6+ IMH (PR #36), not recomputed by plan/panel_plan/ddi_plan:
    # a wrong formula in igfx_plan.py now disagrees with the trace instead of planning both sides to match.
    vbt = _vbt([(27, _edp([(2000, 20, 5, 500, 7000)] * 16, rate=27000)),
                (40, b"\x02"), (43, _backlight([200] * 16))])
    # PLANE_STRIDE_1 is the linear 0xA0 plan; the machine's 4-tiled niri fb wrote 0x50, so stride is not pinned.
    regs = [(0x60000, 0x0A9F09FF), (0x60004, 0x0A9F09FF), (0x60008, 0x0A4F0A2F),
            (0x6000C, 0x069F063F), (0x60010, 0x069F0000), (0x60014, 0x06480642),
            (0x6001C, 0x09FF063F), (0x70188, 0xA0), (0x70190, 0x063F09FF),
            (0x60400, 0x8A100006), (0x64000, 0x80000006),
            (PP_ON_DELAYS, 0x07D00001), (PP_OFF_DELAYS, 0x01F40001),
            (BLC_PWM_PCH_CTL2, 0x0002EE00), (PP_CONTROL, 8 << 4)]
    with tempfile.TemporaryDirectory() as d:
        _upload(d, {TRACE: _trace(_lines(regs) + _write_msg(0x100, b"\x0a\x04")),
                    EDID_MEMBER: THINKBOOK_EDID, VBT_MEMBER: vbt})
        assert _check(d) == ("A", {}, [])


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
