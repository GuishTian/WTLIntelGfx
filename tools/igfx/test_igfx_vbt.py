#!/usr/bin/env python3
"""Host tests for igfx_plan.py's VBT path: BDB block parsing, eDP panel selection (panel type, PnP id fallback,
backlight PWM frequency, eDP max link rate) and the panel power registers. The synthetic VBT follows Linux's
intel_vbt_defs.h layout; expected register values follow Linux intel_pps.c."""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import igfx_plan as P  # noqa: E402

EDID = b"\0" * 8 + b"PNP0001\x01\x02" + b"\0" * 110   # only bytes 8..17 matter to the VBT panel match


def _vbt(blocks, version=244):
    body = b"".join(bytes([bid]) + struct.pack("<H", len(p)) + p for bid, p in blocks)
    bdb = b"BIOS_DATA_BLOCK\0" + struct.pack("<HHH", version, 22, 22 + len(body)) + body
    hdr = b"$VBT" + bytes(16) + struct.pack("<HHHBB", 0x100, 48, 48 + len(bdb), 0, 0) + struct.pack("<I", 48) + bytes(16)
    assert len(hdr) == 48
    return hdr + bdb


def _edp(seqs=None, rates=None):
    """BDB_EDP (block 27): 16 power sequences of 5 u16, edp_max_port_link_rate[16] at byte 780."""
    b = bytearray(812)
    for i, s in enumerate(seqs if seqs is not None else [(100, 20, 5, 300, 5000)]):
        struct.pack_into("<5H", b, i * 10, *s)
    for i, r in (rates or {}).items():
        struct.pack_into("<H", b, 780 + 2 * i, r)
    return bytes(b)


def _backlight(hz):
    """BDB_LFP_BACKLIGHT (block 43): entry size, then 16 entries (pwm_freq_hz is the u16 at entry offset 1)."""
    return bytes([6]) + b"".join(bytes([0]) + struct.pack("<H", h) + bytes(3) for h in hz)


def _lfp_data(pnp, at):
    """BDB_LFP_DATA (block 42): 16 equal entries; `pnp` is placed inside entry `at`."""
    e = [bytearray(16) for _ in range(16)]
    e[at][6:6 + len(pnp)] = pnp
    return b"".join(e)


def test_vbt_blocks_reads_the_bdb_blocks():
    b = P.vbt_blocks(_vbt([(27, _edp()), (40, b"\x02")]))
    assert b["version"] == 244
    assert b[40] == b"\x02" and len(b[27]) == 812


def test_vbt_blocks_rejects_a_non_vbt():
    try:
        P.vbt_blocks(b"$VBX" + bytes(40))
    except ValueError:
        pass
    else:
        raise AssertionError("no ValueError")


def test_vbt_panel_reads_the_power_sequence_of_the_panel_type():
    seqs = [(100 + i, 20 + i, 5 + i, 300 + i, 5000 + 10 * i) for i in range(16)]
    p = P.vbt_panel(_vbt([(27, _edp(seqs)), (40, b"\x03")]), EDID)
    assert p["panel_type"] == 3
    assert (p["t1_t3"], p["t8"], p["t9"], p["t10"], p["t11_t12"]) == seqs[3]
    assert p["pwm_hz"] is None and p["max_link_rate"] == 0


def test_vbt_panel_matches_the_pnp_id_when_the_type_is_unset():
    vbt = _vbt([(27, _edp()), (40, b"\xff"), (42, _lfp_data(EDID[8:18], 5))])
    assert P.vbt_panel(vbt, EDID)["panel_type"] == 5


def test_vbt_panel_falls_back_to_the_first_panel():
    vbt = _vbt([(27, _edp()), (40, b"\xff"), (42, _lfp_data(b"XXXXXXXXXX", 5))])
    assert P.vbt_panel(vbt, EDID)["panel_type"] == 0


def test_vbt_panel_reads_the_backlight_frequency():
    vbt = _vbt([(27, _edp()), (40, b"\x05"), (43, _backlight(range(200, 216)))])
    assert P.vbt_panel(vbt, EDID)["pwm_hz"] == 205


def test_vbt_panel_reads_the_edp_max_link_rate():
    vbt = _vbt([(27, _edp(rates={2: 27000})), (40, b"\x02")])
    assert P.vbt_panel(vbt, EDID)["max_link_rate"] == 27000 * 20 // 100 == 5400
    vbt = _vbt([(27, _edp(rates={2: 27000})), (40, b"\x02")], version=243)
    assert P.vbt_panel(vbt, EDID)["max_link_rate"] == 0


def test_panel_plan_programs_the_panel_delays():
    regs = P.panel_plan({"t1_t3": 0x123, "t10": 0x456, "t11_t12": 0, "pwm_hz": None}, 12)
    assert regs == {"PP_ON_DELAYS": 0x123 << 16 | 1, "PP_OFF_DELAYS": 0x456 << 16 | 1, "PP_CYCLE": 1}


def test_panel_plan_rounds_the_power_cycle_delay_up():
    # Linux intel_pps.c: DIV_ROUND_UP(power_cycle, 1000) + 1 (PPS units are 100 us, the field is 100 ms)
    assert P.panel_plan({"t1_t3": 1, "t10": 1, "t11_t12": 1500, "pwm_hz": None}, 12)["PP_CYCLE"] == 3
    assert P.panel_plan({"t1_t3": 1, "t10": 1, "t11_t12": 5000, "pwm_hz": None}, 12)["PP_CYCLE"] == 6


def test_panel_plan_backlight_uses_the_display_raw_clock():
    p = {"t1_t3": 1, "t10": 1, "t11_t12": 1, "pwm_hz": 200}
    assert P.panel_plan(p, 12)["BLC_PWM_PCH_CTL2"] == 19200000 // 200
    assert P.panel_plan(p, 14)["BLC_PWM_PCH_CTL2"] == 38400000 // 200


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
