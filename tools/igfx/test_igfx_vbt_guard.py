#!/usr/bin/env python3
"""Host tests for igfx_plan.py's VBT input guards: a truncated VBT header or block table, empty blocks, a panel type
outside the BDB_EDP arrays, and short backlight, link-rate and LFP-data blocks. They either raise ValueError (the
documented rejection) or leave the optional field unset - never IndexError, struct.error or ZeroDivisionError."""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import igfx_plan as P  # noqa: E402

EDID = b"\0" * 8 + b"PNP0001\x01\x02" + b"\0" * 110


def _vbt(blocks, version=244, bdb_size=None):
    body = b"".join(bytes([bid]) + struct.pack("<H", len(p)) + p for bid, p in blocks)
    size = len(body) if bdb_size is None else bdb_size
    bdb = b"BIOS_DATA_BLOCK\0" + struct.pack("<HHH", version, 22, 22 + size) + body
    return b"$VBT" + bytes(16) + struct.pack("<HHHBB", 0x100, 48, 48 + len(bdb), 0, 0) + struct.pack("<I", 48) + bytes(16) + bdb


def _rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("no ValueError")


def test_a_truncated_vbt_header_is_rejected():
    _rejects(P.vbt_blocks, b"$VBT")
    _rejects(P.vbt_blocks, b"$VBT" + bytes(24))


def test_a_bdb_outside_the_vbt_is_rejected():
    vbt = bytearray(_vbt([(40, b"\x02")]))
    struct.pack_into("<I", vbt, 0x1C, 0x1000)
    _rejects(P.vbt_blocks, bytes(vbt))


def test_a_block_table_longer_than_the_vbt_stops_at_the_end():
    b = P.vbt_blocks(_vbt([(40, b"\x02")], bdb_size=100))
    assert b[40] == b"\x02"


def test_a_block_header_cut_by_the_end_is_ignored():
    vbt = _vbt([(40, b"\x02")], bdb_size=100) + b"\x00"      # one dangling byte, end beyond the buffer
    assert P.vbt_blocks(vbt)[40] == b"\x02"


def test_a_missing_edp_block_is_rejected():
    _rejects(P.vbt_panel, _vbt([(40, b"\x02")]), EDID)


def test_a_panel_type_outside_the_power_sequences_is_rejected():
    _rejects(P.vbt_panel, _vbt([(27, bytes(10)), (40, b"\x05")]), EDID)


def test_an_empty_panel_type_block_falls_back_to_zero():
    p = P.vbt_panel(_vbt([(27, bytes(812)), (40, b"")]), EDID)
    assert p["panel_type"] == 0


def test_a_short_backlight_block_leaves_the_pwm_unset():
    p = P.vbt_panel(_vbt([(27, bytes(812)), (40, b"\x00"), (43, b"\x06")]), EDID)
    assert p["pwm_hz"] is None


def test_a_short_link_rate_area_leaves_the_cap_at_zero():
    # panel type 15: its power sequence fits in 811 bytes, its byte-780 entry does not
    p = P.vbt_panel(_vbt([(27, bytes(811)), (40, b"\x0f")]), EDID)
    assert p["panel_type"] == 15 and p["max_link_rate"] == 0


def test_invalid_panel_type_16_falls_back_to_zero():
    # Linux vbt_get_panel_type(): > 0xf and != 0xff is invalid -> panel 0
    p = P.vbt_panel(_vbt([(27, bytes(812)), (40, b"\x10")]), EDID)
    assert p["panel_type"] == 0


def test_invalid_panel_type_254_falls_back_to_zero():
    # 254 is invalid (not 0-15, not 0xff); block is large enough that only the validity check rejects it
    p = P.vbt_panel(_vbt([(27, bytes(2550)), (40, b"\xfe")]), EDID)
    assert p["panel_type"] == 0


def test_panel_type_0xff_matches_pnp_id():
    # 0xff is the PnP-id sentinel, not an invalid panel type: match the EDID's id in block 42
    lfp = bytearray(256)                       # 16 x 16-byte entries
    lfp[32:42] = EDID[8:18]                    # match at index 2
    p = P.vbt_panel(_vbt([(27, bytes(812)), (40, b"\xff"), (42, bytes(lfp))]), EDID)
    assert p["panel_type"] == 2


def test_a_short_lfp_data_does_not_divide_by_zero():
    p = P.vbt_panel(_vbt([(27, bytes(812)), (40, b"\xff"), (42, b"\x00" + EDID[8:18])]), EDID)
    assert p["panel_type"] == 0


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
