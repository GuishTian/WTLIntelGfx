#!/usr/bin/env python3
"""Host tests for igfx_plan.py: no recorded machine needed, so they run anywhere with python3.

The fixture is the EDID of the built-in eDP panel of a Lenovo ThinkBook 16 G6+ IMH (8086:7D55): a 2560x1600
120 Hz panel whose base DTD is the 60 Hz mode and whose DisplayID type I timing (flagged preferred) is the
120 Hz one Linux lights. It covers the path the recorded-machine check never sees without an upload: a
high-refresh eDP panel whose preferred mode lives only in the DisplayID extension.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import igfx_plan as P  # noqa: E402

# base block: DTD 2560x1600@60.0 (276790 kHz, 2720x1696, hsync 2608..2640 +, vsync 1603..1609 -), 10 bpc
# extension: DisplayID 1.3, type I timing 2560x1600@120.0 (553580 kHz), preferred
EDID = bytes.fromhex(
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

# issue #21: the reporter's 2880x1800 eDP panel EDID (256 bytes on the machine; only the first block was pasted).
# DTD0 is 2880x1800@60.001: pixel clock bytes 54-55 = 17 88 = 34839 in 10 kHz units -> 348390 kHz,
# horizontal 2880 active + 160 blanking = 3040 total, vertical 1800 active + 110 blanking = 1910 total.
# The issue questioned this arithmetic (a binary printed 34839000 Hz), so freeze it here.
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


def test_preferred_timing_is_the_displayid_120hz_mode():
    t = P.preferred_timing(EDID)
    assert t == {"pclk_khz": 553580, "hactive": 2560, "htotal": 2720, "hsync_start": 2608, "hsync_end": 2640,
                 "vactive": 1600, "vtotal": 1696, "vsync_start": 1603, "vsync_end": 1609,
                 "hsync_pos": 0, "vsync_pos": 0}, t
    assert abs(t["pclk_khz"] * 1000 / (t["htotal"] * t["vtotal"]) - 120.0) < 0.01


def test_panel_identity():
    assert P.display_version(0x7D55) == 14
    assert P.edid_bpp(EDID) == 30
    assert P.edid_modes(EDID) == [(276790, 2560), (553580, 2560)]


def test_issue21_edid_dtd_is_348_39mhz_2880x1800():
    t = P._dtd(EDID_ISSUE_21[54:72])
    assert t["pclk_khz"] == 348390          # 34839 * 10; a *1000 unit would give 34839000
    assert t["hactive"] == 2880 and t["htotal"] == 3040
    assert t["vactive"] == 1800 and t["vtotal"] == 1910
    assert round(t["pclk_khz"] * 1000 / (t["htotal"] * t["vtotal"]), 3) == 60.001
    r = P.plan(t, 14)
    assert r["HTOTAL"] == 0x0BDF0B3F        # pack(2880, 3040)
    assert r["VTOTAL"] == 0x07750707        # pack(1800, 1910)


def test_plan_display14_vblank_is_one():
    t = P.preferred_timing(EDID)
    r = P.plan(t, 14)
    assert r["HTOTAL"] == 0x0A9F09FF
    assert r["HSYNC"] == 0x0A4F0A2F
    assert r["VTOTAL"] == 0x069F063F
    assert r["VBLANK"] == 0x069F0000          # vblank_start = 1 -> low half 0
    assert r["VSYNC"] == 0x06480642
    assert r["PIPESRC"] == 0x09FF063F         # width-1 high, height-1 low
    assert r["PLANE_SIZE_1"] == 0x063F09FF    # height-1 high, width-1 low
    assert r["PLANE_STRIDE_1"] == 0x0A0       # 2560*4 bytes / 64


def test_plan_display12_vblank_starts_at_vactive():
    r = P.plan(P.preferred_timing(EDID), 12)
    assert r["VBLANK"] == 0x069F063F


def test_link_plan_edp14_picks_rate_and_lanes_to_fit():
    dpcd = {2: 4, 0x700: 0x03}
    for i, r in enumerate((13500, 27000)):    # 2700 and 5400 Mbps, 200 kHz units
        dpcd[0x10 + 2 * i] = r & 0xFF
        dpcd[0x11 + 2 * i] = r >> 8
    assert P.link_plan(dpcd, EDID) == (5400, 4)


def test_link_plan_edp12_takes_max_rate_and_lanes():
    dpcd = {2: 4, 0x700: 0x02, 0x10: 0x78, 0x11: 0x69}
    assert P.link_plan(dpcd, EDID) == (5400, 4)


def test_ddi_plan_10bpc():
    t = P.preferred_timing(EDID)
    r = P.ddi_plan(t, P.edid_bpp(EDID), 4)
    assert r["TRANS_DDI_FUNC_CTL"] == (1 << 31 | 1 << 27 | 2 << 24 | 1 << 20 | 6), hex(r["TRANS_DDI_FUNC_CTL"])
    assert r["DDI_BUF_CTL"] == 1 << 31 | 3 << 1


def test_dpll_plan_24mhz_reference():
    # COMBO_PLL[24000][5400] = (dco 0x151, frac 0x4000, pdiv 2, kdiv 1, qmode 0, qratio 0):
    #   cfgcr0 = frac << 10 | dco  = 0x4000 << 10 | 0x151 = 0x1000000 | 0x151 = 0x1000151
    #   cfgcr1 = qratio << 10 | qmode << 9 | kdiv << 6 | pdiv << 2 = 1 << 6 | 2 << 2 = 0x48
    assert P.dpll_plan(5400, 24000, 12) == {"DPLL_CFGCR0": 0x1000151, "DPLL_CFGCR1": 0x48}


def test_dpll_plan_19_2mhz_reference():
    # COMBO_PLL[19200][2700] = (dco 0x1A5, frac 0x7000, pdiv 2, kdiv 2, qmode 0, qratio 0):
    #   cfgcr0 = 0x7000 << 10 | 0x1A5 = 0x1C00000 | 0x1A5 = 0x1C001A5
    #   cfgcr1 = 2 << 6 | 2 << 2 = 0x80 | 0x8 = 0x88
    assert P.dpll_plan(2700, 19200, 12) == {"DPLL_CFGCR0": 0x1C001A5, "DPLL_CFGCR1": 0x88}


def test_dpll_plan_38_4mhz_halves_the_fraction():
    # 38.4 MHz uses the 19.2 MHz table: COMBO_PLL[19200][5400] = (0x1A5, 0x7000, 2, 1, 0, 0), and display 12+ halves
    # the DCO fraction (ehl_combo_pll_div_frac_wa_needed): (0x7000 + 1) // 2 = 0x3800, so cfgcr0 = 0x3800 << 10 | 0x1A5
    # = 0xE00000 | 0x1A5 = 0xE001A5. cfgcr1 is unchanged (kdiv 1, pdiv 2 -> 0x48); the 24 MHz path keeps 0x1000151.
    r = P.dpll_plan(5400, 38400, 12)
    assert r["DPLL_CFGCR0"] == 0xE001A5
    assert r["DPLL_CFGCR1"] == 0x48
    assert r["DPLL_CFGCR0"] != P.dpll_plan(5400, 24000, 12)["DPLL_CFGCR0"]


def test_dpll_plan_pre_tgl_sets_central_freq_bits():
    # display < 12 (ICL) ORs DPLL_CFGCR1_CENTRAL_FREQ_8400 = 3 into cfgcr1: 0x48 | 3 = 0x4B; display 12 leaves 0x48.
    assert P.dpll_plan(5400, 24000, 11)["DPLL_CFGCR1"] == 0x4B
    assert P.dpll_plan(5400, 24000, 12)["DPLL_CFGCR1"] == 0x48


def test_dpll_plan_unknown_rate_raises_keyerror():
    try:
        P.dpll_plan(1000, 24000, 12)
    except KeyError:
        pass
    else:
        raise AssertionError("rate 1000 is not in COMBO_PLL")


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
