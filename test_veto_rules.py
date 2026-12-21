"""Regression tests for Dec-2026 VETO utility fixes (Fixes #1, #2, #3)."""
from __future__ import annotations

import numpy as np

from utils import forensics as FX
from utils import stock_rating as SR
from utils import stock_report_xray as XRAY
from utils import ui_components as UIC


def _mk_grade_arrays(post_closes):
    """Build tiny synthetic arrays around a bullish anchor day at index 5."""
    n = 6 + len(post_closes)
    c = np.full(n, 100.0)
    h = np.full(n, 101.0)
    l = np.full(n, 99.0)
    v = np.full(n, 1000.0)
    vmed = np.full(n, 1000.0)
    ma50 = np.full(n, 98.0)
    atr = np.full(n, 2.0)
    clv = np.full(n, 0.5)
    # Bullish anchor at index 5: low=100, close=106, high=107, clv=0.86
    c[5], h[5], l[5], v[5], clv[5] = 106.0, 107.0, 100.0, 5000.0, 0.86
    for k, px in enumerate(post_closes, start=6):
        c[k], h[k], l[k] = float(px), float(px) + 1.0, float(px) - 1.0
    return c, h, l, v, vmed, ma50, atr, clv


def test_forensics_reclaimed_clears_stale_ghost_veto():
    # Dipped below anchor_low=100 on day 6 (98), stayed below on day 7 (97) -> active VETO
    f_veto, _ = FX.grade(*_mk_grade_arrays([98, 97]), a=5, i=7)
    assert f_veto["state"] == "VETO"
    assert f_veto["veto_reclaimed"] is False

    # Reclaimed >= anchor_low=100 on day 8 (108) -> RECLAIMED (not ghost VETO!)
    f_rec, _ = FX.grade(*_mk_grade_arrays([98, 97, 108]), a=5, i=8)
    assert f_rec["state"] == "RECLAIMED"
    assert f_rec["veto_reclaimed"] is True
    # Action remains WATCH (never auto-upgrades to BUY NOW without fresh anchor)
    assert FX.action_for(True, f_rec["state"], "CLEAN AIR") == "WATCH"
    assert FX.action_for(True, f_veto["state"], "CLEAN AIR") == "WATCH"


def test_stock_rating_no_blind_cap49_on_stage2_veto_and_reclaimed():
    base = dict(
        v3_state="CLEAN_STAGE2", sec_b50=72, ind_score=78,
        price=120, ma50=110, ma200=100, d50_pct=9.1, d200_pct=20.0, dist_52w=-3.0,
        comp_rs=15.0, rs_3m=12.0, stage=2,
        biz_score=80, sales_yoy=22, pat_yoy=32, inst_label="ACCUMULATING",
        fx_supply="CLEAN AIR", rsi14=60,
        val_ok=True, val_gates_ok=True, val_bucket="BUY", val_upside_p50=25, val_exp_gap=10, val_cf_up=15,
    )
    r_veto = SR.compute_stock_rating("S2VETO", fx_state="VETO", **base)
    r_rec = SR.compute_stock_rating("S2REC", fx_state="RECLAIMED", **base)
    assert r_veto["veto_cap"] is None and r_veto["total"] >= 70
    assert r_rec["veto_cap"] is None and r_rec["total"] >= r_veto["total"]
    assert r_rec["pillar_map"]["setup"]["pct"] > r_veto["pillar_map"]["setup"]["pct"]
    assert r_veto["risk_warnings"] == []
    assert r_rec["risk_warnings"] == []

    # Structural breaks MUST still hard-cap at <= 49
    r_ew = SR.compute_stock_rating("EW", fx_state="GO", exit_watch_triggered=True, **base)
    assert r_ew["veto_cap"]["cap"] == 49 and r_ew["total"] <= 49


def test_lethal_breakdown_and_exhaustion_crack_warnings():
    # 1. Stage-4 + Tight Coil (<=0.75) + active VETO -> Lethal Breakdown warning
    r_s4 = SR.compute_stock_rating(
        "BEARCOIL", stage=4, d50_pct=-8, d200_pct=-12, ma50=92, ma200=100,
        fx_state="VETO", volcomp=0.72, rs_3m=-10.0,
    )
    assert any("Lethal Breakdown" in w for w in r_s4["risk_warnings"])
    assert not any("Exhaustion Crack" in w for w in r_s4["risk_warnings"])

    # Does NOT fire when volcomp > 0.75 or when RECLAIMED
    assert SR.compute_stock_rating("WIDE", stage=4, d200_pct=-12, fx_state="VETO", volcomp=0.90)["risk_warnings"] == []
    assert SR.compute_stock_rating("REC", stage=4, d200_pct=-12, fx_state="RECLAIMED", volcomp=0.65)["risk_warnings"] == []

    # 2. Super RS > +25 + active VETO -> Exhaustion Crack warning
    r_ex = SR.compute_stock_rating(
        "PARAB", stage=2, d50_pct=15, d200_pct=40, fx_state="VETO", volcomp=1.05, rs_3m=28.5,
    )
    assert any("Exhaustion Crack" in w for w in r_ex["risk_warnings"])
    assert r_ex["veto_cap"] is None  # warning only, NOT a blind Cap-49!

    # Banner HTML renders the warning cleanly
    html = UIC.render_score_banner_html(r_ex)
    assert "Exhaustion Crack" in html


def test_score_from_stock_report_reads_ta_core_volcomp_key():
    R = {"price": 80, "tech": {"ma50": 92, "ma200": 100, "stage": 4, "rs_3m": -12}, "plan": {"state": "VETO"}}
    ck = {"coil": {"volcomp": 0.70}, "d200_pct": -20, "forensics": {"state": "VETO"}}
    sc = SR.score_from_stock_report("TEST", None, R, {}, ck, {}, {})
    assert any("Lethal Breakdown" in w for w in sc["risk_warnings"])


def test_xray_surfaces_lethal_combos_and_clears_reclaimed():
    R_rec = {"price": 120, "tech": {"stage": 2, "ma50": 110, "ma200": 100, "rs_3m": 10}, "plan": {"state": "RECLAIMED", "action": "WATCH"}}
    xr_rec = XRAY.build_scanner_xray("REC", None, R_rec, {}, ck={"coil": {"volcomp": 0.70}}, val_card={"ok": False})
    assert any("RECLAIMED" in h.get("Signal", "") for h in xr_rec["bullish"])
    assert not any("VETO" in w.get("Signal", "") for w in xr_rec["warnings"])

    R_ex = {"price": 150, "tech": {"stage": 2, "ma50": 130, "ma200": 100, "rs_3m": 31.0}, "plan": {"state": "VETO", "action": "WATCH"}}
    xr_ex = XRAY.build_scanner_xray("EXH", None, R_ex, {}, ck={"coil": {"volcomp": 1.1}}, val_card={"ok": False})
    assert any("SUPER RS + VETO" in w.get("Signal", "") for w in xr_ex["warnings"])

    R_s4 = {"price": 80, "tech": {"stage": 4, "ma50": 92, "ma200": 100, "rs_3m": -8.0}, "plan": {"state": "VETO", "action": "WATCH"}}
    xr_s4 = XRAY.build_scanner_xray("S4C", None, R_s4, {}, ck={"coil": {"volcomp": 0.68}, "d200_pct": -20.0}, val_card={"ok": False})
    assert any("S4 + COIL + VETO" in w.get("Signal", "") for w in xr_s4["warnings"])


def test_forensics_uses_pure_max_volume_anchor_not_smaller_bull():
    """Dec-2026 A/B test: bigger BEAR/MIXED spike must NOT be hidden by a smaller green spike."""
    import pandas as pd
    n = 220
    idx = pd.bdate_range("2025-01-01", periods=n)
    c = np.full(n, 1000.0)
    h = np.full(n, 1010.0)
    l = np.full(n, 990.0)
    v = np.full(n, 100_000.0)  # Rs 10 cr/day normal turnover
    # Day 190: HUGE BEAR spike (10x vol, closes at low -> CLV=0.0)
    c[190], h[190], l[190], v[190] = 980.0, 1030.0, 980.0, 1_000_000.0
    # Day 205: smaller BULL spike (4x vol, closes at high -> CLV=1.0)
    c[205], h[205], l[205], v[205] = 1040.0, 1040.0, 1000.0, 400_000.0
    df = pd.DataFrame({"Open": c, "High": h, "Low": l, "Close": c, "Volume": v}, index=idx)
    r = FX.analyse(df)
    assert r["anchor_date"] == idx[190]
    assert r["state"] == "BEAR anchor"


def test_stock_rating_does_not_reward_stage4_dead_cat_go():
    r_g1 = SR.compute_stock_rating("G1", stage=2, d200_pct=15, d50_pct=5, dist_52w=-4, ma50=110, ma200=100, fx_state="GO")
    r_dip = SR.compute_stock_rating("DIP", stage=2, d200_pct=8, d50_pct=-4, dist_52w=-18, ma50=110, ma200=100, fx_state="GO")
    r_dn = SR.compute_stock_rating("DN", stage=4, d200_pct=-15, d50_pct=-5, dist_52w=-30, ma50=90, ma200=100, fx_state="GO")
    assert r_g1["pillar_map"]["setup"]["pct"] > r_dip["pillar_map"]["setup"]["pct"] > r_dn["pillar_map"]["setup"]["pct"]
