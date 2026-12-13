"""Unit & integration tests for Frozen TF-MaxAlpha + G4c V3-Cycle Shielded Engine."""
import numpy as np
import pandas as pd

from utils import tf_max_alpha as tfm


def test_dual_allocation_three_regimes():
    r_hi = tfm.compute_dual_allocation(62.0)
    assert r_hi["regime"] == "BROAD_RISK_ON"
    assert (r_hi["v3_lean_pct"], r_hi["tf_max_alpha_pct"], r_hi["cash_pct"]) == (60, 40, 0)

    r_mid = tfm.compute_dual_allocation(42.0)
    assert r_mid["regime"] == "NARROW_QUALITY"
    assert (r_mid["v3_lean_pct"], r_mid["tf_max_alpha_pct"], r_mid["cash_pct"]) == (25, 75, 0)

    r_lo = tfm.compute_dual_allocation(22.0)
    assert r_lo["regime"] == "BREADTH_FREEZE"
    assert (r_lo["v3_lean_pct"], r_lo["tf_max_alpha_pct"], r_lo["cash_pct"]) == (0, 40, 60)


def test_tf_and_g4c_sector_shield_throttle_and_idempotency(tmp_path):
    from utils.nifty1000_list import SUB_INDUSTRY_MAP
    # Pick 1 real Pharma stock (CLEAN_STAGE2) and 1 real Chemicals stock (HARD_EXIT)
    pharma_sym = next(k[:-3] for k, v in SUB_INDUSTRY_MAP.items() if v == "Pharmaceuticals & Biotechnology")
    chem_sym = next(k[:-3] for k, v in SUB_INDUSTRY_MAP.items() if v == "Chemicals & Petrochemicals")

    T, N = 270, 5
    dates = pd.bdate_range("2025-11-01", periods=T)
    syms = [pharma_sym, chem_sym, "BAD_TRAP", "LOW_TURN", "BELOW200"]
    C = np.zeros((T, N), dtype=float)
    for j in range(N):
        if j == 4:
            C[:, j] = np.linspace(150.0, 90.0, T)
        else:
            C[:, j] = 100.0 * np.exp(np.linspace(0.0, 0.55 - 0.03 * j, T))
    H = C * 1.01
    O = C * 1.00
    TURN = np.full((T, N), 20.0, dtype=float)
    TURN[:, 3] = 2.0  # fails >= Rs 5 Cr floor
    IS_EQ = np.ones((T, N), dtype=bool)
    UC = np.zeros((T, N), dtype=bool)
    LC = np.zeros((T, N), dtype=bool)
    panel = {
        "dates": dates, "symbols": syms, "O": O, "H": H, "C": C, "TURN": TURN,
        "IS_EQ": IS_EQ, "UC": UC, "LC": LC,
        "nifty50": np.linspace(22000, 25000, T),
        "nifty500": np.linspace(20000, 23000, T),
    }
    funda = pd.DataFrame([
        dict(sym=pharma_sym, sales_yoy=30.0, pat_yoy=60.0, d_opm=3.0, roce_eff=24.0, d_roce=2.0, bad_cash_3y=0.0, inv_trap=0.0),
        dict(sym=chem_sym, sales_yoy=35.0, pat_yoy=75.0, d_opm=4.0, roce_eff=26.0, d_roce=3.0, bad_cash_3y=0.0, inv_trap=0.0),
        dict(sym="BAD_TRAP", sales_yoy=30.0, pat_yoy=60.0, d_opm=2.0, roce_eff=20.0, d_roce=-3.0, bad_cash_3y=0.0, inv_trap=1.0),
        dict(sym="LOW_TURN", sales_yoy=40.0, pat_yoy=80.0, d_opm=4.0, roce_eff=25.0, d_roce=3.0, bad_cash_3y=0.0, inv_trap=0.0),
        dict(sym="BELOW200", sales_yoy=40.0, pat_yoy=80.0, d_opm=4.0, roce_eff=25.0, d_roce=3.0, bad_cash_3y=0.0, inv_trap=0.0),
    ]).set_index("sym")

    cinfo = {
        "sector_states": {
            "Pharmaceuticals & Biotechnology": "CLEAN_STAGE2",
            "Chemicals & Petrochemicals": "HARD_EXIT",
        },
        "top5_sectors": {"Pharmaceuticals & Biotechnology"},
        "clean_sectors": {"Pharmaceuticals & Biotechnology"},
        "throttle_pct": 45.0,
        "regime": "CAUTIOUS_NARROW",
        "rot_6m": 3,
    }

    ranked, meta = tfm.compute_tf_signals_at_day(panel, T - 1, root=str(tmp_path), funda_df=funda, cycle_info=cinfo)
    # Full TF-MaxAlpha keeps BOTH pharma and chem (rejects BAD_TRAP, LOW_TURN, BELOW200)
    assert set(ranked["symbol"]) == {pharma_sym, chem_sym}
    # G4c Shielded STRICTLY bans HARD_EXIT chem_sym and keeps only CLEAN_STAGE2 pharma_sym
    g4c_syms = set(ranked.loc[ranked["g4c_eligible"], "symbol"])
    assert g4c_syms == {pharma_sym}
    assert meta["g4c_throttle_pct"] == 45.0

    # Day-0 forward book: verify G4c scales target spend by 45% throttle & is 100% idempotent
    snap1 = tfm.update_forward_tf_book(root=str(tmp_path), panel=panel, funda_df=funda, cycle_info=cinfo)
    snap2 = tfm.update_forward_tf_book(root=str(tmp_path), panel=panel, funda_df=funda, cycle_info=cinfo)
    assert snap1["rule_hash"] == tfm.RULE_HASH
    assert snap1["g4c_rule_hash"] == tfm.G4C_RULE_HASH
    assert snap1["tf_nav"] == snap2["tf_nav"]
    assert snap1["g4c_nav"] == snap2["g4c_nav"]
    # Tranche 1 starts with Rs 2,50,000 -> Full spends Rs 2,50,000 across 2 picks; G4c spends 45% = Rs 1,12,500 on pharma_sym only
    assert len(snap1["action_queue"]) == 2
    assert len(snap1["g4c_action_queue"]) == 1
    assert snap1["g4c_action_queue"][0]["symbol"] == pharma_sym
    assert abs(sum(o["target_val"] for o in snap1["g4c_action_queue"]) - 250000.0 * 0.45) < 1.0


def test_tf_max_alpha_wired_into_ui_eod_and_health():
    import inspect
    from scripts import eod_pipeline, health_check
    from views import trend_scanner
    from utils import tf_max_alpha_view

    assert "tf_max_alpha_book" in eod_pipeline.STEPS
    assert "tf_max_alpha_snapshot.json" in inspect.getsource(health_check.check)
    assert "TF-MaxAlpha" in inspect.getsource(trend_scanner.render)
    assert "G4c" in inspect.getsource(tf_max_alpha_view.render)


def test_tf_max_alpha_view_renders_all_modes_in_apptest():
    """Headless Streamlit render test across all 3 switcher modes (G4C, FULL, BOTH)."""
    from streamlit.testing.v1 import AppTest

    for mode in ("G4C", "FULL", "BOTH"):
        code = (
            "import streamlit as st\n"
            f"st.session_state['tf_book_mode'] = '{mode}'\n"
            "from utils.tf_max_alpha_view import render\n"
            "render()\n"
        )
        at = AppTest.from_string(code, default_timeout=30)
        at.run()
        assert not at.exception, f"tf_max_alpha_view mode={mode} raised: {[str(e.value) for e in at.exception]}"
        assert len(at.markdown) >= 4
        assert len(at.dataframe) >= 2
