"""Unit & integration tests for Frozen TF-MaxAlpha Engine + Dual-MaxAlpha Allocator."""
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


def test_tf_signals_strict_gates_and_idempotent_day0(tmp_path):
    T, N = 270, 6
    dates = pd.bdate_range("2025-11-01", periods=T)
    syms = ["GOOD1", "GOOD2", "BAD_TRAP", "LOW_TURN", "BELOW200", "GOOD_BANK"]
    C = np.zeros((T, N), dtype=float)
    for j in range(N):
        base = 100.0
        if j == 4:  # BELOW200 downtrend
            C[:, j] = np.linspace(150.0, 90.0, T)
        else:
            C[:, j] = base * np.exp(np.linspace(0.0, 0.55 - 0.05 * j, T))
    H = C * 1.01
    O = C * 1.00
    TURN = np.full((T, N), 20.0, dtype=float)  # Rs 20 Cr/d (matches v3.build_recent_panel units)
    TURN[:, 3] = 2.0  # Rs 2 Cr/d -> fails >=Rs 5 Cr floor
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
        dict(sym="GOOD1", sales_yoy=30.0, pat_yoy=60.0, d_opm=3.0, roce_eff=24.0, d_roce=2.0, bad_cash_3y=0.0, inv_trap=0.0),
        dict(sym="GOOD2", sales_yoy=18.0, pat_yoy=25.0, d_opm=1.0, roce_eff=16.0, d_roce=1.0, bad_cash_3y=0.0, inv_trap=0.0),
        dict(sym="BAD_TRAP", sales_yoy=30.0, pat_yoy=60.0, d_opm=2.0, roce_eff=20.0, d_roce=-3.0, bad_cash_3y=0.0, inv_trap=1.0),
        dict(sym="LOW_TURN", sales_yoy=40.0, pat_yoy=80.0, d_opm=4.0, roce_eff=25.0, d_roce=3.0, bad_cash_3y=0.0, inv_trap=0.0),
        dict(sym="BELOW200", sales_yoy=40.0, pat_yoy=80.0, d_opm=4.0, roce_eff=25.0, d_roce=3.0, bad_cash_3y=0.0, inv_trap=0.0),
        dict(sym="GOOD_BANK", sales_yoy=16.0, pat_yoy=22.0, d_opm=np.nan, roce_eff=np.nan, d_roce=np.nan, bad_cash_3y=0.0, inv_trap=0.0),
    ]).set_index("sym")

    ranked, meta = tfm.compute_tf_signals_at_day(panel, T - 1, root=str(tmp_path), funda_df=funda, top5_sectors=set())
    # GOOD1 and GOOD2 pass; BAD_TRAP (inv_trap), LOW_TURN (<5Cr), BELOW200 (<DMA200) rejected
    assert "GOOD1" in set(ranked["symbol"])
    assert "GOOD2" in set(ranked["symbol"])
    assert "BAD_TRAP" not in set(ranked["symbol"])
    assert "LOW_TURN" not in set(ranked["symbol"])
    assert "BELOW200" not in set(ranked["symbol"])
    assert ranked.iloc[0]["symbol"] == "GOOD1"

    # Idempotent Day-0 forward mock book update
    snap1 = tfm.update_forward_tf_book(root=str(tmp_path), panel=panel)
    snap2 = tfm.update_forward_tf_book(root=str(tmp_path), panel=panel)
    assert snap1["rule_hash"] == tfm.RULE_HASH
    assert snap1["tf_nav"] == snap2["tf_nav"]
    assert snap1["sessions_live"] == snap2["sessions_live"]


def test_tf_max_alpha_wired_into_ui_eod_and_health():
    import inspect
    from scripts import eod_pipeline, health_check
    from views import trend_scanner

    assert "tf_max_alpha_book" in eod_pipeline.STEPS
    assert "tf_max_alpha_snapshot.json" in inspect.getsource(health_check.check)
    assert "TF-MaxAlpha" in inspect.getsource(trend_scanner.render)
