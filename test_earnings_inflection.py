"""Tests for utils/earnings_inflection.py and its Investment Funnel integration."""
import numpy as np
import pandas as pd

from utils import earnings_inflection as ei


def _sample_funnel_and_master():
    funnel_rows = [
        # 1. Core Top-5 Sector Compounder (Micro-cap, ASM Stage I allowed, strong inflection)
        dict(
            ticker="CORE_AUTO.NS", name="Core Auto", industry="Auto Components", ind_group="LEADING",
            price=350.0, dist_200dma=40.0, dist_ma50=8.0, dist_52w=-2.0, comp_rs=12.0, rs_3m=15.0,
            stage=2.0, technicals="BUY NOW", biz_verdict="STRONG", biz_score=82.0,
            sales_yoy=45.0, np_yoy=95.0, opm_chg=4.0, roce=25.0, inst_label="ACCUMULATING", inst_q=1.8,
            hi52_bo_days=2.0, ath_bo_days=np.nan, nse_flags="⚠️ ASM long-term Stage I", val_loss=False,
        ),
        # 2. Early Turnaround in HARD_EXIT sector (Chemicals, PAT >= 50% & OPM > 0 -> passes Early bucket)
        dict(
            ticker="EARLY_CHEM.NS", name="Early Chem", industry="Chemicals & Petrochemicals", ind_group="LAGGING",
            price=500.0, dist_200dma=15.0, dist_ma50=-2.0, dist_52w=-10.0, comp_rs=4.0, rs_3m=5.0,
            stage=2.0, technicals="WATCH", biz_verdict="HEALTHY", biz_score=66.0,
            sales_yoy=35.0, np_yoy=80.0, opm_chg=2.5, roce=18.0, inst_label="NEUTRAL", inst_q=0.5,
            hi52_bo_days=np.nan, ath_bo_days=np.nan, nse_flags="", val_loss=False,
        ),
        # 3. Financial in Top-5 Sector (Banks: OPM/ROCE are NaN, PAT >= 18% -> passes cleanly)
        dict(
            ticker="CORE_BANK.NS", name="Core Bank", industry="Banks", ind_group="LEADING",
            price=1600.0, dist_200dma=20.0, dist_ma50=10.0, dist_52w=-1.0, comp_rs=6.0, rs_3m=8.0,
            stage=2.0, technicals="WAIT", biz_verdict="STRONG", biz_score=80.0,
            sales_yoy=16.0, np_yoy=22.0, opm_chg=np.nan, roce=np.nan, inst_label="NEUTRAL", inst_q=0.4,
            hi52_bo_days=np.nan, ath_bo_days=4.0, nse_flags="", val_loss=False,
        ),
        # 4. Mediocre stock in HARD_EXIT sector (PAT only +30% < 50% -> rejected)
        dict(
            ticker="WEAK_CHEM.NS", name="Weak Chem", industry="Chemicals & Petrochemicals", ind_group="LAGGING",
            price=200.0, dist_200dma=10.0, dist_ma50=2.0, dist_52w=-8.0, comp_rs=2.0, rs_3m=3.0,
            stage=2.0, technicals="BUY NOW", biz_verdict="HEALTHY", biz_score=60.0,
            sales_yoy=15.0, np_yoy=30.0, opm_chg=1.0, roce=15.0, inst_label="NEUTRAL", inst_q=0.0,
            hi52_bo_days=np.nan, ath_bo_days=np.nan, nse_flags="", val_loss=False,
        ),
        # 5. Falling knife below 200-DMA -> rejected even with great earnings
        dict(
            ticker="FALL_KNIFE.NS", name="Fall Knife", industry="Auto Components", ind_group="LEADING",
            price=100.0, dist_200dma=-12.0, dist_ma50=-8.0, dist_52w=-35.0, comp_rs=-15.0, rs_3m=-20.0,
            stage=4.0, technicals="WATCH", biz_verdict="STRONG", biz_score=78.0,
            sales_yoy=40.0, np_yoy=90.0, opm_chg=3.0, roce=22.0, inst_label="NEUTRAL", inst_q=0.0,
            hi52_bo_days=np.nan, ath_bo_days=np.nan, nse_flags="", val_loss=False,
        ),
        # 6. Severe surveillance (GSM) -> hard-blocked
        dict(
            ticker="GSM_BLOCK.NS", name="GSM Block", industry="Auto Components", ind_group="LEADING",
            price=80.0, dist_200dma=30.0, dist_ma50=12.0, dist_52w=-1.0, comp_rs=10.0, rs_3m=12.0,
            stage=2.0, technicals="BUY NOW", biz_verdict="STRONG", biz_score=75.0,
            sales_yoy=50.0, np_yoy=100.0, opm_chg=4.0, roce=20.0, inst_label="NEUTRAL", inst_q=0.0,
            hi52_bo_days=1.0, ath_bo_days=np.nan, nse_flags="⚠️ GSM Stage II", val_loss=False,
        ),
    ]
    master_rows = [
        dict(ticker="CORE_AUTO.NS", return_6m=65.0, marketCap=3000e7, size_tier="Micro", sq_days=np.nan),
        dict(ticker="EARLY_CHEM.NS", return_6m=25.0, marketCap=4000e7, size_tier="Micro", sq_days=np.nan),
        dict(ticker="CORE_BANK.NS", return_6m=28.0, marketCap=900000e7, size_tier="Large", sq_days=np.nan),
        dict(ticker="WEAK_CHEM.NS", return_6m=20.0, marketCap=3500e7, size_tier="Micro", sq_days=np.nan),
        dict(ticker="FALL_KNIFE.NS", return_6m=-25.0, marketCap=5000e7, size_tier="Small", sq_days=np.nan),
        dict(ticker="GSM_BLOCK.NS", return_6m=50.0, marketCap=2000e7, size_tier="Micro", sq_days=np.nan),
    ]
    pulse_map = {
        "Auto Components": {"v3_state": "CLEAN_STAGE2", "v3_rank": 4},
        "Banks": {"v3_state": "CLEAN_STAGE2", "v3_rank": 3},
        "Chemicals & Petrochemicals": {"v3_state": "HARD_EXIT", "v3_rank": np.nan},
    }
    return pd.DataFrame(funnel_rows), pd.DataFrame(master_rows), pulse_map


def test_earnings_inflection_gates_and_buckets():
    fdf, mdf, pmap = _sample_funnel_and_master()
    out, meta = ei.screen_earnings_inflection(fdf, mdf, pulse_map=pmap, recent_bo={}, preset="ALL")
    assert set(out["ticker"]) == {"CORE_AUTO.NS", "EARLY_CHEM.NS", "CORE_BANK.NS"}
    assert meta == {"universe": 6, "passed": 3, "core": 2, "early": 1, "actionable": 3}

    # CORE_AUTO ranks #1 with highest earnings + margin + top-5 sector + accumulation + breakout
    assert out.iloc[0]["ticker"] == "CORE_AUTO.NS"
    assert out.iloc[0]["Cycle Bucket"] == "🏆 Top-5 Sector"
    assert out.iloc[0]["Entry Trigger"] == "💥 Breakout"

    # EARLY_CHEM tagged as Early Turnaround + 50-DMA Pullback
    ec = out[out["ticker"] == "EARLY_CHEM.NS"].iloc[0]
    assert ec["Cycle Bucket"] == "🌱 Early Turnaround"
    assert ec["Entry Trigger"] == "📐 50-DMA Pullback"


def test_earnings_inflection_presets_and_size_filters():
    fdf, mdf, pmap = _sample_funnel_and_master()
    core_only, _ = ei.screen_earnings_inflection(fdf, mdf, pulse_map=pmap, recent_bo={}, preset="CORE")
    assert set(core_only["ticker"]) == {"CORE_AUTO.NS", "CORE_BANK.NS"}

    sm_only, _ = ei.screen_earnings_inflection(fdf, mdf, pulse_map=pmap, recent_bo={}, preset="ALL", size_filter="SM_MICRO")
    assert set(sm_only["ticker"]) == {"CORE_AUTO.NS", "EARLY_CHEM.NS"}

    ml_only, _ = ei.screen_earnings_inflection(fdf, mdf, pulse_map=pmap, recent_bo={}, preset="ALL", size_filter="MID_LARGE")
    assert set(ml_only["ticker"]) == {"CORE_BANK.NS"}


def test_funnel_view_wires_earnings_inflection():
    import inspect
    from utils import funnel_view
    src = inspect.getsource(funnel_view.render)
    assert "Earnings Inflection (CAN SLIM)" in src
    assert "screen_earnings_inflection" in src
