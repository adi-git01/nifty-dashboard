"""Multibagger screen rules, on made-up prices and results (no network, no repo data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from utils import multibagger as MB

DAYS = pd.bdate_range("2024-01-01", periods=620)
AS_OF = DAYS[-1]                                                       # mid-May 2026
QUARTERS = pd.to_datetime(["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31"])


def bars(ret, vol=1e6):
    c = 100 * np.exp(np.cumsum(np.broadcast_to(ret, len(DAYS)).astype(float)))
    return pd.DataFrame({"Close": c, "Volume": np.broadcast_to(vol, len(DAYS)).astype(float)}, index=DAYS)


def long(ticker, field, periods, values):
    return pd.DataFrame({"ticker": ticker, "field": field, "period": [f"{p:%Y-%m-%d}" for p in periods], "value": values})


def quarterly(sales=(100, 110, 115, 120, 130), op=(10, 12, 13, 14, 15), t="A.NS", periods=QUARTERS):
    return pd.concat([long(t, "sales", periods, sales), long(t, "op", periods, op), long(t, "eps", periods, [1.0] * len(sales))])


def annual(t="A.NS", sales=(100, 140), op=(10, 14.2), assets=(100, 120), roce=(15, 19)):
    y = pd.to_datetime(["2025-03-31", "2026-03-31"])
    return pd.concat([long(t, f, y, v) for f, v in (("sales", sales), ("op", op), ("total_liab", assets), ("roce", roce))])


def test_smooth_is_net_move_over_total_movement():
    zig = np.where(np.arange(len(DAYS)) % 2, 0.03, -0.02)
    f = MB.price_features({"UP.NS": bars(0.002), "ZIG.NS": bars(zig)})
    assert f.at["UP.NS", "smooth"] == pytest.approx(1.0)
    assert 0.1 < f.at["ZIG.NS", "smooth"] < 0.3


def test_short_history_and_suspended_stock_never_pass():
    f = MB.price_features({"UP.NS": bars(0.002), "NEW.NS": bars(0.002).tail(60), "GONE.NS": bars(0.002).iloc[:-30]})
    assert np.isnan(f.at["NEW.NS", "smooth"]) and "GONE.NS" not in f.index


@pytest.mark.parametrize("after, held", [(0.0, True), (-0.01, False)])
def test_jump_must_hold_its_price(after, held):
    ret = np.zeros(len(DAYS))
    vol = np.full(len(DAYS), 1e6)
    ret[-20], vol[-20], ret[-5] = 0.10, 6e6, after
    f = MB.price_features({"J.NS": bars(ret, vol), **{f"F{i}.NS": bars(0.0) for i in range(3)}})
    assert bool(f.at["J.NS", "jump_held"]) is held and f.at["J.NS", "big_days"] == 1


def test_month_ends_extend_the_fall_and_a_split_is_not_a_fall():
    daily = bars(0.0)["Close"].tail(300)                               # flat at 100
    months = pd.date_range(daily.index[0] - pd.DateOffset(months=8), periods=12, freq="MS")
    unadjusted = pd.Series(1000.0, index=months)                       # same flat price before a 10-for-1 split
    assert MB.deepest_fall(daily, unadjusted) == pytest.approx(0.0)
    fell = unadjusted.copy()
    fell.iloc[:3] = 2500.0
    assert MB.deepest_fall(daily, fell) == pytest.approx(-0.6)


def test_quarter_is_matched_by_date_not_position():
    q = quarterly()
    r = MB.result_features(q, annual(), AS_OF).loc["A.NS"]
    assert r["sales_yoy"] == pytest.approx(30) and r["margin_chg"] == pytest.approx(15 / 130 * 100 - 10)
    gap = q[q["period"] != "2025-03-31"]                               # year-ago quarter missing: no growth figure at all
    assert np.isnan(MB.result_features(gap, annual(), AS_OF).at["A.NS", "sales_yoy"])


def test_stale_results_are_dropped():
    assert MB.result_features(quarterly(), annual(), AS_OF + pd.Timedelta(days=300)).empty


def test_loss_to_profit_is_flagged_not_divided():
    r = MB.result_features(quarterly(op=(-5, 1, 2, 3, 8)), annual(), AS_OF).loc["A.NS"]
    assert np.isnan(r["op_yoy"]) and r["op_from_loss"]


def _screen(**results):
    n = 10
    p = pd.DataFrame({"close": 100.0, "as_of": AS_OF, "turn_cr": 5.0, "ret_6m": np.arange(n) * 5.0, "smooth": np.arange(n) / 20,
                      "vs_200d": 5.0, "off_high": -2.0, "big_days": 0, "big_held": False, "jump_held": False, "deep_fall": -20.0},
                     index=[f"S{i}.NS" for i in range(n)])
    base = {"quarter": AS_OF, "sales_yoy": 30.0, "margin": 15.0, "margin_chg": 2.0, "op_yoy": 40.0, "op_from_loss": False,
            "eps_ttm": 4.0, "roce": 15.0, "roce_chg": 0.0, "op_year": 5.0, "margin_year": 0.0, "turns_year": 0.0}
    info = pd.DataFrame({"name": "x", "industry": "Banks", "mcap_cr": 1000.0}, index=p.index)
    info.loc["S9.NS", "industry"] = "Chemicals"
    return MB.screen(p, pd.DataFrame({**base, **results}, index=p.index), info)


def test_steady_climber_needs_all_three():
    d = _screen()
    assert set(d.index[d["steady"]]) == {"S8.NS", "S9.NS"}
    assert d.at["S0.NS", "steps"] == 2 and d.at["S0.NS", "missing"] == "Smooth rise"
    assert not _screen(sales_yoy=25.0)["steady"].any()                 # must be above, not equal
    assert not _screen(margin_chg=np.nan)["steady"].any()              # missing data never passes


def test_hidden_margin_edges_and_no_financials():
    d = _screen(op_year=30.0, margin_year=-1.0, roce_chg=3.0)
    assert list(d.index[d["hidden"]]) == ["S9.NS"]                      # the rest are banks
    assert not _screen(op_year=30.0, margin_year=1.2, roce_chg=3.0)["hidden"].any()
    assert _screen(op_year=30.0, margin_year=0.0, turns_year=10.0)["hidden"].any()


def test_thin_stocks_do_not_enter_the_ranking():
    p = MB.price_features({"UP.NS": bars(0.002, 100), "OK.NS": bars(0.002)})
    r = MB.result_features(pd.concat([quarterly(t="UP.NS"), quarterly(t="OK.NS")]), annual(), AS_OF)
    assert list(MB.screen(p, r).index) == ["OK.NS"]


def test_log_adds_a_name_once_and_grades_it_against_the_median():
    d = _screen()
    empty = pd.DataFrame(columns=MB.LOG_COLS)
    first = MB.new_signals(d, empty, "2026-05-01")
    assert set(first[first["pattern"] == "steady"]["ticker"]) == {"S8.NS", "S9.NS"}
    assert "need_cagr" in first.columns and "need_tier" in first.columns
    assert first["need_cagr"].notna().all() and (first["need_tier"] != "").all()
    assert MB.new_signals(d, first, "2026-06-01").empty
    assert len(MB.new_signals(d, first, "2026-12-01")) == len(first)
    log = pd.DataFrame([{"signal_date": f"{DAYS[-11]:%Y-%m-%d}", "ticker": "UP.NS", "pattern": "steady", "price": 1.0}],
                       columns=MB.LOG_COLS)
    g = MB.grade(log, {"UP.NS": bars(0.01), "A.NS": bars(0.0), "B.NS": bars(0.0)}).iloc[0]
    assert g["sessions"] == 10 and g["market_pct"] == 0 and g["return_pct"] == pytest.approx((np.exp(0.1) - 1) * 100, abs=0.01)


def test_every_pattern_has_evidence_and_an_explanation():
    from utils.multibagger_view import HOW
    assert set(MB.EVIDENCE) == set(MB.PATTERNS) == set(HOW)


def test_screen_uses_pick_pe_for_splits_and_computes_need_columns():
    d = _screen(eps_ttm=50.0, np_ttm=50.0)  # close=100, mcap_cr=1000 -> a=2, b=20 -> a/b=0.1 (split) -> P/E 20
    assert np.allclose(d["pe"], 20.0)
    assert "need_cagr" in d.columns and "need_tier" in d.columns
    assert d["need_cagr"].notna().all() and (d["need_tier"] != "").all()


def test_september_fy_kept_while_march_half_year_ignored():
    y_sep = pd.to_datetime(["2024-09-30", "2025-09-30"])
    a_sep = pd.concat([long("S.NS", f, y_sep, v) for f, v in (("sales", (100, 140)), ("op", (10, 14)), ("total_liab", (100, 110)), ("roce", (15, 20)))])
    # March-FY company with a stray September half-year row
    y_mar = pd.to_datetime(["2025-03-31", "2025-09-30", "2026-03-31"])
    a_mar = pd.concat([
        long("M.NS", "sales", pd.to_datetime(["2025-03-31", "2026-03-31"]), (100, 120)),
        long("M.NS", "op", pd.to_datetime(["2025-03-31", "2026-03-31"]), (10, 12)),
        long("M.NS", "total_liab", y_mar, (100, 999, 110)),
        long("M.NS", "roce", y_mar, (15, 99, 18)),
    ])
    q = pd.concat([quarterly(t="S.NS"), quarterly(t="M.NS")])
    r = MB.result_features(q, pd.concat([a_sep, a_mar]), AS_OF)
    assert r.at["S.NS", "roce_chg"] == pytest.approx(5.0)
    assert r.at["S.NS", "op_year"] == pytest.approx(40.0)
    assert r.at["M.NS", "roce_chg"] == pytest.approx(3.0)  # Sep half-year (99) ignored


def test_cash_snap_edges_and_excludes_financials_and_payable_tricks():
    pass_d = _screen(cfo_op_prev=0.20, cfo_op_1y=0.90, cfo_op_2y=0.55, ccc_chg=-30.0, deb_inv_chg=-25.0, sales_year=20.0)
    assert list(pass_d.index[pass_d["cash_snap"]]) == ["S9.NS"]  # others are Banks
    # Payable-only CCC drop (deb_inv_chg > -20) must fail
    pay_only = _screen(cfo_op_prev=0.20, cfo_op_1y=0.90, cfo_op_2y=0.55, ccc_chg=-30.0, deb_inv_chg=-5.0, sales_year=20.0)
    assert not pay_only["cash_snap"].any()
    # Already-high prior CFO/OP (>= 0.40) must fail
    high_prev = _screen(cfo_op_prev=0.45, cfo_op_1y=0.90, cfo_op_2y=0.70, ccc_chg=-30.0, deb_inv_chg=-25.0, sales_year=20.0)
    assert not high_prev["cash_snap"].any()
    # Sales growth < 15% must fail
    low_sales = _screen(cfo_op_prev=0.20, cfo_op_1y=0.90, cfo_op_2y=0.55, ccc_chg=-30.0, deb_inv_chg=-25.0, sales_year=10.0)
    assert not low_sales["cash_snap"].any()
