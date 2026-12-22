"""
Tests for the industry leadership board, business trends, the funnel and the stock report.

    python -m pytest -q test_funnel.py
"""
import numpy as np
import pandas as pd
import pytest

from utils import fund_trends, funnel, industry_board, stock_report


def _snap():
    from utils.nifty1000_list import SUB_INDUSTRY_MAP
    by = {}
    for t, g in SUB_INDUSTRY_MAP.items():
        by.setdefault(g, []).append(t)
    groups = [g for g, m in by.items() if len(m) >= 6 and g != "Unknown"][:4]
    rows = []
    for k, g in enumerate(groups):
        for j, t in enumerate(by[g][:6]):
            strong = k == 0
            rows.append(dict(ticker=t, name=t, currentPrice=100.0, fiftyDayAverage=90.0 if strong else 110.0,
                             twoHundredDayAverage=80.0 if strong else 120.0, dist_52w=-3.0 if strong else -40.0,
                             comp_rs=10.0 - j if strong else -10.0 - k, rs_3m=8.0 if strong else -8.0 - k,
                             dna_signal="BUY" if strong else "HOLD", fx_action="BUY NOW" if (strong and j == 0) else "WATCH",
                             fx_stop=92.0 if j == 0 else 70.0, fx_t1=116.0, fx_t2=np.nan, simba_stage=2.0 if strong else 4.0,
                             simba_m_since=np.nan, simba_si_since=np.nan))
    return pd.DataFrame(rows), groups


def test_board_ranks_broad_strength_first_and_groups():
    df, groups = _snap()
    B = industry_board.board(df)
    assert B.iloc[0].industry == groups[0] and B.iloc[0].score == 100 and B.iloc[0].status == "UPTREND"
    assert B.iloc[0].group == "LEADING" and B.iloc[0].above_50 == 100 and B.iloc[-1].above_200 == 0
    assert set(B.group) <= set(industry_board.GROUP_ICON) and B.change.isna().all()      # no month-ago snapshot given
    prev = df.assign(fiftyDayAverage=110.0, twoHundredDayAverage=120.0, dist_52w=-40.0, comp_rs=-5.0, rs_3m=-5.0)
    B2 = industry_board.board(df, prev)
    assert B2.change.notna().all()
    v = industry_board.stock_industry_view(B, df.ticker.iloc[0])
    assert v["rank"] == 1 and v["of"] == len(B)


def _files(tmp_path, cfo=(80, 90, 100, 110, 120, 130), opm=(10, 10, 10, 14, 15, 16), deposits=False):
    d = tmp_path / "data"
    d.mkdir()
    a = []
    for i, y in enumerate(range(2021, 2027)):
        p = f"{y}-03-31"
        sales = 1000 * 1.15 ** i
        a += [("X.NS", "sales", p, sales), ("X.NS", "op", p, sales * opm[i] / 100), ("X.NS", "opm", p, opm[i]),
              ("X.NS", "np", p, sales * 0.08), ("X.NS", "roce", p, 15 + 2 * i), ("X.NS", "cfo", p, sales * opm[i] / 100 * cfo[i] / 100),
              ("X.NS", "borrowings", p, 100), ("X.NS", "eq_cap", p, 50), ("X.NS", "reserves", p, 450 + 50 * i),
              ("X.NS", "interest", p, 10), ("X.NS", "fixed_assets", p, 400 + 20 * i), ("X.NS", "dep", p, 30),
              ("X.NS", "inventory_days", p, 90 - 5 * i)]
        if deposits:
            a.append(("X.NS", "deposits", p, 5000))
    pd.DataFrame(a, columns=["ticker", "field", "period", "value"]).to_csv(d / "fundamentals_annual.csv.gz", index=False)
    q = []
    for i, p in enumerate(pd.date_range("2024-06-30", periods=10, freq="QE")):
        q += [("X.NS", "sales", p.strftime("%Y-%m-%d"), 250 * 1.04 ** i), ("X.NS", "np", p.strftime("%Y-%m-%d"), 20 * 1.06 ** i),
              ("X.NS", "promoters", p.strftime("%Y-%m-%d"), 60 + 0.2 * i)]
    pd.DataFrame(q, columns=["ticker", "field", "period", "value"]).to_csv(d / "fundamentals_quarterly.csv.gz", index=False)
    return str(tmp_path)


def test_business_trends_direction_and_tables(tmp_path):
    root = _files(tmp_path)
    a = fund_trends.annual("X.NS", root)
    assert len(a) == 6 and round(a.sales_g.iloc[-1], 0) == 15 and round(a.cash_conv.iloc[-1], 0) == 130
    assert round(a.debt_eq.iloc[-1], 2) == round(100 / 750, 2) and a.inventory_days.iloc[-1] == 65
    r = fund_trends.read("X.NS", root)
    way = {f["metric"]: f["way"] for f in r["findings"] + r["ownership"]}
    assert way["Operating margin"] == "IMPROVING" and way["ROCE"] == "IMPROVING" and way["Sales growth"] == "STABLE"
    assert way["Inventory days"] == "IMPROVING" and way["Promoter holding"] == "IMPROVING"      # fewer days = better
    assert set(r["pillars"]) == set(fund_trends.WEIGHTS) and r["verdict"] in ("STRONG", "HEALTHY") and r["score"] >= 60
    assert r["direction"] == "IMPROVING" and r["investing"] is None and not r["hard_flags"]
    assert all(not f["scored"] for f in r["ownership"]) and fund_trends.headline(r).startswith(r["verdict"].title())
    assert r["latest"]["quarter"] == "Sep 2026" and r["has_wc_days"] and not r["has_q_opm"]
    assert round(r["latest"]["sales_yoy"], 0) == round((1.04 ** 4 - 1) * 100, 0)
    assert "OPM %" in stock_report.annual_view(a).index and "Sales YoY %" in stock_report.quarterly_view(fund_trends.quarterly("X.NS", root)).index


def test_poor_cash_conversion_is_flagged_and_fails_business(tmp_path):
    root = _files(tmp_path, cfo=(90, 80, 60, 40, 30, 20))
    r = fund_trends.read("X.NS", root)
    cc = next(f for f in r["findings"] if f["metric"] == "Cash conversion")
    assert cc["way"] == "WORSENING" and "not turning into cash" in cc["text"]
    b = fund_trends.brief("X.NS", root)
    assert not b["ok"] and any(f.startswith("cash conversion") for f in b["flags"]) and b["score"] is not None


def test_investment_phase_does_not_count_roce_dilution_against_the_business(tmp_path):
    root = _files(tmp_path)
    f = tmp_path / "data" / "fundamentals_annual.csv.gz"
    A = pd.read_csv(f)
    late = A.period >= "2025-03-31"
    A.loc[late & (A.field == "borrowings"), "value"] = 550.0            # an acquisition: capital employed up about 70%
    A.loc[late & (A.field == "fixed_assets"), "value"] = 1400.0
    A.loc[A.field == "roce", "value"] = A.loc[A.field == "roce", "period"].map(
        dict(zip(sorted(A.period.unique()), [30, 30, 30, 28, 16, 14]))).values
    A.to_csv(f, index=False)
    fund_trends._load.cache_clear()
    r = fund_trends.read("X.NS", root)
    way = {x["metric"]: x["way"] for x in r["findings"]}
    assert r["investing"] and "FY25" in r["investing"]["text"] and way["ROCE"] == "INVESTING" and way["Investment phase"] == "INVESTING"
    assert way["Fixed-asset turnover"] == "INVESTING" and r["down"] == 0 and r["verdict"] in ("STRONG", "HEALTHY")
    assert r["pillars"]["Returns on capital"]["dir"] == 0 and "investment phase" in fund_trends.headline(r)
    assert fund_trends.brief("X.NS", root)["ok"]


def test_lenders_skip_cash_and_debt_tests(tmp_path):
    root = _files(tmp_path, cfo=(5, 5, 5, 5, 5, 5), deposits=True)
    r = fund_trends.read("X.NS", root)
    names = {f["metric"] for f in r["findings"]}
    assert r["financial"] and r["lender_kind"] == "BANK" and "Cash conversion" not in names and "Debt / equity" not in names
    assert "Cash & balance sheet" not in r["pillars"] and not r["hard_flags"]
    assert fund_trends.read("NOPE.NS", root)["verdict"] == "NO DATA"


def test_funnel_stages_counts_near_misses_and_wide_stop(monkeypatch):
    df, groups = _snap()
    monkeypatch.setattr(fund_trends, "brief", lambda t, root=".": dict(ok=True, verdict="IMPROVING", flags=[], roce=20.0,
                                                                         quarter="Sep 2026", sales_yoy=12.0, np_yoy=15.0))
    B = industry_board.board(df)
    val = pd.DataFrame({"status": ["OK"], "cmp_pct": [95.0], "p50": [80.0], "rating": ["REDUCE"]}, index=[df.ticker.iloc[0]])
    T = funnel.table(df, B, val)
    lead = T[T.industry == groups[0]]
    assert lead.s_industry.all() and lead.s_trend.all() and not T[T.industry != groups[0]].s_trend.any()
    assert lead.s_setup.sum() == 1 and round(lead.risk_pct.iloc[0], 1) == 8.0          # only the BUY NOW stock, stop 8% away
    assert T.s_business.notna().all()                                                   # business is checked for every stock (near misses)
    R = funnel.run(T)
    assert R["counts"].left.tolist() == [len(T), 6, 6, 6, 1] and R["picks"].ticker.tolist() == [df.ticker.iloc[0]]
    assert len(R["near"]) == 5 and set(R["near"].missed) == {"🎯 Setup"}
    assert len(funnel.run(T, funnel.DEFAULT_ON + ("value",))["picks"]) == 0            # 95th percentile fails VALUE
    assert T[T.ticker != df.ticker.iloc[0]].s_value.all()                              # unvalued stocks pass as n/a
    wide = df.assign(fx_stop=70.0)                                                     # 30% stop: signal but not tradable
    Tw = funnel.table(wide, B, None)
    assert Tw.signal.sum() == 1 and Tw.s_setup.sum() == 0


def test_stock_report_verdicts_and_markdown(tmp_path, monkeypatch):
    df, groups = _snap()
    root = _files(tmp_path)
    for fn in ("read", "annual", "quarterly"):
        monkeypatch.setattr(fund_trends, fn, (lambda f: lambda t, r=".", as_of=None: f("X.NS", root))(getattr(fund_trends, fn)))
    monkeypatch.setattr(fund_trends, "brief", lambda t, r=".": dict(ok=True, verdict="IMPROVING", flags=[], roce=20.0,
                                                                      quarter="Sep 2026", sales_yoy=12.0, np_yoy=15.0))
    B = industry_board.board(df)
    R = stock_report.gather(df.ticker.iloc[0], df, B, None, {"regime": "NORMAL BULL", "risk_scale": 6})
    assert R["verdict"]["tag"] == "ACTIONABLE" and round(R["plan"]["risk_pct"], 1) == 8.0 and R["plan"]["t1"] == 116.0
    assert round(R["plan"]["size_pct"], 1) == 12.5                                     # 1% risk / 8% stop
    md = stock_report.markdown(R)
    for part in ("## Verdict: ACTIONABLE", "## Funnel checklist", "## Industry", "## Entry plan", "## Business: ", "Pillars: Growth",
                 "### Quarterly", "## Valuation"):
        assert part in md
    assert stock_report.gather(df.ticker.iloc[1], df, B)["verdict"]["tag"] == "WAIT FOR A TIGHTER ENTRY" or \
        stock_report.gather(df.ticker.iloc[1], df, B)["verdict"]["tag"] == "WATCHLIST"
    assert stock_report.gather(df.ticker.iloc[-1], df, B)["verdict"]["tag"] == "NOT NOW"
    assert not stock_report.gather("NOPE.NS", df)["ok"]


def test_scraper_collects_working_capital_days_and_quarterly_margin():
    import glob
    import fundamentals_annual as fa
    files = sorted(glob.glob("analysis/screener_samples/*.html"))
    if not files:
        pytest.skip("no saved Screener sample")
    html = open(files[0]).read()
    a, q = {k[0] for k in fa.parse_annual(html)}, {k[0] for k in fa.parse_quarterly(html)}
    assert {"debtor_days", "inventory_days", "ccc_days", "wc_days", "roce", "sales"} <= a
    assert {"opm", "op", "sales", "np", "promoters"} <= q


def test_signal_scorecard_measures_excess_and_verdicts(tmp_path):
    from utils import signal_scorecard as sc
    (tmp_path / "data" / "cache").mkdir(parents=True)
    days = pd.bdate_range("2026-01-05", periods=120)
    tick = [f"S{i}.NS" for i in range(40)]
    for k, d in enumerate(days):                       # S0-S9 rise 0.5% a day, the rest are flat
        px = [100 * 1.005 ** k if i < 10 else 100 + 0.01 * ((k + i) % 3) for i in range(40)]
        pd.DataFrame({"ticker": tick, "currentPrice": px, "dna_signal": ["BUY" if i < 20 else "HOLD" for i in range(40)],
                      "trend_score": 50, "volume_signal_score": 5}).to_parquet(
            tmp_path / "data" / "cache" / f"market_master_{d:%Y_%m_%d}.parquet")
    sig = [(d.strftime("%Y-%m-%d"), t) for d in days[:60:1] for t in tick[:4]]           # winners
    pd.DataFrame(sig, columns=["signal_date", "ticker"]).to_csv(tmp_path / "data" / "tc_log.csv", index=False)
    los = [(d.strftime("%Y-%m-%d"), t) for d in days[:60] for t in tick[30:34]]
    pd.DataFrame(los, columns=["signal_date", "ticker"]).to_csv(tmp_path / "data" / "rs_divergence_log.csv", index=False)
    S = sc.build(str(tmp_path), save=True).set_index("signal")
    tc = S.loc["Turnaround Catalyst"]
    assert tc.signals == 16 and round(tc.avg_21d, 1) == round((1.005 ** 21 - 1) * 100, 1)   # a re-signal within 21 days does not count again
    assert S.loc[sc.YARDSTICK].verdict == "YARDSTICK" and S.loc[sc.YARDSTICK].avg_21d > 0
    assert tc.verdict == "TOO NEW" and abs(S.loc["RS Divergence"].avg_21d) < 0.1
    assert (tmp_path / "data" / "signal_scorecard.csv").exists()
    r = pd.Series(dict(n_21d=500, n_63d=300, avg_21d=-1.0, avg_63d=-2.0, hit_21d=40))
    base = pd.Series(dict(avg_21d=1.0, avg_63d=4.0))
    assert sc._verdict(r, base) == "LAGS MARKET"
    assert sc._verdict(r.replace({-1.0: 2.5, -2.0: 6.0, 40: 55}), base) == "BEATS MOMENTUM"
    assert sc._verdict(r.replace({-1.0: 0.9, -2.0: 3.9}), base) == "LIKE MOMENTUM"
    assert sc._verdict(r.replace({-1.0: 0.2, -2.0: 3.0}), base) == "NO EDGE"


def test_book_diff_status_and_funnel_label():
    from utils import book_view as bv
    known = {"CUMMINSIND.NS", "FEDERALBNK.NS", "SBIN.NS"}
    assert bv.norm("cumminsind", known) == "CUMMINSIND.NS" and bv.norm("FEDERALBANK", known) == "FEDERALBNK.NS"
    assert bv.norm("", known) is None and bv.norm(None, known) is None
    before = pd.DataFrame({"Stock": ["CUMMINSIND", "FEDERALBANK"], "Entry": [4000.0, 270.0], "Stop": [3850.0, 230.0], "Notes": ["", ""]})
    after = pd.DataFrame({"Stock": ["CUMMINSIND", "SBIN", "NOSUCH", None], "Entry": [4000.0, 1000.0, 5.0, None],
                          "Stop": [3900.0, 950.0, None, None], "Notes": ["", "new", "", ""]})
    d = bv.diff(before, after, known, ["Stock", "Entry", "Stop", "Notes"])
    assert [t for t, _ in d["add"]] == ["SBIN.NS"] and [t for t, _ in d["update"]] == ["CUMMINSIND.NS"]
    assert d["remove"] == ["FEDERALBNK.NS"] and [t for t, _ in d["unknown"]] == ["NOSUCH.NS"]
    same = bv.diff(before, before.copy(), known, ["Stock", "Entry", "Stop", "Notes"])
    assert not same["add"] and not same["update"] and not same["remove"]
    assert bv.status(100, 110, None, "BUY", False, 0) == "🔴 stop hit" and bv.status(120, 100, 115, "BUY", False, 0) == "🎯 target hit"
    assert bv.status(102, 100, 150, "BUY", False, 0).startswith("⚠️") and bv.status(120, 100, 150, "HOLD", True, 0) == "🟣 trend weakening"
    assert bv.status(120, 100, 150, "BUY", False, 0) == "✅ on track" and bv.status(None, 100, 150, "BUY", False, 0) == "❔ no price"
    r = pd.Series(dict(s_industry=True, s_trend=True, s_business=True, s_setup=False))
    assert bv.funnel_label(r) == "Missing: entry" and bv.funnel_label(r.replace({False: True})) == "✅ Buyable now"
    assert bv.funnel_label(None) == "—"


def test_strong_names_group_and_label(tmp_path, monkeypatch):
    from utils import strong_names as sn
    rs = pd.DataFrame({"signal_date": ["2026-11-02", "2026-11-05", "2026-11-05", "2026-09-01"], "ticker": ["A.NS", "A.NS", "B.NS", "C.NS"],
                       "name": ["A", "A", "B", "C"], "signal_price": [100.0, 104.0, 50.0, 10.0], "delta_rs": [1.0, 3.0, 2.0, 5.0]})
    es = pd.DataFrame({"signal_date": ["2026-11-03", "2026-11-06", "2026-11-04"], "ticker": ["A.NS", "A.NS", "B.NS"], "name": ["A", "A", "B"],
                       "signal_price": [100.0, 108.0, 50.0], "jump_pct": [6.0, 5.0, 9.0], "vol_mult": [3.0, 2.6, 4.0]})
    rs.to_csv(tmp_path / "rs.csv", index=False), es.to_csv(tmp_path / "es.csv", index=False)
    monkeypatch.setattr(sn, "RS_LOG", str(tmp_path / "rs.csv")), monkeypatch.setattr(sn, "ES_LOG", str(tmp_path / "es.csv"))
    T = pd.DataFrame({"ticker": ["A.NS", "B.NS"], "industry": ["X", "Y"], "ind_group": ["LEADING", "LAGGING"], "scanner": ["BUY", "HOLD"],
                      "technicals": ["BUY NOW", "WATCH"], "comp_rs": [5.0, -2.0], "dist_52w": [-2.0, -30.0], "price": [110.0, 45.0],
                      "s_industry": [True, False], "s_trend": [True, False], "s_business": [True, np.nan], "s_setup": [True, False],
                      "risk_pct": [8.0, np.nan]})
    R = sn.rs_divergence(T, 30).set_index("ticker")
    assert list(R.index) == ["A.NS", "B.NS"] and R.at["A.NS", "red_days"] == 2 and round(R.at["A.NS", "since_first"], 0) == 10
    assert R.at["A.NS", "funnel"] == "✅ Buyable" and R.at["B.NS", "funnel"] == "— Not in uptrend" and R.today.all()
    E = sn.earnings_drift(T, 45).set_index("ticker")
    assert E.at["A.NS", "jump_pct"] == 6.0 and E.at["A.NS", "holds"] and not E.at["B.NS", "holds"]      # first jump in the window


def test_signals_for_collects_every_log(tmp_path, monkeypatch):
    from utils import strong_names as sn
    pd.DataFrame({"signal_date": ["2026-11-05", "2026-10-01"], "ticker": ["A.NS", "B.NS"], "signal_price": [100.0, 50.0],
                  "return_since_signal": [np.nan, 4.0], "stock_ret_on_day": [1.2, 0.5], "nifty_ret_on_day": [-0.8, -0.6]}).to_csv(tmp_path / "rs.csv", index=False)
    pd.DataFrame({"breakout_date": ["2026-11-10"], "ticker": ["A.NS"], "kind": ["52W breakout"], "vol_x": [3.2], "signal_price": [105.0],
                  "return_pct": [2.0]}).to_csv(tmp_path / "bo.csv", index=False)
    src = [(l, {"💪 RS Divergence": str(tmp_path / "rs.csv"), "🚀 Breakout": str(tmp_path / "bo.csv")}.get(l, str(tmp_path / "none.csv")), *rest)
           for l, _, *rest in sn.SOURCES]
    monkeypatch.setattr(sn, "SOURCES", src)
    S = sn.signals_for("A.NS", {"A.NS": 110.0})
    assert S.signal.tolist() == ["🚀 Breakout", "💪 RS Divergence"] and S.return_since.round(1).tolist() == [4.8, 10.0]      # to the latest close
    assert "52W breakout" in S.detail.iloc[0] and "v Nifty -0.8%" in S.detail.iloc[1]
    assert len(sn.signals_for(["A.NS", "B.NS"])) == 3 and sn.signals_for("Z.NS").empty


def test_sector_history_has_a_benchmark_the_chart_accepts():
    from utils import trend_engine as te
    from utils.visuals import chart_sector_rotation
    idx = pd.bdate_range("2026-01-05", periods=40)
    P = pd.DataFrame({f"A{i}.NS": 100 * 1.01 ** np.arange(40) for i in range(3)} | {f"B{i}.NS": 100.0 for i in range(3)} | {"C0.NS": 50.0},
                     index=idx)
    smap = {**{f"A{i}.NS": "Up" for i in range(3)}, **{f"B{i}.NS": "Flat" for i in range(3)}, "C0.NS": "Tiny"}
    H = te.sector_indices(P, smap)
    assert set(H.columns) == {"Up", "Flat", te.BENCH} and H["Up"].iloc[-1] > H[te.BENCH].iloc[-1] > H["Flat"].iloc[-1] == 100
    assert len(chart_sector_rotation(H).data) == 2                                        # benchmark is the baseline, not a line
    assert len(chart_sector_rotation(H.rename(columns={te.BENCH: "Nifty 500 (Eq Wt)"})).data) == 2   # the old name still works
    assert chart_sector_rotation(H.drop(columns=[te.BENCH])) is None                      # no benchmark: no crash


def test_funnel_log_adds_once_and_reenters(tmp_path, monkeypatch):
    from utils import funnel_log
    df, groups = _snap()
    monkeypatch.setattr(fund_trends, "brief", lambda t, root=".": dict(ok=True, verdict="STRONG", score=75, headline="Strong 75/100",
                                                                         flags=[], roce=20.0, quarter="Sep 2026", sales_yoy=12.0, np_yoy=15.0))
    monkeypatch.setattr(funnel_log, "LOG_FILE", str(tmp_path / "fl.csv"))
    B = industry_board.board(df)
    d1, d2, d3 = pd.Timestamp("2026-11-09"), pd.Timestamp("2026-11-10"), pd.Timestamp("2026-12-10")
    log, new = funnel_log.update(df, d1, B, pd.DataFrame())
    assert new.kind.value_counts().to_dict() == {"NEAR": 5, "PASS": 1} and set(new.missed) == {"", "🎯 Setup"}
    assert new[new.kind == "PASS"].ticker.tolist() == [df.ticker.iloc[0]] and log.active.all()
    log, new = funnel_log.update(df, d2, B, pd.DataFrame())
    assert len(new) == 0 and len(log) == 6 and (pd.to_datetime(log.last_seen) == d2).all()
    log, new = funnel_log.update(df, d3, B, pd.DataFrame())                 # a month later: fresh rows
    assert len(new) == 6 and len(log) == 12 and int(log.active.sum()) == 6


def test_exit_guide_and_portfolio_risk():
    from utils import book_view as bv
    g = bv.exit_guide(100, 90, 120, 0.12, 80)                               # 12% below a 120 peak = 105.6 > 50-day 90
    assert g["hit"] and round(g["level"], 1) == 105.6 and "peak" in g["text"]
    g = bv.exit_guide(100, 95, 105, 0.12, 80)
    assert not g["hit"] and g["level"] == 95 and g["text"].startswith("Raise stop to ₹95.0")
    assert bv.exit_guide(100, 90, 100, 0.12, 93)["text"].startswith("Stop is at or above") and bv.exit_guide(None, 90, 100, 0.12, 80)["level"] is None
    H = pd.DataFrame({"Stock": ["A", "B", "C"], "Price": [100.0, 200.0, 50.0], "Qty": [10, 5, 20], "Stop": [90.0, None, 45.0],
                      "Exit below": [92.0, 180.0, 46.0], "Sector": ["Banks", "Banks", "IT"], "Daily traded": [1e7, 1e4, 1e7]})
    K = bv.risk_summary(H, capital=10000)
    assert K["invested"] == 3000 and K["risk"] == 100 + 100 + 100 and K["risk_pct"] == 3.0     # B uses its exit level
    assert K["no_stop"] == ["B"] and K["thin"] == ["B"] and K["largest"][0] in ("A", "B", "C")
    assert round(K["by_industry"]["Banks"], 1) == 66.7 and bv.risk_summary(H.assign(Price=np.nan)) == {}


def test_daily_message_leads_with_the_book(monkeypatch):
    from utils import book_view as bv, daily_message
    df, groups = _snap()
    monkeypatch.setattr(fund_trends, "brief", lambda t, root=".": dict(ok=True, verdict="STRONG", score=75, headline="Strong 75/100",
                                                                         flags=[], roce=20.0, quarter="Sep 2026", sales_yoy=12.0, np_yoy=15.0))
    monkeypatch.setattr(bv, "peak_since", lambda t, d, px: px)
    a, b, c = df.ticker.iloc[0], df.ticker.iloc[1], df.ticker.iloc[-1]
    pos = [dict(ticker=a, status="active", entry_price=80.0, stop_loss=95.0, target=150.0),       # on track, stop above exit level
           dict(ticker=c, status="active", entry_price=120.0, stop_loss=90.0, target=None),       # below its 50-day: exit rule
           dict(ticker=a, status="watching"), dict(ticker=b, status="watching")]
    new = pd.DataFrame({"kind": ["PASS", "NEAR"], "ticker": [a, b], "industry": ["X", "X"], "signal_price": [100.0, 100.0], "risk_pct": [8.0, 30.0]})
    msg = daily_message.build(df, pd.Timestamp("2026-11-13"), None, new, [{"Ticker": a, "Jump_Pct": 5.0}, {"Ticker": c, "Jump_Pct": 6.0}],
                              [{"Ticker": c}], 3, pos)
    t = lambda x: x.replace(".NS", "")
    assert "Holdings (2)</b>: 1 need a look" in msg and f"🔴 {t(c)}" in msg and "exit rule hit" in msg
    assert f"{t(a)} now buyable" in msg and "New funnel passes (1)" in msg
    assert f"Earnings jumps in an uptrend (1)</b>: {t(a)}" in msg and "Up on a red day" not in msg     # c is not in an uptrend
    assert "2 earnings jumps, 1 red-day gainers, 3 turnaround catalysts" in msg
    assert msg.index("Holdings") < msg.index("funnel passes") < msg.index("Other scanners")


def test_lender_ceiling_is_not_below_the_banks_own_trough():
    import os
    from utils import fund_paths, valuation as V
    if not os.path.exists(fund_paths.resolve(fund_paths.ANNUAL)):
        pytest.skip("no fundamentals on disk")
    ctx = V.load_context()
    o = V.value_stock("ICICIBANK", ctx, price=1500.0)
    if o.get("status", "OK") != "OK" or o["multiple"]["kind"] != "P/B":
        pytest.skip("ICICIBANK not valued on P/B in this data")
    m = o["multiple"]
    assert m["ceiling"] >= m["own_5y_p10"] - 1e-9 or m["ceiling"] >= 1.6 * m["sector_median"] - 1e-9


def _lender_files(tmp_path, deposits=True, roa=(1.0, 1.1, 1.2, 1.3, 1.4, 1.5), lev=10.0):
    d = tmp_path / "data"
    d.mkdir()
    rows = []
    for i, y in enumerate(range(2021, 2027)):
        p, assets = f"{y}-03-31", 100000.0
        eq = assets / lev
        sales, interest = assets * 0.08, assets * 0.045            # NII 3.5% of assets
        np_ = assets * roa[i] / 100
        pbt = np_ / 0.75
        op = pbt - assets * 0.01                                   # other income 1% of assets, no depreciation
        f = dict(sales=sales, interest=interest, op=op, pbt=pbt, np=np_, total_liab=assets, eq_cap=eq * 0.1, reserves=eq * 0.9,
                 borrowings=assets * 0.2, opm=10.0)
        if deposits:
            f["deposits"] = assets * 0.7
        rows += [("X.NS", k, p, v) for k, v in f.items()]
    pd.DataFrame(rows, columns=["ticker", "field", "period", "value"]).to_csv(d / "fundamentals_annual.csv.gz", index=False)
    q = [("X.NS", f, p.strftime("%Y-%m-%d"), v) for i, p in enumerate(pd.date_range("2024-06-30", periods=10, freq="QE"))
         for f, v in (("sales", 2000 * 1.03 ** i), ("np", 300 * 1.04 ** i), ("nnpa", 1.5 - 0.08 * i))]
    pd.DataFrame(q, columns=["ticker", "field", "period", "value"]).to_csv(d / "fundamentals_quarterly.csv.gz", index=False)
    fund_trends._load.cache_clear()
    return str(tmp_path)


def test_roa_tree_adds_up_and_scores_a_bank(tmp_path):
    root = _lender_files(tmp_path)
    T = fund_trends.roa_tree("X.NS", root)
    L = T.iloc[-1]
    assert T.attrs["kind"] == "BANK" and round(L.nii, 2) == 3.5 and round(L.other_income, 2) == 1.0 and round(L.roa, 2) == 1.5
    assert abs(L.nii + L.other_income - L.costs - L.pretax_roa) < 1e-9 and abs(L.pretax_roa - L.tax - L.roa) < 1e-9     # the tree adds up
    assert round(L.leverage, 1) == 10.0 and round(L.roe, 1) == 15.0 and abs(L.roa * L.leverage - L.roe) < 1e-6
    r = fund_trends.read("X.NS", root)
    assert r["lender_kind"] == "BANK" and set(r["pillars"]) == set(fund_trends.LENDER_WEIGHTS) and r["financial"]
    way = {f["metric"]: f["way"] for f in r["findings"]}
    assert way["ROA"] == "IMPROVING" and way["Net NPA"] == "IMPROVING" and way["Costs / assets"] == "IMPROVING"
    assert "costs" in next(f["text"] for f in r["findings"] if f["metric"] == "What moved ROA in 3 years")
    assert r["verdict"] in ("STRONG", "HEALTHY") and not r["hard_flags"] and fund_trends.brief("X.NS", root)["ok"]
    assert "= ROA %" in stock_report.roa_tree_view(T).index and abs(sum(v["weight"] for v in r["pillars"].values()) - 1) < 1e-9


def test_lender_is_judged_against_its_own_type_and_flags(tmp_path, monkeypatch):
    root = _lender_files(tmp_path, roa=(1.0,) * 6)
    bank = fund_trends.read("X.NS", root)["pillars"]["ROA & ROE"]["score"]
    monkeypatch.setattr(fund_trends, "GOLD_LOAN", {"X.NS"})
    root2 = _lender_files(tmp_path / "g", deposits=False, roa=(1.0,) * 6) if (tmp_path / "g").mkdir() is None else None
    r = fund_trends.read("X.NS", root2)
    assert r["lender_kind"] == "GOLD LOAN" and r["pillars"]["ROA & ROE"]["score"] < bank          # 1% ROA: fine for a bank, poor for gold loans
    assert any(f.startswith("leverage") for f in r["hard_flags"])                                # 10x is too much for a gold-loan company
    monkeypatch.setattr(fund_trends, "GOLD_LOAN", set())
    (tmp_path / "l").mkdir()
    root3 = _lender_files(tmp_path / "l", roa=(1.0, 1.0, 1.0, 0.5, -0.2, -0.8))
    r = fund_trends.read("X.NS", root3)
    assert "loss-making lender" in r["hard_flags"] and not fund_trends.brief("X.NS", root3)["ok"]
    assert fund_trends.roa_tree("NOPE.NS", root3).empty


def test_broker_file_parsing_zerodha_dhan_and_excel():
    import io
    from utils import portfolio_import as pi
    z = b"Instrument,Qty.,Avg. cost,LTP,Cur. val,P&L\nCUMMINSIND,8,4198.5,4369,34952,1364\nFEDERALBNK,100,270.00,360,36000,9000\nGOLDBEES,50,60,70,3500,500\n"
    Z = pi.parse(z, "holdings.csv")
    assert Z.symbol.tolist() == ["CUMMINSIND", "FEDERALBNK", "GOLDBEES"] and Z.qty.tolist() == [8, 100, 50] and Z.avg.iloc[0] == 4198.5
    d = b'Name,Symbol,Quantity,Avg Price,LTP\nState Bank of India,NSE:SBIN-EQ,"1,000","812.40",1080\nCummins India Limited,CUMMINSIND,2,4000,4369\nSold Out Ltd,SOLD,0,10,11\n'
    Dn = pi.parse(d, "dhan.csv")
    assert Dn.symbol.tolist() == ["SBIN", "CUMMINSIND"] and Dn.qty.iloc[0] == 1000 and Dn.avg.iloc[0] == 812.4       # zero-quantity row dropped
    x = pd.DataFrame([["Holdings Statement", None, None, None, None], ["Client ID", "AB1234", None, None, None], [None] * 5,
                      ["Symbol", "ISIN", "Quantity Available", "Quantity Pledged (Margin)", "Average Price"],
                      ["TCS", "INE467B01029", "10", "5", "3500.5"], ["Total", None, "15", None, None]])
    b = io.BytesIO()
    x.to_excel(b, header=False, index=False)
    X = pi.parse(b.getvalue(), "console.xlsx")
    assert X.symbol.tolist() == ["TCS"] and X.qty.iloc[0] == 15                                    # title rows skipped, pledged added, Total dropped
    C = pi.combine([Z, Dn]).set_index("symbol")
    assert C.at["CUMMINSIND", "qty"] == 10 and round(C.at["CUMMINSIND", "avg"], 1) == 4158.8       # two brokers, weighted average
    with pytest.raises(ValueError):
        pi.parse(b"a,b\n1,2\n", "junk.csv")
    assert pi.clean_symbol("NSE:TCS-EQ") == "TCS" and pi.clean_symbol("m&m.ns") == "M&M"


def test_broker_import_reconciles_without_deleting(monkeypatch):
    from utils import portfolio_import as pi, positions as pos
    known = {"CUMMINSIND.NS", "FEDERALBNK.NS", "SBIN.NS", "TCS.NS", "HDFCBANK.NS"}
    names = {"SBIN.NS": "State Bank of India", "TCS.NS": "Tata Consultancy Services Limited"}
    book = [dict(ticker="CUMMINSIND.NS", status="active", quantity=8, entry_price=4198.5, stop_loss=3850),      # unchanged
            dict(ticker="FEDERALBANK.NS", status="active", quantity=50, entry_price=250.0),                   # changed (old symbol spelling)
            dict(ticker="HDFCBANK.NS", status="active", quantity=10, entry_price=800.0),                      # not in the file
            dict(ticker="SBIN.NS", status="watching")]                                                        # watched, now bought
    rows = pd.DataFrame({"symbol": ["CUMMINSIND", "FEDERALBNK", "SBIN", "", "GOLDBEES"],
                         "name": ["", "", "", "Tata Consultancy Services Ltd", ""], "qty": [8, 100, 20, 5, 50],
                         "avg": [4198.5, 270.0, 812.4, 3500.0, 60.0]})
    plan = pi.reconcile(rows, book, known, names, whole=False)
    assert [u["ticker"] for u in plan["unchanged"]] == ["CUMMINSIND.NS"] and plan["close"] == []
    assert [(u["orig"], u["qty"], u["old_qty"]) for u in plan["update"]] == [("FEDERALBANK.NS", 100, 50)]
    assert {a["ticker"]: a["was"] for a in plan["add"]} == {"SBIN.NS": "on the watchlist", "TCS.NS": "not in the book"}   # TCS matched by name
    assert [u["symbol"] for u in plan["unknown"]] == ["GOLDBEES"]
    assert [c["ticker"] for c in pi.reconcile(rows, book, known, names, whole=True)["close"]] == ["HDFCBANK.NS"]
    calls = []
    monkeypatch.setattr(pos, "add_position", lambda t, **k: calls.append(("add", t, k)))
    monkeypatch.setattr(pos, "update_position", lambda t, **k: calls.append(("upd", t, k)))
    monkeypatch.setattr(pos, "close_position", lambda t, px: calls.append(("close", t, px)))
    monkeypatch.setattr(pos, "remove_position", lambda t: calls.append(("REMOVE", t)))
    n = pi.apply(pi.reconcile(rows, book, known, names, whole=True), {"HDFCBANK.NS": 804.0}, names, close=True)
    assert {k: n[k] for k in ("added", "updated", "closed")} == dict(added=2, updated=1, closed=1) and not any(c[0] == "REMOVE" for c in calls)
    upd = {c[1]: c[2] for c in calls if c[0] == "upd"}
    assert upd["FEDERALBANK.NS"]["quantity"] == 100 and "stop_loss" not in upd["FEDERALBANK.NS"]            # stops are never touched
    assert upd["SBIN.NS"]["status"] == "active" and ("close", "HDFCBANK.NS", 804.0) in calls
    assert pi.apply(pi.reconcile(rows, book, known, names, whole=True), {}, names, close=False)["closed"] == 0
    acts = {(e[0], e[1]): e for e in n["events"]}
    assert acts[("BUY", "TCS.NS")][2:] == (5, 3500.0, False) and acts[("SELL", "HDFCBANK.NS")][2:] == (10, 804.0, True)
    add = acts[("ADD", "FEDERALBNK.NS")]
    assert add[2] == 50 and round(add[3], 2) == 290.0 and add[4] is False              # price implied by the change in average cost


def test_sync_detects_sales_per_broker():
    from utils import portfolio_import as pi
    known = {"SBIN.NS", "TCS.NS", "INFY.NS", "ITC.NS"}
    row = lambda sym, q, a: pd.DataFrame({"symbol": sym, "name": [""] * len(sym), "qty": q, "avg": a})
    book = [dict(ticker="SBIN.NS", status="active", quantity=30, entry_price=800.0,                 # held at both brokers
                 lots={"Zerodha": {"qty": 20, "avg": 790.0}, "Dhan": {"qty": 10, "avg": 820.0}}),
            dict(ticker="TCS.NS", status="active", quantity=5, entry_price=3500.0, lots={"Zerodha": {"qty": 5, "avg": 3500.0}}),
            dict(ticker="INFY.NS", status="active", quantity=7, entry_price=1500.0, lots={"Dhan": {"qty": 7, "avg": 1500.0}}),
            dict(ticker="ITC.NS", status="active", quantity=100, entry_price=400.0)]                      # typed in by hand
    # Zerodha now shows 12 SBIN (8 sold) and no TCS (all sold). Dhan was not synced.
    plan = pi.reconcile_sources({"Zerodha": row(["SBIN"], [12], [790.0])}, book, known)
    u = plan["update"][0]
    assert (u["ticker"], u["qty"], u["old_qty"]) == ("SBIN.NS", 22, 30) and u["lots"]["Dhan"]["qty"] == 10   # Dhan's shares untouched
    assert [(c["ticker"], c["auto"]) for c in plan["close"]] == [("TCS.NS", True)]                        # sold: no tick-box needed
    assert not any(x["ticker"] in ("INFY.NS", "ITC.NS") for k in ("update", "close") for x in plan[k])  # other broker / typed in: left alone
    calls = []
    from utils import positions as pos
    import pytest as _pt
    mp = _pt.MonkeyPatch()
    mp.setattr(pos, "update_position", lambda t, **k: calls.append(("upd", t, k)))
    mp.setattr(pos, "close_position", lambda t, px: calls.append(("close", t, px)))
    try:
        n = pi.apply(plan, {"SBIN.NS": 850.0, "TCS.NS": 3900.0}, close=False)
    finally:
        mp.undo()
    assert sorted((e[0], e[1], e[2], e[4]) for e in n["events"]) == [("REDUCE", "SBIN.NS", 8, True), ("SELL", "TCS.NS", 5, True)]
    assert ("close", "TCS.NS", 3900.0) in calls and n["closed"] == 1
    # a 1:1 bonus (twice the shares, half the cost) is not a purchase
    solo = [dict(ticker="TCS.NS", status="active", quantity=5, entry_price=3500.0, lots={"Zerodha": {"qty": 5, "avg": 3500.0}})]
    mp.setattr(pos, "update_position", lambda t, **k: None)
    try:
        ev = pi.apply(pi.reconcile_sources({"Zerodha": row(["TCS"], [10], [1750.0])}, solo, known), {"TCS.NS": 1900.0})["events"]
    finally:
        mp.undo()
    assert ev == [("SPLIT", "TCS.NS", 2.0, None, False)]
    # a broker figure replaces a typed-in one for the same stock rather than adding to it
    p2 = pi.reconcile_sources({"Dhan": row(["ITC"], [100], [400.0])}, book, known)
    assert "ITC.NS" not in [u["ticker"] for u in p2["update"]] and p2["lots_only"][0]["lots"] == {"Dhan": {"qty": 100, "avg": 400.0}}


def test_mcp_insight_tools_return_json_with_dates():
    import json
    from mcp_server import data_access as D
    if not D.snapshot_dates():
        pytest.skip("no snapshots on disk")
    from mcp_server import insight as I
    for fn in (lambda: I.get_funnel(3), lambda: I.get_industry_board("LEADING", 3), lambda: I.get_scorecard(),
               lambda: I.get_business("HDFCBANK"), lambda: I.get_stock_report("NOSUCHSTOCK")):
        out = fn()
        json.dumps(out)
        assert isinstance(out, dict)
    f = I.get_funnel(3)
    assert f["as_of"] == D.snapshot_dates()[-1] and f["counts"][0]["stage"] == "Universe" and "evidence" in f
    assert I.get_business("HDFCBANK")["lender_kind"] == "BANK" and "error" in I.get_stock_report("NOSUCHSTOCK")


def test_remote_mcp_needs_a_long_token_and_hides_behind_it(monkeypatch):
    pytest.importorskip("mcp")
    from starlette.testclient import TestClient
    from mcp_server import remote
    monkeypatch.delenv("MCP_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        remote.token()
    monkeypatch.setenv("MCP_TOKEN", "short")
    with pytest.raises(SystemExit):
        remote.token()
    tok = "test-token-0123456789abcdefgh"
    monkeypatch.setenv("MCP_TOKEN", tok)
    assert remote.token() == tok
    with TestClient(remote.build_app(tok)) as c:
        assert c.get("/").text.startswith("ok")
        h = {"content-type": "application/json", "accept": "application/json, text/event-stream"}
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        assert c.post("/mcp", json=body, headers=h).status_code == 404                      # no token: nothing there
        assert c.post("/wrong-token-0123456789abcdef/mcp", json=body, headers=h).status_code == 404
        r = c.post(f"/{tok}/mcp", json=body, headers=h)
        assert r.status_code == 200 and len(r.json()["result"]["tools"]) == 17


def test_hot_reload_picks_up_a_changed_module(tmp_path, monkeypatch):
    import importlib, os, sys, time
    from utils import hot_reload
    pkg = tmp_path / "hrpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "base.py").write_text("def f():\n    return 1\n")
    (pkg / "user_view.py").write_text("from hrpkg.base import f\n\ndef g():\n    return f() * 10\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    import hrpkg.base, hrpkg.user_view                                         # noqa: E401
    assert hot_reload.refresh(("hrpkg.",)) == [] and hrpkg.user_view.g() == 10   # first sight: nothing stale
    (pkg / "base.py").write_text("def f():\n    return 2\n\ndef new():\n    return 'added'\n")
    future = time.time() + 5
    os.utime(pkg / "base.py", (future, future))
    assert hot_reload.refresh(("hrpkg.",)) == ["hrpkg.base"]
    assert sys.modules["hrpkg.base"].new() == "added" and sys.modules["hrpkg.user_view"].g() == 20   # the dependant sees the new code
    hot_reload._SEEN["hrpkg.base"] = future + 1
    assert hot_reload.refresh(("hrpkg.",)) == []
    for n in ("hrpkg.base", "hrpkg.user_view", "hrpkg"):
        sys.modules.pop(n, None)
        hot_reload._SEEN.pop(n, None)


class _Resp:
    def __init__(self, code, body):
        self.status_code, self._b = code, body

    def json(self):
        if isinstance(self._b, Exception):
            raise self._b
        return self._b


def test_broker_sync_kite_and_dhan_read_holdings_only(monkeypatch):
    import hashlib
    from utils import broker_sync as bs
    calls = []

    class H:
        @staticmethod
        def post(url, **k):
            calls.append(("POST", url, k))
            if url.endswith("/session/token"):
                ok = k["data"]["checksum"] == hashlib.sha256(b"KEYreqSECRET").hexdigest()
                return _Resp(200, {"status": "success", "data": {"access_token": "ATOK"}}) if ok else _Resp(403, {"message": "Invalid `checksum`"})
            if url.endswith("/app/generate-consent"):
                return _Resp(200, {"consentAppId": "CID-1"})
            if url.endswith("/app/consumeApp-consent"):
                return _Resp(200, {"accessToken": "DTOK"})
            return _Resp(404, {})

        @staticmethod
        def get(url, **k):
            calls.append(("GET", url, k))
            if url.endswith("/portfolio/holdings"):
                if k["headers"]["Authorization"] != "token KEY:ATOK":
                    return _Resp(403, {"status": "error", "message": "Incorrect `api_key` or `access_token`."})
                return _Resp(200, {"status": "success", "data": [
                    {"tradingsymbol": "CUMMINSIND", "exchange": "NSE", "quantity": 6, "t1_quantity": 2, "collateral_quantity": 0, "average_price": 4198.5},
                    {"tradingsymbol": "SBIN-BE", "exchange": "BSE", "quantity": 0, "t1_quantity": 0, "collateral_quantity": 10, "average_price": 800},
                    {"tradingsymbol": "NIFTY26DECFUT", "exchange": "NFO", "quantity": 50, "average_price": 1},
                    {"tradingsymbol": "SOLD", "exchange": "NSE", "quantity": 0, "average_price": 5}]})
            if url.endswith("/v2/holdings"):
                if k["headers"]["access-token"] == "EMPTY":
                    return _Resp(500, {"errorCode": "DH-1111", "errorMessage": "No holdings available"})
                if k["headers"]["access-token"] != "DTOK":
                    return _Resp(401, {"errorCode": "DH-901", "errorMessage": "Client ID or user generated access token is invalid or expired."})
                return _Resp(200, [{"exchange": "ALL", "tradingSymbol": "HDFCBANK", "totalQty": 1000, "avgCostPrice": 780.5},
                                   {"exchange": "NSE_EQ", "tradingSymbol": "TCS", "totalQty": 0, "avgCostPrice": 3000}])
            return _Resp(404, {})

    monkeypatch.setattr(bs, "_http", lambda: H)
    assert bs.kite_login_url("KEY") == "https://kite.zerodha.com/connect/login?v=3&api_key=KEY"
    assert bs.kite_session("KEY", "SECRET", "req") == "ATOK"
    with pytest.raises(bs.BrokerError, match="checksum"):
        bs.kite_session("KEY", "WRONG", "req")
    Z = bs.kite_holdings("KEY", "ATOK")
    assert Z.symbol.tolist() == ["CUMMINSIND", "SBIN"] and Z.qty.tolist() == [8, 10] and Z.avg.iloc[0] == 4198.5   # T1 and pledged counted, F&O and zero rows dropped
    with pytest.raises(bs.BrokerError, match="expired"):
        bs.kite_holdings("KEY", "STALE")
    assert bs.dhan_login_url(bs.dhan_consent("1000", "APP", "SEC")).endswith("consentApp-login?consentAppId=CID-1")
    assert bs.dhan_session("tid", "APP", "SEC") == "DTOK"
    Dn = bs.dhan_holdings("DTOK")
    assert Dn.symbol.tolist() == ["HDFCBANK"] and Dn.qty.iloc[0] == 1000 and Dn.avg.iloc[0] == 780.5
    assert bs.dhan_holdings("EMPTY").empty
    with pytest.raises(bs.BrokerError, match="24 hours"):
        bs.dhan_holdings("BAD")
    urls = {u for _, u, _ in calls}
    assert all("order" not in u and "/funds" not in u and "/margins" not in u for u in urls)   # holdings, today's positions (read) and login only
    assert {u for m, u, _ in calls if m == "GET"} == {"https://api.kite.trade/portfolio/holdings", "https://api.kite.trade/portfolio/positions",
                                                           "https://api.dhan.co/v2/holdings", "https://api.dhan.co/v2/positions"}
    from utils import portfolio_import as pi
    C = pi.combine([Z, Dn]).set_index("symbol")
    assert set(C.index) == {"CUMMINSIND", "SBIN", "HDFCBANK"}                                # both brokers feed one portfolio
    assert bs.config({"kite": {"api_key": "a", "api_secret": "b"}, "dhan": {"client_id": "1"}}) == {"kite": {"api_key": "a", "api_secret": "b"}}
    assert bs.config({}) == {}
    want = {"dhan": {"client_id": "1000", "app_id": "KEY", "app_secret": "SEC"}}
    assert bs.config({"dhan": {"client_id": 1000, "api_key": " KEY ", "api_secret": "SEC"}}) == want      # Dhan's own names
    assert bs.config({"dhan": {"client_id": "1000", "app_id": "KEY", "app_secret": "SEC"}}) == want


def _fake_bars(n=320, drift=0.0015, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-11-13", periods=n)
    c = pd.Series(100 * np.cumprod(1 + drift + rng.normal(0, 0.01, n)), idx)
    return pd.DataFrame({"Open": c * 0.995, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 2e6}, index=idx)


def test_extended_rows_use_the_nightly_engine_without_saving(tmp_path, monkeypatch):
    import glob
    from utils import extended, fast_data_engine as fde
    stock = _fake_bars()
    multi = pd.concat({"NEWCO.NS": stock}, axis=1)                         # yfinance's [Ticker, Field] shape for a list input
    monkeypatch.setattr(fde, "safe_download", lambda tickers, **k: multi)
    monkeypatch.setattr(fde, "safe_history", lambda sym, **k: _fake_bars(drift=0.0003, seed=2))
    before = sorted(glob.glob("data/cache/market_master_*.parquet"))
    R = extended.rows_for(["newco"])
    assert sorted(glob.glob("data/cache/market_master_*.parquet")) == before          # the day's snapshot is never touched
    assert R.ticker.tolist() == ["NEWCO.NS"] and bool(R.extended.iloc[0])
    r = R.iloc[0]
    assert abs(r.currentPrice - stock.Close.iloc[-1]) < 1e-6 and r.fiftyDayAverage > 0 and r.twoHundredDayAverage > 0
    for c in ("comp_rs", "rs_3m", "dist_52w", "dna_signal", "trend_score", "return_1m"):
        assert c in R.columns and pd.notna(r[c]), c
    base = pd.DataFrame({"ticker": ["A.NS"], "currentPrice": [10.0], "bar_date": ["2026-11-13"]})
    W = extended.with_rows(base, ["NEWCO", "A.NS"])
    assert W.ticker.tolist() == ["A.NS", "NEWCO.NS"] and W.bar_date.tolist() == ["2026-11-13"] * 2
    monkeypatch.setattr(fde, "safe_download", lambda tickers, **k: pd.DataFrame())
    assert extended.rows_for(["NOPE"]).empty and len(extended.with_rows(base, ["NOPE"])) == 1


def test_tracked_extras_and_extended_list():
    from utils import extended
    import build_extended_universe as bx
    core = {"SBIN.NS", "TCS.NS"}
    book = [dict(ticker="SBIN.NS", status="active"), dict(ticker="NEWCO", status="active"), dict(ticker="OLDCO.NS", status="closed"),
            dict(ticker="WATCHME.NS", status="watching"), dict(ticker="bad symbol!", status="active"), dict(ticker="NEWCO.NS", status="watching")]
    import utils.extended as _e
    real = _e.eq_symbols
    _e.eq_symbols = lambda: {"NEWCO.NS": "New Co", "WATCHME.NS": "Watch Me", "SBIN.NS": "SBI", "TCS.NS": "TCS"}
    try:
        assert extended.tracked(core, book) == ["NEWCO.NS", "WATCHME.NS"]              # core, closed, invalid and duplicates dropped
        # a misspelt universe stock is not an extra, and a symbol that is not an NSE equity is never downloaded
        assert extended.tracked({"FEDERALBNK.NS"}, [dict(ticker="FEDERALBANK.NS", status="active"),
                                                    dict(ticker="GOLDBEES.NS", status="active")]) == []
    finally:
        _e.eq_symbols = real
    f = extended.add_tracked(pd.DataFrame({"ticker": ["SBIN.NS", "TCS.NS"], "name": ["S", "T"]}), ["NEWCO.NS", "SBIN.NS"])
    assert f.ticker.tolist() == ["SBIN.NS", "TCS.NS", "NEWCO.NS"] and f.sector_granular.iloc[-1] in ("Unknown", f.sector_granular.iloc[-1])
    A = pd.DataFrame([("BIG.NS", "mcap_cr", "2026-11-10", 5000.0), ("BIG.NS", "price_scr", "2026-11-10", 250.0),
                      ("SMALL.NS", "mcap_cr", "2026-11-10", 400.0), ("HELD.NS", "mcap_cr", "2026-11-10", 300.0),
                      ("BIG.NS", "sales", "2026-03-31", 900.0)], columns=["ticker", "field", "period", "value"])
    U = bx.assemble(A, {"BIG.NS": "Industrial  Products"}, {"BIG.NS": "Big Co Ltd"}, {"HELD.NS"}, pd.DataFrame())
    assert U.Ticker.tolist() == ["BIG.NS", "HELD.NS"]                                    # Rs 1,000 cr and above, plus what you hold
    assert U.iloc[0].to_dict() | {} == dict(Ticker="BIG.NS", Company_Name="Big Co Ltd", Sub_Industry="Industrial Products",
                                              mcap_cr=5000.0, price=250.0, as_of="2026-11-10")
    assert U.Sub_Industry.iloc[1] == "Unknown" and extended.norm(" tatacap ") == "TATACAP.NS"
    from utils.nifty1000_list import EXTENDED, SUB_INDUSTRY_MAP, TICKERS_1000
    assert not (set(EXTENDED) & set(TICKERS_1000))
    known_ext = [t for t in list(EXTENDED)[:20] if EXTENDED[t].get("industry") not in (None, "", "Unknown")]
    assert known_ext and all(t in SUB_INDUSTRY_MAP for t in known_ext)


def test_trade_journal_folds_events_into_round_trips():
    from utils import trade_journal as tj
    ev = lambda a, t, q, p, d, **k: {**tj.event(a, t, q, p, date=d, **k), "ts": d + "T10:00:00"}
    evs = [ev("BUY", "AAA.NS", 10, 100.0, "2026-01-05", notes="breakout", metrics={"stages_passed": 4, "technicals": "BUY NOW", "comp_rs": 12.0}),
           ev("ADD", "AAA.NS", 10, 120.0, "2026-01-20"),
           ev("REDUCE", "AAA.NS", 5, 130.0, "2026-02-01", estimated=True),
           ev("SELL", "AAA.NS", 0, 143.0, "2026-03-06", estimated=True, metrics={"status": "🔴 stop hit", "exit_rule_hit": True}),
           ev("BUY", "BBB.NS", 4, 50.0, "2026-02-10", metrics={"stages_passed": 2, "technicals": "WAIT", "comp_rs": -3.0}),
           ev("SELL", "BBB.NS", 4, 45.0, "2026-02-20"),
           ev("BUY", "AAA.NS", 3, 150.0, "2026-04-01"),                                       # bought again: a second trade
           ev("BUY", "CCC.NS", 1, 10.0, "2026-04-02"), ev("VOID", "CCC.NS", 0, None, "2026-04-03"),   # deleted by mistake: no trade
           ev("SELL", "ZZZ.NS", 5, 9.0, "2026-04-04")]                                        # a sale with no buy on record is ignored
    T = tj.trades(evs, {"AAA.NS": 165.0})
    assert list(T.status) == ["closed", "closed", "open"] and "CCC.NS" not in set(T.ticker) and "ZZZ.NS" not in set(T.ticker)
    a = T[(T.ticker == "AAA.NS") & (T.status == "closed")].iloc[0]
    assert a.entry_price == 110.0 and round(a.exit_price, 2) == 139.75 and round(a.return_pct, 2) == 27.05     # 5 @130 + 15 @143
    assert a.current_price == 165.0 and round(a.since_sell_pct, 2) == round((165.0 / 139.75 - 1) * 100, 2)
    b = T[(T.ticker == "BBB.NS") & (T.status == "closed")].iloc[0]
    assert np.isnan(b.since_sell_pct)
    # bare-symbol fallback: "BBB" in prices matches "BBB.NS" in journal
    T2 = tj.trades(evs, {"BBB": 36.0})
    b2 = T2[(T2.ticker == "BBB.NS") & (T2.status == "closed")].iloc[0]
    assert b2.current_price == 36.0 and round(b2.since_sell_pct, 1) == -20.0
    assert (a.days, a.adds, a.partial_exits, a.entry_note) == (60, 1, 1, "breakout") and a.exit_estimated
    assert a.entry_stages_passed == 4 and a.exit_status == "🔴 stop hit"                   # entry and exit readings side by side
    o = T[T.status == "open"].iloc[0]
    assert o.open_qty == 3 and round(o.return_pct, 1) == 10.0
    sp = tj.trades([ev("BUY", "DDD.NS", 10, 100.0, "2026-01-05"), ev("SPLIT", "DDD.NS", 2, None, "2026-02-01"),
                    ev("SELL", "DDD.NS", 0, 60.0, "2026-03-01")]).iloc[0]
    assert (sp.qty, sp.entry_price, round(sp.return_pct, 1)) == (20, 50.0, 20.0)           # a 1:1 bonus halves the cost per share
    S = tj.stats(T)
    assert (S["closed"], S["open"], S["win_rate"]) == (2, 1, 50.0) and round(S["avg_loss"], 1) == -10.0
    P = tj.patterns(T, "Technicals read at entry").set_index("group")
    assert P.loc["BUY NOW", "trades"] == 1 and P.loc["WAIT", "win_rate"] == 0
    assert set(tj.patterns(T, "RS vs Nifty at entry").group) == {"5 to 15", "below 0"}
    assert tj.patterns(T, "Your tag").group.tolist() == ["not recorded"]


def test_trade_journal_catches_up_with_the_book():
    from utils import trade_journal as tj
    book = [dict(ticker="FEDERALBANK.NS", status="active", quantity=50, entry_price=250.0, entry_date="2025-12-01", notes="old"),
            dict(ticker="TCS.NS", status="closed", quantity=5, entry_price=3500.0, exit_price=3900.0, exit_date="2026-05-02"),
            dict(ticker="SBIN.NS", status="watching")]
    res = lambda t: {"FEDERALBANK.NS": "FEDERALBNK.NS"}.get(t, t)
    first = tj.catch_up(book, [], resolve=res)                       # a holding older than the journal gets its opening buy
    assert [(e["action"], e["ticker"], e["qty"], e["price"], e["date"]) for e in first] == [("BUY", "FEDERALBNK.NS", 50.0, 250.0, "2025-12-01")]
    assert first[0]["source"] == "before the journal" and tj.catch_up(book, first, resolve=res) == []      # and only once
    assert tj.catch_up(book, [], resolve=res)[0]["id"] == first[0]["id"]                  # same id if written twice: stored once
    evs = first + [tj.event("BUY", "TCS.NS", 5, 3500.0, date="2026-03-01"), tj.event("BUY", "ITC.NS", 9, 400.0, date="2026-03-02")]
    more = {e["ticker"]: e for e in tj.catch_up(book, evs, resolve=res)}
    assert (more["TCS.NS"]["action"], more["TCS.NS"]["price"], more["TCS.NS"]["date"]) == ("SELL", 3900.0, "2026-05-02")   # closed on a classic tab
    assert more["ITC.NS"]["action"] == "VOID"                                             # deleted from the book
    T = tj.trades(evs + list(more.values()))
    assert T[T.ticker == "TCS.NS"].iloc[0].status == "closed" and "ITC.NS" not in set(T.ticker)


def test_trade_journal_captures_the_days_readings():
    from utils import trade_journal as tj
    df, _ = _snap()
    t = df.ticker.iloc[0]
    M = tj.capture([t, "NOTINIT.NS"], df, regime=dict(regime="BULL", breadth_regime="NEUTRAL", breadth=55.5))
    assert M["NOTINIT.NS"] == dict(regime_nifty="BULL", regime_breadth="NEUTRAL", breadth_pct=55.5)   # unknown stock: market regime only
    m = M[t]
    assert m["regime_nifty"] == "BULL" and 0 <= m["stages_passed"] <= 4 and "technicals" in m and "industry" in m
    import json
    json.dumps(M)                                                                          # must be storable as it is


class _MemStore:
    """Stands in for the GitHub-backed store in tests."""
    def __init__(self):
        self.rows = []

    def load(self):
        return [dict(r) for r in self.rows]

    def commit(self, d, reason, background=False):
        self.rows += [dict(r) for r in d.get("adds", [])]
        for i, f in (d.get("patches") or {}).items():
            for r in self.rows:
                if r["id"] == i:
                    r.update(f)
        self.rows = [r for r in self.rows if r["id"] not in (d.get("removes") or [])]
        return True


def _model_snap():
    port = [("AAA.NS", 100.0, 30), ("BBB.NS", 2500.0, 25), ("CCC.NS", 14000.0, 20), ("DDD.NS", 30000.0, 15), ("EEE.NS", 50.0, 10)]
    return dict(date="2026-11-13", regime="BULL", config=dict(max_positions=15, initial_capital=1000000),
                holdings={t: dict(entry_price=p, shares=10, entry_date="2026-11-13") for t, p, _ in port},
                portfolio=[dict(Ticker=t, Price=p, RS_Score=rs, Trail_Stop=round(p * 0.88, 2)) for t, p, rs in port])


def test_model_ticket_sizes_buys_and_sells_what_the_model_left():
    from utils import model_book as mb
    snap, meta = _model_snap(), dict(mb.DEFAULTS, capital=200000.0, cash=150000.0)
    book = [dict(ticker="OLD.NS", qty=40, avg=1000.0), dict(ticker="AAA.NS", qty=130, avg=95.0)]      # OLD left the model, AAA is held by both
    prices = {"OLD.NS": 1100.0, "AAA.NS": 100.0, "BBB.NS": 2500.0, "CCC.NS": 14000.0, "DDD.NS": 30000.0, "EEE.NS": 50.0}
    T = mb.ticket(snap, meta, book, prices, {"OLD.NS": "Trend Break (< MA50)"}, today="2026-11-14")
    S = T["summary"]
    assert S["equity"] == 150000 + 44000 + 13000 and round(S["slot"]) == 13800                     # 207,000 over 15 slots
    o = {(x["side"], x["ticker"]): x for x in T["orders"]}
    assert set(o) == {("SELL", "OLD.NS"), ("BUY", "BBB.NS"), ("BUY", "CCC.NS"), ("BUY", "EEE.NS")}  # AAA untouched: no resizing
    assert (o[("SELL", "OLD.NS")]["qty"], o[("SELL", "OLD.NS")]["limit"], o[("SELL", "OLD.NS")]["reason"]) == (40, 1089.0, "Trend Break (< MA50)")
    assert (o[("BUY", "BBB.NS")]["qty"], o[("BUY", "BBB.NS")]["limit"]) == (5, 2525.0)             # floor(13,800 / 2,525)
    assert o[("BUY", "CCC.NS")]["qty"] == 1 and o[("BUY", "EEE.NS")]["qty"] == 273                # one share a little over a slot is allowed
    assert [x["ticker"] for x in T["skipped"]] == ["DDD.NS"] and "more than" in T["skipped"][0]["why"]   # ₹30,300 a share: too big for a slot
    assert [x["ticker"] for x in T["orders"]][:2] == ["OLD.NS", "BBB.NS"]                          # sells first, then buys by RS
    assert o[("BUY", "BBB.NS")]["stop"] == 2200.0 and o[("BUY", "BBB.NS")]["id"] == "2026-11-13-BBB-BUY"
    # short of cash: later buys shrink, then stop
    tight = mb.ticket(snap, dict(meta, cash=5000.0), [dict(ticker="AAA.NS", qty=130, avg=95.0)], prices, today="2026-11-14")
    assert [(x["ticker"], x["qty"]) for x in tight["orders"]] == [("EEE.NS", 23)]                  # slot is ₹1,200 now; dearer names are skipped
    assert all(x["value"] <= 5000 for x in tight["orders"])
    assert "stale" in mb.ticket(snap, meta, book, prices, today="2026-11-25")["problem"]
    assert "Paused" in mb.ticket(snap, dict(meta, paused=True), book, prices, today="2026-11-14")["problem"]
    log = [dict(id="2026-11-13-BBB-BUY", status="SENT"), dict(id="2026-11-13-CCC-BUY", status="REJECTED")]
    assert [x["ticker"] for x in mb.pending(T["orders"], log)] == ["OLD.NS", "CCC.NS", "EEE.NS"]     # sent: not again; refused: offered again


def test_model_book_records_fills(monkeypatch):
    from utils import model_book as mb
    monkeypatch.setattr(mb, "BOOK", _MemStore())
    monkeypatch.setattr(mb, "LOG", _MemStore())
    mb.save_meta(capital=200000.0, cash=200000.0)
    buy = dict(id="d-AAA-BUY", ticker="AAA.NS", side="BUY", qty=100, limit=101.0, ref=100.0)
    assert mb.apply_fill(buy, 100, 100.5)["cash"] == 200000 - 10050
    mb.apply_fill(buy, 50, 103.5)
    meta, book = mb.load()
    assert (book[0]["qty"], book[0]["avg"], meta["cash"]) == (150, 101.5, 200000 - 10050 - 5175)
    r = mb.apply_fill(dict(id="d-AAA-SELL", ticker="AAA.NS", side="SELL", qty=999, limit=110.0), 999, 110.0)   # cannot sell more than is held
    assert r["filled"] == 150 and mb.load()[1] == [] and mb.load()[0]["cash"] == 200000 - 15225 + 16500
    mb.log_order(buy, "SENT", mode="manual")
    mb.log_order(buy, "FILLED", fill_price=100.5)
    assert [(x["id"], x["status"], x["fill_price"]) for x in mb.LOG.load()] == [("d-AAA-BUY", "FILLED", 100.5)]


def test_dhan_orders_are_guarded():
    from utils import dhan_orders as do
    from utils.broker_sync import BrokerError
    o = dict(id="2026-11-13-TCS-BUY", ticker="TCS.NS", side="BUY", qty=3, limit=3500.0)
    assert do.settings({}) == dict(enabled=False, client_id="", proxy="")
    with pytest.raises(BrokerError, match="switched off"):                                     # off unless the secret says otherwise
        do.place("tok", o, do.settings({"client_id": "1"}), {"TCS": "11536"})
    cfg = do.settings({"client_id": "1000", "orders_enabled": "true"})
    with pytest.raises(BrokerError, match="not found"):
        do.place("tok", o, cfg, {})
    b = do.body(o, "1000", "11536", amo=True)
    assert (b["productType"], b["orderType"], b["exchangeSegment"], b["validity"]) == ("CNC", "LIMIT", "NSE_EQ", "DAY")
    assert (b["securityId"], b["quantity"], b["price"], b["afterMarketOrder"], b["correlationId"]) == ("11536", 3, 3500.0, True, "20261113-TCS-B")
    chk = lambda order, log=(), held=None: do.check(order, held or {}, list(log), 15000.0, 200000.0, today="2026-11-14")
    assert chk(o) is None
    assert "per-order cap" in chk(dict(o, qty=5))
    assert chk(o, [dict(id=o["id"], status="SENT")]) == "already sent"                         # a double tap cannot double an order
    sent = [dict(id=f"x{i}", ts="2026-11-14T09:20:00", status="SENT", mode="dhan", side="BUY", qty=1, limit=14000.0) for i in range(14)]
    assert "over the cap" in chk(o, sent)                                                      # 196,000 already bought today
    sell = dict(id="s", ticker="TCS.NS", side="SELL", qty=3, limit=3500.0)
    assert "more shares" in chk(sell) and chk(sell, held={"TCS.NS": 3}) is None
    assert do.market_open(pd.Timestamp("2026-11-16 10:00", tz="Asia/Kolkata").to_pydatetime())
    assert not do.market_open(pd.Timestamp("2026-11-15 10:00", tz="Asia/Kolkata").to_pydatetime())   # a Sunday
    M = pd.DataFrame({"SEM_EXM_EXCH_ID": ["NSE", "BSE", "NSE"], "SEM_SEGMENT": ["E", "E", "D"], "SEM_SMST_SECURITY_ID": [11536, 532540, 99],
                      "SEM_TRADING_SYMBOL": ["TCS", "TCS", "TCS-Nov2026-FUT"], "SEM_SERIES": ["EQ", "A", ""]})
    assert do.parse_master(M) == {"TCS": "11536"}


def test_dhan_order_is_sent_once_and_ip_refusal_is_explained(monkeypatch):
    from utils import dhan_orders as do
    from utils.broker_sync import BrokerError
    calls = []

    class R:
        def __init__(self, code, data):
            self.status_code, self._d = code, data

        def json(self):
            return self._d

    class H:
        reply = R(200, {"orderId": "552", "orderStatus": "TRANSIT"})

        @classmethod
        def post(cls, url, **k):
            calls.append((url, k))
            return cls.reply

        @classmethod
        def get(cls, url, **k):
            return R(200, {"orderId": "552", "orderStatus": "TRADED", "filledQty": 3, "averageTradedPrice": 3498.2})

    monkeypatch.setattr(do, "_http", lambda: H)
    cfg = do.settings({"client_id": "1000", "orders_enabled": True, "order_proxy": "http://p:1"})
    o = dict(id="2026-11-13-TCS-BUY", ticker="TCS.NS", side="BUY", qty=3, limit=3500.0)
    r = do.place("tok", o, cfg, {"TCS": "11536"}, now=pd.Timestamp("2026-11-15 20:00", tz="Asia/Kolkata").to_pydatetime())
    assert r == dict(order_id="552", status="TRANSIT")
    url, k = calls[0]
    assert url.endswith("/v2/orders") and k["headers"]["access-token"] == "tok" and k["proxies"]["https"] == "http://p:1"
    assert k["json"]["afterMarketOrder"] is True                                               # sent on a Sunday evening: for the next open
    assert do.status("tok", "552", cfg) == dict(status="TRADED", filled=3.0, price=3498.2, message="")
    class IP:
        status_code, text = 200, "203.0.113.7\n"
    seen = {}
    monkeypatch.setattr(H, "get", classmethod(lambda cls, url, **k: seen.update(url=url, **k) or IP))
    assert do.sending_ip(cfg) == "203.0.113.7" and seen["proxies"]["https"] == "http://p:1" and "headers" not in seen   # nothing of yours is sent
    H.reply = R(400, {"errorCode": "DH-905", "errorMessage": "Invalid IP"})
    with pytest.raises(BrokerError, match="registered IP"):
        do.place("tok", o, cfg, {"TCS": "11536"})


def test_model_orders_reach_the_daily_message(monkeypatch):
    from utils import model_book as mb
    monkeypatch.setattr(mb, "BOOK", _MemStore())
    monkeypatch.setattr(mb, "LOG", _MemStore())
    monkeypatch.setattr(mb, "snapshot", lambda root=".": dict(_model_snap(), date=pd.Timestamp.today().strftime("%Y-%m-%d")))
    monkeypatch.setattr(mb, "exit_reasons", lambda root=".": {})
    prices = {"AAA.NS": 100.0, "BBB.NS": 2500.0, "CCC.NS": 14000.0, "DDD.NS": 30000.0, "EEE.NS": 50.0}
    assert mb.telegram_line(prices) == ""                                                # no model book yet: say nothing
    mb.save_meta(capital=200000.0, cash=200000.0)
    msg = mb.telegram_line(prices)
    assert "Model orders (4)" in msg and "AAA 132@101" in msg and "Sell:" not in msg and "DDD" not in msg


def test_zerodha_sync_includes_todays_buys_and_full_sales(monkeypatch):
    """Shapes taken from a live account: holdings net out today's sales but not today's buys (those sit in positions)."""
    from utils import broker_sync as bs, portfolio_import as pi, positions as pos
    H = lambda sym, q, avg, used=0, t1=0, exch="NSE": dict(tradingsymbol=sym, exchange=exch, quantity=q, t1_quantity=t1,
                                                           collateral_quantity=0, used_quantity=used, average_price=avg)
    P = lambda sym, b=0, bp=0, s=0, sp=0, product="CNC": dict(tradingsymbol=sym, exchange="NSE", product=product, day_buy_quantity=b,
                                                              day_buy_price=bp, day_sell_quantity=s, day_sell_price=sp)
    hold = [H("KIRLPNU", 36, 550.225, exch="BSE"), H("NORTHARC", 99, 296.8018, used=40), H("SWARAJENG", 0, 3446.55, used=2, exch="BSE"),
            H("MAHSEAMLES", 0, 577.37, t1=52), H("SAREGAMA", 128, 485.42)]
    day = [P("KIRLPNU", b=15, bp=644.2433), P("SWARAJENG", s=2, sp=3490.3), P("BHARTIARTL", b=13, bp=2159.2), P("NORTHARC", s=40, sp=275.68),
           P("UNIONBANK", b=58, bp=204.72), P("RELIANCE", b=10, bp=1400.0, s=10, sp=1410.0), P("INFY", b=5, bp=1500.0, product="MIS")]
    R = bs._rows(bs.kite_merge(hold, day)).set_index("symbol")
    assert R.qty.to_dict() == {"KIRLPNU": 51, "NORTHARC": 99, "SWARAJENG": 0, "MAHSEAMLES": 52, "SAREGAMA": 128, "BHARTIARTL": 13, "UNIONBANK": 58}
    assert round(R.avg["KIRLPNU"], 2) == round((36 * 550.225 + 15 * 644.2433) / 51, 2) and R.avg["BHARTIARTL"] == 2159.2
    assert R.sell_px["SWARAJENG"] == 3490.3 and "RELIANCE" not in R.index and "INFY" not in R.index   # bought and sold today, intraday: nothing held
    known = {s + ".NS" for s in R.index}
    book = [dict(ticker="KIRLPNU.NS", status="active", quantity=36, entry_price=550.23), dict(ticker="NORTHARC.NS", status="active", quantity=139, entry_price=296.8),
            dict(ticker="SWARAJENG.NS", status="active", quantity=2, entry_price=3446.55), dict(ticker="SAREGAMA.NS", status="active", quantity=128, entry_price=485.42),
            dict(ticker="MAHSEAMLES.NS", status="active", quantity=52, entry_price=577.37), dict(ticker="HDFCBANK.NS", status="active", quantity=5, entry_price=900.0)]
    plan = pi.reconcile_sources({"Zerodha": R.reset_index()}, book, known)
    assert sorted(a["ticker"] for a in plan["add"]) == ["BHARTIARTL.NS", "UNIONBANK.NS"]
    assert sorted((u["ticker"], u["old_qty"], u["qty"]) for u in plan["update"]) == [("KIRLPNU.NS", 36, 51), ("NORTHARC.NS", 139, 99)]
    assert [(c["ticker"], c["auto"], c["sell_px"]) for c in plan["close"]] == [("SWARAJENG.NS", True, 3490.3)]   # sold out today, though never linked
    assert plan["unknown"] == [] and "HDFCBANK.NS" not in [c["ticker"] for c in plan["close"]]                 # held elsewhere: untouched
    for f in ("add_position", "update_position", "close_position"):
        monkeypatch.setattr(pos, f, lambda *a, **k: None)
    ev = {(e[0], e[1]): e[2:] for e in pi.apply(plan, {}, close=False)["events"]}
    assert ev[("SELL", "SWARAJENG.NS")] == (2, 3490.3, False) and ev[("REDUCE", "NORTHARC.NS")] == (40, 275.68, False)   # real fills, not estimates
    assert ev[("ADD", "KIRLPNU.NS")] == (15, 644.24, False) and ev[("BUY", "UNIONBANK.NS")] == (58, 204.72, False)


def test_close_panel_file_matches_reading_every_snapshot(tmp_path, monkeypatch):
    from utils import book_logic as bl
    import glob as _g
    files = sorted(_g.glob("data/cache/market_master_*.parquet"))[-4:]
    if len(files) < 4:
        pytest.skip("needs stored snapshots")
    monkeypatch.setattr(bl.glob, "glob", lambda pat: files[:3] if "market_master" in pat else _g.glob(pat))
    f = str(tmp_path / "panel.parquet")
    assert bl.build_close_panel(f) == 3
    monkeypatch.setattr(bl, "PANEL_FILE", f)
    monkeypatch.setattr(bl.glob, "glob", lambda pat: files if "market_master" in pat else _g.glob(pat))   # a newer snapshot than the file
    bl._panel.cache_clear()
    P = bl._panel(-1)
    monkeypatch.setattr(bl, "PANEL_FILE", str(tmp_path / "missing.parquet"))
    bl._panel.cache_clear()
    Q = bl._panel(-2)
    bl._panel.cache_clear()
    assert len(P) == len(Q) == 4 and list(P.index) == list(Q.index)          # the newest snapshot is added on top of the file
    j = P.columns.intersection(Q.columns)
    assert len(j) > 500 and np.allclose(P[j].values, Q[j].values, rtol=1e-5, equal_nan=True)


def test_stock_report_fills_from_my_book_and_updates_the_holding(tmp_path):
    from streamlit.testing.v1 import AppTest
    app = tmp_path / "tx_app.py"
    app.write_text('''
import numpy as np, pandas as pd, streamlit as st
from utils import positions as pos, technicals_view as tv
df = pd.DataFrame({"ticker": ["SAREGAMA.NS", "TCS.NS"]})
P = [dict(id="1", ticker="SAREGAMA.NS", status="active", entry_price=485.42, quantity=128, stop_loss=430.0, entry_date="2026-06-02")]
pos.get_all_positions = lambda status=None: [dict(p) for p in P]
calls = st.session_state.setdefault("calls", [])
pos.update_position = lambda t, **k: calls.append((t, k))
idx = pd.bdate_range(end="2026-11-17", periods=500)
c = pd.Series(np.linspace(400, 680, 500), index=idx)
tv._history = lambda t: pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e6}, index=idx)
tv._trade_plan_card = lambda *a, **k: None
tv._visual_report = lambda *a, **k: None
tv._deep_dive(df)
''')
    at = AppTest.from_file(str(app), default_timeout=120).run()
    at.selectbox(key="tx_pick").select("SAREGAMA.NS").run()
    assert not at.exception and not at.warning
    assert (at.toggle(key="tx_held").value, at.number_input(key="tx_hp").value, str(at.date_input(key="tx_hd").value)) == (True, 485.42, "2026-06-02")
    at.button(key="tx_run").click().run()
    at.button(key="tx_update").click().run()
    (t, f), = at.session_state["calls"]
    assert t == "SAREGAMA.NS" and set(f) == {"stop_loss"} and 430 < f["stop_loss"] < 680       # only the stop is raised; buy details matched
    at.selectbox(key="tx_pick").select("TCS.NS").run()                                       # not held: the fields are cleared
    assert (at.toggle(key="tx_held").value, at.number_input(key="tx_hp").value) == (False, 0.0)


def test_engine_gate_runs_once_in_the_evening_window():
    import importlib.util
    from datetime import datetime
    spec = importlib.util.spec_from_file_location("engine_gate", "scripts/engine_gate.py")
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    at = lambda s: datetime.fromisoformat(s).replace(tzinfo=g.IST)
    sch = "schedule"
    assert g.decide(at("2026-11-19 10:30"), sch, {})[0]                                   # market hours: would be intraday prices
    assert g.decide(at("2026-11-19 16:05"), sch, {})[0]                                   # before NSE publishes: wait
    assert not g.decide(at("2026-11-19 19:05"), sch, {})[0]                               # NSE files out: run
    assert g.decide(at("2026-11-21 18:00"), sch, {})[0]                                   # Saturday afternoon: weekend
    done = {"date": "2026-11-19", "bar_date": "2026-11-19", "tries": 1}
    assert g.decide(at("2026-11-19 19:00"), sch, done)[0]                                  # captured: later firings skip
    stale = {"date": "2026-11-19", "bar_date": "2026-11-18", "tries": 1}
    assert not g.decide(at("2026-11-19 19:00"), sch, stale)[0]                             # one more try
    assert g.decide(at("2026-11-19 21:00"), sch, {**stale, "tries": 2})[0]                 # then stop (holiday)
    assert not g.decide(at("2026-11-19 19:00"), sch, {"date": "2026-11-19"})[0]            # old-style mark from a late run: still runs
    assert not g.decide(at("2026-11-19 11:00"), "workflow_dispatch", done)[0]              # manual run always goes

    # Overnight / pre-market catch-up (00:00-08:59 IST Mon-Sat): recovers delayed runs on NSE bhavcopy
    assert not g.decide(at("2026-11-20 00:19"), sch, {})[0]                                # Nov 19 missed -> catch up
    assert g.decide(at("2026-11-20 00:19"), sch, done)[0]                                  # Nov 19 already captured -> skip
    assert not g.decide(at("2026-11-20 08:45"), sch, {"date": "2026-11-18", "bar_date": "2026-11-18"})[0]
    assert g.decide(at("2026-11-20 09:05"), sch, {})[0]                                    # 09:00 IST -> market open, skip
    assert not g.decide(at("2026-11-21 03:30"), sch, {})[0]                                # Sat pre-market catches Friday
    assert g.decide(at("2026-11-21 03:30"), sch, {"date": "2026-11-20", "bar_date": "2026-11-20"})[0]
    assert g.decide(at("2026-11-22 03:30"), sch, {})[0]                                    # Sunday always skipped
    hol = {"date": "2026-11-19", "target": "2026-11-19", "bar_date": "2026-11-18", "tries": 2}
    assert g.decide(at("2026-11-20 02:30"), sch, hol)[0]                                   # same Nov 19 target, max tries hit
    assert not g.decide(at("2026-11-20 19:05"), sch, hol)[0]                               # new Nov 20 evening target runs
    assert g.target_session(at("2026-11-23 04:00")) == "2026-11-20"                        # Mon pre-market targets Fri


def test_audit_fixes_split_direction_scores_and_order_ids():
    from utils import book_logic as bl, scoring, dhan_orders as do
    bl._panel.cache_clear()
    P = bl._panel(-7)
    s = P["CONCORDBIO.NS"].dropna()                                    # 1:2 split on 4 Nov 2026 (factor 0.5)
    before, after = s[s.index < "2026-11-04"].iloc[-1], s[s.index >= "2026-11-04"].iloc[0]
    assert 0.7 < after / before < 1.4                                   # no fake halving / doubling across the split
    assert s.max() < 2 * s.iloc[-1]                                     # no phantom peak that fires the exit rule
    assert scoring.normalize(float("nan"), 0, 10) == 5 and scoring.normalize(float("inf"), 0, 10) == 5
    for oid in ("2026-11-13-EIMCOELECO-SELL", "2026-11-13-M&M-BUY", "2026-11-13-BAJAJ-AUTO-BUY"):
        c = do.correlation_id(oid)
        assert len(c) <= 25 and all(ch.isalnum() or ch == "-" for ch in c), c
    assert do.correlation_id("2026-11-13-EIMCOELECO-SELL") != do.correlation_id("2026-11-13-EIMCOELECO-BUY")
    log = [dict(id="x", status="REJECTED"), dict(id="x", status="SENDING")]
    assert do.check(dict(id="x", ticker="T.NS", side="BUY", qty=1, limit=10.0), {}, log, 1e6, 1e6) == "already sent"
    assert "registered IP" in do._error({"errorMessage": "Invalid IP"}, 400) and "registered IP" not in do._error({"errorMessage": "Invalid scrip"}, 400)


def test_github_read_over_1mb_is_never_treated_as_empty(monkeypatch):
    from utils import repo_store as rs
    import json as _j

    class R:
        def __init__(self, code, body=None, text=""):
            self.status_code, self._b, self.text = code, body, text
        def json(self): return self._b
        def raise_for_status(self):
            if self.status_code >= 400: raise RuntimeError(self.status_code)

    calls = []
    def get(url, headers=None, params=None, timeout=None):
        calls.append(headers.get("Accept", ""))
        if "raw" in headers.get("Accept", ""):
            return R(200, text=_j.dumps([{"id": "a"}, {"id": "b"}]))
        return R(200, {"content": "", "encoding": "none", "size": 1_500_000, "sha": "abc"})
    monkeypatch.setattr(rs.requests, "get", get)
    monkeypatch.setattr(rs, "is_configured", lambda: True)
    monkeypatch.setattr(rs, "get_repo", lambda: "o/r")
    monkeypatch.setattr(rs, "_headers", lambda: {"Authorization": "token x"})
    data, sha, ok = rs.read_json("big.json", use_cache=False, branch="alert-state")
    assert ok and sha == "abc" and [d["id"] for d in data] == ["a", "b"] and any("raw" in a for a in calls)


def test_wave_a_sync_tickers_ath_and_db(tmp_path):
    from utils import broker_sync as bs, ath
    from utils.positions import resolve_ticker
    H = lambda s, t, av, a: dict(tradingSymbol=s, exchange="NSE", totalQty=t, availableQty=av, avgCostPrice=a)
    P = lambda s, b=0, bv=0, sl=0, sv=0: dict(tradingSymbol=s, productType="CNC", dayBuyQty=b, dayBuyValue=bv, daySellQty=sl, daySellValue=sv)
    R = bs._rows(bs.dhan_merge([H("TCS", 10, 10, 3000.0), H("INFY", 8, 3, 1500.0)],
                               [P("SBIN", b=20, bv=16000), P("INFY", sl=5, sv=7750), P("TCS", b=2, bv=6200)])).set_index("symbol")
    assert R.qty.to_dict() == {"TCS": 12, "INFY": 3, "SBIN": 20} and R.sell_px["INFY"] == 1550   # today's buy kept, sale taken off
    known = {"ITC.NS", "FEDERALBNK.NS", "MANKIND.NS", "BEL.NS"}
    assert resolve_ticker("FEDERALBANK.NS", known) == "FEDERALBNK.NS"                            # a misspelling is still fixed
    assert resolve_ticker("ITDC.NS", known) is None and resolve_ticker("MBEL.NS", known) is None  # a real other company is not
    idx = pd.bdate_range(end="2026-11-17", periods=260)
    c = pd.Series(np.linspace(230, 262, 260), index=idx)
    row = dict(ticker="BUILDPRO.NS", base_max=1347.8, base_asof=pd.Timestamp("2026-09-30"), ath_close=1347.8,
               ath_date=pd.Timestamp("2026-08-05"), history_start=pd.Timestamp("2026-01-09"), sessions=181, basis_close=np.nan)
    out, new = ath.ath_breakout(pd.DataFrame({"Close": c, "High": c, "Low": c, "Volume": 1e6}, index=idx), row)
    assert -10 < out["dist_ath"] < 0 and round(new["base_max"], 1) == 269.6                       # 1:5 split applied once
    import trading_db
    d = tmp_path
    pd.DataFrame({"record_date": ["2026-11-01", "2026-11-01", "2026-11-02"], "sub_industry": ["Banks", "Banks", "Banks"],
                  "rs_momentum": [1, 2, 3], "top_components": ["a", "b", "c"], "score_0_100": [50, 60, 70],
                  "members": [5, 5, 5], "breadth_pct": [40, 41, 42]}).to_csv(d / "sub_industry_rotation.csv", index=False)
    db = trading_db.TradingDatabase(str(d)); db.close()
    out = pd.read_csv(d / "sub_industry_rotation.csv")
    assert len(out) == 2 and out.rs_momentum.tolist() == [2, 3]                                   # duplicate key: kept, not wiped


def test_wave_a_logs_reentry_health_and_weekly(monkeypatch, tmp_path):
    import importlib.util, sys
    from utils import funnel_log
    old = dict(first_seen=pd.Timestamp("2026-10-01"), ticker="AAA.NS", name="A", kind="PASS", missed="", industry="", ind_group="",
               signal_price=100.0, biz_score=60, technicals="", risk_pct=5.0, last_seen=pd.Timestamp("2026-10-05"), active=False)
    recent = {**old, "first_seen": pd.Timestamp("2026-11-10"), "last_seen": pd.Timestamp("2026-11-12"), "signal_price": 130.0}
    log = pd.DataFrame([recent, old])                                                            # newest first, as saved
    monkeypatch.setattr(funnel_log, "load", lambda: log.copy())
    pick = pd.DataFrame([dict(ticker="AAA.NS", name="A", industry="", ind_group="", price=131.0, biz_score=60, technicals="",
                              risk_pct=5.0, missed="")])
    monkeypatch.setattr(funnel_log.funnel, "run", lambda T: {"picks": pick, "near": pick.iloc[0:0]})
    monkeypatch.setattr(funnel_log.funnel, "table", lambda *a, **k: None)
    out, new = funnel_log.update(pd.DataFrame(), pd.Timestamp("2026-11-13"), board=pd.DataFrame(), val=pd.DataFrame(), save=False)
    o = out.set_index("first_seen")
    assert new.empty and o.loc["2026-11-10", "active"] and not o.loc["2026-10-01", "active"]      # the recent run continues
    spec = importlib.util.spec_from_file_location("health_check", "scripts/health_check.py")
    h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
    f, w = h.check("2026_11_18")
    assert any("17 Nov" in x for x in w + f)                                                     # file 18 Nov holds 17 Nov's prices
    import weekly_summary as ws
    assert "days)" in ws.build_email_summary(ws.load_data())                                     # the Saturday email builds


def test_one_evening_brief_orders_and_splits(tmp_path, monkeypatch):
    import sys as _sys
    from utils import telegram_notifier as tn
    q = str(tmp_path / "batch.jsonl")
    monkeypatch.setenv("TELEGRAM_BATCH", q)
    for src, text in (("rs_alert_daemon", "📈 RS ALERT\nA crossed"), ("trading_engine", "🟢 SCANNER BUY\nX"),
                      ("run_daily_signals", "<b>📋 Daily Brief</b>\nmarket ok"), ("dna3_current_portfolio", "BUY TCS")):
        monkeypatch.setattr(_sys, "argv", [f"/repo/{src}.py"])
        assert tn.send_telegram_message(text) == (True, "queued for the daily brief")
    sent = []
    monkeypatch.setattr(tn, "_send_now", lambda m: sent.append(m) or (True, "ok"))
    monkeypatch.delenv("TELEGRAM_BATCH")
    ok, info = tn.send_batch(q)
    assert ok and len(sent) == 1
    body = sent[0]
    order = [body.index(k) for k in ("Daily Brief", "BUY TCS", "RS ALERT", "SCANNER BUY")]
    assert order == sorted(order)                                     # brief first, scanner buys last
    sent.clear()
    big = "\n".join(f"line {i} " + "x" * 80 for i in range(120))      # ~10,000 characters
    open(q, "w").write(__import__("json").dumps({"src": "alert_daemon", "text": big}) + "\n")
    tn.send_batch(q)
    assert len(sent) >= 3 and all(len(c) <= tn.TG_LIMIT for c in sent)


def test_stock_picker_and_alert_tracking():
    """Mistyped / unlisted alert symbols are caught; alert stocks outside the universe are priced nightly."""
    import pandas as pd
    from utils import stock_picker as sp, extended as ex
    df = pd.DataFrame(dict(ticker=["SANSERA.NS", "FEDERALBNK.NS"], name=["Sansera Engineering", "The Federal Bank"]))
    nm = sp.names(df)
    if "INVPRECQ.NS" in nm:                                   # needs EQUITY_L.csv
        assert sp.suggest("INVPRVECQ.NS", df)[0] == "INVPRECQ.NS"
        assert "SGIL.NS" in ex.tracked(set(df.ticker), [dict(ticker="SGIL.NS", status="watching")])
    assert sp.suggest("FEDERALBANK.NS", df)[0] == "FEDERALBNK.NS"
    assert sp.matches("federal", "FEDERALBNK.NS", "The Federal Bank") and not sp.matches("sbi", "FEDERALBNK.NS", "The Federal Bank")
    tr = ex.tracked(set(df.ticker), [dict(ticker="500325.BO", status="watching"), dict(ticker="MAGNA ELECTRO", status="watching")])
    assert "500325.BO" in tr and not any("MAGNA" in t for t in tr)


def test_nse_corporate_actions_and_flags():
    """NSE purpose text -> price factor; official factors override detected ones; surveillance / events flags."""
    import numpy as np
    import pandas as pd
    from utils.nse_data import action_factor
    from utils.corp_actions import reconcile
    assert action_factor("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share") == ("split", 0.2)
    assert action_factor("Bonus 1:1") == ("bonus", 0.5) and action_factor("Bonus 3:2")[1] == 0.4
    assert action_factor("Consolidation Of Shares From Rs 1/- Per Share To Rs 10/- Per Share") == ("consolidation", 10.0)
    k, f = action_factor("Interim Dividend - Rs 5 Per Share")
    assert k == "dividend" and np.isnan(f)
    tab = pd.DataFrame(dict(ticker=["A.NS", "B.NS"], date=["2026-03-13", "2026-04-02"], factor=[0.48, 1.4], prev_snapshot=["x", "x"]))
    off = pd.DataFrame(dict(ticker=["A.NS", "D.NS", "E.NS"], date=pd.to_datetime(["2026-03-12", "2026-06-01", "2027-01-01"]),
                            factor=[0.5, 0.2, 0.5]))
    out = reconcile(tab, pd.Timestamp("2026-02-24"), pd.Timestamp("2026-11-20"), off).set_index("ticker")
    assert out.at["A.NS", "factor"] == 0.5 and out.at["A.NS", "source"] == "nse"
    assert out.at["B.NS", "source"] == "detected" and "D.NS" in out.index and "E.NS" not in out.index


def test_nse_price_store_adjusts_and_serves(tmp_path, monkeypatch):
    """NSE day files -> store -> split-adjusted bars via PREV_CLOSE; yf_safe serves them without Yahoo."""
    import pandas as pd
    import yfinance as yf
    from utils import nse_prices as npx, yf_safe as ys
    monkeypatch.chdir(tmp_path)
    npx._load.cache_clear()
    H = ("SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, "
         "TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n")
    rows = {"18-Nov-2026": [("ABC", 990, 1000, 1000)], "19-Nov-2026": [("ABC", 1000, 1010, 1000)], "20-Nov-2026": [("ABC", 202, 205, 5000)]}
    for d, rr in rows.items():
        txt = H + "".join(f"{s}, EQ, {d}, {pc}, {c}, {c}, {c}, {c}, {c}, {c}, {v}, 1, 1, {v // 2}, 50.00\n" for s, pc, c, v in rr)
        npx.write_day("stocks", pd.Timestamp(d), npx.parse_stocks(txt.encode()))
    h = npx.history(["ABC.NS"])["ABC.NS"]
    assert h.Close.round(2).tolist() == [200.0, 202.0, 205.0] and h["Stock Splits"].tolist() == [0.0, 0.0, 5.0]
    assert h.Volume.tolist() == [5000, 5000, 5000]
    monkeypatch.setattr(npx, "is_current", lambda now=None: True)
    monkeypatch.setattr(yf, "download", lambda *a, **k: (_ for _ in ()).throw(AssertionError("Yahoo must not be called")))
    d = ys.safe_download(["ABC.NS"], start="2026-11-01", group_by="ticker", auto_adjust=True)
    assert d["ABC.NS"]["Close"].iloc[-1] == 205.0
    monkeypatch.setenv("PRICE_SOURCE", "yahoo")                    # the rollback switch
    monkeypatch.setattr(yf, "download", lambda *a, **k: pd.DataFrame())
    assert ys.safe_download(["ABC.NS"], start="2026-11-01", retries=1, backoff=0) is not None
    npx._load.cache_clear()


def test_fundamentals_without_yahoo_units():
    """Screener-built ratios use Yahoo's units: fractions for ROE / margins, percent for debt / equity."""
    import pandas as pd
    from utils.fundamentals_build import screener_ratios
    idx = pd.to_datetime(["2024-03-31", "2025-03-31", "2026-03-31"])
    A = {"X.NS": pd.DataFrame(dict(np=[80, 90, 100.0], eq_cap=[10] * 3, reserves=[390, 440, 490.0], borrowings=[100, 100, 150.0],
                                   total_liab=[900, 1000, 1100.0], cfo=[90, 95, 120.0], sales=[800, 900, 1000.0], dep=[20, 25, 30.0]),
                              index=idx)}
    qi = pd.to_datetime(["2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30"])
    Q = {"X.NS": pd.DataFrame(dict(sales=[240, 250, 260, 270, 300.0], np=[24, 25, 26, 27, 30.0], op=[40, 42, 44, 46, 50.0]), index=qi)}
    r = screener_ratios("X.NS", A, Q, mcap_cr=2000.0)
    assert abs(r["roe"] - 100 / 475) < 1e-9 and abs(r["debtToEquity"] - 30.0) < 1e-9 and abs(r["pb"] - 4.0) < 1e-9
    assert abs(r["profitMargins"] - 108 / 1080) < 1e-9 and abs(r["revenueGrowth"] - 0.25) < 1e-9
    assert abs(r["operatingMargins"] - (182 / 1080 - 0.03)) < 1e-9 and abs(r["earningsQuality"] - 1.2) < 1e-9


def test_yahoo_only_fills_gaps(monkeypatch):
    """Yahoo is the last resort: it fills NaN cells only, never overwrites NSE / Screener values."""
    import numpy as np
    import pandas as pd
    import yfinance as yf
    from utils.fundamentals_build import yahoo_fill

    class T:
        def __init__(self, t):
            self.info = {"grossMargins": 0.41, "forwardPE": 18.5, "trailingPE": 99.0} if t == "A.NS" else {}
    monkeypatch.setattr(yf, "Ticker", T)
    df = pd.DataFrame(dict(ticker=["A.NS", "B.NS"], pe=[20.0, np.nan], grossMargins=[np.nan] * 2, forwardPE=[np.nan] * 2,
                           fund_source=["nse+screener", "screener"]))
    out = yahoo_fill(df, fields=["pe", "grossMargins", "forwardPE"], sleep=0, log=lambda *a: None)
    assert out.loc[0, "pe"] == 20.0 and out.loc[0, "grossMargins"] == 0.41 and out.loc[0, "fund_source"] == "nse+screener+yahoo"
    assert np.isnan(out.loc[1, "pe"]) and out.loc[1, "fund_source"] == "screener"


def test_nse_split_without_prev_close_adjustment():
    """NSE sometimes leaves PREV_CLOSE unadjusted on a split (CUPID 9 Mar 2026): the opening gap must still find 1:5."""
    import pandas as pd
    from utils import nse_prices as npx
    g = pd.DataFrame({"date": pd.to_datetime(["2026-03-05", "2026-03-06", "2026-03-09", "2026-03-10"]),
                      "open": [380.0, 412.85, 82.0, 92.0], "close": [405.5, 402.2, 91.6, 92.85],
                      "prev_close": [379.15, 405.5, 402.2, 91.6]})
    g["high"], g["low"], g["volume"] = g[["open", "close"]].max(axis=1), g[["open", "close"]].min(axis=1), 1000.0
    f = npx.factors(g)
    assert abs(f[2] - 0.2) < 1e-9 and (f[[0, 1, 3]] == 1).all()
    # an official record wins over the guess
    f = npx.factors(g, [(pd.Timestamp("2026-03-09"), 0.25, "split")])
    assert abs(f[2] - 0.25) < 1e-9
    a = npx.adjust(g)
    assert abs(a["Close"].iloc[1] - 80.44) < 0.01 and a["Stock Splits"].iloc[2] == 5.0


def test_nse_renamed_symbol_served_from_new_name(tmp_path, monkeypatch):
    """A universe still listing ICICIPRULI must get ICICILIFE's prices after the rename, not a frozen series."""
    import pandas as pd
    from utils import nse_prices as npx
    sc = tmp_path / "symbol_changes.csv"
    pd.DataFrame({"company": ["x"], "old": ["OLDX"], "new": ["NEWX"], "date": ["2026-10-23"]}).to_csv(sc, index=False)
    monkeypatch.setattr(npx, "SYMCHG", str(sc))
    d = pd.to_datetime(["2026-10-21", "2026-10-22", "2026-10-23", "2026-10-26"])
    rows = pd.DataFrame({"date": list(d[:2]) + list(d[2:]), "symbol": ["OLDX", "OLDX", "NEWX", "NEWX"], "series": "EQ",
                         "open": [100.0, 101, 102, 103], "high": [101.0, 102, 103, 104], "low": [99.0, 100, 101, 102],
                         "close": [100.5, 101.5, 102.5, 103.5], "prev_close": [100.0, 100.5, 101.5, 102.5], "volume": 1000.0})
    monkeypatch.setattr(npx, "_rows_for", lambda syms: rows[rows.symbol.isin(syms)].copy())
    monkeypatch.setattr(npx, "_actions", lambda: {})
    h = npx.history(["OLDX.NS"])["OLDX.NS"]
    assert len(h) == 4 and h["Close"].iloc[-1] == 103.5
    # a demerger-sized gap (0.357) is not snapped to a 1:3 split
    g = pd.DataFrame({"date": pd.to_datetime(["2026-09-04", "2026-09-07"]), "open": [709.0, 260.0], "high": [730.0, 275.0],
                      "low": [705.0, 255.0], "close": [728.25, 272.2], "prev_close": [707.45, 728.25], "volume": 1.0})
    assert (npx.factors(g) == 1).all()


def test_nse_same_day_split_and_bonus_multiply():
    """DELPHIFX 13 Feb 2026: a 1:5 split and a 2:1 bonus on one day = 1/15; GOLDIAM's bonus is judged by the opening gap."""
    import pandas as pd
    from utils import nse_prices as npx
    g = pd.DataFrame({"date": pd.to_datetime(["2026-02-12", "2026-02-13"]), "open": [100.0, 6.97], "high": [101.0, 7.5],
                      "low": [99.0, 6.9], "close": [100.0, 7.32], "prev_close": [99.0, 100.0], "volume": 1.0})
    acts = [(pd.Timestamp("2026-02-13"), 1 / 3, "bonus"), (pd.Timestamp("2026-02-13"), 0.2, "split")]
    assert abs(npx.factors(g, acts)[1] - 1 / 15) < 1e-9
    g2 = pd.DataFrame({"date": pd.to_datetime(["2026-07-09", "2026-07-10"]), "open": [426.0, 321.5], "high": [430.0, 380.0],
                       "low": [420.0, 320.0], "close": [420.5, 378.0], "prev_close": [425.05, 420.5], "volume": 1.0})
    assert abs(npx.factors(g2, [(pd.Timestamp("2026-07-10"), 0.75, "bonus")])[1] - 0.75) < 1e-9


def test_nse_rights_issue_theoretical_price():
    """GANGAFORGE 2 Jul 2026, Rights 3:2 at Re 1 face + Re 0.63 premium: factor (2 x 2.48 + 3 x 1.63) / 5 / 2.48 = 0.794."""
    import pandas as pd
    from utils import nse_prices as npx
    g = pd.DataFrame({"date": pd.to_datetime(["2026-07-01", "2026-07-02"]), "open": [2.49, 2.33], "high": [2.5, 2.5],
                      "low": [2.4, 2.3], "close": [2.48, 2.36], "prev_close": [2.45, 2.48], "volume": 1.0})
    f = npx.factors(g, [(pd.Timestamp("2026-07-02"), float("nan"), "rights", (3.0, 2.0, 1.63))])
    assert abs(f[1] - (2 * 2.48 + 3 * 1.63) / 5 / 2.48) < 1e-9


def test_fundamentals_quote_breakers(monkeypatch):
    """NSE down: quoting stops after 15 failures in a row. Flaky NSE (every other call fails): the time budget stops it."""
    import time as _t
    import utils.nse_data as nd
    import utils.fundamentals_build as fb
    from utils.nifty1000_list import TICKERS_1000
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    tickers = list(TICKERS_1000)[:40]
    import types
    monkeypatch.setattr(nd, "Session", lambda: types.SimpleNamespace(warm_quote=lambda *a: None))
    calls = {"n": 0}

    def dead(S, sym):
        calls["n"] += 1
        raise RuntimeError("quote-equity: HTTP 403")
    monkeypatch.setattr(fb, "nse_quote", dead)
    logs = []
    df = fb.build(tickers, log=logs.append, sleep=0)
    # refused outright (HTTP 403 on the test call): one call, then Screener for everything
    assert calls["n"] == 1 and len(df) == len(tickers) and any("unavailable" in m for m in logs)

    calls["n"] = 0

    def dies_later(S, sym):                    # answers the test call, then stops answering
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("quote-equity: HTTP 403")
        return {}
    monkeypatch.setattr(fb, "nse_quote", dies_later)
    logs.clear()
    fb.build(tickers, log=logs.append, sleep=0)
    assert calls["n"] == 16 and any("stopped at 15/" in m for m in logs)

    calls["n"] = 0
    clock = {"t": 0.0}
    monkeypatch.setattr(fb.time, "time", lambda: clock["t"])

    def flaky(S, sym):
        calls["n"] += 1
        clock["t"] += 100                      # each call "takes" 100 s
        if calls["n"] % 2 == 0:                # the test call (1st) answers, then every other call fails
            raise RuntimeError("timeout")
        return {}
    monkeypatch.setattr(fb, "nse_quote", flaky)
    logs.clear()
    fb.build(tickers, log=logs.append, sleep=0, quote_budget_s=1000)
    assert calls["n"] == 12 and any("stopped at 11/" in m for m in logs)    # test call + 11 within the 1,000 s budget


def test_yahoo_fill_core_gaps_first_and_budget(monkeypatch):
    import sys
    import types
    import pandas as pd
    import utils.fundamentals_build as fb
    asked = []
    fake = types.SimpleNamespace(Ticker=lambda t: (asked.append(t), types.SimpleNamespace(info={"grossMargins": 0.3}))[1])
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    df = pd.DataFrame({"ticker": [f"T{i}.NS" for i in range(6)], "fund_source": "nse"})
    for c in fb.YAHOO_FIELDS:
        df[c] = 1.0
    df["grossMargins"] = float("nan")
    df.loc[4, "roe"] = float("nan")                       # the one real gap
    out = fb.yahoo_fill(df, sleep=0, log=lambda m: None)
    assert asked[0] == "T4.NS" and len(asked) == 6 and out["grossMargins"].eq(0.3).all()
    asked.clear()
    clock = {"t": 0.0}
    monkeypatch.setattr(fb.time, "time", lambda: clock["t"])
    slow = types.SimpleNamespace(Ticker=lambda t: (asked.append(t), clock.__setitem__("t", clock["t"] + 60),
                                                   types.SimpleNamespace(info={}))[2])
    monkeypatch.setitem(sys.modules, "yfinance", slow)
    fb.yahoo_fill(df, sleep=0, log=lambda m: None, budget_s=100)
    assert asked[0] == "T4.NS" and len(asked) == 2      # 60 s per call, 100 s budget: the real gap, then one more


def test_industry_board_excludes_extended_guards_invalid_prices_and_improving_floor(monkeypatch):
    from utils import nifty1000_list as nl
    smap = {f"LEAD{i}.NS": "LeadGrp" for i in range(201)}
    smap.update({f"IMP{i}.NS": "DowntrendJump" for i in range(10)})
    smap.update({f"NANS{i}.NS": "MissingRS3" for i in range(6)})
    smap.update({f"FLAT{i}.NS": "MidFlat" for i in range(6)})
    smap["EXT0.NS"] = "LeadGrp"
    monkeypatch.setattr(nl, "SUB_INDUSTRY_MAP", smap)

    # LeadGrp: 100 of 201 above 50-day => raw 49.751% (rounds to 50, but strictly < MIN_BREADTH=50)
    # Plus an extended=True row that would alter members/score if included.
    rows = []
    for i in range(201):
        up = i < 100
        rows.append(dict(ticker=f"LEAD{i}.NS", currentPrice=110.0 if up else 90.0, price=110.0 if up else 90.0,
                         fiftyDayAverage=100.0, twoHundredDayAverage=95.0, dist_52w=-2.0, comp_rs=10.0, rs_3m=12.0,
                         dna_signal="BUY" if up else "HOLD", extended=False))
    rows.append(dict(ticker="EXT0.NS", currentPrice=200.0, price=200.0, fiftyDayAverage=100.0, twoHundredDayAverage=100.0,
                     dist_52w=-1.0, comp_rs=25.0, rs_3m=30.0, dna_signal="BUY", extended=True))
    # DowntrendJump: only 3/10 (30%) above 50-day & 200-day (DOWNTREND), but jumps past MidFlat in score (+50)
    for i in range(10):
        up = i < 3
        rows.append(dict(ticker=f"IMP{i}.NS", currentPrice=105.0 if up else 80.0, price=np.nan,
                         fiftyDayAverage=100.0, twoHundredDayAverage=100.0, dist_52w=-5.0, comp_rs=5.0, rs_3m=20.0,
                         dna_signal="HOLD", extended=False))
    # MissingRS3: rs_3m is NaN, 1 member uses fallback `price` while currentPrice is NaN + 1 invalid px=0 row
    for i in range(6):
        cur = np.nan if i == 0 else (0.0 if i == 1 else 105.0)
        alt = 105.0 if i == 0 else np.nan
        rows.append(dict(ticker=f"NANS{i}.NS", currentPrice=cur, price=alt, fiftyDayAverage=100.0, twoHundredDayAverage=100.0,
                         dist_52w=-5.0, comp_rs=2.0, rs_3m=np.nan, dna_signal="HOLD", extended=False))
    # MidFlat: stays flat so DowntrendJump overtakes it in percentile score
    for i in range(6):
        rows.append(dict(ticker=f"FLAT{i}.NS", currentPrice=102.0 if i < 2 else 90.0, fiftyDayAverage=100.0,
                         twoHundredDayAverage=100.0, dist_52w=-20.0, comp_rs=-5.0, rs_3m=-5.0, dna_signal="HOLD", extended=False))

    prev_rows = []
    for i in range(201):
        prev_rows.append(dict(ticker=f"LEAD{i}.NS", currentPrice=110.0 if i < 100 else 90.0, fiftyDayAverage=100.0,
                              twoHundredDayAverage=95.0, dist_52w=-2.0, comp_rs=10.0, rs_3m=12.0, dna_signal="HOLD"))
    for i in range(10):
        prev_rows.append(dict(ticker=f"IMP{i}.NS", currentPrice=70.0, fiftyDayAverage=100.0, twoHundredDayAverage=110.0,
                              dist_52w=-35.0, comp_rs=-20.0, rs_3m=-25.0, dna_signal="HOLD"))
    for i in range(6):
        prev_rows.append(dict(ticker=f"NANS{i}.NS", currentPrice=80.0, fiftyDayAverage=100.0, twoHundredDayAverage=100.0,
                              dist_52w=-25.0, comp_rs=-10.0, rs_3m=-15.0, dna_signal="HOLD"))
    for i in range(6):
        prev_rows.append(dict(ticker=f"FLAT{i}.NS", currentPrice=102.0 if i < 2 else 90.0, fiftyDayAverage=100.0,
                              twoHundredDayAverage=100.0, dist_52w=-20.0, comp_rs=-5.0, rs_3m=-5.0, dna_signal="HOLD"))

    B = industry_board.board(pd.DataFrame(rows), pd.DataFrame(prev_rows)).set_index("industry")
    assert B.at["LeadGrp", "members"] == 201                            # extended=True excluded
    assert B.at["LeadGrp", "above_50"] == 50 and B.at["LeadGrp", "group"] == "LAGGING"  # 49.75% < 50 -> not LEADING
    assert B.at["DowntrendJump", "change"] >= 10 and B.at["DowntrendJump", "group"] == "LAGGING"  # 30% < 40% floor
    assert B.at["MissingRS3", "above_50"] == 100 and pd.notna(B.at["MissingRS3", "score"])  # px=0 ignored, NaN rs_3m renormalized


def test_snapshots_unique_session_skips_holiday_duplicates(tmp_path):
    from utils import snapshots
    base = pd.DataFrame({"ticker": ["A.NS", "B.NS"], "currentPrice": [100.0, 200.0]})
    f1 = tmp_path / "market_master_2026_10_09.parquet"
    f2 = tmp_path / "market_master_2026_10_12.parquet"     # holiday dup (no bar_date, identical prices)
    f3 = tmp_path / "market_master_2026_10_13.parquet"     # moved prices (no bar_date)
    f4 = tmp_path / "market_master_2026_10_14.parquet"     # bar_date stamped
    f5 = tmp_path / "market_master_2026_10_15.parquet"     # holiday dup (same bar_date 2026-10-14)
    f6 = tmp_path / "market_master_2026_10_16.parquet"     # next session
    base.to_parquet(f1)
    base.to_parquet(f2)
    base.assign(currentPrice=[105.0, 210.0]).to_parquet(f3)
    base.assign(currentPrice=[108.0, 215.0], bar_date="2026-10-14").to_parquet(f4)
    base.assign(currentPrice=[108.0, 215.0], bar_date="2026-10-14").to_parquet(f5)
    base.assign(currentPrice=[112.0, 220.0], bar_date="2026-10-16").to_parquet(f6)
    files = [str(f) for f in (f1, f2, f3, f4, f5, f6)]
    uniq = [p for p, _ in snapshots.unique_session_files(files)]
    assert uniq == [str(f1), str(f3), str(f4), str(f6)]
    cur = pd.read_parquet(f6)
    assert snapshots.snapshot_n_sessions_ago(1, current_df=cur, files=files) == str(f4)
    assert snapshots.snapshot_n_sessions_ago(2, current_df=cur, files=files) == str(f3)
    assert snapshots.snapshot_n_sessions_ago(1, files=files) == str(f4)


def test_funnel_excludes_extended_blocks_weakening_and_reprices_valuation(monkeypatch):
    import json
    df, groups = _snap()
    ext_row = df.iloc[0:1].assign(ticker="EXTSTOCK.NS", extended=True)
    df_ext = pd.concat([df.assign(extended=False), ext_row], ignore_index=True)
    monkeypatch.setattr(fund_trends, "brief", lambda t, root=".": dict(ok=True, verdict="STRONG", score=75, headline="Strong 75/100",
                                                                         flags=[], roce=20.0, quarter="Sep 2026", sales_yoy=12.0, np_yoy=15.0))
    B = industry_board.board(df_ext)
    # Mark groups[0] WEAKENING (even with status UPTREND, WEAKENING must fail s_industry)
    Bw = B.copy()
    Bw.loc[Bw.industry == groups[0], "group"] = "WEAKENING"
    Tw = funnel.table(df_ext, Bw, None)
    assert not Tw[Tw.industry == groups[0]].s_industry.any()

    # Re-percentile valuation from grid at moved price + test setup/t1/extended guards
    grid = json.dumps([round(x, 2) for x in np.linspace(50.0, 150.0, 99)])
    t0 = df.ticker.iloc[0]
    val = pd.DataFrame({
        "status": ["OK"], "price": [80.0], "cmp_pct": [30.0], "p50": [100.0],
        "rating": ["BUY"], "gates_ok": [True], "confidence": ["HIGH"], "identity": ["COMPOUNDER"], "grid": [grid],
    }, index=[t0])
    df_moved = df_ext.copy()
    df_moved.loc[df_moved.ticker == t0, "currentPrice"] = 145.0        # now near top of grid (> 90th pctile)
    df_moved.loc[df_moved.ticker == t0, "fx_t1"] = np.nan              # triggers 2R fallback from entry & stop
    T = funnel.table(df_moved, B, val)
    r0 = T[T.ticker == t0].iloc[0]
    assert r0.val_pct > 90 and not r0.s_value                          # repriced above VALUE_MAX_PCT=70
    assert round(r0.t1, 1) == round(145.0 + 2 * (145.0 - 92.0), 1)
    assert stock_report.gather(t0, df_moved, B, val)["val"]["cmp_pct"] == r0.val_pct

    # Extended stock appears in table() (for single-stock reports) but not in funnel.run() Universe/picks
    R = funnel.run(T)
    assert R["counts"].iloc[0]["left"] == len(df)
    assert "EXTSTOCK.NS" not in set(R["picks"].ticker)

    # Zero stop or negative simba_days cannot pass s_setup
    bad_setup = df.copy()
    bad_setup.loc[0, "fx_stop"] = 0.0
    bad_setup.loc[1, "fx_action"] = "WATCH"
    bad_setup.loc[1, "simba_m_since"] = -1.0
    Tb = funnel.table(bad_setup, B, None)
    assert not Tb.loc[0, "s_setup"] and not Tb.loc[1, "s_setup"]


def test_fund_trends_investment_phase_blocks_loss_makers_and_crlf_fingerprint(tmp_path):
    # Loss-making operating profit must not be excused as investment_phase
    root = _files(tmp_path, opm=(10, 10, 10, 10, 10, -5))
    f = tmp_path / "data" / "fundamentals_annual.csv.gz"
    A = pd.read_csv(f)
    late = A.period >= "2025-03-31"
    A.loc[late & (A.field == "borrowings"), "value"] = 550.0
    A.loc[late & (A.field == "fixed_assets"), "value"] = 1400.0
    A.to_csv(f, index=False)
    fund_trends._load.cache_clear()
    a = fund_trends.annual("X.NS", root)
    assert "op" in a.columns and a["op"].iloc[-1] < 0
    assert fund_trends.investment_phase(a) is None
    assert fund_trends.read("X.NS", root)["investing"] is None
    # Fingerprint resolves .csv.gz fixtures cleanly
    assert fund_trends.fingerprint(root) != fund_trends.SCORE_VERSION + "|-|-|-|-|-"

    # CRLF vs LF CSVs produce identical fingerprints
    lf_dir = tmp_path / "lf"
    crlf_dir = tmp_path / "crlf"
    (lf_dir / "data").mkdir(parents=True)
    (crlf_dir / "data").mkdir(parents=True)
    sample = "ticker,field,period,value\nX.NS,sales,2026-03-31,1000\n"
    for rel in fund_trends.FILES + fund_trends.QFILES:
        (lf_dir / rel).write_bytes(sample.encode("utf-8"))
        (crlf_dir / rel).write_bytes(sample.replace("\n", "\r\n").encode("utf-8"))
    assert fund_trends.fingerprint(str(lf_dir)) == fund_trends.fingerprint(str(crlf_dir))


def test_funnel_log_out_of_order_rerun_preserves_last_seen(tmp_path, monkeypatch):
    from utils import funnel_log
    df, _ = _snap()
    monkeypatch.setattr(fund_trends, "brief", lambda t, root=".": dict(ok=True, verdict="STRONG", score=75, headline="Strong 75/100",
                                                                         flags=[], roce=20.0, quarter="Sep 2026", sales_yoy=12.0, np_yoy=15.0))
    monkeypatch.setattr(funnel_log, "LOG_FILE", str(tmp_path / "fl.csv"))
    B = industry_board.board(df)
    d1, d2 = pd.Timestamp("2026-11-19"), pd.Timestamp("2026-11-20")
    log, _ = funnel_log.update(df, d2, B, pd.DataFrame())
    assert (pd.to_datetime(log.last_seen) == d2).all() and log.active.all()
    log2, new2 = funnel_log.update(df, d1, B, pd.DataFrame())
    assert len(new2) == 0 and len(log2) == len(log)
    assert (pd.to_datetime(log2.last_seen) == d2).all() and log2.active.all()


def test_regime_badge_uses_single_regime_label_and_action_based_model_rules():
    from utils import regime_badge as rb, regime_manager as rm

    # Backtested engine thresholds must remain completely untouched
    assert rm.REGIME_PARAMS["BULL"]["trail_stop"] == 0.15
    assert rm.REGIME_PARAMS["CAUTION"]["trail_stop"] == 0.12
    assert rm.REGIME_PARAMS["BEAR"]["trail_stop"] == 0.08
    assert rm.REGIME_PARAMS["CRISIS"]["trail_stop"] == 0.06

    # Action-based labels across all 4 engine states + UNKNOWN
    assert rb.engine_short({"mode": "BULL"}) == "🟢 Full risk-on"
    assert rb.engine_short({"mode": "CAUTION"}) == "🟡 Tightened"
    assert rb.engine_short({"mode": "BEAR"}) == "🟠 Defensive"
    assert rb.engine_short({"mode": "CRISIS"}) == "🔴 Entries paused"
    assert rb.engine_short({"mode": "UNKNOWN"}) == "⚪ —"

    assert rb.engine_status({"mode": "BULL"}) == "🟢 Full risk-on (15% trail)"
    assert rb.engine_status({"mode": "CAUTION"}) == "🟡 Tightened (12% trail)"
    assert rb.engine_status({"mode": "BEAR"}) == "🟠 Defensive (8% trail)"
    assert rb.engine_status({"mode": "CRISIS"}) == "🔴 Entries paused (6% trail)"
    assert rb.engine_status({"mode": "UNKNOWN"}) == "⚪ —"

    info = {
        "nifty": {"regime": "MILD BULL", "vs_ma200": 4.2, "dd": -2.1, "ma200_rising": True},
        "breadth": {"regime": "CHOPPY", "pct": 42.1, "n": 1168},
        "engine": {"mode": "BULL", **rm.get_regime_params("BULL")},
    }
    line = rb.sidebar_line(info)
    assert "**Market:** 🟢 **MILD BULL** · Breadth 42% (Choppy)" in line
    assert "**Model rules:** 🟢 Full risk-on (15% trail)" in line
    assert "Engine mode" not in line
    assert "BULL" not in line.split("**Model rules:**", 1)[1]

    class _FakeSt:
        def __init__(self):
            self.html = []

        def markdown(self, s, **kwargs):
            self.html.append(s)

    st_bull = _FakeSt()
    rb.render(info, st_bull, compact=True)
    html_bull = "\n".join(st_bull.html)
    assert "Model rules (drives the live book):" in html_bull
    assert "Full risk-on" in html_bull and "Engine mode" not in html_bull

    crisis_info = {
        "nifty": {"regime": "BEAR", "vs_ma200": -18.0, "dd": -32.0, "ma200_rising": False},
        "breadth": {"regime": "BEAR", "pct": 12.0, "n": 1168},
        "engine": {"mode": "CRISIS", **rm.get_regime_params("CRISIS")},
    }
    st_crisis = _FakeSt()
    rb.render(crisis_info, st_crisis, compact=True)
    html_crisis = "\n".join(st_crisis.html)
    assert "Entries paused" in html_crisis and "rebalance paused" in html_crisis
    assert "999 sessions" not in html_crisis and "Engine mode" not in html_crisis

    # breadth_regime() deduplicates tickers and excludes extended=True stocks
    core = pd.DataFrame({
        "ticker": [f"C{i}.NS" for i in range(60)],
        "currentPrice": [110.0 if i < 30 else 90.0 for i in range(60)],
        "twoHundredDayAverage": [100.0] * 60,
        "extended": [False] * 60,
    })
    ext = pd.DataFrame({
        "ticker": [f"E{i}.NS" for i in range(40)],
        "currentPrice": [200.0] * 40,
        "twoHundredDayAverage": [100.0] * 40,
        "extended": [True] * 40,
    })
    b = rb.breadth_regime(pd.concat([core, ext, core.iloc[:5]], ignore_index=True))
    assert b["n"] == 60 and round(b["pct"], 1) == 50.0 and b["regime"] == "MILD BULL"
