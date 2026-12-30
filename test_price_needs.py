"""'What must be true' card: the arithmetic and the track-record counts, on made-up figures (no network, no repo data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from utils import price_needs as PN

Q = pd.to_datetime(["2025-12-31", "2026-03-31", "2026-06-30", "2026-09-30"])


def test_growth_needed_and_value_today_are_inverses():
    g = PN.growth_needed(pe=50, end_pe=25, want=0.12, dividend=0.01)
    assert g == pytest.approx(1.11 * 2 ** 0.2 - 1)
    assert PN.value_today(4.0, g, 25, 0.12, 0.01) == pytest.approx(200)      # 4 x 50
    assert PN.growth_needed(20, 20, 0.12) == pytest.approx(0.12)             # same P/E: profit must grow at the return
    assert np.isnan(PN.growth_needed(-5, 20)) and np.isnan(PN.growth_needed(np.nan, 20))


def test_ttm_needs_four_consecutive_quarters():
    q = pd.DataFrame({"np": [1.0, 2, 3, 4]}, index=Q)
    assert PN.ttm(q, "np") == 10
    assert np.isnan(PN.ttm(q.iloc[1:], "np")) and np.isnan(PN.ttm(q, "eps"))
    gap = q.rename(index={Q[0]: pd.Timestamp("2025-06-30")})
    assert np.isnan(PN.ttm(gap, "np"))


def test_pe_handles_minority_owners_and_unadjusted_splits():
    assert PN.pick_pe(100, 5, 1000, 50) == (20, "")
    pe, note = PN.pick_pe(3100, 71, 210000, 10800)                          # holding company
    assert pe == pytest.approx(3100 / 71) and "minority" in note
    pe, note = PN.pick_pe(100, 50, 1000, 50)                                # per-share profit 10x too high after a split
    assert pe == 20 and "share count" in note
    assert np.isnan(PN.pick_pe(100, -2, 1000, -20)[0])


def _annual(rows):
    return pd.DataFrame([(t, "np", f"{y}-{m}", v) for t, y, m, v in rows], columns=["ticker", "field", "period", "value"])


def test_windows_match_by_year_and_count_losses_as_misses():
    a = _annual([("A", 2016, "03-31", 100), ("A", 2021, "03-31", 100 * 1.2 ** 5), ("A", 2022, "03-31", 50),
                 ("B", 2016, "03-31", 100), ("B", 2021, "03-31", -30), ("C", 2016, "03-31", 1), ("C", 2021, "03-31", 90)])
    w = PN.growth_windows(a).set_index("ticker")["cagr"]
    assert w["A"] == pytest.approx(0.2) and w["B"] == -1 and "C" not in w      # A has no 2017 row; C started too small
    r = PN.how_often(PN.growth_windows(a), 0.2)
    assert r == dict(n=2, companies=2, pct=50.0)


def test_half_year_rows_are_ignored():
    a = _annual([("A", 2016, "03-31", 100), ("A", 2017, "03-31", 100), ("A", 2021, "03-31", 200), ("A", 2021, "09-30", 9)])
    assert len(PN.growth_windows(a)) == 1


def _case(profit=100.0, sales=1000.0, eps=5.0, **kw):
    q = pd.DataFrame({"np": [profit / 4] * 4, "sales": [sales / 4] * 4}, index=Q)
    a = pd.DataFrame({"np": [50.0] * 6, "sales": [1000.0] * 6, "payout": [0.0] * 6}, index=pd.date_range("2021-03-31", periods=6, freq="12ME"))
    w = pd.DataFrame({"ticker": [f"W{i}" for i in range(100)], "end": Q[0], "start_np": 100.0, "cagr": np.arange(100) / 100})
    pes = pd.Series({f"P{i}": 20.0 + i for i in range(11)} | {"X": 40.0})
    ind = {t: "Pumps" for t in pes.index}
    return PN.assess("X", 200.0, 4000.0, a, q, w, pes, ind, eps, **kw)


def test_card_defaults_and_levers():
    d = _case()
    assert d["pe"] == 40 and d["end_pe"] == 25 and d["pe_source"] == "industry"     # the industry's middle P/E, without X itself
    assert d["need"] == pytest.approx(1.12 * 1.6 ** 0.2 - 1)
    assert d["size"]["pct"] == pytest.approx(76) and d["verdict"] == "Ordinary"
    for name, labels, values in d["levers"]:
        assert values == sorted(values)
        if name != "Profit growth a year":
            assert values[1] == pytest.approx(200)
    assert d["margin"]["now"] == 10 and d["margin"]["need"] == pytest.approx((1 + d["need"]) * 2 ** 0.2 - 1)


def test_pe_is_never_assumed_to_rise():
    assert _case(eps=20.0, profit=400.0)["end_pe"] == 10


def test_loss_maker_gets_the_profit_it_needs():
    d = _case(profit=-40.0, eps=-2.0)
    assert d["loss"] and d["profit_needed"] == pytest.approx(4000 * 1.12 ** 5 / 25)
    assert d["margin_doubled_sales"] == pytest.approx(d["margin_today_sales"] / 2)


def test_missing_quarters_give_a_reason():
    d = PN.assess("X", 200.0, 4000.0, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), {})
    assert not d["ok"] and d["reason"]


def test_size_group_widens_until_it_has_enough_companies():
    w = pd.DataFrame({"ticker": [f"W{i}" for i in range(60)], "start_np": [100.0] * 5 + [450.0] * 55, "cagr": 0.1})
    assert PN.similar_size(w, 100.0)["ticker"].nunique() == 60
    assert PN.similar_size(w, 450.0)["ticker"].nunique() == 55


def test_pick_pe_minority_uncapped_loss_guard_and_split_fallback():
    # Minority-interest holdcos (EIDPARRY a/b ~= 3.1, RPSGVENT a/b ~= 15.2) keep shareholder EPS P/E
    pe_eid, note_eid = PN.pick_pe(100, 100 / 31.0, 1000, 100)
    assert pe_eid == pytest.approx(31.0) and "minority" in note_eid
    pe_rpsg, note_rpsg = PN.pick_pe(100, 100 / 152.0, 1000, 100)
    assert pe_rpsg == pytest.approx(152.0) and "minority" in note_rpsg
    # Negative EPS (DIGITIDE) returns NaN even when consolidated profit_cr > 0
    pe_loss, note_loss = PN.pick_pe(59.0, -1.37, 883.0, 4.78)
    assert np.isnan(pe_loss) and note_loss == ""
    # Dilution / subsidiary loss (HIRECT a/b = 0.60, PVP tiny profit_cr = 1.49) keeps shareholder P/E
    pe_hirect, note_hirect = PN.pick_pe(588.55, 9.66, 2087.76, 20.49)
    assert pe_hirect == pytest.approx(588.55 / 9.66) and note_hirect == ""
    pe_pvp, note_pvp = PN.pick_pe(36.91, 0.27, 959.66, 1.49)
    assert pe_pvp == pytest.approx(36.91 / 0.27) and note_pvp == ""
    # True unadjusted split (a/b = 0.1, profit_cr >= 10) falls back to mcap/profit
    pe_split, note_split = PN.pick_pe(100, 50.0, 1000, 50.0)
    assert pe_split == pytest.approx(20.0) and "share count" in note_split


def test_assess_peer_counts_holdco_other_income_and_loss_sales_mult():
    d = _case()
    assert d["pe_peers_n"] == 11 and d["industry_peers_n"] == 11
    assert d["holdco_flag"] is False
    assert "other_income_pct" not in d

    # Holding-company / minority-interest flag
    d_hc = _case(profit=310.0, eps=5.0)  # a = 40, b = 4000/310 = 12.9 -> a/b = 3.1
    assert d_hc["holdco_flag"] is True and d_hc["pe"] == pytest.approx(40.0)

    # Other income >= 25% of TTM profit triggers warning metadata
    q_oi = pd.DataFrame({"np": [25.0] * 4, "sales": [250.0] * 4, "other_income": [10.0] * 4}, index=Q)
    a = pd.DataFrame({"np": [50.0] * 6, "sales": [1000.0] * 6, "payout": [0.0] * 6}, index=pd.date_range("2021-03-31", periods=6, freq="12ME"))
    w = pd.DataFrame({"ticker": [f"W{i}" for i in range(100)], "end": Q[0], "start_np": 100.0, "cagr": np.arange(100) / 100})
    pes = pd.Series({f"P{i}": 20.0 + i for i in range(11)} | {"X": 40.0})
    ind = {t: "Pumps" for t in pes.index}
    d_oi = PN.assess("X", 200.0, 4000.0, a, q_oi, w, pes, ind, 5.0)
    assert d_oi["other_income_pct"] == pytest.approx(40.0)

    # Loss-maker includes implied sales multiple at 10% net margin
    d_loss = _case(profit=-40.0, eps=-2.0)
    assert d_loss["sales_mult_at_10pct"] == pytest.approx((d_loss["profit_needed"] / 0.10) / 1000.0)
