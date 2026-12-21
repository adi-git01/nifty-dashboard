"""
SIMBA -- Ghoomega / Machayega / Bachayega, as a scanner.
=========================================================

Implements the rule-based reconstruction in adi-git01/desktop-tutorial
(trading-system/SIMBA_Ghoomega_Machayega_System.md and GMB_Suite_Reconstruction.pine)
of Kumar Saurabh's (Scientific Investing) Techno-Funda process. The original SIMBA and
GMB indicators are closed-source: every threshold here is that document's reconstruction,
not Scientific Investing's own numbers.

Chart side (chart_signals) is a line-for-line port of the Pine indicator, computed in the
EOD engine from each stock's daily bars and stored in the master snapshot as simba_*:
  Ghoomega  G1 prior dormancy (150-DMA rose <= 5% over the 100 bars ending 20 bars ago)
            G2 150-DMA curving up   G3 close > 150-DMA   G4 50-DMA > 150-DMA and rising
            G5 higher low (40-bar low above the 140-bar low)
            G6 Mansfield RS (vs Nifty 500, 250 bars) > 0 and rising   G7 <= 25% above 150-DMA
  Machayega M1 close > prior 50-bar high   M2 prior 15-bar range <= 15%
            M3 volume >= 2x 50-day average   M4 range >= 1.2x ATR(14)   M5 CLV >= 0.7, up day
  SI Opportunity = Machayega within 30 bars of an active Ghoomega, MTF RSI aligned
            (daily > 55, last completed week > 55, last completed month > 50), not extended
  Bachayega caution (no position needed): L1 >= 4 distribution days in 25 or weekly RSI < 50;
            L2 close < falling 50-DMA, Mansfield < 0, 10-day ROC <= -12% or climactic gap-down;
            L3 stage breach (close < flat/falling 150-DMA)

Fundamental side (fundamentals) reads data/fundamentals_quarterly.csv.gz and
fundamentals_annual.csv.gz: Earnings Reversal (profit outran sales, turnaround,
accelerating profit, net-margin inflection), ROCE, margin stability, cash conversion,
leverage, capex strain, promoter holding (low float).

Not available in our data, scored as 0 and shown as n/a: insider cluster buying (6 pts),
delivery % (1 pt), volume-vs-price growth split (3 pts). So the best possible score is 90.

Our own evidence disagrees with parts of this (analysis/REGIME_VERDICT.md, entry/exit and
industry-turn studies): early turns lagged confirmed uptrends, and expensive momentum beat
"no valuation froth". The tab shows SIMBA as written; it is not the live engine.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

# Pine inputs (defaults of GMB_Suite_Reconstruction.pine)
STAGE_LEN, FAST_LEN, BASE_LEN, DORM_MAX = 150, 50, 100, 5.0
HL_LEN, MAX_EXT, RS_LEN = 40, 25.0, 250
PIVOT_LEN, TIGHT_LEN, MAX_RANGE, VOL_LEN, VOL_MULT, SPREAD_MULT, MIN_CLV = 50, 15, 15.0, 50, 2.0, 1.2, 0.7
CONF_BARS, RSI_LEN, RSI_D, RSI_W, RSI_M = 30, 14, 55.0, 55.0, 50.0
SL_INIT, DIST_LEN, DIST_MAX, ROC_LEN, ROC_MIN = 15.0, 25, 4, 10, -12.0

MIN_BARS = STAGE_LEN + 20          # stage MA and its 20-bar slope
FULL_BARS = STAGE_LEN + 20 + BASE_LEN   # G1 needs the stage MA 120 bars back
HISTORY_DAYS = 760                 # ~520 sessions: ~250 bars of full Ghoomega history
BENCH = "^CRSLDX"                  # Nifty 500, the document's RS benchmark
LOOKBACK = 60                      # "bars since" fields are reported within this window


def _rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder's moving average (SMA-seeded over the first `n` non-null bars, Pine ta.rma)."""
    vals = pd.to_numeric(s, errors="coerce")
    valid = vals.dropna()
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    if len(valid) == 0:
        return out
    if len(valid) <= n:
        # Short HTF histories (<= 14 diffs): avoid 100%-weight bar-0 lock and NaN on shifted HTF RSI
        exp = valid.ewm(alpha=1.0 / n, adjust=True).mean()
        out.loc[exp.index] = exp.values
        return out
    arr = valid.to_numpy(dtype="float64")
    res = np.full(len(arr), np.nan, dtype="float64")
    res[n - 1] = arr[:n].mean()
    alpha = 1.0 / n
    one_m = 1.0 - alpha
    for i in range(n, len(arr)):
        res[i] = alpha * arr[i] + one_m * res[i - 1]
    out.loc[valid.index] = res
    return out


def _rsi(close: pd.Series, n: int = RSI_LEN) -> pd.Series:
    d = pd.to_numeric(close, errors="coerce").diff()
    up = _rma(d.clip(lower=0), n)
    dn = _rma((-d).clip(lower=0), n)
    out = pd.Series(np.nan, index=close.index, dtype="float64")
    valid = up.notna() & dn.notna()
    both_zero = valid & (up == 0) & (dn == 0)
    dn_zero = valid & (dn == 0) & (up > 0)
    up_zero = valid & (up == 0) & (dn > 0)
    normal = valid & (dn > 0) & (up > 0)
    out.loc[normal] = 100.0 - 100.0 / (1.0 + (up.loc[normal] / dn.loc[normal]))
    out.loc[both_zero] = 50.0
    out.loc[dn_zero] = 100.0
    out.loc[up_zero] = 0.0
    return out


def _htf_rsi(close: pd.Series, rule: str) -> pd.Series:
    """RSI of the last COMPLETED week/month, aligned to daily bars (Pine: rsi[1], lookahead_on)."""
    per = close.index.to_period(rule)
    htf = close.groupby(per).last()
    prev = _rsi(htf).shift(1)
    return pd.Series(prev.reindex(per).values, index=close.index)


def _bars_since(flag: pd.Series) -> float:
    """Bars since `flag` was last true (0 = today), NaN if not within LOOKBACK."""
    f = flag.fillna(False).values[-LOOKBACK:]
    idx = np.flatnonzero(f)
    return float(len(f) - 1 - idx[-1]) if len(idx) else np.nan


def _streak(flag: pd.Series) -> int:
    f = flag.fillna(False).values
    n = 0
    for v in f[::-1]:
        if not v:
            break
        n += 1
    return n


def chart_signals(df: pd.DataFrame, bench: Optional[pd.Series] = None) -> Dict[str, Any]:
    """SIMBA chart fields for the last bar of one stock's daily OHLCV (auto-adjusted)."""
    out: Dict[str, Any] = {"simba_bars": int(len(df))}
    if len(df) < MIN_BARS:
        return out
    c, h, l = df["Close"].astype(float), df["High"].astype(float), df["Low"].astype(float)
    o = df["Open"].astype(float) if "Open" in df else c
    v = df["Volume"].astype(float).fillna(0) if "Volume" in df else pd.Series(0.0, index=c.index)

    maS, maF = c.rolling(STAGE_LEN).mean(), c.rolling(FAST_LEN).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = _rma(tr, 14)
    vol_avg = v.rolling(VOL_LEN).mean()

    if bench is not None and len(bench):
        b = bench.reindex(c.index).ffill()
        rp = c / b
        mrs = (rp / rp.rolling(RS_LEN).mean() - 1) * 100
    else:
        mrs = pd.Series(np.nan, index=c.index)

    rsi_d = _rsi(c)
    rsi_w = _htf_rsi(c, "W-FRI")
    rsi_m = _htf_rsi(c, "M")
    mtf = (rsi_d > RSI_D) & (rsi_w > RSI_W) & (rsi_m > RSI_M)
    extended = (rsi_d > 80) & (c > maF * 1.25)

    slope_now = (maS - maS.shift(20)) / maS.shift(20) * 100
    slope_prev = (maS.shift(20) - maS.shift(60)) / maS.shift(60) * 100
    flat = slope_now.abs() < 1.0
    # When slope_prev is NaN (170..209 bars), classify flat stocks as Stage 1 base rather than Stage 3 top.
    stage = np.where(flat, np.where(slope_prev > 0, 3, 1), np.where(slope_now > 0, 2, 4))

    g = {
        1: (maS.shift(20) - maS.shift(20 + BASE_LEN)) / maS.shift(20 + BASE_LEN) * 100 <= DORM_MAX,
        2: (maS > maS.shift(10)) & (maS.shift(10) >= maS.shift(20)),
        3: c > maS,
        4: (maF > maS) & (maF > maF.shift(5)),
        5: l.rolling(HL_LEN).min() > l.rolling(BASE_LEN + HL_LEN).min(),
        6: (mrs > 0) & (mrs > mrs.shift(10)),
        7: c <= maS * (1 + MAX_EXT / 100),
    }
    ghoo = g[1] & g[2] & g[3] & g[4] & g[5] & g[6] & g[7]

    pivot = h.rolling(PIVOT_LEN).max().shift(1)
    t_hi, t_lo = h.rolling(TIGHT_LEN).max().shift(1), l.rolling(TIGHT_LEN).min().shift(1)
    base_range = (t_hi - t_lo) / t_lo * 100
    rng = h - l
    clv = ((c - l) / rng).where(rng > 0, np.where(c >= c.shift(1).fillna(c), 1.0, 0.0))
    vavg_prev = vol_avg.shift(1)
    m = {
        1: c > pivot,
        2: base_range <= MAX_RANGE,
        3: (vavg_prev > 0) & (v >= vavg_prev * VOL_MULT),
        4: rng >= atr.shift(1) * SPREAD_MULT,
        5: (clv >= MIN_CLV) & (c > c.shift(1)),
    }
    mach = m[1] & m[2] & m[3] & m[4] & m[5]
    dry_up = v.rolling(10).mean().shift(1) < vavg_prev * 0.8
    vol_x = (v / vavg_prev).where(vavg_prev > 0)
    down_vol = v.where(c < c.shift(1), 0.0)
    pocket = (c > c.shift(1)) & (v > down_vol.rolling(10).max().shift(1)) & (c > maF) & ~mach

    # bars since the last Ghoomega, per bar (Pine: ta.barssince), for the SI Opportunity window
    gi = pd.Series(np.where(ghoo.fillna(False), np.arange(len(c)), np.nan), index=c.index).ffill()
    since_g = np.arange(len(c)) - gi
    si = mach & (since_g <= CONF_BARS) & mtf & ~extended

    dist_day = (c < c.shift(1) * 0.998) & (v > v.shift(1)) & (v > vol_avg)
    dist_cnt = dist_day.astype(int).rolling(DIST_LEN).sum()
    roc = (c / c.shift(ROC_LEN) - 1) * 100
    gap_climax = (o < l.shift(1)) & (c < c.shift(1) * 0.95) & (v > vol_avg * 2)
    l1 = (dist_cnt >= DIST_MAX) | (rsi_w < 50)
    l2 = ((c < maF) & (maF < maF.shift(5))) | (mrs < 0) | (roc <= ROC_MIN) | gap_climax
    breach = (c < maS) & (maS <= maS.shift(10))
    atr_pct_avg = (atr / c * 100).rolling(50).mean()
    atr_pct = atr / c * 100
    vcp = atr_pct <= atr_pct.rolling(126, min_periods=100).min() * 1.0001

    # good weekly close: last COMPLETED week closed above the pivot of the latest Machayega,
    # in the upper half of its weekly range
    wk = c.index.to_period("W-FRI")
    wc, whi, wlo = c.groupby(wk).last(), h.groupby(wk).max(), l.groupby(wk).min()
    m_since = _bars_since(mach)
    m_pivot = float(pivot.iloc[-1 - int(m_since)]) if np.isfinite(m_since) else np.nan
    good_wc = np.nan                     # unknown until a week closes after the breakout
    if np.isfinite(m_pivot):
        complete = wc if c.index[-1].weekday() == 4 else wc.iloc[:-1]   # EOD Friday closes the week
        after = complete[complete.index >= wk[-1 - int(m_since)]]
        if len(after):
            k = after.index[0]           # the breakout's own week
            good_wc = bool(wc[k] > m_pivot and wc[k] >= (whi[k] + wlo[k]) / 2)

    last = lambda s: (None if pd.isna(s.iloc[-1]) else s.iloc[-1])
    fl = lambda s: (np.nan if pd.isna(s.iloc[-1]) else round(float(s.iloc[-1]), 2))
    bits = lambda d: "".join("1" if bool(d[k].iloc[-1]) else "0" for k in sorted(d))
    lvl = 3 if bool(breach.iloc[-1]) else 2 if bool(l2.iloc[-1]) else 1 if bool(l1.iloc[-1]) else 0
    ap = fl(atr_pct_avg)
    out.update({
        "simba_full": bool(len(df) >= FULL_BARS and pd.notna(mrs.iloc[-1])),
        "simba_stage": int(stage[-1]),
        "simba_g": bool(ghoo.iloc[-1]),
        "simba_g_bits": bits(g),
        "simba_g_since": _bars_since(ghoo),
        "simba_g_streak": _streak(ghoo),
        "simba_m": bool(mach.iloc[-1]),
        "simba_m_bits": bits(m),
        "simba_m_since": m_since,
        "simba_m_pivot": None if not np.isfinite(m_pivot) else round(m_pivot, 2),
        "simba_si_since": _bars_since(si),
        "simba_pp_since": _bars_since(pocket),
        "simba_good_wc": good_wc,
        "simba_mrs": fl(mrs),
        "simba_mrs_cross": bool(((mrs > 0) & (mrs.shift(1) <= 0)).iloc[-20:].any()),
        "simba_rsi_d": fl(rsi_d), "simba_rsi_w": fl(rsi_w), "simba_rsi_m": fl(rsi_m),
        "simba_mtf": int(rsi_d.iloc[-1] > RSI_D) + int(rsi_w.iloc[-1] > RSI_W) + int(rsi_m.iloc[-1] > RSI_M),
        "simba_ext": bool(extended.iloc[-1]),
        "simba_ext_ma150": round(float(c.iloc[-1] / maS.iloc[-1] - 1) * 100, 1),
        "simba_base_range": fl(base_range),
        "simba_base_low": fl(t_lo),
        "simba_vol_x": fl(vol_x),
        "simba_vol_x_m": (round(float(vol_x.iloc[-1 - int(m_since)]), 2) if np.isfinite(m_since) else np.nan),
        "simba_dryup": (bool(dry_up.iloc[-1 - int(m_since)]) if np.isfinite(m_since) else bool(dry_up.iloc[-1])),
        "simba_vcp": bool(vcp.iloc[-1]),
        "simba_caution": lvl,
        "simba_dist_days": int(dist_cnt.iloc[-1]) if pd.notna(dist_cnt.iloc[-1]) else 0,
        "simba_trail": (np.nan if not np.isfinite(ap) else 20 if ap < 3 else 25 if ap < 5 else 30),
    })
    return out


# ----------------------------------------------------------------------------
# fundamentals (repo files, no network)
# ----------------------------------------------------------------------------
def _yoy(s: pd.Series) -> pd.Series:
    """Year-on-year % change vs the same quarter a year earlier (requires positive prior base)."""
    prev = pd.Series(s.reindex(s.index - pd.DateOffset(years=1)).values, index=s.index)
    return ((s - prev) / prev * 100).where(prev > 0)


def _read_fund_parts(paths) -> pd.DataFrame:
    frames = []
    for path in paths:
        if os.path.exists(path):
            d = pd.read_csv(path)
            if not d.empty:
                frames.append(d)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    if {"ticker", "field", "period"} <= set(out.columns):
        out["period"] = pd.to_datetime(out["period"])
        out = out.drop_duplicates(subset=["ticker", "field", "period"], keep="last")
    return out


def fundamentals(root: str = ".", stale_days: int = 270) -> pd.DataFrame:
    """One row per ticker: Earnings Reversal legs, quality and forensic checks."""
    from utils import fund_paths, fund_trends
    p = lambda f: fund_paths.resolve(f, root=root)
    rows: Dict[str, Dict[str, Any]] = {}
    Q = _read_fund_parts([p(fund_paths.QUARTERLY), p(fund_paths.EXT_QUARTERLY)])
    if not Q.empty:
        Q = Q[Q.period.dt.month.isin([3, 6, 9, 12])]
        W = Q.pivot_table(index=["ticker", "period"], columns="field", values="value", aggfunc="last")
        cutoff = pd.Timestamp.today() - pd.Timedelta(days=stale_days)
        for t, g in W.groupby(level=0):
            g = g.droplevel(0).sort_index()
            r = rows.setdefault(t, {})
            if "promoters" in g and g["promoters"].notna().any():
                r["promoters"] = float(g["promoters"].dropna().iloc[-1])
            if not {"sales", "np"} <= set(g.columns):
                continue
            g = g.dropna(subset=["sales", "np"])     # shareholding rows can run a quarter ahead
            if len(g) < 5 or g.index[-1] < cutoff:
                continue
            s, n = g["sales"], g["np"]
            sg, ng = _yoy(s), _yoy(n)
            npm = (n / s * 100).where(s > 0)
            r.update(quarter=g.index[-1].strftime("%b %Y"),
                     sales_g=None if pd.isna(sg.iloc[-1]) else round(float(sg.iloc[-1]), 1),
                     np_g=None if pd.isna(ng.iloc[-1]) else round(float(ng.iloc[-1]), 1))
            last_np = n.iloc[-1]
            prev_np = n.get(g.index[-1] - pd.DateOffset(years=1), np.nan)
            op_lev = bool(pd.notna(prev_np) and prev_np > 0 and pd.notna(sg.iloc[-1]) and pd.notna(ng.iloc[-1])
                          and last_np > 0 and sg.iloc[-1] >= 15 and ng.iloc[-1] >= 1.5 * sg.iloc[-1])
            turn = bool(pd.notna(prev_np) and prev_np <= 0 < last_np)
            ng_clean = ng.dropna()
            accel = False
            if len(ng_clean) >= 3 and last_np > 0 and ng_clean.index[-1] == g.index[-1]:
                q_span_ok = (ng_clean.index[-1] - ng_clean.index[-2]).days <= 105 and (
                    ng_clean.index[-2] - ng_clean.index[-3]).days <= 105
                accel = bool(q_span_ok and ng_clean.iloc[-1] > 0 and ng_clean.iloc[-1] > ng_clean.iloc[-2] > ng_clean.iloc[-3])
            npm_prev = npm.get(g.index[-1] - pd.DateOffset(years=1), np.nan)
            margin = bool(pd.notna(npm_prev) and pd.notna(npm.iloc[-1])
                          and npm.iloc[-1] - npm_prev >= 2.0 and last_np > 0)
            r.update(er_oplev=op_lev, er_turn=turn, er_accel=accel, er_margin=margin,
                     er=op_lev or turn or accel or margin)
    A = _read_fund_parts([p(fund_paths.ANNUAL), p(fund_paths.EXT_ANNUAL), p(fund_paths.EXTRA_ANNUAL)])
    if not A.empty:
        # Exclude scrape-date headline rows (mcap_cr/price_scr) so backwards 220-day dedup never drops the latest FY.
        A = A[~A["field"].isin(["mcap_cr", "price_scr"])]
        W = A.pivot_table(index=["ticker", "period"], columns="field", values="value", aggfunc="last")
        pnl_cols = [c for c in ("sales", "np", "op") if c in W.columns]
        if pnl_cols:
            W = W[W[pnl_cols].notna().any(axis=1)]
        for t, g in W.groupby(level=0):
            g = g.droplevel(0).sort_index()
            kept_pos, last_dt = [], None
            for pos in range(len(g) - 1, -1, -1):
                dt = pd.Timestamp(g.index[pos])
                if last_dt is None or (last_dt - dt).days >= 220:
                    kept_pos.append(pos)
                    last_dt = dt
            g = g.iloc[sorted(kept_pos)].tail(10)                               # keep FY-end switchers' history
            r = rows.setdefault(t, {})
            lk = fund_trends.lender_kind(t, g)
            if lk:
                r["lender_kind"] = lk
            col = lambda f: g[f].dropna() if f in g else pd.Series(dtype=float)
            roce, opm = col("roce"), col("opm")
            if len(roce):
                r["roce"] = round(float(roce.iloc[-1]), 1)
                r["roce3"] = round(float(roce.tail(3).mean()), 1)
                r["roce_rising"] = bool(len(roce) >= 3 and roce.iloc[-1] > roce.iloc[-3])
            if len(opm) >= 4 and opm.tail(5).mean() > 0:
                r["opm_cv"] = round(float(opm.tail(5).std() / opm.tail(5).mean()), 2)
            # Date-aligned multi-year ratios
            cfo_s, op_s = col("cfo"), col("op")
            common_cfo = cfo_s.index.intersection(op_s.index)[-5:]
            if len(common_cfo) >= 3 and op_s.loc[common_cfo].sum() > 0:
                r["cfo_ebitda"] = round(float(cfo_s.loc[common_cfo].sum() / op_s.loc[common_cfo].sum()), 2)
            eq_cap = g["eq_cap"] if "eq_cap" in g else pd.Series(0.0, index=g.index)
            res = g["reserves"] if "reserves" in g else pd.Series(np.nan, index=g.index)
            eq = (eq_cap.fillna(0) + res).dropna()
            bor = col("borrowings")
            common_de = bor.index.intersection(eq.index)
            if len(common_de) and eq.loc[common_de[-1]] > 0:
                r["de"] = round(float(bor.loc[common_de[-1]] / eq.loc[common_de[-1]]), 2)
            cw, fa = col("cwip"), col("fixed_assets")
            common_cw = cw.index.intersection(fa.index)
            if len(common_cw) and fa.loc[common_cw[-1]] > 0:
                r["cwip_fa"] = round(float(cw.loc[common_cw[-1]] / fa.loc[common_cw[-1]]), 2)
            np_a = col("np")
            common_roe = np_a.index.intersection(eq.index)
            if len(common_roe) and eq.loc[common_roe[-1]] > 0:
                r["roe"] = round(float(np_a.loc[common_roe[-1]] / eq.loc[common_roe[-1]] * 100), 1)
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "ticker"
    return out.reset_index()


# ----------------------------------------------------------------------------
# top-down: regime, risk scale, industries
# ----------------------------------------------------------------------------
def market_regime(nifty: Optional[pd.DataFrame], breadth_pct: Optional[float]) -> Dict[str, Any]:
    """
    SIMBA regime (document Part 3-A) on Nifty month-end closes vs their 10-month SMA plus
    breadth (% of the universe above its 200-DMA). The document's main gauge is the
    Smallcap 250; Nifty 50 is what the dashboard has, so froth is judged on it.
    """
    out: Dict[str, Any] = {"regime": "UNKNOWN", "breadth": breadth_pct}
    if nifty is None or getattr(nifty, "empty", True) or breadth_pct is None:
        return out
    c = pd.to_numeric(nifty["Close"], errors="coerce").dropna()
    if getattr(c.index, "tz", None) is not None:
        c.index = c.index.tz_localize(None)
    mc = c.groupby(c.index.to_period("M")).last()
    if len(mc) < 11:
        return out
    sma = mc.rolling(10).mean()
    px, s_now, s_prev = float(c.iloc[-1]), float(sma.iloc[-1]), float(sma.iloc[-2])
    rising = s_now > s_prev
    above = px > s_now
    dist = (px / s_now - 1) * 100
    rsi_m = float(_rsi(mc).iloc[-1]) if len(mc) > 15 else np.nan
    ret12 = (px / float(mc.iloc[-13]) - 1) * 100 if len(mc) >= 13 else np.nan
    b = breadth_pct
    if b < 20 and (not np.isfinite(rsi_m) or rsi_m < 40):
        reg = "WASHOUT"
    elif not above and not rising and b < 35:
        reg = "BEAR CONTRACTION"
    elif not above:
        reg = "CORRECTION"
    elif rising and b >= 50:
        froth = sum([dist > 25, np.isfinite(ret12) and ret12 > 50, b > 80])
        reg = "FROTH" if froth >= 2 else "NORMAL BULL"
    else:
        reg = "CORRECTION"
    # Risk Scale: 2 of the document's 5 inputs exist here (breadth, distance above the 10M SMA)
    raw = (0 if b < 40 else 1 if b <= 75 else 2) + (0 if dist < 10 else 1 if dist <= 25 else 2)
    risk = int(round(1 + raw * 9 / 4))
    n_lo, n_hi = {1: (5, 8), 2: (5, 8), 3: (9, 12), 4: (9, 12), 5: (13, 16), 6: (13, 16),
                  7: (17, 20), 8: (17, 20), 9: (21, 25), 10: (21, 25)}[risk]
    out.update(regime=reg, nifty=px, sma10m=s_now, sma_rising=bool(rising), dist_sma=round(dist, 1),
               rsi_m=None if not np.isfinite(rsi_m) else round(rsi_m, 1),
               ret12=None if not np.isfinite(ret12) else round(ret12, 1),
               risk_scale=risk, holdings=(n_lo, n_hi))
    return out


REGIME_PTS = {"NORMAL BULL": 8, "WASHOUT": 6, "CORRECTION": 4, "FROTH": 3, "BEAR CONTRACTION": 0, "UNKNOWN": 0}
REGIME_ACTION = {
    "WASHOUT": "Build the Ghoomega watchlist aggressively -- earliest Stage-1 bases form here.",
    "BEAR CONTRACTION": "No new breakout buys. Only Earnings-Reversal leaders with RS >= 90, half size.",
    "CORRECTION": "Only A+ setups, starter positions only; keep >= 25% cash.",
    "NORMAL BULL": "Full system: all setups, full scaling.",
    "FROTH": "Stop concentrating: more stocks (toward 25), trails tightened to 20%, no story stocks.",
    "UNKNOWN": "Regime unavailable (needs Nifty history and breadth).",
}
INDUSTRY_MAP = {"UPTREND": "LEADING", "TURNING UP": "IMPROVING", "DOWNTREND": "STAGE 4"}
INDUSTRY_PTS = {"LEADING": 12, "IMPROVING": 10, "NEUTRAL": 4, "STAGE 4": 0}


def industry_stages(df: pd.DataFrame) -> Dict[str, str]:
    """ticker -> LEADING / IMPROVING / NEUTRAL / STAGE 4, from the industry-alert status ladder."""
    from utils.industry_alerts import all_sub_industry_readings
    from utils.nifty1000_list import SUB_INDUSTRY_MAP
    rd = all_sub_industry_readings(df)
    stat = dict(zip(rd["industry"], rd["status"])) if not rd.empty else {}
    return {t: INDUSTRY_MAP.get(stat.get(g), "NEUTRAL") for t, g in SUB_INDUSTRY_MAP.items()}


# ----------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------
def _b(x) -> bool:
    if x is None:
        return False
    try:
        return False if pd.isna(x) else bool(x)
    except Exception:
        return bool(x)


def _f(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return np.nan
    return x


def score_table(df: pd.DataFrame, regime: Dict[str, Any], fund: Optional[pd.DataFrame] = None,
                ind: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """The document's 100-point score, grade and hard gates, one row per stock with SIMBA fields."""
    if df is None or df.empty or "simba_stage" not in df.columns:
        return pd.DataFrame()
    x = df[df["simba_stage"].notna()].drop_duplicates(subset=["ticker"], keep="last").copy()
    if x.empty:
        return pd.DataFrame()
    if fund is not None and not fund.empty:
        f_dedup = fund.drop_duplicates(subset=["ticker"], keep="last")
        x = x.merge(f_dedup, on="ticker", how="left", suffixes=("", "_f"))
    ind = ind or {}
    core_mask = (x["extended"] != True) if "extended" in x.columns else pd.Series(True, index=x.index)
    r6 = pd.to_numeric(x["return_6m"] if "return_6m" in x.columns else pd.Series(np.nan, index=x.index), errors="coerce")
    r6_core = r6.where(core_mask)
    x["rs_rating"] = (r6_core.rank(pct=True) * 98 + 1).round(0)
    sec_pe = pd.to_numeric(x["pe"] if "pe" in x.columns else pd.Series(np.nan, index=x.index), errors="coerce")
    sec_pe = sec_pe.replace([np.inf, -np.inf], np.nan).where(lambda s: (s > 0) & (s < 500))
    sec_med = sec_pe.where(core_mask).groupby(x.get("sector", pd.Series("", index=x.index))).transform("median")
    x["pe_vs_sector"] = sec_pe / sec_med
    reg = regime.get("regime", "UNKNOWN")
    rows = []
    for _, r in x.iterrows():
        g_recent = _b(r.get("simba_g")) or (_f(r.get("simba_g_since")) <= CONF_BARS)
        m_recent = _f(r.get("simba_m_since")) <= 10
        istage = ind.get(r["ticker"], "NEUTRAL")
        er = _b(r.get("er"))
        top = REGIME_PTS.get(reg, 0) + INDUSTRY_PTS[istage]
        gh = (14 if g_recent else 0) + (3 if _b(r.get("simba_vcp")) else 0) + \
             (3 if (_f(r.get("rs_rating")) >= 80 or (_b(r.get("simba_mrs_cross")))) else 0)
        ma = 0
        if m_recent:
            ma = 12 + (3 if _f(r.get("simba_vol_x_m")) >= 3 else 0) + (2 if _b(r.get("simba_dryup")) else 0) + \
                 (2 if _b(r.get("simba_good_wc")) else 0)
        q = 0
        if er:
            q += 12 if _b(r.get("er_oplev")) else 10
        is_lender = bool(r.get("lender_kind")) and pd.notna(r.get("lender_kind"))
        roce_v = _f(r.get("roce"))
        roe_v = _f(r.get("roe"))
        if np.isfinite(roce_v):
            q += 4 if roce_v >= 20 else 0
        elif is_lender and np.isfinite(roe_v):
            q += 4 if roe_v >= 15 else 0
        q += 4 if _f(r.get("opm_cv")) <= 0.25 else 0
        pe_rel = _f(r.get("pe_vs_sector"))
        q += 4 if (np.isfinite(pe_rel) and pe_rel <= 2.0) else 0
        q = min(q, 25)
        flow = 4 if _f(r.get("promoters")) >= 60 else 0
        mtf = {3: 5, 2: 3}.get(int(_f(r.get("simba_mtf")) if np.isfinite(_f(r.get("simba_mtf"))) else 0), 0)
        total = top + gh + ma + q + flow + mtf

        px = _f(r.get("currentPrice"))
        if not np.isfinite(px):
            px = _f(r.get("price"))
        adv = _f(r.get("averageVolume")) * px
        base_low = _f(r.get("simba_base_low"))
        stop_pct = (px - base_low) / px * 100 if np.isfinite(base_low) and np.isfinite(px) and px > 0 else np.nan
        gates = []
        if not (adv >= 5e7):
            gates.append("liquidity < ₹5 cr/day")
        if not (np.isfinite(px) and px >= 20):
            gates.append("price < ₹20")
        de_v, cfo_v = _f(r.get("de")), _f(r.get("cfo_ebitda"))
        if is_lender:
            if np.isfinite(roe_v) and roe_v < 8.0:
                gates.append("lender ROE < 8%")
        elif not np.isfinite(de_v) or not np.isfinite(cfo_v) or de_v > 1 or cfo_v < 0.6:
            gates.append("forensics (D/E > 1, CFO/EBITDA < 60%, or missing)")
        if reg == "BEAR CONTRACTION" and not (_f(r.get("rs_rating")) >= 90 and er):
            gates.append("bear contraction")
        if _b(r.get("simba_ext")) or _f(r.get("simba_ext_ma150")) > MAX_EXT:
            gates.append("extended")
        if not (np.isfinite(stop_pct) and 0 < stop_pct <= SL_INIT):
            gates.append("stop > 15% below")
        grade = "A+" if total >= 80 else "A" if total >= 65 else "B" if total >= 50 else "—"
        if gates and grade != "—":
            grade = f"{grade} (gated)"
        rows.append({"ticker": r["ticker"], "score": total, "grade": grade, "gates": "; ".join(gates),
                     "pts_topdown": top, "pts_ghoomega": gh, "pts_machayega": ma, "pts_quality": q,
                     "pts_float": flow, "pts_mtf": mtf, "industry_stage": istage, "stop_pct": stop_pct})
    s = pd.DataFrame(rows)
    return x.merge(s, on="ticker", how="left").sort_values("score", ascending=False)


# ----------------------------------------------------------------------------
# SIMBA v2 (Empirically Backtested 2019-2026: 147,935 causal checkpoints)
# ----------------------------------------------------------------------------
def g_core_from_bits(bits: Any) -> bool:
    """True when G2-G6 all pass (indices 1..5 of simba_g_bits); ignores G1 dormancy & G7 ext cap."""
    s = str(bits or "").strip()
    return len(s) >= 6 and s[1:6] == "11111"


def g_core_bits_str(bits: Any) -> str:
    """Return G2-G6 bit substring (5 chars) or empty string if unavailable."""
    s = str(bits or "").strip()
    return s[1:6] if len(s) >= 6 else ""


def caution_v2(cau_v1: Any, rsi_w: Any, mrs: Any) -> int:
    """
    Backtested Bachayega caution level:
      3 = stage breach (close < flat/falling 150-DMA) -- -2.08 pp 6M (7/8 yrs negative)
      2 = weekly RSI < 50 or Mansfield RS < 0 or v1 L2 -- real warning
      0 = clean (does NOT penalize dist_days >= 4 alone, which tested +0.49 pp / 59.1% win)
    """
    c1 = _f(cau_v1)
    if np.isfinite(c1) and int(c1) >= 3:
        return 3
    rw = _f(rsi_w)
    mv = _f(mrs)
    if (np.isfinite(c1) and int(c1) == 2) or (np.isfinite(rw) and rw < 50.0) or (np.isfinite(mv) and mv < 0.0):
        return 2
    return 0


def simba_flags_row(r: Any) -> Dict[str, Any]:
    """Canonical dict of SIMBA v1 + v2 flags for a single stock row (Series or dict)."""
    g = r.get if hasattr(r, "get") else lambda k, d=None: d
    g_bits = str(g("simba_g_bits") or "")
    m_bits = str(g("simba_m_bits") or "")
    g_core = g_core_from_bits(g_bits)
    g_active = _b(g("simba_g"))
    g_since = _f(g("simba_g_since"))
    m_since = _f(g("simba_m_since"))
    si_since = _f(g("simba_si_since"))
    pp_since = _f(g("simba_pp_since"))
    stage = int(_f(g("simba_stage"))) if np.isfinite(_f(g("simba_stage"))) else None
    mtf = int(_f(g("simba_mtf"))) if np.isfinite(_f(g("simba_mtf"))) else None
    vcp = _b(g("simba_vcp"))
    dryup = _b(g("simba_dryup"))
    mrs = _f(g("simba_mrs"))
    mrs_cross = _b(g("simba_mrs_cross"))
    rsi_d, rsi_w, rsi_m = _f(g("simba_rsi_d")), _f(g("simba_rsi_w")), _f(g("simba_rsi_m"))
    ext_ma150 = _f(g("simba_ext_ma150"))
    dist_days = int(_f(g("simba_dist_days"))) if np.isfinite(_f(g("simba_dist_days"))) else None
    cau_v1 = int(_f(g("simba_caution"))) if np.isfinite(_f(g("simba_caution"))) else None
    cau_v2 = caution_v2(cau_v1, rsi_w, mrs) if (cau_v1 is not None or np.isfinite(rsi_w) or np.isfinite(mrs)) else None
    trail = _f(g("simba_trail"))
    base_range = _f(g("simba_base_range"))
    m_pivot = _f(g("simba_m_pivot"))
    vol_x_m = _f(g("simba_vol_x_m"))
    vol_x = _f(g("simba_vol_x"))

    mach_10d = bool(np.isfinite(m_since) and m_since <= 10 and stage != 4)
    si_10d = bool(np.isfinite(si_since) and si_since <= 10)
    vcp_s2_mtf3 = bool(vcp and stage == 2 and mtf == 3)
    vcp_s4_trap = bool(vcp and stage == 4)

    tags = []
    if g_core:
        tags.append("G-CORE")
    if g_active:
        tags.append("GHOO_V1")
    if vcp_s2_mtf3:
        tags.append("VCP+S2+MTF3")
    elif vcp_s4_trap:
        tags.append("VCP+S4_TRAP")
    elif vcp:
        tags.append("VCP")
    if mtf == 3:
        tags.append("MTF3")
    if mach_10d:
        tags.append("MACH<=10D")
    if si_10d:
        tags.append("SI_OPP")
    if dryup:
        tags.append("DRYUP")
    if mrs_cross:
        tags.append("MRS_CROSS")
    if cau_v2 == 3:
        tags.append("CAU_V2_L3_EXIT")
    elif cau_v2 == 2:
        tags.append("CAU_V2_L2_WARN")

    return {
        "simba_stage": stage,
        "simba_g_core": g_core,
        "simba_g_core_bits": g_core_bits_str(g_bits),
        "simba_g_bits": g_bits or None,
        "simba_g_active": g_active,
        "simba_g_since": None if not np.isfinite(g_since) else int(g_since),
        "simba_m_bits": m_bits or None,
        "simba_m_since": None if not np.isfinite(m_since) else int(m_since),
        "simba_mach_10d": mach_10d,
        "simba_si_since": None if not np.isfinite(si_since) else int(si_since),
        "simba_si_10d": si_10d,
        "simba_pp_since": None if not np.isfinite(pp_since) else int(pp_since),
        "simba_mtf": mtf,
        "simba_rsi_d": None if not np.isfinite(rsi_d) else round(float(rsi_d), 1),
        "simba_rsi_w": None if not np.isfinite(rsi_w) else round(float(rsi_w), 1),
        "simba_rsi_m": None if not np.isfinite(rsi_m) else round(float(rsi_m), 1),
        "simba_vcp": vcp,
        "simba_vcp_s2_mtf3": vcp_s2_mtf3,
        "simba_vcp_s4_trap": vcp_s4_trap,
        "simba_dryup": dryup,
        "simba_base_range": None if not np.isfinite(base_range) else round(float(base_range), 2),
        "simba_m_pivot": None if not np.isfinite(m_pivot) else round(float(m_pivot), 2),
        "simba_vol_x": None if not np.isfinite(vol_x) else round(float(vol_x), 2),
        "simba_vol_x_m": None if not np.isfinite(vol_x_m) else round(float(vol_x_m), 2),
        "simba_mrs": None if not np.isfinite(mrs) else round(float(mrs), 2),
        "simba_mrs_cross": mrs_cross,
        "simba_ext_ma150": None if not np.isfinite(ext_ma150) else round(float(ext_ma150), 1),
        "simba_dist_days": dist_days,
        "simba_caution_v1": cau_v1,
        "simba_caution_v2": cau_v2,
        "simba_trail": None if not np.isfinite(trail) else int(trail),
        "simba_tags": tags,
    }


def score_table_v2(df: pd.DataFrame, regime: Dict[str, Any], fund: Optional[pd.DataFrame] = None,
                   ind: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """
    SIMBA v2 (Backtested 2019-2026) 100-point score, grade, and hard gates.
    Uses only existing `simba_*` snapshot columns -- no snapshot rebuild required.

    Weighting (max 100):
      Top-down /20     : regime + industry stage (same as v1)
      Trend & G-Core/24: G-Core (G2-G6) 16 else Stage-2 8; VCP+S2+MTF3 +6; MRS>0 +2; VCP+S4 -10 (floor 0)
      MTF RSI /18      : 3/3 -> 18, 2/3 -> 10, 1/3 -> 3, 0/3 -> 0
      Machayega /13    : m_since<=10 & stage!=4 -> 10, +3 if vol_x_m>=3 or dryup
      Quality /21      : scaled from v1's 25-pt earnings+quality block (max 21)
      Float /4         : promoters >= 60% -> 4

    Hard gates v2: liquidity < Rs 5 Cr/d, price < Rs 20, forensics (D/E>1 / CFO<60% / lender ROE<8%),
                   bear contraction (unless RS>=90 + ER), Stage-4, Caution v2 L3 (< falling 150D),
                   VCP + Stage-4 trap. Dropped: extended (G7) and stop > 15%.
    """
    if df is None or df.empty or "simba_stage" not in df.columns:
        return pd.DataFrame()
    x = df[df["simba_stage"].notna()].drop_duplicates(subset=["ticker"], keep="last").copy()
    if x.empty:
        return pd.DataFrame()
    if fund is not None and not fund.empty:
        f_dedup = fund.drop_duplicates(subset=["ticker"], keep="last")
        x = x.merge(f_dedup, on="ticker", how="left", suffixes=("", "_f"))
    ind = ind or {}
    core_mask = (x["extended"] != True) if "extended" in x.columns else pd.Series(True, index=x.index)
    r6 = pd.to_numeric(x["return_6m"] if "return_6m" in x.columns else pd.Series(np.nan, index=x.index), errors="coerce")
    x["rs_rating"] = (r6.where(core_mask).rank(pct=True) * 98 + 1).round(0)
    sec_pe = pd.to_numeric(x["pe"] if "pe" in x.columns else pd.Series(np.nan, index=x.index), errors="coerce")
    sec_pe = sec_pe.replace([np.inf, -np.inf], np.nan).where(lambda s: (s > 0) & (s < 500))
    sec_med = sec_pe.where(core_mask).groupby(x.get("sector", pd.Series("", index=x.index))).transform("median")
    x["pe_vs_sector"] = sec_pe / sec_med

    reg = regime.get("regime", "UNKNOWN")
    rows = []
    for _, r in x.iterrows():
        fl = simba_flags_row(r)
        stage = fl["simba_stage"]
        g_core = fl["simba_g_core"]
        mtf_n = fl["simba_mtf"] or 0
        vcp_s2_mtf3 = fl["simba_vcp_s2_mtf3"]
        vcp_s4_trap = fl["simba_vcp_s4_trap"]
        mrs_v = _f(r.get("simba_mrs"))
        m_recent = fl["simba_mach_10d"]
        cau_v2 = fl["simba_caution_v2"] if fl["simba_caution_v2"] is not None else 0
        istage = ind.get(r["ticker"], "NEUTRAL")
        er = _b(r.get("er"))

        top = REGIME_PTS.get(reg, 0) + INDUSTRY_PTS[istage]
        trend = (16 if g_core else (8 if stage == 2 else 0)) + (6 if vcp_s2_mtf3 else 0) + (2 if (np.isfinite(mrs_v) and mrs_v > 0) else 0)
        if vcp_s4_trap:
            trend -= 10
        trend = max(0, min(24, trend))
        mtf_pts = {3: 18, 2: 10, 1: 3}.get(mtf_n, 0)
        ma = 0
        if m_recent:
            ma = 10 + (3 if (_f(r.get("simba_vol_x_m")) >= 3 or _b(r.get("simba_dryup"))) else 0)

        q_raw = 0
        if er:
            q_raw += 12 if _b(r.get("er_oplev")) else 10
        is_lender = bool(r.get("lender_kind")) and pd.notna(r.get("lender_kind"))
        roce_v, roe_v = _f(r.get("roce")), _f(r.get("roe"))
        if np.isfinite(roce_v):
            q_raw += 4 if roce_v >= 20 else 0
        elif is_lender and np.isfinite(roe_v):
            q_raw += 4 if roe_v >= 15 else 0
        q_raw += 4 if _f(r.get("opm_cv")) <= 0.25 else 0
        pe_rel = _f(r.get("pe_vs_sector"))
        q_raw += 4 if (np.isfinite(pe_rel) and pe_rel <= 2.0) else 0
        q_raw = min(q_raw, 25)
        q = min(21, int(round(q_raw * 21.0 / 25.0)))
        flow = 4 if _f(r.get("promoters")) >= 60 else 0

        total = int(top + trend + mtf_pts + ma + q + flow)
        # Pure technical sub-score (out of 55) used for apples-to-apples 2019-2026 shadow backtest
        tech_score = int(trend + mtf_pts + ma)

        px = _f(r.get("currentPrice"))
        if not np.isfinite(px):
            px = _f(r.get("price"))
        adv = _f(r.get("averageVolume")) * px
        base_low = _f(r.get("simba_base_low"))
        stop_pct = (px - base_low) / px * 100 if np.isfinite(base_low) and np.isfinite(px) and px > 0 else np.nan

        gates = []
        if not (adv >= 5e7):
            gates.append("liquidity < ₹5 cr/day")
        if not (np.isfinite(px) and px >= 20):
            gates.append("price < ₹20")
        de_v, cfo_v = _f(r.get("de")), _f(r.get("cfo_ebitda"))
        if is_lender:
            if np.isfinite(roe_v) and roe_v < 8.0:
                gates.append("lender ROE < 8%")
        elif not np.isfinite(de_v) or not np.isfinite(cfo_v) or de_v > 1 or cfo_v < 0.6:
            gates.append("forensics (D/E > 1, CFO/EBITDA < 60%, or missing)")
        if reg == "BEAR CONTRACTION" and not (_f(r.get("rs_rating")) >= 90 and er):
            gates.append("bear contraction")
        if stage == 4:
            gates.append("Stage-4 declining")
        if cau_v2 == 3:
            gates.append("Caution v2 L3 (< falling 150D)")
        if vcp_s4_trap:
            gates.append("VCP + Stage-4 trap")

        grade = "A+" if total >= 75 else "A" if total >= 60 else "B" if total >= 45 else "—"
        if gates and grade != "—":
            grade = f"{grade} (gated)"
        rows.append({
            "ticker": r["ticker"],
            "score": total,
            "tech_score": tech_score,
            "grade": grade,
            "gates": "; ".join(gates),
            "pts_topdown": top,
            "pts_trend": trend,
            "pts_mtf": mtf_pts,
            "pts_machayega": ma,
            "pts_quality": q,
            "pts_float": flow,
            "industry_stage": istage,
            "stop_pct": stop_pct,
            "g_core": g_core,
            "g_core_bits": fl["simba_g_core_bits"],
            "vcp_s2_mtf3": vcp_s2_mtf3,
            "vcp_s4_trap": vcp_s4_trap,
            "caution_v2": cau_v2,
            "mach_10d": m_recent,
            "si_10d": fl["simba_si_10d"],
            "simba_tags_str": " · ".join(fl["simba_tags"]),
        })
    s = pd.DataFrame(rows)
    return x.merge(s, on="ticker", how="left").sort_values(["score", "tech_score"], ascending=[False, False])
