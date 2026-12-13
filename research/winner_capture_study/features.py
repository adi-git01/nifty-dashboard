"""
Causal feature engine. For every ticker/day, compute features using ONLY data
available at the close of day t (no lookahead). Produces data_cache/features_panel.parquet.

Two groups:
  (A) Faithful reconstructions of EXISTING dashboard signals (for Phase-3 audit)
  (B) NOVEL candidate features (for Phase-4 discovery)

Reconstruction sources (production code):
  trend_score     -> utils/scoring.py calculate_trend_metrics
  comp_rs         -> utils/fast_data_engine.py  (0.10*rs1w + 0.50*rs1m + 0.40*rs3m), rs = ret - nifty_ret
  dist_52w        -> (close-high252)/high252*100
  volume_score    -> scoring.py fallback vol-ratio (10d vs ~3m) normalized 0.7->0,1.0->5,1.5->10 + up/down adj
  A/B turnaround  -> utils/advanced_scanners.py find_turnaround_catalysts
  RS divergence   -> utils/advanced_scanners.py find_rs_divergence
"""
import numpy as np
import pandas as pd
import config as C


def _trend_score(close, ma50, ma200, high52, low52):
    """Vectorised reconstruction of scoring.calculate_trend_metrics (0-100)."""
    score = pd.Series(50.0, index=close.index)
    score += np.where(ma50 > 0, np.where(close > ma50, 15, -10), 0)
    score += np.where(ma200 > 0, np.where(close > ma200, 15, -15), 0)
    score += np.where((ma50 > 0) & (ma200 > 0), np.where(ma50 > ma200, 10, -5), 0)
    rng = (high52 - low52)
    pos = np.where(rng > 0, (close - low52) / rng.replace(0, np.nan), 0.5)
    score += ((pos - 0.5) * 30).astype(float).round()
    dist_hi = np.where(high52 > 0, (close - high52) / high52 * 100, 0)
    score += np.where(dist_hi > -5, 10, np.where(dist_hi < -30, -10, 0))
    return score.clip(0, 100)


def _norm_vol(ratio):
    """scoring.py fallback volume normalisation: 0.7x->0, 1.0x->5, 1.5x->10."""
    r = ratio
    out = np.where(r <= 0.7, 0.0,
          np.where(r >= 1.5, 10.0,
          np.where(r < 1.0, (r - 0.7) / 0.3 * 5.0, 5.0 + (r - 1.0) / 0.5 * 5.0)))
    return out


def build_panel():
    px = pd.read_parquet("data_cache/prices_long.parquet")
    nf = pd.read_parquet("data_cache/nifty.parquet")
    nf = nf.sort_values("date")
    nf["nret_1w"] = nf["nifty_close"].pct_change(5) * 100
    nf["nret_1m"] = nf["nifty_close"].pct_change(21) * 100
    nf["nret_3m"] = nf["nifty_close"].pct_change(63) * 100
    nf["nifty_chg"] = nf["nifty_close"].pct_change() * 100

    px = px.merge(nf, on="date", how="left").sort_values(["ticker", "date"])
    out = []
    for tk, g in px.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        if len(g) < 60:
            continue
        c, h, l, v = g["close"], g["high"], g["low"], g["volume"]
        # --- moving averages / 52w ---
        g["ma20"] = c.rolling(20).mean()
        g["ma50"] = c.rolling(50).mean()
        g["ma200"] = c.rolling(200, min_periods=120).mean()
        g["ema10"] = c.ewm(span=10, adjust=False).mean()
        g["ema21"] = c.ewm(span=21, adjust=False).mean()
        g["high252"] = h.rolling(252, min_periods=60).max()
        g["low252"] = l.rolling(252, min_periods=60).min()
        g["dist_52w"] = (c - g["high252"]) / g["high252"] * 100
        g["dist_ma50"] = (c - g["ma50"]) / g["ma50"] * 100
        g["dist_ma200"] = (c - g["ma200"]) / g["ma200"] * 100
        # --- returns ---
        g["change_p"] = c.pct_change() * 100
        g["ret_1w"] = c.pct_change(5) * 100
        g["ret_1m"] = c.pct_change(21) * 100
        g["ret_3m"] = c.pct_change(63) * 100
        g["ret_6m"] = c.pct_change(126) * 100
        g["ret_12m"] = c.pct_change(252) * 100
        # --- trend score + comp_rs ---
        g["trend_score"] = _trend_score(c, g["ma50"].fillna(0), g["ma200"].fillna(0),
                                        g["high252"].fillna(0), g["low252"].fillna(0))
        g["ts_pre"] = g["trend_score"].shift(1)
        g["ts_gain_1d"] = g["trend_score"] - g["ts_pre"]
        rs1w = g["ret_1w"] - g["nret_1w"]; rs1m = g["ret_1m"] - g["nret_1m"]; rs3m = g["ret_3m"] - g["nret_3m"]
        g["rs_1m"] = rs1m
        g["comp_rs"] = 0.10 * rs1w + 0.50 * rs1m + 0.40 * rs3m
        # --- volume score (fallback reconstruction) ---
        vr = v.rolling(10).mean() / v.rolling(63).mean()
        vs = pd.Series(_norm_vol(vr.values), index=g.index)
        vs = np.where((vr > 1.15) & (g["ret_1m"] > 0), np.minimum(vs + 1.0, 10),
             np.where((vr > 1.3) & (g["ret_1m"] < -5), np.maximum(vs - 1.5, 0), vs))
        g["vol_ratio"] = vr
        g["volume_score"] = vs
        # --- ATR / volatility ---
        tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        g["atr14"] = tr.rolling(14).mean()
        g["atr_pct"] = g["atr14"] / c * 100
        g["vol_21"] = g["change_p"].rolling(21).std()
        # --- existing signal flags ---
        g["sig_rs_div"] = ((g["change_p"] > 0.3) & (g["nifty_chg"] < -0.3) & (g["dist_52w"] >= -20)).astype(int)
        g["sig_patA"] = ((g["change_p"] >= 5) & (g["volume_score"] >= 7) & (g["dist_52w"] < -20) & (g["ts_pre"] < 80)).astype(int)
        g["sig_patB"] = ((g["ts_gain_1d"] >= 20) & (g["volume_score"] >= 6) & (g["dist_52w"] < -20) & (g["ts_pre"] < 55) & (g["change_p"] >= 2.5)).astype(int)
        g["sig_golden"] = ((g["ma50"] > g["ma200"]) & (g["ma50"].shift(1) <= g["ma200"].shift(1))).astype(int)
        g["sig_ts_up"] = (g["trend_score"] >= 60).astype(int)
        g["sig_near_high"] = (g["dist_52w"] >= -8).astype(int)
        # --- Weinstein-style stage ---
        ma200_slope = g["ma200"].diff(21)
        g["stage"] = np.select(
            [(c > g["ma200"]) & (ma200_slope > 0) & (c > g["ma50"]),
             (c < g["ma200"]) & (ma200_slope < 0),
             (c > g["ma200"]) & (ma200_slope <= 0)],
            [2, 4, 3], default=1)

        # ================= NOVEL FEATURES (Phase 4) =================
        # B1: base & ignition microstructure
        mb = c.rolling(20).mean(); sb = c.rolling(20).std()
        g["bbw"] = (4 * sb) / mb * 100                       # Bollinger band width %
        g["bbw_rank"] = g["bbw"].rolling(126).rank(pct=True)  # low = compressed base
        updv = v.where(g["change_p"] > 0, 0.0).rolling(20).sum()
        dnv = v.where(g["change_p"] < 0, 0.0).rolling(20).sum()
        g["ud_vol_asym"] = updv / dnv.replace(0, np.nan)       # >1 = quiet accumulation
        rs_line = c / g["nifty_close"]
        g["rs_line_nh"] = (rs_line >= rs_line.rolling(63).max() * 0.999).astype(int)
        price_nh = (c >= c.rolling(63).max() * 0.999).astype(int)
        g["rs_leads_price"] = ((g["rs_line_nh"] == 1) & (price_nh == 0)).astype(int)
        rng10 = ((h - l) / c).rolling(10).mean()
        g["range_contraction_z"] = (rng10 - rng10.rolling(252).mean()) / rng10.rolling(252).std()
        dn_vol_max10 = v.where(g["change_p"] < 0, 0.0).rolling(10).max()
        g["pocket_pivot"] = ((g["change_p"] > 0) & (v > dn_vol_max10) & (c > g["ema10"])).astype(int)
        g["gap_thrust"] = (g["open"] - c.shift(1)) / c.shift(1) * 100
        # high-tight-flag proxy: +50% in 8w then 3w tight
        up8 = c.pct_change(40) * 100
        tight3 = g["change_p"].rolling(15).std()
        g["htf"] = ((up8 >= 50) & (tight3 < tight3.rolling(252).median())).astype(int)
        # B3: exhaustion / exit forensics
        g["ext_z50"] = (g["dist_ma50"] - g["dist_ma50"].rolling(252).mean()) / g["dist_ma50"].rolling(252).std()
        g["ext_z200"] = (g["dist_ma200"] - g["dist_ma200"].rolling(252).mean()) / g["dist_ma200"].rolling(252).std()
        volz = (v - v.rolling(50).mean()) / v.rolling(50).std()
        g["climax_churn"] = ((volz > 2) & (g["change_p"].abs() < 1.5)).astype(int)
        ext_run = g["ret_3m"] > 40
        g["char_break"] = ((c < g["ema21"]) & (c.shift(1) >= g["ema21"].shift(1)) & ext_run).astype(int)
        g["rs_accel"] = g["rs_1m"].diff(5)                      # RS 2nd-derivative proxy
        out.append(g)

    panel = pd.concat(out, ignore_index=True)

    # ---- cross-sectional sector-wave features (needs the full panel) ----
    uni = pd.read_csv(C.UNIVERSE_CSV)[["Ticker", "Sub_Industry"]].rename(columns={"Ticker": "ticker"})
    panel = panel.merge(uni, on="ticker", how="left")
    panel["above_ma50"] = (panel["close"] > panel["ma50"]).astype(int)
    # sector breadth = % of sub-industry names above MA50 per day
    br = panel.groupby(["date", "Sub_Industry"])["above_ma50"].transform("mean") * 100
    panel["sector_breadth"] = br
    panel = panel.sort_values(["ticker", "date"])
    panel["sector_breadth_thrust"] = panel.groupby("ticker")["sector_breadth"].diff(10)
    # sector RS leader: rank comp_rs within sub-industry each day
    panel["sector_rs_rank"] = panel.groupby(["date", "Sub_Industry"])["comp_rs"].rank(ascending=False)
    panel["is_sector_leader"] = (panel["sector_rs_rank"] <= 1).astype(int)

    panel.to_parquet("data_cache/features_panel.parquet", index=False)
    print(f"[features] panel rows={len(panel)} tickers={panel.ticker.nunique()} cols={panel.shape[1]}")
    return panel


if __name__ == "__main__":
    build_panel()
