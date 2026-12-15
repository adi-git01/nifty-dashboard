"""
Shared capture-metrics framework (Phase 2 ground-truth benchmarking).
All signal evaluation in Phases 3-5 goes through these functions.

Oracle entry T_entry = winner trough; oracle exit T_exit = winner peak.
Entry capture  = (peak_px - entry_px) / (peak_px - trough_px)   [1.0 = caught the bottom]
% missed       = (entry_px - trough_px) / (peak_px - trough_px)
Entry lead/lag = trading days of first signal fire minus trough (negative = early)
Exit giveback  = (peak_px - exit_px) / (peak_px - trough_px)     [0.0 = sold the top]
"""
import numpy as np
import pandas as pd


def load_panel_by_ticker(path="data_cache/features_panel.parquet"):
    p = pd.read_parquet(path)
    p["date"] = pd.to_datetime(p["date"])
    return {tk: g.sort_values("date").set_index("date") for tk, g in p.groupby("ticker", sort=False)}


def entry_capture(pbt, winners, signal_col, pre_days=21):
    """First fire of signal in [trough-pre_days, peak]; capture if caught."""
    rows = []
    for _, w in winners.iterrows():
        g = pbt.get(w["ticker"])
        if g is None or signal_col not in g.columns:
            continue
        t0 = pd.Timestamp(w["trough_date"]); t1 = pd.Timestamp(w["peak_date"])
        lo = t0 - pd.Timedelta(days=pre_days * 1.6)
        seg = g.loc[(g.index >= lo) & (g.index <= t1)]
        if seg.empty:
            continue
        fired = seg[seg[signal_col] == 1]
        rng = w["peak_px"] - w["trough_px"]
        if fired.empty or rng <= 0:
            rows.append(dict(ticker=w["ticker"], fired=0, lead_days=np.nan,
                             pct_missed=np.nan, capture=0.0, archetype=w["archetype"]))
            continue
        ts = fired.index[0]; epx = fired.iloc[0]["close"]
        lead = int(np.busday_count(t0.date(), ts.date()))
        capture = (w["peak_px"] - epx) / rng
        rows.append(dict(ticker=w["ticker"], fired=1, lead_days=lead,
                         pct_missed=float((epx - w["trough_px"]) / rng),
                         capture=float(np.clip(capture, -1, 1.5)), archetype=w["archetype"]))
    return pd.DataFrame(rows)


def exit_capture(pbt, winners, signal_col, post_days=180):
    """First fire of exit signal at/after peak within post_days; measures giveback."""
    rows = []
    for _, w in winners.iterrows():
        g = pbt.get(w["ticker"])
        if g is None or signal_col not in g.columns:
            continue
        t1 = pd.Timestamp(w["peak_date"]); hi = t1 + pd.Timedelta(days=post_days * 1.6)
        seg = g.loc[(g.index >= t1) & (g.index <= hi)]
        rng = w["peak_px"] - w["trough_px"]
        if seg.empty or rng <= 0:
            continue
        fired = seg[seg[signal_col] == 1]
        if fired.empty:
            rows.append(dict(ticker=w["ticker"], fired=0, lag_days=np.nan, giveback=np.nan))
            continue
        ts = fired.index[0]; xpx = fired.iloc[0]["close"]
        lag = int(np.busday_count(t1.date(), ts.date()))
        rows.append(dict(ticker=w["ticker"], fired=1, lag_days=lag,
                         giveback=float((w["peak_px"] - xpx) / rng)))
    return pd.DataFrame(rows)


def false_positive_rate(pbt, controls, signal_col, window=21):
    """Fraction of control (failed-move) events where signal fires within +/- window."""
    hits = 0; n = 0
    for _, k in controls.iterrows():
        g = pbt.get(k["ticker"])
        if g is None or signal_col not in g.columns:
            continue
        e = pd.Timestamp(k["event_date"])
        seg = g.loc[(g.index >= e - pd.Timedelta(days=window * 1.6)) &
                    (g.index <= e + pd.Timedelta(days=window * 1.6))]
        if seg.empty:
            continue
        n += 1
        if (seg[signal_col] == 1).any():
            hits += 1
    return hits / n if n else np.nan, n


def univariate_scorecard(pbt, winners, controls, signal_col, kind="entry"):
    """One row: fire rate, capture/giveback, lead/lag, false-positive, SNR lift."""
    fp, n_ctrl = false_positive_rate(pbt, controls, signal_col)
    if kind == "entry":
        ec = entry_capture(pbt, winners, signal_col)
        if ec.empty:
            return None
        fire = ec["fired"].mean()
        d = dict(signal=signal_col, kind="entry", n_win=len(ec),
                 fire_rate=round(fire, 3),
                 med_capture=round(ec.loc[ec.fired == 1, "capture"].median(), 3) if fire else np.nan,
                 med_pct_missed=round(ec.loc[ec.fired == 1, "pct_missed"].median(), 3) if fire else np.nan,
                 med_lead_days=round(ec.loc[ec.fired == 1, "lead_days"].median(), 1) if fire else np.nan,
                 fp_rate=round(fp, 3), snr_lift=round(fire / fp, 2) if fp and fp > 0 else np.nan)
    else:
        xc = exit_capture(pbt, winners, signal_col)
        if xc.empty:
            return None
        fire = xc["fired"].mean()
        d = dict(signal=signal_col, kind="exit", n_win=len(xc),
                 fire_rate=round(fire, 3),
                 med_giveback=round(xc.loc[xc.fired == 1, "giveback"].median(), 3) if fire else np.nan,
                 med_lag_days=round(xc.loc[xc.fired == 1, "lag_days"].median(), 1) if fire else np.nan,
                 fp_rate=round(fp, 3))
    return d
