"""
Pattern engine — statistical "situations" + stock-specific chart-history analogs.

Three layers, all pure pandas (no Streamlit), shared by the dashboard tab, the CLI
(pattern_cli.py) and the library builder (build_pattern_library.py):

1. SITUATIONS: named, causal chart states (e.g. "uptrend pause 3-6% below 50-DMA").
   build_pattern_library.py measures every situation across the liquid Nifty-1000,
   per market-cap bucket, and writes data/pattern_library_stats.csv.
2. current_flags(): which situations a stock is in *today*, joined to the library stats
   for its cap bucket, so the UI can say "mid-caps in this state reclaimed the 50-DMA
   within 20 sessions 68% of the time (n=1,240)".
3. find_analogs(): nearest-neighbour search over the stock's OWN history for days whose
   trend/momentum/volume/regime state looks like today, with how each analog fared
   and how today differs from it.

Every state feature is computed from data available at the close of day t. Forward
outcomes (used only for statistics, never as features) are measured close(t) -> later.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB_STATS = os.path.join(ROOT, "data", "pattern_library_stats.csv")
LIB_FLAGS = os.path.join(ROOT, "data", "pattern_flags_latest.csv")
FUND_CACHE = os.path.join(ROOT, "data", "fundamentals_cache.csv")

COOLDOWN = 15            # sessions between counted events of the same situation per stock
MIN_TURNOVER_CR = 1.0    # liquidity floor (63d median daily turnover, Rs crore)

# Market-cap buckets (Rs crore), roughly aligned to AMFI large/mid cut-offs.
CAP_BUCKETS = [(100_000, "Large (>₹1L cr)"), (30_000, "Mid (₹30k–1L cr)"),
               (5_000, "Small (₹5k–30k cr)"), (0, "Micro (<₹5k cr)")]


def cap_bucket(mcap_cr):
    if mcap_cr is None or not np.isfinite(mcap_cr) or mcap_cr <= 0:
        return "Unknown"
    for floor, name in CAP_BUCKETS:
        if mcap_cr >= floor:
            return name
    return "Unknown"


# --------------------------------------------------------------------------- features
def _rsi(c: pd.Series, n=14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def add_features(df: pd.DataFrame, nifty: pd.Series | None = None,
                 deliv: pd.DataFrame | None = None) -> pd.DataFrame:
    """df: one ticker, DatetimeIndex, columns open/high/low/close/volume. Returns copy with
    causal state features + forward outcomes (fwd_* / mae / mfe / situation extras).
    deliv: optional NSE bhavcopy panel (utils.bhavcopy.load_symbol) adding delivery features."""
    d = df.sort_index().copy()
    c, h, l, o, v = d["close"], d["high"], d["low"], d["open"], d["volume"].astype(float)
    d["ma20"], d["ma50"], d["ma200"] = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    d["d50"], d["d200"] = c / d["ma50"] - 1, c / d["ma200"] - 1
    d["ma50_slope"] = d["ma50"] / d["ma50"].shift(20) - 1
    d["high252"] = c.rolling(252, min_periods=120).max()
    d["dd"] = c / d["high252"] - 1
    for k in (5, 21, 63, 126, 252):
        d[f"ret{k}"] = c / c.shift(k) - 1
    d["vavg50"] = v.rolling(50).mean().shift(1)
    d["vratio"] = v.rolling(20).mean() / v.rolling(63).mean()
    d["vratio10"] = v.rolling(10).mean() / v.rolling(63).mean()
    d["vol20"] = c.pct_change().rolling(20).std() * np.sqrt(252)
    d["volrel"] = d["vol20"] / d["vol20"].rolling(252, min_periods=120).median()
    d["rsi14"] = _rsi(c)
    bbw = 4 * c.rolling(20).std() / d["ma20"]
    d["bbw_rank"] = bbw.rolling(252, min_periods=120).rank(pct=True)
    d["above50_60"] = (c > d["ma50"]).astype(float).rolling(60).sum().shift(1)
    d["below200_120"] = (c < d["ma200"]).astype(float).rolling(120).sum().shift(1)
    d["turnover_cr"] = (c * v).rolling(63, min_periods=40).median() / 1e7
    nh = c >= c.rolling(252, min_periods=120).max()
    last_nh = pd.Series(np.where(nh, np.arange(len(d)), np.nan), index=d.index).ffill().shift(1)
    d["days_since_nh"] = np.arange(len(d)) - last_nh
    d["is_nh"] = nh
    if nifty is not None:
        n = nifty.reindex(d.index).ffill()
        d["nifty_d200"] = n / n.rolling(200).mean() - 1
        d["rs63"] = d["ret63"] - (n / n.shift(63) - 1)
    else:
        d["nifty_d200"] = np.nan
        d["rs63"] = np.nan

    # ---- NSE bhavcopy delivery / participation (2020+ only; NaN elsewhere) ----
    if deliv is not None and not deliv.empty:
        b = deliv.reindex(d.index)
        dp, dq = b["deliv_per"].astype(float), b["deliv_qty"].astype(float)
        d["deliv_per"] = dp
        d["deliv20"] = dp.rolling(20, min_periods=10).mean()
        d["deliv_rel"] = d["deliv20"] / dp.rolling(252, min_periods=120).median()
        d["dqty_ratio"] = dq.rolling(20, min_periods=10).mean() / dq.rolling(63, min_periods=40).mean()
        tsz = b["turnover_lacs"].astype(float) * 1e5 / b["trades"].replace(0, np.nan)
        d["ticket_rel"] = tsz.rolling(20, min_periods=10).mean() / tsz.rolling(252, min_periods=120).median()
    else:
        for col in ("deliv_per", "deliv20", "deliv_rel", "dqty_ratio", "ticket_rel"):
            d[col] = np.nan

    # ---- forward outcomes (statistics only) ----
    for k in (21, 63, 126):
        d[f"fwd{k}"] = c.shift(-k) / c - 1
    rev_low = l[::-1].rolling(63, min_periods=40).min()[::-1].shift(-1)
    rev_high = h[::-1].rolling(63, min_periods=40).max()[::-1].shift(-1)
    d["mae63"], d["mfe63"] = rev_low / c - 1, rev_high / c - 1
    d["mae21"] = l[::-1].rolling(21, min_periods=15).min()[::-1].shift(-1) / c - 1
    above50 = (c > d["ma50"]).astype(float)
    d["x_reclaim50_20"] = above50[::-1].rolling(20, min_periods=15).max()[::-1].shift(-1)
    below200 = (c < d["ma200"]).astype(float)
    d["x_lose200_63"] = below200[::-1].rolling(63, min_periods=40).max()[::-1].shift(-1)
    deep200 = (c < d["ma200"] * 0.95).astype(float)
    d["x_break200_63"] = deep200[::-1].rolling(63, min_periods=40).max()[::-1].shift(-1)
    prev_close = c.shift(1)
    d["x_gapfill_20"] = ((l[::-1].rolling(20, min_periods=15).min()[::-1].shift(-1)) <= prev_close).astype(float)
    d["x_dd10_21"] = (d["mae21"] <= -0.10).astype(float)
    # forward columns are NaN where future data does not exist
    for col in ("x_reclaim50_20", "x_lose200_63", "x_break200_63", "x_gapfill_20", "x_dd10_21"):
        d.loc[d["fwd21"].isna(), col] = np.nan
    return d


# --------------------------------------------------------------------------- situations
def _uptrend(d):
    return (d["ma50"] > d["ma200"]) & (d["close"] > d["ma200"]) & (d["ret126"] >= 0.15) & (d["above50_60"] >= 40)


SITUATIONS = [
    dict(id="pause50_0_3", group="Uptrend pause below 50-DMA", name="Pause 0–3% below 50-DMA",
         desc="Established uptrend (50>200-DMA, +15% over 6m, above 50-DMA ≥40 of last 60 sessions); "
              "close now 0–3% below the 50-DMA.",
         fn=lambda d: _uptrend(d) & (d["d50"] < 0) & (d["d50"] >= -0.03),
         extras=["x_reclaim50_20", "x_lose200_63"]),
    dict(id="pause50_3_6", group="Uptrend pause below 50-DMA", name="Pause 3–6% below 50-DMA",
         desc="Same uptrend filter; close 3–6% below the 50-DMA.",
         fn=lambda d: _uptrend(d) & (d["d50"] < -0.03) & (d["d50"] >= -0.06),
         extras=["x_reclaim50_20", "x_lose200_63"]),
    dict(id="pause50_6_10", group="Uptrend pause below 50-DMA", name="Pause 6–10% below 50-DMA",
         desc="Same uptrend filter; close 6–10% below the 50-DMA.",
         fn=lambda d: _uptrend(d) & (d["d50"] < -0.06) & (d["d50"] >= -0.10),
         extras=["x_reclaim50_20", "x_lose200_63"]),
    dict(id="pause50_10p", group="Uptrend pause below 50-DMA", name="Break >10% below 50-DMA",
         desc="Same uptrend filter; close more than 10% below the 50-DMA (still above 200-DMA).",
         fn=lambda d: _uptrend(d) & (d["d50"] < -0.10),
         extras=["x_reclaim50_20", "x_lose200_63"]),
    dict(id="below50_above200", group="Uptrend pause below 50-DMA", name="3–10% below 50-DMA, above 200-DMA (any trend)",
         desc="Looser companion to the pause family: close 3–10% below the 50-DMA and above the 200-DMA, "
              "with no requirement that the prior trend was strong.",
         fn=lambda d: (d["d50"] < -0.03) & (d["d50"] >= -0.10) & (d["close"] > d["ma200"]),
         extras=["x_reclaim50_20", "x_lose200_63"]),
    dict(id="pullback200", group="Trend support", name="Pullback to 200-DMA in uptrend",
         desc="50-DMA above 200-DMA, stock was +25% over 12m, close within ±3% of the 200-DMA.",
         fn=lambda d: (d["ma50"] > d["ma200"]) & (d["d200"].abs() <= 0.03) & (d["ret252"] >= 0.25),
         extras=["x_break200_63"]),
    dict(id="reclaim200", group="Trend support", name="Reclaim 200-DMA after long downtrend",
         desc="First close above the 200-DMA after ≥100 of the prior 120 sessions below it.",
         fn=lambda d: (d["close"] > d["ma200"]) & (d["close"].shift(1) <= d["ma200"].shift(1)) & (d["below200_120"] >= 100),
         extras=["x_break200_63"]),
    dict(id="death_cross", group="Trend support", name="Death cross (50 below 200-DMA)",
         desc="50-DMA crosses below the 200-DMA today.",
         fn=lambda d: (d["ma50"] < d["ma200"]) & (d["ma50"].shift(1) >= d["ma200"].shift(1)),
         extras=[]),
    dict(id="first_52wh", group="Breakouts", name="First 52-week high after ≥6-month base",
         desc="Close at a 252-day high; previous 252-day-high close was ≥120 sessions ago.",
         fn=lambda d: d["is_nh"] & (d["days_since_nh"] >= 120),
         extras=["x_dd10_21"]),
    dict(id="gap_up_vol", group="Breakouts", name="High-volume gap-up (results-type)",
         desc="Open ≥5% above prior close on ≥3× 50-day volume, closes at/above the open.",
         fn=lambda d: (d["open"] / d["close"].shift(1) - 1 >= 0.05) & (d["volume"] >= 3 * d["vavg50"]) & (d["close"] >= d["open"]),
         extras=["x_gapfill_20"]),
    dict(id="squeeze", group="Bases", name="Volatility squeeze in uptrend",
         desc="Bollinger bandwidth in the tightest 10% of its 1-year range, above a rising 200-DMA.",
         fn=lambda d: (d["bbw_rank"] <= 0.10) & (d["close"] > d["ma200"]) & (d["ma50"] > d["ma200"]),
         extras=["x_dd10_21"]),
    dict(id="dryup_pullback", group="Bases", name="Quiet pullback (volume dry-up)",
         desc="Uptrend (50>200-DMA), 8–20% off the 20-day high, 10-day volume ≤75% of 63-day average.",
         fn=lambda d: (d["ma50"] > d["ma200"]) & (d["close"] / d["close"].rolling(20).max() - 1 <= -0.08)
                      & (d["close"] / d["close"].rolling(20).max() - 1 >= -0.20) & (d["vratio10"] <= 0.75),
         extras=["x_reclaim50_20"]),
    dict(id="oversold_up", group="Mean reversion", name="Oversold (RSI<30) above 200-DMA",
         desc="RSI(14) below 30 while the close is still above the 200-DMA.",
         fn=lambda d: (d["rsi14"] < 30) & (d["close"] > d["ma200"]),
         extras=["x_reclaim50_20"]),
    dict(id="extended50", group="Mean reversion", name="Stretched ≥25% above 50-DMA",
         desc="Close at least 25% above the 50-DMA.",
         fn=lambda d: d["d50"] >= 0.25,
         extras=["x_dd10_21"]),
    dict(id="deliv_accum", group="Delivery (NSE bhavcopy)", name="Delivery surge on an up-move",
         desc="Delivered quantity (20d avg) ≥1.8× its 63d avg, delivery % ≥1.2× its 1-year norm, and +5% over 1 month "
              "— genuine buying, not intraday churn. Data from 2020.",
         fn=lambda d: (d["dqty_ratio"] >= 1.8) & (d["deliv_rel"] >= 1.2) & (d["ret21"] >= 0.05),
         extras=["x_dd10_21"]),
    dict(id="deliv_distrib", group="Delivery (NSE bhavcopy)", name="Delivery surge on a down-move",
         desc="Same delivery surge but the stock is −5% or worse over 1 month — holders delivering out. Data from 2020.",
         fn=lambda d: (d["dqty_ratio"] >= 1.8) & (d["deliv_rel"] >= 1.2) & (d["ret21"] <= -0.05),
         extras=["x_dd10_21"]),
    dict(id="deliv_dryup_pause", group="Delivery (NSE bhavcopy)", name="50-DMA pause on falling delivery",
         desc="Uptrend pause 0–6% below the 50-DMA while delivery % runs ≤85% of its norm — the dip is traded, "
              "not delivered. Data from 2020.",
         fn=lambda d: _uptrend(d) & (d["d50"] < 0) & (d["d50"] >= -0.06) & (d["deliv_rel"] <= 0.85),
         extras=["x_reclaim50_20", "x_lose200_63"]),
    dict(id="deliv_held_pause", group="Delivery (NSE bhavcopy)", name="50-DMA pause with delivery held up",
         desc="Uptrend pause 0–6% below the 50-DMA while delivery % runs ≥1.05× its norm — holders keep taking "
              "delivery into the dip. Within 2020–26 pauses, the high-delivery third beat the low-delivery third in "
              "7 of 7 years. Data from 2020.",
         fn=lambda d: _uptrend(d) & (d["d50"] < 0) & (d["d50"] >= -0.06) & (d["deliv_rel"] >= 1.05),
         extras=["x_reclaim50_20", "x_lose200_63"]),
    dict(id="capitulation", group="Mean reversion", name="Capitulation day in deep drawdown",
         desc="≥40% below the 52-week high, falls ≥5% on ≥3× 50-day volume.",
         fn=lambda d: (d["dd"] <= -0.40) & (d["close"] / d["close"].shift(1) - 1 <= -0.05) & (d["volume"] >= 3 * d["vavg50"]),
         extras=[]),
]
SIT_BY_ID = {s["id"]: s for s in SITUATIONS}

EXTRA_LABELS = {
    "x_reclaim50_20": "Reclaimed 50-DMA within 20 sessions",
    "x_lose200_63": "Closed below 200-DMA within 63 sessions",
    "x_break200_63": "Broke >5% below 200-DMA within 63 sessions",
    "x_gapfill_20": "Gap filled within 20 sessions",
    "x_dd10_21": "Fell ≥10% within 21 sessions",
}


def situation_events(d: pd.DataFrame, sit: dict, cooldown=COOLDOWN, liquid_only=True) -> pd.Series:
    """Boolean Series: first day of each occurrence (refractory `cooldown` sessions)."""
    m = sit["fn"](d).fillna(False).astype(bool)
    if liquid_only and "turnover_cr" in d:
        m &= d["turnover_cr"] >= MIN_TURNOVER_CR
    arr = m.values
    out = np.zeros(len(arr), bool)
    last = -10 ** 9
    for i in np.flatnonzero(arr):
        if i - last > cooldown:
            out[i] = True
            last = i
    return pd.Series(out, index=d.index)


def active_situations(d: pd.DataFrame) -> list[str]:
    """Situation ids true on the LAST row (state as of the latest close)."""
    act = []
    for s in SITUATIONS:
        try:
            v = s["fn"](d).iloc[-1]
        except Exception:
            v = False
        if bool(v) if pd.notna(v) else False:
            act.append(s["id"])
    return act


# --------------------------------------------------------------------------- statistics
def summarize_events(ev: pd.DataFrame, extras: list[str]) -> dict:
    ev = ev.dropna(subset=["fwd63"])
    if ev.empty:
        return dict(n=0)
    out = dict(
        n=len(ev),
        med_fwd21=ev["fwd21"].median(), med_fwd63=ev["fwd63"].median(),
        med_fwd126=ev["fwd126"].median(),
        hit63=(ev["fwd63"] > 0).mean(),
        med_mae63=ev["mae63"].median(), med_mfe63=ev["mfe63"].median(),
        p_dd15_63=(ev["mae63"] <= -0.15).mean(),
    )
    for x in extras:
        out[x] = ev[x].mean()
    return out


def stock_situation_history(d: pd.DataFrame) -> pd.DataFrame:
    """For one stock: every past occurrence of every situation with its outcome."""
    rows = []
    for s in SITUATIONS:
        e = situation_events(d, s, liquid_only=False)
        for dt in d.index[e.values]:
            r = d.loc[dt]
            rows.append(dict(situation=s["name"], sit_id=s["id"], date=dt, close=r["close"],
                             d50=r["d50"], fwd21=r["fwd21"], fwd63=r["fwd63"], fwd126=r["fwd126"],
                             mae63=r["mae63"], mfe63=r["mfe63"], **{x: r[x] for x in s["extras"]}))
    return pd.DataFrame(rows)


def load_library() -> pd.DataFrame | None:
    if os.path.exists(LIB_STATS):
        return pd.read_csv(LIB_STATS)
    return None


def current_flags(d: pd.DataFrame, bucket: str, lib: pd.DataFrame | None = None) -> list[dict]:
    """Active situations for the latest bar + universe stats (cap bucket, then All)
    + this stock's own record in the same situation."""
    lib = load_library() if lib is None else lib
    hist = stock_situation_history(d)
    out = []
    for sid in active_situations(d):
        s = SIT_BY_ID[sid]
        row = dict(id=sid, name=s["name"], group=s["group"], desc=s["desc"], extras=s["extras"])
        if lib is not None:
            for b in (bucket, "All"):
                m = lib[(lib["sit_id"] == sid) & (lib["bucket"] == b)]
                if not m.empty and m.iloc[0]["n"] >= 30:
                    row["universe"] = m.iloc[0].to_dict()
                    break
        own = hist[hist["sit_id"] == sid].dropna(subset=["fwd63"]) if not hist.empty else pd.DataFrame()
        if len(own):
            row["own"] = summarize_events(own, s["extras"])
            row["own_events"] = own
        out.append(row)
    return out


# --------------------------------------------------------------------------- analogs
ANALOG_FEATURES = {          # feature: weight
    "d50": 1.5, "d200": 1.0, "ma50_slope": 1.0, "ret21": 1.0, "ret63": 1.5, "ret126": 1.0,
    "dd": 1.5, "vratio": 0.75, "volrel": 0.5, "rs63": 1.0, "rsi14": 0.75, "nifty_d200": 0.75,
    "deliv_rel": 0.75, "dqty_ratio": 0.5,
}
# Optional features (bhavcopy, 2020+): used in the distance when both days have them,
# so pre-2020 analogs remain eligible on the core features.
OPTIONAL_FEATURES = {"deliv_rel", "dqty_ratio"}
FEATURE_LABELS = {
    "d50": "distance from 50-DMA", "d200": "distance from 200-DMA", "ma50_slope": "50-DMA slope (20d)",
    "ret21": "1-month return", "ret63": "3-month return", "ret126": "6-month return",
    "dd": "drawdown from 52w high", "vratio": "volume (20d vs 63d)", "volrel": "volatility vs its norm",
    "rs63": "3-month RS vs Nifty", "rsi14": "RSI(14)", "nifty_d200": "Nifty vs its 200-DMA",
    "deliv_rel": "delivery % vs its 1y norm", "dqty_ratio": "delivered qty (20d vs 63d)",
}
PCT_FEATURES = {"d50", "d200", "ma50_slope", "ret21", "ret63", "ret126", "dd", "rs63", "nifty_d200"}


def fmt_feature(f, v):
    if v is None or not np.isfinite(v):
        return "—"
    if f in PCT_FEATURES:
        return f"{v * 100:+.1f}%"
    if f in ("vratio", "volrel", "deliv_rel", "dqty_ratio", "ticket_rel"):
        return f"{v:.2f}×"
    if f in ("deliv_per", "deliv20"):
        return f"{v:.0f}%"
    return f"{v:.0f}"


def find_analogs(d: pd.DataFrame, k=8, min_gap=21, horizon=63, exclude_recent=63, asof=None, since=None):
    """Nearest-neighbour days in the stock's own history.

    Similarity = weighted Euclidean distance over z-scored state features (scaled by the
    stock's own history). Analogs must have `horizon` sessions of forward data, must be
    at least `exclude_recent` sessions before the as-of day, and are spaced `min_gap`
    sessions apart so one episode can't fill the list.
    Returns (analogs DataFrame, forward paths DataFrame [day x analog], today Series)."""
    feats = [f for f in ANALOG_FEATURES if f in d and d[f].notna().sum() > 100]
    if asof is None:
        t_idx = len(d) - 1
    else:
        t_idx = int(d.index.get_indexer([pd.Timestamp(asof)], method="pad")[0])
    today = d.iloc[t_idx]
    X = d[feats].astype(float)
    mu, sd = X.mean(), X.std().replace(0, np.nan)
    Z = (X - mu) / sd
    zt = (today[feats].astype(float) - mu) / sd
    usable = [f for f in feats if pd.notna(zt[f])]
    w = np.array([ANALOG_FEATURES[f] for f in usable])
    wsr = pd.Series(w, index=usable)
    core = [f for f in usable if f not in OPTIONAL_FEATURES]
    diff = (Z[usable] - zt[usable]) * w
    # NaN-aware: optional (bhavcopy) features count only where the candidate day has them,
    # normalised by the weights actually used; core features must all be present.
    sq = (diff ** 2)
    wused = Z[usable].notna().mul(wsr, axis=1).sum(axis=1)
    dist = np.sqrt(sq.sum(axis=1) / wused)
    dist[Z[core].isna().any(axis=1)] = np.nan
    cand = dist.copy()
    pos = np.arange(len(d))
    cand[(pos > t_idx - exclude_recent) | (pos + horizon >= len(d))] = np.nan
    cand[d["fwd63"].isna().values] = np.nan
    if since is not None:           # e.g. restrict to the stock's current business regime
        cand[d.index < pd.Timestamp(since)] = np.nan
    picks = []
    order = cand.dropna().sort_values()
    for dt, dv in order.items():
        i = d.index.get_loc(dt)
        if all(abs(i - j) >= min_gap for j, _ in picks):
            picks.append((i, dv))
        if len(picks) >= k:
            break
    rows, paths = [], {}
    c = d["close"].values
    for i, dv in picks:
        r = d.iloc[i]
        zd = ((Z.iloc[i][usable] - zt[usable]) * w).abs().dropna().sort_values(ascending=False)
        diffs = []
        for f in zd.index[:3]:
            diffs.append(f"{FEATURE_LABELS[f]}: then {fmt_feature(f, r[f])} vs now {fmt_feature(f, today[f])}")
        rows.append(dict(date=d.index[i], similarity=round(100 / (1 + dv), 1), distance=dv,
                         close=r["close"], **{f: r[f] for f in usable},
                         fwd21=r["fwd21"], fwd63=r["fwd63"], fwd126=r["fwd126"],
                         mae63=r["mae63"], mfe63=r["mfe63"], key_differences=" | ".join(diffs)))
        end = min(len(d), i + 127)
        paths[d.index[i].strftime("%Y-%m-%d")] = pd.Series(c[i:end] / c[i] - 1, index=range(end - i))
    return pd.DataFrame(rows), pd.DataFrame(paths), today[usable]


def analog_summary(an: pd.DataFrame, d: pd.DataFrame, since=None) -> dict:
    if an.empty:
        return {}
    base = (d.loc[pd.Timestamp(since):] if since is not None else d)["fwd63"].dropna()
    return dict(
        n=len(an),
        med_fwd21=an["fwd21"].median(), med_fwd63=an["fwd63"].median(),
        med_fwd126=an["fwd126"].median(),
        hit63=(an["fwd63"] > 0).mean(), worst_mae63=an["mae63"].min(),
        med_mae63=an["mae63"].median(),
        stock_base_fwd63=base.median(), stock_base_hit63=(base > 0).mean(),
    )


# --------------------------------------------------------------------------- data access
def to_yf(ticker: str) -> str:
    t = ticker.strip().upper()
    return t if t.endswith((".NS", ".BO")) or t.startswith("^") else t + ".NS"


def fetch_history(ticker: str, period="max") -> pd.DataFrame:
    import yfinance as yf
    df = yf.Ticker(to_yf(ticker)).history(period=period, auto_adjust=True)
    if df is None or df.empty:
        return pd.DataFrame()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.columns = [c.lower() for c in df.columns]
    return df[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])


def fetch_nifty(period="max") -> pd.Series:
    df = fetch_history("^NSEI", period)
    return df["close"] if not df.empty else pd.Series(dtype=float)


def market_cap_cr(ticker: str) -> float:
    t = to_yf(ticker)
    if os.path.exists(FUND_CACHE):
        f = pd.read_csv(FUND_CACHE, usecols=["ticker", "marketCap"])
        m = f.loc[f["ticker"] == t, "marketCap"]
        if len(m) and pd.notna(m.iloc[0]):
            return float(m.iloc[0]) / 1e7
    try:
        import yfinance as yf
        mc = yf.Ticker(t).fast_info.get("marketCap")
        return float(mc) / 1e7 if mc else np.nan
    except Exception:
        return np.nan


def fundamentals_snapshot(ticker: str) -> dict:
    """Current fundamentals + recent quarterly revenue / net income (YoY) from yfinance.
    Historical point-in-time fundamentals are NOT available for older analog dates."""
    out = {}
    t = to_yf(ticker)
    if os.path.exists(FUND_CACHE):
        f = pd.read_csv(FUND_CACHE)
        m = f[f["ticker"] == t]
        if len(m):
            out["snapshot"] = m.iloc[0].to_dict()
    try:
        import yfinance as yf
        q = yf.Ticker(t).quarterly_income_stmt
        if q is not None and not q.empty:
            keep = [r for r in ("Total Revenue", "Net Income", "Operating Income") if r in q.index]
            qt = q.loc[keep].T.sort_index()
            qt.index = pd.to_datetime(qt.index)
            out["quarters"] = qt / 1e7  # Rs crore
    except Exception:
        pass
    return out


def analyze_ticker(ticker: str, k=8, nifty: pd.Series | None = None, asof=None, since=None) -> dict:
    """One-call analysis used by the CLI and the dashboard."""
    raw = fetch_history(ticker)
    if asof is not None:            # strict point-in-time replay: drop everything after asof
        raw = raw.loc[:pd.Timestamp(asof)]
    if raw.empty or len(raw) < 300:
        return dict(error=f"Not enough price history for {ticker} ({len(raw)} bars).")
    nifty = fetch_nifty() if nifty is None else nifty
    deliv = None
    if to_yf(ticker).endswith(".NS"):
        try:
            from utils import bhavcopy as BC
            deliv = BC.load_symbol(to_yf(ticker))
        except Exception:
            deliv = None
    d = add_features(raw, nifty, deliv)
    mc = market_cap_cr(ticker)
    bucket = cap_bucket(mc)
    an, paths, today = find_analogs(d, k=k, since=since)
    return dict(ticker=to_yf(ticker), d=d, asof=d.index[-1], mcap_cr=mc, bucket=bucket,
                flags=current_flags(d, bucket), analogs=an, paths=paths, today=today,
                summary=analog_summary(an, d, since), history=stock_situation_history(d), since=since)
