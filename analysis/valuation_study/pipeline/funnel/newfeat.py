"""New, non-dashboard parameters computed point-in-time from daily OHLCV, peer groups and PIT annual fundamentals."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/nifty-dashboard")
import numpy as np
import pandas as pd

D = "/tmp/valstudy/funnel/data"
P = pd.read_parquet(f"{D}/prices_10y.parquet")
P["date"] = pd.to_datetime(P.date).astype("datetime64[ns]")
W = pd.read_parquet(f"{D}/weekly_enriched.parquet")
wdates = pd.DatetimeIndex(sorted(W.date.unique()))
mk = P[P.ticker == "^CRSLDX"].set_index("date").Close.sort_index()
mret = np.log(mk).diff()

feats = []
for t, g in P[~P.ticker.str.startswith("^")].groupby("ticker"):
    g = g.sort_values("date").set_index("date")
    if len(g) < 300:
        continue
    C, H, L, V = g.Close, g.High, g.Low, g.Volume
    r = np.log(C).diff().fillna(0).clip(-0.4, 0.4)
    m = mret.reindex(g.index).fillna(0)
    pc = C.shift(1)
    tr = (pd.concat([H - L, (H - pc).abs(), (L - pc).abs()], axis=1).max(axis=1) / C)
    turn = C * V / 1e7
    f = pd.DataFrame(index=g.index)
    f["atr_ratio"] = tr.rolling(20).mean() / tr.rolling(250).mean()                       # volatility compression
    f["vol_awake"] = V.rolling(50).mean() / V.rolling(250).mean()                         # participation waking up
    f["turn_growth"] = turn.rolling(63).mean() / turn.rolling(250).mean()
    up = (r > 0)
    f["ud_vol"] = (V * up).rolling(50).sum() / (V * (~up)).rolling(50).sum()              # up-volume / down-volume
    rng = (H - L).replace(0, np.nan)
    f["clv50"] = (((C - L) - (H - C)) / rng).rolling(50).mean()                           # where it closes in the day's range
    dn = m < -0.0075
    f["selloff_res"] = ((r - m).where(dn)).rolling(126, min_periods=15).mean() * 100      # relative move on market-down days
    cov = r.rolling(252).cov(m); var = m.rolling(252).var()
    beta = cov / var
    res = r - beta * m
    f["resid_mom"] = res.shift(10).rolling(116).sum() / (res.rolling(252).std() * np.sqrt(116))  # idiosyncratic momentum
    f["beta"] = beta
    f["eff_ratio"] = (np.log(C / C.shift(126))) / r.abs().rolling(126).sum()              # trend efficiency (signed)
    f["max5"] = r.rolling(21).apply(lambda x: np.sort(x)[-5:].mean(), raw=True) * 100     # lottery-like spikes
    gap = (g.Open / pc - 1 > 0.04) & (V > 2 * V.rolling(50).mean())
    f["gaps63"] = gap.rolling(63).sum()                                                   # high-volume gap-ups (event proxy)
    f["off_low"] = (C / L.rolling(252).min() - 1) * 100
    f["ret3y"] = (C / C.shift(756) - 1) * 100                                             # long-term reversal
    f["dist3y"] = (C / H.rolling(756, min_periods=500).max() - 1) * 100
    hi = H.rolling(252).max()
    f["days_since_hi"] = (g.index.to_series().where(H >= hi).ffill().rsub(g.index.to_series())).dt.days
    f["skew126"] = r.rolling(126).skew()
    f["r3m_d"] = (C / C.shift(63) - 1) * 100
    f = f.reindex(wdates, method="ffill", limit=3)
    f["ticker"] = t
    feats.append(f.rename_axis("date").reset_index())
F = pd.concat(feats, ignore_index=True)
W = W.merge(F, on=["ticker", "date"], how="left")

# ---- peer-group features (within sub-industry, liquid names)
L = W[W.liquid]
med = L.groupby(["date", "sub_ind"]).r3m_d.median().rename("ind_r3m_med")
W = W.join(med, on=["date", "sub_ind"])
W["ind_rel3m"] = W.r3m_d - W.ind_r3m_med                                                   # leader vs laggard in its group
a50 = L.groupby(["date", "sub_ind"]).above50.mean().rename("ind_a50")
W = W.join(a50, on=["date", "sub_ind"])
W = W.sort_values(["ticker", "date"])
W["ind_thrust"] = W.ind_a50 - W.groupby("ticker").ind_a50.shift(4)                         # 4-week breadth thrust in its group
W["ind_disp"] = W.groupby(["date", "sub_ind"]).r3m_d.transform(lambda s: s.quantile(.8) - s.quantile(.2))

# ---- PIT fundamentals: capex cycle, asset turns, cash conversion, ROCE inflection
from utils import tf_max_alpha as tf
rows = []
for mth in pd.date_range(W.date.min(), W.date.max(), freq="ME"):
    f = tf.load_pit_annual_fundamentals("/home/user/nifty-dashboard", as_of=mth)
    if f is None or f.empty:
        continue
    fa = f.fixed_assets.where(f.fixed_assets > 0)
    rows.append(pd.DataFrame(dict(sym=f.index, bdate2=mth, capex_int=(f.cwip / fa).values, asset_turn=(f.sales / fa).values,
                                  cash_conv=(f.cfo / f.np.where(f.np > 0)).values, d_roce=f.d_roce.values, opm=f.opm.values,
                                  d_opm2=f.d_opm.values)))
B = pd.concat(rows, ignore_index=True)
B["bdate2"] = pd.to_datetime(B.bdate2).astype("datetime64[ns]")
W = pd.merge_asof(W.sort_values("date"), B.sort_values("bdate2"), left_on="date", right_on="bdate2", by="sym", direction="backward")
W.to_parquet(f"{D}/weekly_newfeat.parquet", index=False)
print(W.shape)
