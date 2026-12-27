import numpy as np, pandas as pd
W = pd.read_parquet("data/weekly_newfeat.parquet")
U = W[W.liquid & W.f6m.notna()].copy()
U["half"] = np.where(U.date < "2022-01-01", "design", "test")
NEW = {"Volatility compression (ATR20/ATR250)": "atr_ratio", "Volume awakening (50d/250d vol)": "vol_awake",
       "Turnover growth (3M/12M)": "turn_growth", "Up/down volume ratio 50d": "ud_vol", "Close-in-range 50d (CLV)": "clv50",
       "Sell-off resilience": "selloff_res", "Residual (idiosyncratic) momentum": "resid_mom", "Beta": "beta",
       "Trend efficiency 6M": "eff_ratio", "Lottery spikes (MAX5)": "max5", "High-vol gap-ups 3M": "gaps63",
       "Rise off 52w low": "off_low", "3-year return": "ret3y", "Distance from 3y high": "dist3y",
       "Days since 52w high": "days_since_hi", "Return skew 6M": "skew126", "Leader vs own industry (3M)": "ind_rel3m",
       "Industry breadth thrust 4w": "ind_thrust", "Industry dispersion": "ind_disp",
       "Capex intensity (CWIP/FA)": "capex_int", "Asset turnover": "asset_turn", "Cash conversion (CFO/PAT)": "cash_conv",
       "ROCE change": "d_roce", "OPM level": "opm", "OPM change": "d_opm2",
       "(ref) V3B score": "v3b_pct", "(ref) RS 6M": "rs6m"}

def ic(x, c, y="f6m_xu"):
    if len(x) < 1000: return np.nan, np.nan
    a = x.groupby("date")[c].rank(); b = x.groupby("date")[y].rank()
    d = pd.DataFrame(dict(date=x.date, a=a, b=b))
    n = d.groupby("date").a.transform("size"); d = d[n > 50]
    s = d.groupby("date")[["a", "b"]].corr().xs("a", level=1)["b"].dropna()
    return s.mean(), s.mean() / s.std() * np.sqrt(len(s) / 26)

def deciles(x, c):
    q = x.groupby("date")[c].rank(pct=True)
    top, bot = x[q >= .9], x[q <= .1]
    b, bc = (x.f12m >= 100).mean(), (x.f12m <= -40).mean()
    return top.f6m_xu.mean() - bot.f6m_xu.mean(), (top.f12m >= 100).mean() / b, (top.f12m <= -40).mean() / bc, (bot.f12m >= 100).mean() / b

out = []
for scope, X in (("ALL", U), ("NOT-YET-V3B", U[U.v3b_pct < 80]), ("INSIDE V3B POOL", U[U.v3b_pct >= 80])):
    for n, c in NEW.items():
        if scope != "ALL" and n.startswith("(ref)") and "V3B" in n: continue
        x = X[["date", "half", c, "f6m_xu", "f12m"]].dropna()
        if len(x) < 5000: continue
        r = dict(scope=scope, feature=n, cover=len(x) / len(X) * 100)
        r["IC"], r["IC_t"] = ic(x, c)
        r["IC_design"], _ = ic(x[x.half == "design"], c)
        r["IC_test"], _ = ic(x[x.half == "test"], c)
        r["top_minus_bot_6m"], r["dbl_top"], r["crash_top"], r["dbl_bot"] = deciles(x, c)
        out.append(r)
R = pd.DataFrame(out); R.to_csv("out/new_features.csv", index=False)
pd.set_option("display.width", 250)
for s in R.scope.unique():
    print("\n=====", s)
    print(R[R.scope == s].drop(columns="scope").sort_values("IC", ascending=False).round(3).to_string(index=False))
