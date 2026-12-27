"""Weekly point-in-time replay of the dashboard's stock-level tools (data <= each Friday close).

Per (ticker, week): price/trend, RS vs Nifty 500, SIMBA (stage, Ghoomega/Machayega), forensics v6 (gate1, state,
action, absorption/distribution, supply), V3-Lean raw factors, breakout/volume; plus forward returns from the
NEXT session's open (no same-close fills). Cross-sectional ranks, industry and business layers are added later.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/nifty-dashboard")
import numpy as np
import pandas as pd
from multiprocessing import Pool

D = "/tmp/valstudy/funnel/data"
START = pd.Timestamp("2017-06-30")          # >= 1 year of warm-up before the first decision
HZ = {"f1m": 21, "f3m": 63, "f6m": 126, "f12m": 252}

P = pd.read_parquet(f"{D}/prices_10y.parquet")
BENCH = P[P.ticker == "^CRSLDX"].set_index("date")["Close"].sort_index()


def one(t):
    from utils import forensics as fx, simba
    x = P[P.ticker == t].set_index("date").sort_index()[["Open", "High", "Low", "Close", "Volume"]]
    x = x[x.Close > 0]
    if len(x) < 300:
        return []
    c, o, v = x.Close, x.Open, x.Volume
    ma50, ma150, ma200 = c.rolling(50).mean(), c.rolling(150).mean(), c.rolling(200).mean()
    hi52 = x.High.rolling(252, min_periods=200).max()
    turn = (c * v).rolling(20).median() / 1e7
    vol50 = v.rolling(50).median().shift(1)
    b = BENCH.reindex(x.index).ffill()
    r = c.pct_change()
    fridays = x.index[(x.index >= START)]
    wk = pd.Series(fridays, index=fridays).groupby(fridays.to_period("W-FRI")).last().values
    idx = {d: i for i, d in enumerate(x.index)}
    rows = []
    for d in wk:
        i = idx[pd.Timestamp(d)]
        if i < 260:
            continue
        h = x.iloc[: i + 1]
        row = dict(ticker=t, date=pd.Timestamp(d), close=float(c.iloc[i]), turn_cr=float(turn.iloc[i]),
                   above50=bool(c.iloc[i] > ma50.iloc[i]), above200=bool(c.iloc[i] > ma200.iloc[i]),
                   ma200_up=bool(ma200.iloc[i] > ma200.iloc[i - 20]), ma50_gt_200=bool(ma50.iloc[i] > ma200.iloc[i]),
                   dist52=float(c.iloc[i] / hi52.iloc[i] - 1) * 100 if hi52.iloc[i] > 0 else np.nan,
                   dist200=float(c.iloc[i] / ma200.iloc[i] - 1) * 100,
                   rs3m=float((c.iloc[i] / c.iloc[i - 63] - 1) - (b.iloc[i] / b.iloc[i - 63] - 1)) * 100,
                   rs6m=float((c.iloc[i] / c.iloc[i - 126] - 1) - (b.iloc[i] / b.iloc[i - 126] - 1)) * 100,
                   r12_10=float(c.iloc[i - 10] / c.iloc[i - 252] - 1) * 100 if i >= 252 else np.nan,
                   vol_x=float(v.iloc[i] / vol50.iloc[i]) if vol50.iloc[i] > 0 else np.nan)
        win = r.iloc[max(0, i - 130): i - 4].fillna(0)
        pos = win.clip(lower=0)
        row["updays"] = float((win > 0).mean() * 100)
        row["top3"] = float(np.sort(pos.values)[-3:].sum() / (pos.sum() + 1e-9) * 100)
        try:
            s = simba.chart_signals(h, b.iloc[: i + 1])
            row.update(simba_stage=s.get("simba_stage"), simba_g=bool(s.get("simba_g")), simba_m=bool(s.get("simba_m")),
                       g_n=str(s.get("simba_g_bits") or "").count("1"), m_n=str(s.get("simba_m_bits") or "").count("1"),
                       vcp=bool(s.get("simba_vcp")), dryup=bool(s.get("simba_dryup")), mtf=s.get("simba_mtf"),
                       caution=s.get("simba_caution"), mrs=s.get("simba_mrs"))
        except Exception:
            pass
        try:
            a = fx.analyse(h)
            row.update(gate1=bool(a.get("gate1")), fx_state=a.get("state"), signature=a.get("signature"), supply=a.get("supply"),
                       shakeout=bool(a.get("shakeout")), fx_stop=a.get("stop"), fx_stop_pct=a.get("stop_pct"),
                       fx_action=fx.action_for(bool(a.get("gate1")), a.get("state"), a.get("supply")))
        except Exception:
            pass
        if i + 1 < len(x):                                  # forward returns from the next open
            e = float(o.iloc[i + 1]) if o.iloc[i + 1] > 0 else float(c.iloc[i + 1])
            be = float(b.iloc[i])
            for k, n in HZ.items():
                j = i + n
                if j < len(x):
                    row[k] = (float(c.iloc[j]) / e - 1) * 100
                    row[k + "_x"] = row[k] - (float(b.iloc[j]) / be - 1) * 100
                    seg = c.iloc[i + 1: j + 1]
                    row[k + "_mae"] = (float(seg.min()) / e - 1) * 100
                    row[k + "_mfe"] = (float(seg.max()) / e - 1) * 100
        rows.append(row)
    return rows


if __name__ == "__main__":
    ticks = sorted(t for t in P.ticker.unique() if not t.startswith("^"))
    if len(sys.argv) > 1:
        ticks = ticks[: int(sys.argv[1])]
    out = []
    with Pool(4) as pool:
        for k, rows in enumerate(pool.imap_unordered(one, ticks, chunksize=4)):
            out.extend(rows)
            if k % 50 == 0:
                print(f"{k}/{len(ticks)} rows {len(out)}", flush=True)
    W = pd.DataFrame(out)
    W.to_parquet(f"{D}/weekly_signals.parquet", index=False)
    print("done", W.ticker.nunique(), len(W))
