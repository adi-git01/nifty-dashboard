"""Back-to-back high-volume green days: 10-year event study + today's scan.

Day qualifies: volume >= 2x its prior 50-day average, close > previous close, close in upper half of the day's range.
Event = the day a run of qualifying days reaches exactly K (K=1 lone spike, 2, 3). Entry = next session open.
"""
import numpy as np
import pandas as pd

D = "/tmp/valstudy/funnel"
P = pd.read_parquet(f"{D}/data/prices_daily.parquet")
P = P[~P.ticker.str.startswith("^")].sort_values(["ticker", "date"]).reset_index(drop=True)
bm = pd.read_parquet(f"{D}/data/prices_daily.parquet").query("ticker == '^CRSLDX'").set_index("date").Close
g = P.groupby("ticker", sort=False)
C, O, H, L, V = P.Close, P.Open, P.High, P.Low, P.Volume
pc = g.Close.shift(1)
P["vx"] = V / g.Volume.transform(lambda s: s.shift(1).rolling(50, min_periods=40).mean())
P["turn_med"] = (C * V / 1e7).groupby(P.ticker).transform(lambda s: s.shift(1).rolling(50, min_periods=40).median())
P["chg"] = (C / pc - 1) * 100
rng = (H - L).replace(0, np.nan)
P["clv"] = ((C - L) / rng).fillna(0.5)
P["ma200"] = g.Close.transform(lambda s: s.rolling(200, min_periods=160).mean())
P["ma50"] = g.Close.transform(lambda s: s.rolling(50, min_periods=40).mean())
P["hi252"] = g.High.transform(lambda s: s.rolling(252, min_periods=150).max())
P["r6m"] = g.Close.pct_change(126) * 100
P["q"] = (P.vx >= 2) & (P.chg > 0) & (P.clv >= 0.5)
# run length of consecutive qualifying days
grp = (~P.q).groupby(P.ticker).cumsum()
P["run"] = P.q.groupby([P.ticker, grp]).cumsum().where(P.q, 0)
P["run_next"] = g.run.shift(-1).fillna(0) if False else P.groupby("ticker").run.shift(-1).fillna(0)

# forward returns from next open
nO = g.Open.shift(-1)
for k, h in (("f1m", 21), ("f3m", 63), ("f6m", 126)):
    P[k] = (g.Close.shift(-h) / nO - 1) * 100
    bfw = (bm.shift(-h) / bm.shift(-1) - 1) * 100  # approx: index close-to-close from next day
    P[k + "_x"] = P[k] - P.date.map(bfw)
P["mae1m"] = (g.Low.transform(lambda s: s[::-1].rolling(21, min_periods=5).min()[::-1]).groupby(P.ticker).shift(-1) / nO - 1) * 100
P["liq"] = (P.turn_med >= 1.0) & (C >= 20)
# same-day average stock (liquid) as the fair baseline
for k in ("f1m", "f3m", "f6m"):
    P[k + "_xu"] = P[k] - P[P.liq].groupby("date")[k].mean().reindex(P.date).values

# streak features at event day
P["streak_gain"] = (C / g.Close.shift(1).groupby(P.ticker).shift(0) - 1)  # placeholder overwritten below
def streak_stats(K):
    start_close = g.Close.shift(K)
    P[f"gain{K}"] = (C / start_close - 1) * 100
    P[f"avgvx{K}"] = g.vx.transform(lambda s: s.rolling(K).mean())
    P[f"low{K}"] = g.Low.transform(lambda s: s.rolling(K).min())
for K in (1, 2, 3):
    streak_stats(K)

ev = P[P.liq & P.f1m.notna()]
pd.set_option("display.width", 250)


def summ(x, label):
    if len(x) < 50:
        return None
    yr = x.groupby(x.date.dt.year).f3m_xu.mean()
    return dict(setup=label, events=len(x), stocks=x.ticker.nunique(),
                f1m_xu=x.f1m_xu.mean(), f3m_xu=x.f3m_xu.mean(), f6m_xu=x.f6m_xu.mean(), f3m_med=x.f3m_xu.median(),
                hit3m=(x.f3m_xu > 0).mean() * 100, yrs_pos=f"{(yr > 0).sum()}/{len(yr)}",
                big_win=(x.f6m >= 50).mean() * 100, big_loss=(x.f6m <= -25).mean() * 100, mae1m=x.mae1m.median())


rows = []
base = ev[ev.date <= ev.date.max() - pd.Timedelta(days=200)]
rows.append(summ(base.sample(min(len(base), 400000), random_state=1), "All liquid stock-days (baseline)"))
rows.append(summ(base[(base.run == 1) & (base.run_next == 0)], "Lone spike: 1 day only"))
for K in (2, 3, 4):
    rows.append(summ(base[base.run == K], f"{K} back-to-back days"))
B2 = base[base.run == 2].copy()
B3 = base[base.run == 3].copy()
print(pd.DataFrame([r for r in rows if r]).round(2).to_string(index=False))


def split(df, K, col, bins, labels, title):
    df = df.copy(); df["b"] = pd.cut(df[col], bins, labels=labels)
    out = [summ(x, f"{title}: {b}") for b, x in df.groupby("b", observed=True)]
    print(f"\n-- {K}-day streaks by {title}")
    print(pd.DataFrame([o for o in out if o]).round(2).to_string(index=False))


for K, df in ((2, B2), (3, B3)):
    df["d200"] = (df.Close / df.ma200 - 1) * 100
    df["d52"] = (df.Close / df.hi252 - 1) * 100
    split(df, K, "d200", [-100, 0, 25, 50, 1000], ["below 200DMA", "0-25% above", "25-50% above", ">50% above"], "Extension vs 200DMA")
    split(df, K, "d52", [-100, -30, -10, -0.01, 1000], ["30%+ below 52w high", "10-30% below", "within 10%", "NEW 52w high"], "Distance from 52w high")
    split(df, K, f"gain{K}", [0, 8, 15, 25, 1000], ["<8%", "8-15%", "15-25%", ">25%"], "Streak gain")
    split(df, K, f"avgvx{K}", [2, 4, 8, 20, 1e9], ["2-4x", "4-8x", "8-20x", ">20x"], "Avg volume multiple")
    split(df, K, "r6m", [-100, 0, 30, 100, 1e6], ["down 6M", "0-30%", "30-100%", ">100% 6M"], "Prior 6M return")
    split(df, K, "turn_med", [0, 5, 25, 1e9], ["<5 Cr/day", "5-25 Cr", ">25 Cr"], "Liquidity")

# best combo check
for K, df in ((2, B2), (3, B3)):
    m = (df.Close > df.ma200) & (df.Close / df.hi252 >= 0.9) & (df[f"gain{K}"] < 25)
    print(f"\n{K}-day, above 200DMA + within 10% of 52w high + streak gain <25%:")
    print(pd.DataFrame([summ(df[m], "combo"), summ(df[~m], "rest")]).round(2).to_string(index=False))

P.to_parquet(f"{D}/data/b2b_panel.parquet", index=False)
