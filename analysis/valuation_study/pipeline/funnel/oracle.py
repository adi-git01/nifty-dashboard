"""Hindsight-perfect entries/exits on cycle winners vs what each dashboard tool said at the time.

For each stock in a cycle window: ideal entry = the weekly low that precedes the highest peak-to-low ratio,
ideal exit = that peak. Then for every tool:
  entry tools: first week it fires on/after the low (lag, % of the log-move still captured if bought there),
               and whether it was already on within +-4 weeks of the low;
  exit tools:  first week it fires from 13 weeks before the peak (lead/lag, price vs peak), and how many separate
               times it fired during the run-up (false shake-outs).
"""
import numpy as np
import pandas as pd

D = "/tmp/valstudy/funnel/data"
O = "/tmp/valstudy/funnel/out"
W = pd.read_parquet(f"{D}/weekly_enriched.parquet")
W["sym"] = W.ticker.str.replace(".NS", "", regex=False)
W = W.sort_values(["sym", "date"])
W["peak26"] = W.groupby("sym").close.transform(lambda s: s.rolling(26, min_periods=1).max())
W["new_high_vol"] = (W.dist52 >= -2) & (W.vol_x >= 2)
base_entry = lambda x: (x.v3b_pct >= 80) & (x.ind_state != "HARD_EXIT") & (x.supply != "FAR OVERHANG")

ENTRY = {
    "Above 50 & 200 DMA": lambda x: x.above50.astype(bool) & x.above200.astype(bool),
    "SIMBA Stage 2": lambda x: x.simba_stage == 2,
    "RS 6M top 20%": lambda x: x.rs6_pct >= 80,
    "RS 3M top 20%": lambda x: x.rs3_pct >= 80,
    "V3B top 20%": lambda x: x.v3b_pct >= 80,
    "V3B top 5%": lambda x: x.v3b_pct >= 95,
    "Forensics BUY NOW": lambda x: x.fx_action == "BUY NOW",
    "Forensics Gate-1": lambda x: x.gate1 == True,
    "Event GO": lambda x: x.fx_state == "GO",
    "CLEAN AIR": lambda x: x.supply == "CLEAN AIR",
    "INSIDE shelf": lambda x: x.supply == "INSIDE shelf",
    "ABSORPTION pullback": lambda x: x.signature == "ABSORPTION",
    "Ghoomega >= 5": lambda x: x.g_n >= 5,
    "Ghoomega all 7": lambda x: x.simba_g == True,
    "Machayega >= 4": lambda x: x.m_n >= 4,
    "SIMBA VCP": lambda x: x.vcp == True,
    "SIMBA 3 timeframes": lambda x: x.mtf == 3,
    "New high on 2x volume": lambda x: x.new_high_vol,
    "Industry START": lambda x: x.ind_state == "START",
    "Industry START/CLEAN S2": lambda x: x.ind_state.isin(["START", "CLEAN_S2"]),
    "Industry not HARD_EXIT": lambda x: x.ind_state != "HARD_EXIT",
    "PIT earnings pass": lambda x: x.ei_pass == True,
    "FUNNEL entry (V3B+ind+supply)": base_entry,
}
EXIT = {
    "Close < 50 DMA": lambda x: ~x.above50.astype(bool),
    "Close < 200 DMA": lambda x: ~x.above200.astype(bool),
    "SIMBA Stage 3": lambda x: x.simba_stage == 3,
    "SIMBA Stage 4": lambda x: x.simba_stage == 4,
    "SIMBA caution": lambda x: x.caution == True,
    "RS 6M < 50%": lambda x: x.rs6_pct < 50,
    "V3B < 50%": lambda x: x.v3b_pct < 50,
    "Forensics WATCH": lambda x: x.fx_action == "WATCH",
    "Gate-1 fail": lambda x: x.gate1 == False,
    "Event VETO": lambda x: x.fx_state == "VETO",
    "Event FADE": lambda x: x.fx_state == "FADE",
    "DISTRIBUTION pullback": lambda x: x.signature == "DISTRIBUTION",
    "NEAR/FAR OVERHANG": lambda x: x.supply.isin(["NEAR OVERHANG", "FAR OVERHANG"]),
    "Industry SOFT_TRIM": lambda x: x.ind_state == "SOFT_TRIM",
    "Industry HARD_EXIT": lambda x: x.ind_state == "HARD_EXIT",
    "20% off 26w high": lambda x: x.close < 0.8 * x.peak26,
    "FUNNEL exit (V3B<50|Stg4|<200)": lambda x: (x.v3b_pct < 50) | (x.simba_stage == 4) | ~x.above200.astype(bool),
}

CYCLES = {
    "Last 12M stretch": ("2025-12-01", "2026-12-31", "CUPID STLTECH MTARTECH SANSERA NEOGEN AVADHSUGAR MENONBE DIACABS".split()),
    "Chemicals post-Covid": ("2020-03-01", "2022-12-31", "DEEPAKNTR AARTIIND NAVINFLUOR TATACHEM GNFC CLEAN NOCIL ATUL VINATIORGA GUJALKALI DCMSHRIRAM SRF".split()),
    "Amines": ("2020-03-01", "2022-12-31", "ALKYLAMINE BALAMINES".split()),
    "Sugar": ("2020-06-01", "2024-06-30", "BALRAMCHIN TRIVENI DHAMPURSUG EIDPARRY RENUKA DWARKESH BAJAJHIND".split()),
    "Oil & gas (last ~18M)": ("2025-06-01", "2026-12-31", None),
    "Metals post-Covid": ("2020-03-01", "2022-06-30", "TATASTEEL SAIL JINDALSTEL NMDC HINDALCO NATIONALUM VEDL".split()),
    "Defence": ("2022-01-01", "2024-12-31", "HAL BEL BDL MAZDOCK COCHINSHIP".split()),
    "PSU power/finance/rail": ("2022-06-01", "2024-12-31", "RECLTD PFC NHPC IRFC IRCON RVNL".split()),
    "Capital markets": ("2023-01-01", "2026-12-31", "BSE CDSL ANGELONE MCX".split()),
}


def oracle(g):
    c = g.close.values
    best, lo_i, hi_i, run_min = 0, 0, 0, 0
    for i in range(len(c)):
        if c[i] < c[run_min]:
            run_min = i
        if c[i] / c[run_min] > best:
            best, lo_i, hi_i = c[i] / c[run_min], run_min, i
    return lo_i, hi_i


def episodes(mask):
    m = mask.astype(int).values
    return int(((m[1:] == 1) & (m[:-1] == 0)).sum() + (m[0] == 1 if len(m) else 0))


rows_e, rows_x, swings = [], [], []
for cyc, (a, b, names) in CYCLES.items():
    X = W[(W.date >= a) & (W.date <= b)]
    if names is None:
        Y = X[X.sub_ind.isin(["Oil", "Petroleum Products", "Gas"])]
        rr = Y.groupby("sym").apply(lambda g: g.close.max() / g.close.iloc[0] if g.liquid.iloc[-1] else np.nan).dropna()
        names = list(rr.sort_values(ascending=False).head(6).index)
    for s in names:
        g = X[X.sym == s].reset_index(drop=True)
        if len(g) < 30:
            continue
        lo, hi = oracle(g)
        L, H = g.close[lo], g.close[hi]
        mv = np.log(H / L)
        swings.append(dict(cycle=cyc, sym=s, low=g.date[lo].date(), peak=g.date[hi].date(), gain=(H / L - 1) * 100, weeks=hi - lo))
        for k, f in ENTRY.items():
            m = f(g).fillna(False).astype(bool)
            near = m[max(0, lo - 4): lo + 5].any()
            fire = m[lo: hi + 1]
            if fire.any():
                j = fire.idxmax()
                cap = np.log(H / g.close[j]) / mv * 100
                lag = j - lo
            else:
                cap, lag = 0.0, np.nan
            on_run = m[lo: hi + 1].mean() * 100
            rows_e.append(dict(cycle=cyc, sym=s, tool=k, near_low=near, lag_w=lag, capture=cap, on_during_run=on_run))
        for k, f in EXIT.items():
            m = f(g).fillna(False).astype(bool)
            near = m[max(0, hi - 4): hi + 5].any()
            # false alarms: separate firings during the run-up (low+4w .. peak-4w)
            fa = episodes(m[lo + 4: max(lo + 4, hi - 4)]) if hi - lo > 8 else 0
            w = m[max(lo + 1, hi - 13):]
            if w.any():
                j = w.idxmax()
                lead = j - hi
                kept = g.close[j] / H * 100
            else:
                lead, kept = np.nan, np.nan
            rows_x.append(dict(cycle=cyc, sym=s, tool=k, near_peak=near, lead_w=lead, price_vs_peak=kept, false_alarms=fa))

E, X_, S = pd.DataFrame(rows_e), pd.DataFrame(rows_x), pd.DataFrame(swings)
S.to_csv(f"{O}/oracle_swings.csv", index=False)
E.to_csv(f"{O}/oracle_entry.csv", index=False)
X_.to_csv(f"{O}/oracle_exit.csv", index=False)
pd.set_option("display.width", 250)
print(S.round(0).to_string(index=False))
es = E.groupby("tool").agg(on_near_low=("near_low", "mean"), med_lag_w=("lag_w", "median"), never=("lag_w", lambda s: s.isna().mean()),
                           med_capture=("capture", "median"), mean_capture=("capture", "mean"), on_during_run=("on_during_run", "median"))
es[["on_near_low", "never"]] *= 100
print("\nENTRY tools (n swings =", len(S), ")")
print(es.sort_values("mean_capture", ascending=False).round(0).to_string())
xs = X_.groupby("tool").agg(on_near_peak=("near_peak", "mean"), med_lead_w=("lead_w", "median"), never=("lead_w", lambda s: s.isna().mean()),
                            med_price_vs_peak=("price_vs_peak", "median"), false_alarms=("false_alarms", "median"),
                            mean_false=("false_alarms", "mean"))
xs[["on_near_peak", "never"]] *= 100
print("\nEXIT tools")
print(xs.sort_values("med_price_vs_peak", ascending=False).round(1).to_string())
print("\nEntry capture by cycle (median %)")
print(E.pivot_table(index="tool", columns="cycle", values="capture", aggfunc="median").round(0).to_string())
print("\nExit price vs peak by cycle (median %)")
print(X_.pivot_table(index="tool", columns="cycle", values="price_vs_peak", aggfunc="median").round(0).to_string())
