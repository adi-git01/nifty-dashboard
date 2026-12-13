"""
Re-audit (second pass) — unconditional, tradeable evaluation.

Fixes three biases in the Phase 3-5 scorecards:
  1. Window asymmetry: winner fires were counted over [trough-34d, peak] (months-years)
     vs controls over +/-34d, so fire/fp "SNR" mostly measured window length.
  2. Hindsight conditioning: capture was only measured on stocks known to double.
  3. Exit test only looked at fires on/after the known peak -> extension signals scored
     "0 giveback" tautologically.

Here every signal fire on every liquid stock-day is an event (no knowledge of the future),
executed at next-day open, scored on forward outcomes; then entry x exit rules are run as
actual trades with costs. IS = signal date <= 2023-12-31, OOS = signal date >= 2024-01-01.
"""
import numpy as np
import pandas as pd
import config as C

COLS = ["date", "ticker", "open", "high", "low", "close", "volume", "nifty_close",
        "sig_patA", "sig_patB", "sig_rs_div", "sig_golden", "sig_ts_up", "sig_near_high",
        "comp_rs", "bbw_rank", "rs_leads_price", "is_sector_leader", "trend_score",
        "ma50", "ma200", "ema21", "stage", "ext_z50", "char_break", "dist_52w"]
COOLDOWN = 20          # trading days between counted events per ticker/rule
COST = 0.004           # round-trip cost
STOP = 0.25            # catastrophe stop (close basis), applied to every exit rule
IS_END = pd.Timestamp(C.IS_END)
OOS_START = pd.Timestamp(C.OOS_START)


def load():
    p = pd.read_parquet("data_cache/features_panel.parquet", columns=COLS)
    p["date"] = pd.to_datetime(p["date"])
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = p.groupby("ticker", sort=False)
    # causal liquidity: 63d median turnover >= 1cr
    p["turn"] = p["close"] * p["volume"]
    p["liquid"] = g["turn"].transform(lambda s: s.rolling(63, min_periods=40).median()) >= C.MIN_MEDIAN_TURNOVER_CR * 1e7
    # forward outcomes, entry = next-day open
    entry = g["open"].shift(-1)
    for k in (126, 252):
        p[f"fwd{k}"] = g["close"].shift(-k) / entry - 1
        p[f"nfwd{k}"] = g["nifty_close"].shift(-k) / g["nifty_close"].shift(-1) - 1
    # max-favourable / max-adverse over next 252d (did it double? did it crash?)
    rev = p.iloc[::-1]
    gr = rev.groupby("ticker", sort=False)
    fmax = gr["high"].transform(lambda s: s.rolling(252, min_periods=200).max().shift(1)).iloc[::-1]
    fmin = gr["low"].transform(lambda s: s.rolling(252, min_periods=200).min().shift(1)).iloc[::-1]
    p["mfe252"] = fmax / entry - 1
    p["mae252"] = fmin / entry - 1
    return p


def entry_rules(p):
    A, B, T = p["sig_patA"] == 1, p["sig_patB"] == 1, p["sig_ts_up"] == 1
    rs, bc, rl, sl = p["comp_rs"] > 0, p["bbw_rank"] < 0.25, p["rs_leads_price"] == 1, p["is_sector_leader"] == 1
    return {
        "sig_patA": A, "patA+comp_rs>0": A & rs, "patA+base_compressed": A & bc,
        "patA+rs_leads_price": A & rl, "patA+sector_leader": A & sl,
        "sig_patB": B, "patB+comp_rs>0": B & rs, "patB+base_compressed": B & bc,
        "patB+rs_leads_price": B & rl,
        "sig_ts_up": T, "ts_up+comp_rs>0": T & rs, "ts_up+rs_leads_price": T & rl,
        "sig_rs_div": p["sig_rs_div"] == 1, "sig_golden": p["sig_golden"] == 1,
        "sig_near_high": p["sig_near_high"] == 1,
    }


def events(p, mask):
    """Fire days with a COOLDOWN-day refractory period per ticker, liquid only."""
    m = (mask & p["liquid"]).astype(np.int8)
    prev = m.groupby(p["ticker"], sort=False).transform(
        lambda s: s.shift(1).rolling(COOLDOWN, min_periods=1).max()).fillna(0)
    return (m == 1) & (prev == 0)


def summarize(ev, base_dbl):
    ev = ev.dropna(subset=["fwd252", "mfe252"])
    if len(ev) < 20:
        return dict(n=len(ev))
    dbl = (ev["mfe252"] >= 1.0).mean()
    return dict(
        n=len(ev),
        med_fwd126=round(ev["fwd126"].median(), 3),
        med_fwd252=round(ev["fwd252"].median(), 3),
        mean_fwd252=round(ev["fwd252"].clip(upper=5).mean(), 3),
        med_excess252=round((ev["fwd252"] - ev["nfwd252"]).median(), 3),
        hit_pos252=round((ev["fwd252"] > 0).mean(), 3),
        p_double=round(dbl, 3),
        double_lift=round(dbl / base_dbl, 2) if base_dbl else np.nan,
        p_crash30=round((ev["mae252"] <= -0.30).mean(), 3),
    )


def event_study(p, rules):
    liquid = p[p["liquid"]].dropna(subset=["fwd252", "mfe252"])
    out = []
    for per, sel in [("IS", liquid["date"] <= IS_END), ("OOS", liquid["date"] >= OOS_START)]:
        base = liquid[sel]
        base_dbl = (base["mfe252"] >= 1.0).mean()
        out.append(dict(rule="BASE (all liquid stock-days)", period=per, **summarize(base, base_dbl)))
        for nm, m in rules.items():
            e = events(p, m)
            ev = p[e]
            ev = ev[(ev["date"] <= IS_END) if per == "IS" else (ev["date"] >= OOS_START)]
            out.append(dict(rule=nm, period=per, **summarize(ev, base_dbl)))
    return pd.DataFrame(out)


def yearly_stability(p, rules):
    """Per signal-year: rule median fwd252 minus same-year base median (pct points).
    Seven regimes instead of one IS/OOS split; counts years the rule beat its own base."""
    liquid = p[p["liquid"]].dropna(subset=["fwd252"])
    yr = liquid["date"].dt.year
    base = liquid.groupby(yr)["fwd252"].median()
    rows = []
    for nm, m in rules.items():
        ev = p[events(p, m)].dropna(subset=["fwd252"])
        g = ev.groupby(ev["date"].dt.year)["fwd252"].agg(["median", "size"])
        g = g[g["size"] >= 15]
        d = (g["median"] - base.reindex(g.index)).round(3)
        row = {"rule": nm, **{int(y): v for y, v in d.items()}}
        row["years_beat_base"] = f"{int((d > 0).sum())}/{len(d)}"
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------- trade simulation ----------------
def exit_rules(d):
    t50 = d["trend_score"].values < 50
    return {
        "trend<50 (current)": t50,
        "close<ma50": d["close"].values < d["ma50"].values,
        "stage3or4": np.isin(d["stage"].values, [3, 4]),
        "char_break|trend<50": (d["char_break"].values == 1) | t50,
        "close<ema21": d["close"].values < d["ema21"].values,
        "ext_z50>2 (as full exit)": d["ext_z50"].values > 2,
        "close<ma200": d["close"].values < d["ma200"].values,
        "hold 252d": np.zeros(len(d), bool),
    }


def simulate(p, rules, entry_names, max_hold=756):
    trades = []
    for tk, d in p.groupby("ticker", sort=False):
        d = d.reset_index(drop=True)
        n = len(d)
        if n < 300:
            continue
        op, cl, dt = d["open"].values, d["close"].values, d["date"].values
        liq = d["liquid"].values
        xr = exit_rules(d)
        for en in entry_names:
            em = rules[en].reindex(d["_rid"]).values & liq
            for xn, xm in xr.items():
                i = 0
                while i < n - 2:
                    if not em[i]:
                        i += 1
                        continue
                    e_i = i + 1                       # buy next open
                    epx = op[e_i]
                    if not np.isfinite(epx) or epx <= 0:
                        i += 1
                        continue
                    lim = min(n - 1, e_i + (252 if xn == "hold 252d" else max_hold))
                    cand = []
                    # exit arms only after its condition has been FALSE once since entry
                    # (turnaround entries are often already below MA/trend<50 on day 1)
                    if xn != "hold 252d":
                        seg = xm[e_i:lim]
                        falses = np.flatnonzero(~seg)
                        if falses.size:
                            h = np.flatnonzero(seg[falses[0]:])
                            if h.size:
                                cand.append(e_i + falses[0] + h[0])
                    # uniform catastrophe stop: close <= -25% from entry (applies to all rules)
                    st = np.flatnonzero(cl[e_i:lim] <= epx * (1 - STOP))
                    if st.size:
                        cand.append(e_i + st[0])
                    if cand:
                        s_i = min(cand)
                        x_i = min(s_i + 1, n - 1); xpx = op[x_i]; open_ = False
                    else:
                        x_i = lim; xpx = cl[x_i]; open_ = (x_i == n - 1)
                    ret = xpx / epx - 1 - COST
                    trades.append((en, xn, tk, dt[e_i], x_i - e_i, ret,
                                   cl[e_i:x_i + 1].max() / epx - 1, open_))
                    i = x_i + 1                        # one position per ticker
    return pd.DataFrame(trades, columns=["entry", "exit", "ticker", "entry_date", "hold",
                                         "ret", "mfe", "open_at_end"])


def trade_stats(t):
    g = t["ret"]
    wins, losses = g[g > 0].sum(), -g[g < 0].sum()
    big = t[t["mfe"] >= 1.0]                          # trades that rode through a double
    return pd.Series(dict(
        n=len(t), win_rate=round((g > 0).mean(), 3), med_ret=round(g.median(), 3),
        mean_ret=round(g.clip(upper=5).mean(), 3), p10_ret=round(g.quantile(0.10), 3),
        profit_factor=round(wins / losses, 2) if losses > 0 else np.nan,
        med_hold=int(t["hold"].median()),
        ret_per_yr=round(g.clip(upper=5).sum() / t["hold"].sum() * 252, 3),
        kept_of_double=round((big["ret"] / big["mfe"]).median(), 3) if len(big) >= 10 else np.nan,
    ))


def main():
    p = load()
    p["_rid"] = np.arange(len(p))
    print(f"[reaudit] rows={len(p):,} liquid={p['liquid'].mean():.2%}")
    rules = entry_rules(p)

    es = event_study(p, rules)
    es.to_csv("outputs/reaudit_event_study.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n=== Unconditional event study (next-open entry, all liquid fires, 20d cooldown) ===")
    print(es.to_string(index=False))

    ys = yearly_stability(p, rules)
    ys.to_csv("outputs/reaudit_yearly.csv", index=False)
    print("\n=== Year-by-year: rule median fwd252 minus same-year base median ===")
    print(ys.to_string(index=False))

    rules_rid = {k: pd.Series(v.values, index=p["_rid"].values) for k, v in rules.items()}
    sim_entries = ["sig_patA", "patA+comp_rs>0", "sig_patB", "patB+comp_rs>0",
                   "sig_ts_up", "ts_up+rs_leads_price"]
    t = simulate(p, rules_rid, sim_entries)
    t["period"] = np.where(pd.to_datetime(t["entry_date"]) <= IS_END, "IS",
                           np.where(pd.to_datetime(t["entry_date"]) >= OOS_START, "OOS", "gap"))
    t.to_parquet("data_cache/reaudit_trades.parquet")
    ts = (t[t["period"] != "gap"].groupby(["entry", "exit", "period"])
          .apply(trade_stats, include_groups=False).reset_index())
    ts.to_csv("outputs/reaudit_trades.csv", index=False)
    print("\n=== Trade simulation (next-open fills, 0.4% round trip, one position per ticker) ===")
    print(ts.to_string(index=False))


if __name__ == "__main__":
    main()
