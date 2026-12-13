"""
Phase 1 — Winner & control universe construction.
Winner labeling uses hindsight (it is the ground truth). Signals never do.

Winner: a major trough -> peak move of >= WINNER_MIN_GAIN within [3,36] months,
passing a liquidity floor. Peak = running max before a >= EXIT_DRAWDOWN pullback.
Archetype: Fast Cyclical Burst (<=9mo) vs Multi-Year Compounder; plus sector-cycle tag.

Control (failed move): a 20-40% pop off a local low that then round-tripped
(gave back >= 80% of the pop) — a false start the system should NOT chase.
"""
import numpy as np
import pandas as pd
import config as C

TRADING_MONTH = 21
SEED2CYCLE = {t: cyc for cyc, lst in C.CYCLE_SEEDS.items() for t in lst}


def _liquidity_cr(g, i, win=63):
    lo = max(0, i - win)
    seg = g.iloc[lo:i + 1]
    turn = (seg["close"] * seg["volume"]).median()
    return (turn or 0) / 1e7  # rupees -> crore


def detect_winners(g):
    g = g.reset_index(drop=True)
    c = g["close"].values
    n = len(c)
    if n < 200:
        return []
    w = 126  # +/- 6mo window for a "major" trough
    moves = []
    i = w
    while i < n - 63:
        lo = max(0, i - w); hi = min(n, i + w)
        if c[i] == c[lo:hi].min():          # major trough (hindsight ok)
            trough_px = c[i]
            run_max = trough_px; peak_idx = i
            j = i + 1; cap = i + int(C.WINNER_MAX_MONTHS * TRADING_MONTH)
            while j < min(n, cap):
                if c[j] > run_max:
                    run_max = c[j]; peak_idx = j
                if c[j] <= run_max * (1 - C.EXIT_DRAWDOWN):
                    break
                j += 1
            months = (peak_idx - i) / TRADING_MONTH
            gain = run_max / trough_px - 1
            if gain >= C.WINNER_MIN_GAIN and C.WINNER_MIN_MONTHS <= months <= C.WINNER_MAX_MONTHS:
                if _liquidity_cr(g, i) >= C.MIN_MEDIAN_TURNOVER_CR:
                    moves.append(dict(
                        trough_i=i, peak_i=peak_idx,
                        trough_date=g["date"].iloc[i], peak_date=g["date"].iloc[peak_idx],
                        trough_px=round(trough_px, 2), peak_px=round(run_max, 2),
                        gain_pct=round(gain * 100, 1), months=round(months, 1)))
                    i = peak_idx          # jump past this move to avoid overlap
        i += 1
    return moves


def detect_controls(g):
    """Failed 20-40% pops that round-tripped."""
    g = g.reset_index(drop=True)
    c = g["close"].values; n = len(c)
    if n < 150:
        return []
    out = []; i = 63
    while i < n - 126:
        lo = max(0, i - 63)
        if c[i] == c[lo:i + 1].min():     # local low
            seg = c[i:i + 63]             # look 3mo for a pop
            pk = seg.max(); pki = i + seg.argmax()
            pop = pk / c[i] - 1
            if C.CONTROL_MIN_POP <= pop <= C.CONTROL_MAX_POP:
                fwd = c[pki:i + 189]       # 6mo after the peak
                giveback_level = c[i] + 0.2 * (pk - c[i])   # retrace >=80% of the pop
                if len(fwd) and fwd.min() <= giveback_level:
                    out.append(dict(event_date=g["date"].iloc[i], low_px=round(c[i], 2),
                                    pop_pct=round(pop * 100, 1)))
                    i = pki
        i += 1
    return out


def main():
    px = pd.read_parquet("data_cache/prices_long.parquet")
    uni = pd.read_csv(C.UNIVERSE_CSV).rename(columns={"Ticker": "ticker"})
    sub = dict(zip(uni["ticker"], uni["Sub_Industry"]))

    W, K = [], []
    for tk, g in px.groupby("ticker", sort=False):
        g = g.sort_values("date")
        for m in detect_winners(g):
            m["ticker"] = tk
            m["sub_industry"] = sub.get(tk, "Unknown")
            m["archetype"] = "Fast Cyclical Burst" if m["months"] <= C.FAST_BURST_MONTHS else "Multi-Year Compounder"
            m["cycle_tag"] = SEED2CYCLE.get(tk, "")
            W.append(m)
        for k in detect_controls(g):
            k["ticker"] = tk; k["sub_industry"] = sub.get(tk, "Unknown")
            K.append(k)

    wdf = pd.DataFrame(W)
    # drop control events that fall inside any winning move for the same ticker
    kdf = pd.DataFrame(K)
    if not wdf.empty and not kdf.empty:
        win_ranges = wdf.groupby("ticker").apply(
            lambda d: list(zip(d["trough_date"], d["peak_date"])), include_groups=False).to_dict()

        def _in_win(r):
            for a, b in win_ranges.get(r["ticker"], []):
                if a <= r["event_date"] <= b:
                    return True
            return False
        kdf = kdf[~kdf.apply(_in_win, axis=1)].reset_index(drop=True)

    wdf = wdf.sort_values("gain_pct", ascending=False).reset_index(drop=True)
    wdf.to_csv("outputs/winners.csv", index=False)
    kdf.to_csv("outputs/controls.csv", index=False)

    print(f"[winners] {len(wdf)} winning moves across {wdf.ticker.nunique()} tickers")
    print(wdf["archetype"].value_counts().to_string())
    print("by year of trough:")
    print(pd.to_datetime(wdf["trough_date"]).dt.year.value_counts().sort_index().to_string())
    print(f"[controls] {len(kdf)} failed-move events across {kdf.ticker.nunique()} tickers")
    print("\nTop 12 winners:")
    print(wdf[["ticker", "sub_industry", "archetype", "trough_date", "peak_date", "gain_pct", "months"]]
          .head(12).to_string(index=False))


if __name__ == "__main__":
    main()
