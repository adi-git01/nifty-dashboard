import os, sys, numpy as np, pandas as pd
sys.path.insert(0, r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd\scratch\adaptive_30cagr")
from run_ablation_lab import load_panel

F = load_panel()
dates = F["dates"]
syms = F["symbols"]
C = F["C"].astype(np.float64)
O = F["O"].astype(np.float64)
gc, go = F["gold_close"].astype(np.float64), F["gold_open"].astype(np.float64)

# 1. Check GOLDBEES jumps
gr = gc[1:] / gc[:-1] - 1.0
gj = np.where((np.abs(gr) > 0.15) & np.isfinite(gr))[0]
print("=== GOLDBEES SINGLE-DAY JUMPS > 15% ===")
for i in gj:
    print(f"  {str(dates[i+1])[:10]}: C[{i}]={gc[i]:.2f} -> O[{i+1}]={go[i+1]:.2f}, C[{i+1}]={gc[i+1]:.2f} (ret={gr[i]*100:+.1f}%)")

# 2. Check CUPID full trajectory & largest daily moves
for sym in ("CUPID", "TITAGARH", "BAJFINANCE", "SIGMAADV"):
    if sym not in syms: continue
    j = syms.index(sym)
    s = pd.Series(C[:, j], index=dates).dropna()
    r = s.pct_change().dropna()
    print(f"\n=== {sym} (count={len(s)}, min={s.min():.2f}, max={s.max():.2f}) ===")
    for yr in range(2016, 2027):
        sub = s.loc[f"{yr}-01-01":f"{yr}-12-31"]
        if len(sub) > 0:
            print(f"  {yr}: start={sub.iloc[0]:.2f} end={sub.iloc[-1]:.2f} max={sub.max():.2f}")
    big = r[r.abs() > 0.22]
    if len(big) > 0:
        print(f"  Daily moves >22% ({len(big)}): {[(str(d)[:10], round(v*100, 1)) for d, v in big.items()[:10]]}")
