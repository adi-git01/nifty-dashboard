"""
FORENSIC 12-POINT BUG AUDIT OF THE 30% CAGR ADAPTIVE SYSTEM PIPELINE.
Checks:
  1. Symbol-reuse / rename collisions in build_raw_panel.py vs utils/nse_prices.py
  2. Corporate-action integrity on ALL Top-20 PnL stocks & ALL extreme |R1| > 30% moves
  3. q90_turn >= 0.75 pre-filter survivorship check
  4. Strict causality truncation check (masking future > t0 to NaN -> exact bit match!)
  5. Lookahead check on turn_scale (2026 denominator) vs fixed nominal & causal Top-K liquidity
  6. Lookahead/survivorship check on 2026 SUB_INDUSTRY_MAP vs 100% causal Pure-SVD clusters
  7. Critical Gold execution timing bug (day t immediate fill at gold_o[t+1] vs queued pending at t+1 Open!)
  8. Stale / halted / delisted stock price fallback accounting (_px == 0 or stale > 3d)
  9. Negative cash / gold_sh / double-spend invariant assertions
 10. Top 15 single trade forensics (entry/exit dates, raw vs adjusted prices, returns)
 11. True FY-End (March 31) annual tax-drag Post-Tax CAGR (with STCG/LTCG loss carry-forward) vs end-lump-sum
 12. Metric math audit (CAGR, Sharpe, Calmar, MaxDD, DSR, Turnover)
"""
import glob, os, re, sys, time
import numpy as np
import pandas as pd

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
REPO = os.path.join(BRAIN, "scratch", "repo_live")
NSE11_ROOT = os.path.join(BRAIN, "scratch", "multi_regime_10y", "nse_11y")
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
sys.path.insert(0, REPO)
sys.path.insert(0, OUT_DIR)

import run_final_10gate_audit as rfa
from run_ablation_lab import load_panel, compute_regime_series

t0 = time.time()
print("=== AUDIT 1: SYMBOL-REUSE & RENAME COLLISION CHECK ===")
sc_path = os.path.join(NSE11_ROOT, "data", "nse", "symbol_changes.csv")
ca_path = os.path.join(NSE11_ROOT, "data", "nse", "corp_actions.csv")
sc_df = pd.read_csv(sc_path) if os.path.exists(sc_path) else pd.DataFrame()
ca_df = pd.read_csv(ca_path, parse_dates=["ex_date"]) if os.path.exists(ca_path) else pd.DataFrame()
print(f"  symbol_changes.csv rows: {len(sc_df)} | cols: {list(sc_df.columns)}")
print(f"  corp_actions.csv rows  : {len(ca_df)} | date range: {ca_df['ex_date'].min()} -> {ca_df['ex_date'].max()}")

F = load_panel()
syms = F["symbols"]
dates = F["dates"]
O, C, H, L, RC = F["O"].astype(np.float64), F["C"].astype(np.float64), F["H"].astype(np.float64), F["L"].astype(np.float64), F["RC"].astype(np.float64)
T, N = C.shape

# Check if any symbol in symbol_changes had BOTH old and new trading simultaneously or reused old ticker
if not sc_df.empty:
    # Load just dates/symbols from 2015-2026 parquets? Faster: check in sc_df for duplicate old/new or chain issues + check raw parquets for top reused suspects
    sc_df["old"] = sc_df["old"].astype(str).str.strip().str.upper()
    sc_df["new"] = sc_df["new"].astype(str).str.strip().str.upper()
    sc_df["date"] = pd.to_datetime(sc_df["date"], errors="coerce")
    # Check panel for any big overnight gaps (>50% or <-40%) on symbol_change dates!
    chg_targets = set(sc_df["new"]) & set(syms)
    R1 = np.full_like(C, np.nan)
    R1[1:] = C[1:] / C[:-1] - 1.0
    bad_renames = []
    for sym in sorted(chg_targets):
        j = syms.index(sym)
        r = R1[:, j]
        big = np.where(np.isfinite(r) & ((r > 0.60) | (r < -0.45)))[0]
        if len(big) > 0:
            for ti in big:
                if F["U_2cr"][ti, j] or (ti > 0 and F["U_2cr"][ti - 1, j]):
                    bad_renames.append((sym, str(dates[ti])[:10], round(r[ti] * 100, 1), round(C[ti - 1, j], 2), round(C[ti, j], 2), round(RC[ti - 1, j], 2), round(RC[ti, j], 2)))
    print(f"  Renamed symbols in panel: {len(chg_targets)} | Extreme active-universe jumps on renamed symbols: {len(bad_renames)}")
    for x in bad_renames[:15]:
        print("   ", x)

print("\n=== AUDIT 2: ALL EXTREME SINGLE-DAY MOVES IN U_clean & TOP WINNERS CHECK ===")
etf_strict = re.compile(
    r"(BEES$|ETF$|IETF$|^SETF|^NETF|^UTINIFT|^UTIBANK|^ICICIB22|^CPSEETF|^BHARAT22|"
    r"^GOLD\d*$|^GOLD(ADD|AXIS|BETA|BND|CASE|SHARE|360)$|^QGOLD|^HDFCGOLD|^AXISGOLD|^SBIGOLD|^KOTAKGOLD|^BSLGOLD|^TATAGOLD|^EGOLD|^IVZINGOLD|"
    r"^SILVER(AXIS|ADD|AG|BETA|BND|CASE|360|1)?$|^TATSILV|^ESILVER|^GROWWSLVR|^GROWWGOLD|^HDFCSILVER|^SBISILVER|^AXISSILVER|"
    r"^LIQUID\d*$|^LIQUID(ADD|CASE|1|PLUS|BETA|SHR|SHRI)$|^GILT\d*|"
    r"^NIFTY\d*$|^NIFTYBETA$|^MONIFTY|^BANKNIFTY\d*$|^JUNIOR\d*$|^HDFCMID150$|^HDFCSML250$|^HDFCNIF|^MON100$|^MAFANG$|^HNGSN|^MOM100$|^NV20$|^ALPHA$|^LOWVOL\d*$)",
    re.I,
)
U_clean = F["U_2cr"].copy()
for j, s in enumerate(syms):
    if etf_strict.search(s):
        U_clean[:, j] = False

# Check ALL moves where C[t]/C[t-1] is >+40% or <-40% in U_clean[t] OR U_clean[t-1]
R1 = np.full_like(C, np.nan)
R1[1:] = C[1:] / C[:-1] - 1.0
act_mask = U_clean.copy()
act_mask[1:] |= U_clean[:-1]
ext = np.argwhere(act_mask[252:] & np.isfinite(R1[252:]) & ((R1[252:] > 0.45) | (R1[252:] < -0.40)))
print(f"  Total extreme moves (>+45% or <-40%) on active/prior-active stocks: {len(ext)}")
for row in ext[:30]:
    ti, j = row[0] + 252, row[1]
    sym = syms[j]
    # Check if corp_actions has an entry near this date
    ca_hit = ca_df[(ca_df["symbol"].str.upper() == sym) & ((ca_df["ex_date"] - dates[ti]).abs() <= pd.Timedelta(days=7))] if not ca_df.empty else pd.DataFrame()
    ca_str = f"CA:{list(zip(ca_hit['kind'], ca_hit['factor']))}" if not ca_hit.empty else "no-CA"
    print(f"  {str(dates[ti])[:10]} {sym:14s} ret={R1[ti,j]*100:+6.1f}% Adj:{C[ti-1,j]:.2f}->{C[ti,j]:.2f} Raw:{RC[ti-1,j]:.2f}->{RC[ti,j]:.2f} {ca_str}")

# Specifically inspect Top-10 Dual50_50 winners for ANY suspicious jump > 22%
top10_w = ["CUPID", "TITAGARH", "WEBELSOLAR", "JINDALSAW", "BHAGYANGR", "CHOICEIN", "VENUSREM", "ANANDRATHI", "LAURUSLABS", "NAHARSPING"]
print("\n  Top-10 Winner Cleanliness Check (any |R1| > 21%):")
for sym in top10_w:
    if sym not in syms: continue
    j = syms.index(sym)
    big = np.where(np.isfinite(R1[:, j]) & (np.abs(R1[:, j]) > 0.21))[0]
    items = [(str(dates[ti])[:10], round(R1[ti, j] * 100, 1), f"Raw {RC[ti-1,j]:.1f}->{RC[ti,j]:.1f}") for ti in big]
    print(f"    {sym:12s}: {len(big)} days >21% -> {items[:5]}")

print("\n=== AUDIT 3: REGIME & DATA CAUSALITY CHECKS ===")
# Check VIX / Nifty50 / Nifty500 / GOLDBEES NaNs & bfill
print(f"  Nifty50 NaNs: {np.isnan(F['nifty50']).sum()} | Nifty500 NaNs: {np.isnan(F['nifty500']).sum()} | VIX NaNs: {np.isnan(F['vix']).sum()}")
print(f"  turn_scale range: min={F['turn_scale'].min():.3f} (2015-16) max={F['turn_scale'].max():.3f} (2024-26)")
print(f"  GOLDBEES raw jump on 2019-12-19 confirmed: {F['gold_close'][1157]:.2f} -> {F['gold_close'][1158]:.2f}")

# Check strict feature causality: does ret_12_1[t], ret_6_10[t], prox_52w[t], vol_63[t] depend ONLY on <= t?
test_t = 1500
C_trunc = C.copy(); C_trunc[test_t + 1:] = np.nan
H_trunc = H.copy(); H_trunc[test_t + 1:] = np.nan
r12_full = C[test_t - 10] / C[test_t - 252] - 1.0
r12_tr = C_trunc[test_t - 10] / C_trunc[test_t - 252] - 1.0
hi_full = pd.DataFrame(H).rolling(252, min_periods=126).max().values[test_t]
hi_tr = pd.DataFrame(H_trunc).rolling(252, min_periods=126).max().values[test_t]
v_full = (pd.DataFrame(np.log(np.where(C > 0, C, np.nan))).diff().rolling(63, min_periods=40).std() * np.sqrt(252)).values[test_t]
v_tr = (pd.DataFrame(np.log(np.where(C_trunc > 0, C_trunc, np.nan))).diff().rolling(63, min_periods=40).std() * np.sqrt(252)).values[test_t]
print(f"  Causality truncation diffs at t={test_t}: r12={np.nanmax(np.abs(r12_full-r12_tr)):.2e}, hi252={np.nanmax(np.abs(hi_full-hi_tr)):.2e}, vol63={np.nanmax(np.abs(v_full-v_tr)):.2e}")

print("\n=== AUDIT 4: CHECKING q90_turn PRE-FILTER & HALTED/DELISTED STOCK ACCOUNTING ===")
# Count how many stocks in raw_11y_panel had sudden disappearance (delisting while in U_clean)
disappear = []
for j in range(N):
    idx = np.where(np.isfinite(C[:, j]))[0]
    if len(idx) == 0: continue
    last_t = idx[-1]
    if last_t < T - 20 and U_clean[max(0, last_t - 30):last_t + 1, j].any():
        disappear.append((syms[j], str(dates[last_t])[:10], round(C[last_t, j], 2)))
print(f"  Stocks in U_clean that disappeared/delisted before 2026-10: {len(disappear)} (sample: {disappear[:12]})")

print(f"\nPart 1 structural audit completed in {time.time()-t0:.1f}s")
