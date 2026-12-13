"""
STUDY #3: LIVE-WINDOW APPLICATION FROM 27 FEB 2026 TO 30 NOV 2026 (PRESENT DAY!)

Builds a fresh, 100% strictly causal NSE price + index + GOLDBEES + SEBI-lagged PIT fundamental
panel from repo_live/data/nse/ (2024-01-01 -> 2026-11-30, giving 2+ years of exact warm-up for
252d EWLS ResIR_rob, FIP, Ret_12_1, Ret_6_10, Prox_52WH, DMA100, and Pure-SVD Regime D_disp!).

Starts deploying fresh capital strictly on 2026-02-27 close (first execution 2026-03-02 Open)
through 2026-11-30 close, evaluating:
  1. Audited v2 Dual50_50 (Price/Micro Only, 4-Tranche Staggered & 1-Tranche Day-1 Deploy)
  2. Audited v2 + PIT Soft Fundamental Overlay (+25% SEBI-lagged Q/A Fund Blend)
  3. Core Sleeve vs Funnel Sleeve vs T-Bill Only vs 40 bps RT vs 100 bps RT
  4. Same-window benchmarks: Nifty 50, Nifty 500, GOLDBEES, EW Liquid >= Rs 2 Cr/d
Outputs exact metrics (Total Return, Annualized CAGR, MaxDD, Sharpe, Calmar, Monthly Returns,
Regime Allocation Path, Top Winners/Losers, Closed Trades, and Live Open Portfolio as of 2026-11-30!).
"""
import glob, json, os, re, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
REPO = os.path.join(BRAIN, "scratch", "repo_live")
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
sys.path.insert(0, REPO)
sys.path.insert(0, OUT_DIR)

import utils.nse_prices as npx
from run_ablation_lab import compute_regime_series

t0 = time.time()
nse_dir = os.path.join(REPO, "data", "nse")

# 1. Load 2024_01 .. 2026_10 monthly parquets + 202611* daily parquets!
p_monthly = sorted(f for f in glob.glob(os.path.join(nse_dir, "prices", "*.parquet")) if os.path.basename(f) >= "2024_01")
p_daily = sorted(glob.glob(os.path.join(nse_dir, "prices", "d", "*.parquet")))
i_monthly = sorted(f for f in glob.glob(os.path.join(nse_dir, "indices", "*.parquet")) if os.path.basename(f) >= "2024_01")
i_daily = sorted(glob.glob(os.path.join(nse_dir, "indices", "d", "*.parquet")))

print(f"[LOAD] Reading {len(p_monthly)} monthly + {len(p_daily)} daily price files; {len(i_monthly)}+{len(i_daily)} index files...", flush=True)
cols_p = ["date", "symbol", "series", "open", "high", "low", "close", "prev_close", "volume", "deliv_pct"]
raw_eq = pd.concat([pd.read_parquet(f, columns=cols_p) for f in p_monthly + p_daily], ignore_index=True)
raw_eq["date"] = pd.to_datetime(raw_eq["date"]).dt.normalize()
raw_eq["symbol"] = raw_eq["symbol"].astype(str).str.strip().str.upper()
raw_eq["series"] = raw_eq["series"].astype(str).str.strip().str.upper()
raw_eq = raw_eq[raw_eq["series"].isin(["EQ", "BE", "BZ"])].copy()
raw_eq["_sr"] = raw_eq["series"].map({"EQ": 0, "BE": 1, "BZ": 2}).fillna(9)
raw_eq = raw_eq.sort_values(["date", "symbol", "_sr"]).drop_duplicates(["date", "symbol"], keep="first").drop(columns="_sr")

# Load indices
want_ix = {"nifty 50", "nifty 500", "india vix"}
ix_parts = []
for f in i_monthly + i_daily:
    d = pd.read_parquet(f, columns=["date", "index", "close"])
    d["_il"] = d["index"].astype(str).str.strip().str.lower()
    d = d[d["_il"].isin(want_ix)]
    if not d.empty: ix_parts.append(d)
raw_ix = pd.concat(ix_parts, ignore_index=True)
raw_ix["date"] = pd.to_datetime(raw_ix["date"]).dt.normalize()
def _ex_ix(name):
    s = raw_ix[raw_ix["_il"] == name].sort_values("date").drop_duplicates("date", keep="last").set_index("date")["close"]
    return pd.to_numeric(s, errors="coerce").dropna()
nifty50 = _ex_ix("nifty 50")
nifty500 = _ex_ix("nifty 500")
vix = _ex_ix("india vix")

# Stitch symbol renames safely (respecting date < when & reused-symbol guard from utils/nse_prices.py!)
sc_path = os.path.join(nse_dir, "symbol_changes.csv")
ca_path = os.path.join(nse_dir, "corp_actions.csv")
acts_by_sym = {}
if os.path.exists(ca_path):
    ca = pd.read_csv(ca_path, parse_dates=["ex_date"])
    ca = ca[ca["kind"].isin(["split", "bonus", "consolidation", "demerger", "rights"])]
    for r in ca.itertuples():
        fac = float(r.factor) if pd.notna(r.factor) else np.nan
        acts_by_sym.setdefault(str(r.symbol).strip().upper(), []).append((r.ex_date, fac, str(r.kind), None))

if os.path.exists(sc_path):
    sc = pd.read_csv(sc_path)
    sc["old"] = sc["old"].astype(str).str.strip().str.upper()
    sc["new"] = sc["new"].astype(str).str.strip().str.upper()
    sc["date"] = pd.to_datetime(sc["date"], errors="coerce").dt.normalize()
    max_by_sym = raw_eq.groupby("symbol")["date"].max().to_dict()
    for r in sc.dropna(subset=["date"]).itertuples():
        if r.old == r.new or r.old not in max_by_sym: continue
        # Only rename if old symbol actually stopped trading within 7d of rename date (no reuse!)
        if max_by_sym[r.old] <= r.date + pd.Timedelta(days=7):
            m = (raw_eq["symbol"] == r.old) & (raw_eq["date"] < r.date)
            if m.any():
                raw_eq.loc[m, "symbol"] = r.new
                if r.old in acts_by_sym:
                    acts_by_sym.setdefault(r.new, []).extend([a for a in acts_by_sym[r.old] if a[0] < r.date])
    raw_eq = raw_eq.sort_values(["date", "symbol"]).drop_duplicates(["date", "symbol"], keep="last")

cal = pd.DatetimeIndex(sorted(nifty50.index.unique()))
T = len(cal)
print(f"[CAL] {str(cal[0])[:10]} -> {str(cal[-1])[:10]} ({T} sessions)", flush=True)

# Filter eligible equities (ever >= 60 EQ bars & q90 turn >= 0.75 Cr, strict ETF scrub)
etf_strict = re.compile(
    r"(BEES$|ETF$|IETF$|^SETF|^NETF|^UTINIFT|^UTIBANK|^ICICIB22|^CPSEETF|^BHARAT22|"
    r"^GOLD\d*$|^GOLD(ADD|AXIS|BETA|BND|CASE|SHARE|360)$|^QGOLD|^HDFCGOLD|^AXISGOLD|^SBIGOLD|^KOTAKGOLD|^BSLGOLD|^TATAGOLD|^EGOLD|^IVZINGOLD|"
    r"^SILVER(AXIS|ADD|AG|BETA|BND|CASE|360|1)?$|^TATSILV|^ESILVER|^GROWWSLVR|^GROWWGOLD|^HDFCSILVER|^SBISILVER|^AXISSILVER|"
    r"^LIQUID\d*$|^LIQUID(ADD|CASE|1|PLUS|BETA|SHR|SHRI)$|^GILT\d*|"
    r"^NIFTY\d*$|^NIFTYBETA$|^MONIFTY|^BANKNIFTY\d*$|^JUNIOR\d*$|^HDFCMID150$|^HDFCSML250$|^HDFCNIF|^MON100$|^MAFANG$|^HNGSN|^MOM100$|^NV20$|^ALPHA$|^LOWVOL\d*$)",
    re.I,
)
raw_eq["turn_cr"] = raw_eq["close"] * raw_eq["volume"] / 1e7
stats = raw_eq[raw_eq["series"] == "EQ"].groupby("symbol").agg(
    n_bars=("date", "count"),
    q90=("turn_cr", lambda s: float(np.nanpercentile(s, 90)) if len(s) >= 20 else 0.0),
)
syms = sorted(s for s, r in stats.iterrows() if r["n_bars"] >= 60 and r["q90"] >= 0.75 and not etf_strict.search(s))
N = len(syms)
sym_to_j = {s: j for j, s in enumerate(syms)}
date_to_i = {d: i for i, d in enumerate(cal)}

def _adj(g, sym):
    g = g.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    o, h, l, c, pc = [g[k].values.astype(float) for k in ("open", "high", "low", "close", "prev_close")]
    ret_raw = np.where(pc > 0, c / pc - 1.0, 0.0)
    flat = (h <= l * 1.0005) | ((h - l) / np.maximum(c, 1e-6) < 0.002)
    uc = (flat & (ret_raw >= 0.045)).astype(np.int8)
    lc = (flat & (ret_raw <= -0.045)).astype(np.int8)
    f_px, _ = npx._factors_split_aware(g, acts_by_sym.get(sym, []))
    cum = np.cumprod(f_px[::-1])[::-1]
    sc = np.r_[cum[1:], 1.0]
    sc = np.where((sc > 1e-5) & (sc < 1e4), sc, 1.0)
    return g["date"].values, o * sc, h * sc, l * sc, c * sc, c, (c * g["volume"].values.astype(float)) / 1e7, (g["series"].values == "EQ").astype(np.int8), uc, lc

# GOLDBEES
gb = raw_eq[raw_eq["symbol"] == "GOLDBEES"]
gd, go_a, _, _, gc_a, *_ = _adj(gb, "GOLDBEES")
gold_close = pd.Series(gc_a, index=pd.DatetimeIndex(gd)).reindex(cal).ffill().values
gold_open  = pd.Series(go_a, index=pd.DatetimeIndex(gd)).reindex(cal).ffill().values

O = np.full((T, N), np.nan, dtype=np.float64)
H = np.full((T, N), np.nan, dtype=np.float64)
L = np.full((T, N), np.nan, dtype=np.float64)
C = np.full((T, N), np.nan, dtype=np.float64)
RC = np.full((T, N), np.nan, dtype=np.float64)
TURN = np.full((T, N), np.nan, dtype=np.float64)
IS_EQ = np.zeros((T, N), dtype=np.int8)
UC = np.zeros((T, N), dtype=np.int8)
LC = np.zeros((T, N), dtype=np.int8)

for sym, grp in raw_eq[raw_eq["symbol"].isin(syms)].groupby("symbol"):
    j = sym_to_j[sym]
    ds, oa, ha, la, ca, rc, tc, eq, u, lc = _adj(grp, sym)
    ii = np.array([date_to_i.get(pd.Timestamp(d), -1) for d in ds], dtype=np.int32)
    v = ii >= 0
    O[ii[v], j], H[ii[v], j], L[ii[v], j], C[ii[v], j] = oa[v], ha[v], la[v], ca[v]
    RC[ii[v], j], TURN[ii[v], j], IS_EQ[ii[v], j], UC[ii[v], j], LC[ii[v], j] = rc[v], tc[v], eq[v], u[v], lc[v]

for arr in (O, H, L, C):
    arr[arr <= 0] = np.nan

# 2. Strictly Causal Features (identical to Audited v2!)
R = np.full((T, N), np.nan); R[1:] = C[1:] / C[:-1] - 1.0
R_est = np.clip(R, -0.35, 0.50)
n50 = nifty50.reindex(cal).ffill().values.astype(np.float64)
n500 = nifty500.reindex(cal).ffill().values.astype(np.float64)
vix_v = vix.reindex(cal).ffill().bfill().values.astype(np.float64)
r_n50 = np.r_[0.0, n50[1:] / n50[:-1] - 1.0]

df_C = pd.DataFrame(C); df_H = pd.DataFrame(H); df_T = pd.DataFrame(TURN); df_R = pd.DataFrame(R_est)
med_t20 = df_T.rolling(20, min_periods=10).median().values
med_t60 = df_T.rolling(60, min_periods=20).median().values
lock_frac_63 = pd.DataFrame(((UC == 1) | (LC == 1)).astype(float)).rolling(63, min_periods=20).mean().values
rho1_63 = df_R.rolling(63, min_periods=30).corr(df_R.shift(1)).values

U_2cr = (IS_EQ == 1) & np.isfinite(C) & (RC >= 20.0) & (med_t20 >= 2.0) & (lock_frac_63 <= 0.10) & (~(rho1_63 > 0.35))
dma50 = df_C.rolling(50, min_periods=35).mean().values
dma100 = df_C.rolling(100, min_periods=70).mean().values
dma200 = df_C.rolling(200, min_periods=140).mean().values
ema20 = df_C.ewm(span=20, adjust=False).mean().values

f_smb = np.zeros(T)
for t in range(63, T):
    ok = U_2cr[t - 1] & np.isfinite(R_est[t]) & np.isfinite(med_t60[t - 1])
    if ok.sum() >= 50:
        q70 = np.nanpercentile(med_t60[t - 1, ok], 70)
        sm = ok & (med_t60[t - 1] <= q70)
        if sm.sum() >= 20: f_smb[t] = float(np.nanmean(R_est[t, sm])) - r_n50[t]

# Daily 2F EWLS ResIR_rob + FIP + Pure-SVD Cluster D_disp
L_win = 252
w_ewls = np.power(2.0, -np.arange(L_win - 1, -1, -1) / 90.0); w_ewls /= w_ewls.sum()
res_ir = np.full((T, N), np.nan); fip_ppos = np.full((T, N), np.nan); fip_j = np.full((T, N), np.nan)
cluster_id = np.full((T, N), -1, dtype=np.int16)
ret_63 = np.full((T, N), np.nan); ret_63[63:] = C[63:] / C[:-63] - 1.0
r_top_svd = np.full(T, np.nan); r_med_svd = np.full(T, np.nan)

for t in range(252, T):
    idx_u = np.flatnonzero(U_2cr[t])
    if len(idx_u) < 40: continue
    s0 = t - L_win + 1
    Rm = R_est[s0:t + 1, idx_u]
    good = np.isfinite(Rm).sum(axis=0) >= 180
    if good.sum() < 40: continue
    sub_idx = idx_u[good]
    Rsub = np.nan_to_num(Rm[:, good], nan=0.0)
    X = np.column_stack([np.ones(L_win), r_n50[s0:t + 1], f_smb[s0:t + 1]])
    Xw = X * w_ewls[:, None]
    B = np.linalg.solve(Xw.T @ X + np.diag([1e-8, 1e-6, 1e-6]), Xw.T @ Rsub)
    E = Rsub - X[:, 1:] @ B[1:, :]

    E_mom = E[21:242, :]
    med_e = np.median(E_mom, axis=0)
    mad_s = np.maximum(1.4826 * np.median(np.abs(E_mom - med_e), axis=0), 1e-4)
    res_ir[t, sub_idx] = np.clip(E_mom, -3.5 * mad_s, 3.5 * mad_s).sum(axis=0) / (mad_s * np.sqrt(221.0))

    E_fip = E[121:247, :]
    fip_ppos[t, sub_idx] = (E_fip > 0).mean(axis=0)
    pos_e = np.maximum(E_fip, 0.0)
    part = np.partition(pos_e, -4, axis=0)[-4:, :]; part.sort(axis=0)
    fip_j[t, sub_idx] = part[1:, :].sum(axis=0) / (pos_e.sum(axis=0) + 1e-6)

    if (t - 252) % 5 == 0 or t == T - 1:
        E63 = E[189:252, :]
        sd63 = E63.std(axis=0, keepdims=True)
        ok63 = sd63[0] > 1e-4
        if ok63.sum() >= 40:
            Z = (E63[:, ok63] - E63[:, ok63].mean(axis=0, keepdims=True)) / sd63[:, ok63]
            n63 = Z.shape[1]
            G = (Z @ Z.T) / 63.0
            evals, evecs = np.linalg.eigh(G); evals = evals[::-1]; evecs = evecs[:, ::-1]
            mp = (1.0 + np.sqrt(n63 / 63.0)) ** 2 * (np.mean(evals) / max(n63 / 63.0, 1.0))
            K = int(np.clip(np.sum(evals > mp), 5, 15))
            Emb = (Z.T @ evecs[:, :K]) / np.sqrt(63.0)
            Ehat = Emb / (np.linalg.norm(Emb, axis=1, keepdims=True) + 1e-8)
            dom_k = np.argmax(np.abs(Ehat), axis=1)
            cid = (2 * dom_k + (Ehat[np.arange(n63), dom_k] >= 0).astype(np.int16)).astype(np.int16)
            sub63 = sub_idx[ok63]
            cluster_id[t, sub63] = cid
            cl_r = [float(np.nanmedian(ret_63[t, sub63[(cid == cv) & np.isfinite(ret_63[t, sub63])]]))
                    for cv in np.unique(cid) if ((cid == cv) & np.isfinite(ret_63[t, sub63])).sum() >= 5]
            if len(cl_r) >= 4:
                r_top_svd[t] = float(np.percentile(cl_r, 85))
                r_med_svd[t] = float(np.percentile(cl_r, 50))
    else:
        r_top_svd[t] = r_top_svd[t - 1]; r_med_svd[t] = r_med_svd[t - 1]

# Breadth over top 500 liquid EQ stocks
b20, b50, b200, adv_ratio = np.full(T, np.nan), np.full(T, np.nan), np.full(T, np.nan), np.full(T, 0.5)
for t in range(60, T):
    idx_ok = np.flatnonzero((IS_EQ[t] == 1) & np.isfinite(C[t]) & np.isfinite(med_t60[t]))
    if len(idx_ok) < 50: continue
    top500 = idx_ok[np.argpartition(med_t60[t, idx_ok], -500)[-500:]] if len(idx_ok) > 500 else idx_ok
    o20, o50, o200 = np.isfinite(ema20[t, top500]), np.isfinite(dma50[t, top500]), np.isfinite(dma200[t, top500])
    if o20.sum() >= 50: b20[t] = float((C[t, top500[o20]] > ema20[t, top500[o20]]).mean())
    if o50.sum() >= 50: b50[t] = float((C[t, top500[o50]] > dma50[t, top500[o50]]).mean())
    if o200.sum() >= 50: b200[t] = float((C[t, top500[o200]] > dma200[t, top500[o200]]).mean())
    rt = R[t, top500]; adv, dec = np.sum(rt > 0), np.sum(rt < 0)
    if adv + dec > 20: adv_ratio[t] = float(adv / (adv + dec))

F_live = {"dates": cal, "nifty50": n50, "nifty500": n500, "vix": vix_v, "gold_close": gold_close,
          "b20": b20, "b50": b50, "b200": b200, "adv_ratio": adv_ratio}
reg = compute_regime_series(F_live, r_top_svd, r_med_svd)

def cs_gauss(arr, mask):
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(252, T):
        v = arr[t]; ok = mask[t] & np.isfinite(v); n = int(ok.sum())
        if n < 20: continue
        ord_i = np.argsort(v[ok], kind="mergesort")
        rk = np.empty(n); rk[ord_i] = np.arange(1, n + 1)
        out[t, ok] = norm.ppf(rk / (n + 1.0))
    return out

ret_12_1 = np.full((T, N), np.nan); ret_12_1[252:] = C[242:-10] / C[:-252] - 1.0
ret_6_10 = np.full((T, N), np.nan); ret_6_10[126:] = C[116:-10] / C[:-126] - 1.0
hi_252 = df_H.rolling(252, min_periods=126).max().values
prox_52w = C / np.where(hi_252 > 0, hi_252, np.nan)
vol_63 = (pd.DataFrame(np.log(np.where(C > 0, C, np.nan))).diff().rolling(63, min_periods=40).std() * np.sqrt(252.0)).values

z_res = cs_gauss(res_ir, U_2cr); z_fj = cs_gauss(fip_j, U_2cr); z_fp = cs_gauss(fip_ppos, U_2cr)
z_fip = z_fp - z_fj
z_res_d = z_res * (1.0 - 0.5 * np.where(np.isfinite(norm.cdf(z_fj)), norm.cdf(z_fj), 0.5))
z_r6 = cs_gauss(ret_6_10, U_2cr); z_r12 = cs_gauss(ret_12_1, U_2cr); z_52 = cs_gauss(prox_52w, U_2cr)
valid = np.isfinite(z_res_d) & np.isfinite(z_fip)

# Audited v2 Pure Price/Micro signals
SA_v2 = np.where(valid, (0.30 * np.nan_to_num(z_res_d, 0.0) + 0.25 * np.nan_to_num(z_fip, 0.0)
                         + 0.15 * np.nan_to_num(z_r6, 0.0) + 0.15 * np.nan_to_num(z_r12, 0.0)) / 0.85, np.nan)
q_sc = 0.55 * np.nan_to_num(z_res_d, 0.0) + 0.45 * np.nan_to_num(z_fip, 0.0)
v_sc = (0.35 * np.nan_to_num(z_r6, 0.0) + 0.30 * np.nan_to_num(z_r12, 0.0) + 0.15 * np.nan_to_num(z_52, 0.0)) / 0.80
SCe_v2 = np.full((T, N), np.nan, dtype=np.float32)
for t in range(252, T):
    ok = U_2cr[t] & valid[t]
    if ok.sum() < 40: continue
    m = ok & (q_sc[t] >= np.nanpercentile(q_sc[t, ok], 75.0))
    SCe_v2[t, m] = v_sc[t, m]
SCx_v2 = np.where(valid, 0.45 * q_sc + 0.55 * v_sc, np.nan)

# 3. Build SEBI-Lagged PIT Fundamental Score for 2024-2026 (identical to Study #2!)
data_dir = os.path.join(REPO, "data")
q_df = pd.concat([pd.read_csv(os.path.join(data_dir, "fundamentals_quarterly.csv")),
                  pd.read_csv(os.path.join(data_dir, "fundamentals_ext_quarterly.csv"))], ignore_index=True)
a_df = pd.concat([pd.read_csv(os.path.join(data_dir, "fundamentals_annual.csv")),
                  pd.read_csv(os.path.join(data_dir, "fundamentals_annual_extra.csv")),
                  pd.read_csv(os.path.join(data_dir, "fundamentals_ext_annual.csv"))], ignore_index=True)
for df in (q_df, a_df):
    df["sym"] = df["ticker"].astype(str).str.upper().str.replace(".NS", "", regex=False).str.strip()
    df["period"] = pd.to_datetime(df["period"], errors="coerce").dt.normalize()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
if "basis" in a_df.columns:
    a_df["_b"] = a_df["basis"].astype(str).str.lower().map({"consolidated": 0, "standalone": 1}).fillna(2)
    a_df = a_df.sort_values("_b").drop_duplicates(["sym", "field", "period"], keep="first").drop(columns="_b")
q_df = q_df.drop_duplicates(["sym", "field", "period"], keep="last")
q_df = q_df[q_df["sym"].isin(sym_to_j) & q_df["period"].notna() & q_df["value"].notna()].copy()
a_df = a_df[a_df["sym"].isin(sym_to_j) & a_df["period"].notna() & a_df["value"].notna()].copy()
q_df["avail_date"] = q_df["period"] + pd.to_timedelta(np.where(q_df["period"].dt.month == 3, 60, 45), unit="D")
a_df["avail_date"] = a_df["period"] + pd.Timedelta(days=60)
q_std = q_df[q_df["period"].dt.month.isin([3, 6, 9, 12])]
a_std = a_df[a_df["period"].dt.month == 3]

q_sg = np.full((T, N), np.nan); q_pg = np.full((T, N), np.nan); q_in = np.full((T, N), np.nan)
a_sg = np.full((T, N), np.nan); a_pg = np.full((T, N), np.nan); a_ro = np.full((T, N), np.nan)
dvals = cal.values

for sym, grp in a_std.pivot_table(index=["sym", "period", "avail_date"], columns="field", values="value", aggfunc="first").reset_index().sort_values(["sym", "period"]).groupby("sym", sort=False):
    j = sym_to_j[sym]; grp = grp.reset_index(drop=True)
    sal = grp["sales"].values if "sales" in grp else np.full(len(grp), np.nan)
    npv = grp["np"].values if "np" in grp else np.full(len(grp), np.nan)
    opv = grp["op"].values if "op" in grp else np.full(len(grp), np.nan)
    eq = grp["eq_cap"].values if "eq_cap" in grp else np.full(len(grp), np.nan)
    res = grp["reserves"].values if "reserves" in grp else np.full(len(grp), np.nan)
    deb = grp["borrowings"].values if "borrowings" in grp else np.zeros(len(grp))
    ce = np.where(np.isfinite(eq) & np.isfinite(res), eq + res + np.nan_to_num(deb, 0.0), np.nan)
    av = grp["avail_date"].values; yr = grp["period"].dt.year.values
    for k in range(len(grp)):
        t0i = int(np.searchsorted(dvals, av[k], side="left"))
        if t0i >= T: continue
        t1i = min(int(np.searchsorted(dvals, av[k + 1], side="left")) if k + 1 < len(grp) else T, T)
        if t1i <= t0i: continue
        if k > 0 and yr[k] - yr[k - 1] == 1:
            if np.isfinite(sal[k]) and np.isfinite(sal[k - 1]) and sal[k - 1] > 1: a_sg[t0i:t1i, j] = np.clip(sal[k] / sal[k - 1] - 1, -0.8, 3.0)
            if np.isfinite(npv[k]) and np.isfinite(npv[k - 1]):
                if npv[k - 1] > 1: a_pg[t0i:t1i, j] = np.clip(npv[k] / npv[k - 1] - 1, -1.5, 4.0)
                elif npv[k - 1] <= 0 and npv[k] > 1: a_pg[t0i:t1i, j] = 1.5
                elif npv[k] <= 0: a_pg[t0i:t1i, j] = -1.0
        if np.isfinite(opv[k]) and np.isfinite(ce[k]) and ce[k] > 5: a_ro[t0i:t1i, j] = np.clip(opv[k] / ce[k], -0.5, 1.5)

for sym, grp in q_std.pivot_table(index=["sym", "period", "avail_date"], columns="field", values="value", aggfunc="first").reset_index().sort_values(["sym", "period"]).groupby("sym", sort=False):
    j = sym_to_j[sym]; grp = grp.reset_index(drop=True)
    by_p = {r.period: r for r in grp.itertuples()}; av = grp["avail_date"].values
    for k, r in enumerate(grp.itertuples()):
        t0i = int(np.searchsorted(dvals, av[k], side="left"))
        if t0i >= T: continue
        t1i = min(int(np.searchsorted(dvals, av[k + 1], side="left")) if k + 1 < len(grp) else T, T)
        if t1i <= t0i: continue
        py = r.period - pd.DateOffset(months=12); py = pd.Timestamp(py.year, py.month, pd.Period(py, freq="M").days_in_month)
        pq = r.period - pd.DateOffset(months=3);  pq = pd.Timestamp(pq.year, pq.month, pd.Period(pq, freq="M").days_in_month)
        ry, rq = by_p.get(py), by_p.get(pq)
        if ry is not None:
            s1, s0 = getattr(r, "sales", np.nan), getattr(ry, "sales", np.nan)
            if np.isfinite(s1) and np.isfinite(s0) and s0 > 1: q_sg[t0i:t1i, j] = np.clip(s1 / s0 - 1, -0.8, 3.0)
            v1, v0 = getattr(r, "np", np.nan), getattr(ry, "np", np.nan)
            if np.isfinite(v1) and np.isfinite(v0):
                if v0 > 0.5: q_pg[t0i:t1i, j] = np.clip(v1 / v0 - 1, -1.5, 4.0)
                elif v0 <= 0 and v1 > 0.5: q_pg[t0i:t1i, j] = 1.5
                elif v1 <= 0: q_pg[t0i:t1i, j] = -1.0
        if rq is not None:
            f1, d1 = getattr(r, "fii", np.nan), getattr(r, "dii", np.nan)
            f0, d0 = getattr(rq, "fii", np.nan), getattr(rq, "dii", np.nan)
            if (np.isfinite(f1) or np.isfinite(d1)) and (np.isfinite(f0) or np.isfinite(d0)):
                q_in[t0i:t1i, j] = np.clip((f1 if np.isfinite(f1) else 0) + (d1 if np.isfinite(d1) else 0) - ((f0 if np.isfinite(f0) else 0) + (d0 if np.isfinite(d0) else 0)), -10, 10)

z_qsg, z_qpg, z_qin = cs_gauss(q_sg, U_2cr), cs_gauss(q_pg, U_2cr), cs_gauss(q_in, U_2cr)
z_asg, z_apg, z_aro = cs_gauss(a_sg, U_2cr), cs_gauss(a_pg, U_2cr), cs_gauss(a_ro, U_2cr)
z_sg = np.where(np.isfinite(z_qsg), z_qsg, np.nan_to_num(z_asg, 0.0))
z_pg = np.where(np.isfinite(z_qpg), z_qpg, np.nan_to_num(z_apg, 0.0))
has_f = np.isfinite(q_sg) | np.isfinite(a_sg) | np.isfinite(a_ro)
z_fund = np.where(has_f, 0.35 * z_sg + 0.35 * z_pg + 0.20 * np.nan_to_num(z_aro, 0.0) + 0.10 * np.nan_to_num(z_qin, 0.0), 0.0)

SA_f25 = np.where(np.isfinite(SA_v2), 0.75 * SA_v2 + 0.25 * z_fund, np.nan)
SCe_f25 = np.where(np.isfinite(SCe_v2), 0.75 * SCe_v2 + 0.25 * z_fund, np.nan)

# 4. Strictly Causal Live-Window Simulator starting on 2026-02-27 close -> 2026-11-30 close!
t_feb27 = int(np.searchsorted(cal, pd.Timestamp("2026-02-27"), side="left"))
t_end = T - 1
print(f"[LIVE WINDOW] Signal Start: {str(cal[t_feb27])[:10]} (t={t_feb27}) -> End: {str(cal[t_end])[:10]} (t={t_end}), {t_end - t_feb27} sessions!", flush=True)

def sim_live_tranche(en_sc, ex_sc, *, n_hold=12, rank_exit_mult=4.5, rebal_every=21, offset=0,
                     inv_vol_entry=False, def_mode="gold_tbill", rt_bps=100.0):
    t_start = t_feb27
    side_cost = (rt_bps / 2.0) / 10000.0
    etf_cost = 7.5 / 10000.0
    tbill_d = (1.06) ** (1.0 / 252.0) - 1.0
    E_raw = np.maximum(reg["H_macro"], 0.85 * reg["R_narrow"])
    E_cont = np.clip(np.maximum(E_raw, reg["E_floor"]), 0.0, 1.0)

    cash = 1_000_000.0; gold_sh = 0.0; pos = {}; pending = []
    navs, eq_ws, g_ws = [], [], []
    trades = []; uc_b = lc_d = 0; last_crisis_t = -999

    def _px(ti, j, op=False):
        p = O[ti, j] if op else C[ti, j]
        if np.isfinite(p) and p > 0: return float(p), 0
        for age, k in enumerate(range(ti - 1, max(ti - 15, -1), -1), 1):
            if np.isfinite(C[k, j]) and C[k, j] > 0: return float(C[k, j]), age
        return 0.0, 999

    for t in range(t_start, t_end + 1):
        if t > t_start and def_mode in ("tbill", "gold_tbill") and cash > 0:
            cash *= (1.0 + tbill_d)

        rem = []
        sells = [x for x in pending if x["t"] <= t and x["k"] in ("SELL", "TRIM")]
        buys = [x for x in pending if x["t"] <= t and x["k"] == "BUY"]
        g_ord = [x for x in pending if x["t"] <= t and x["k"] == "GOLD_REBAL"]
        fut = [x for x in pending if x["t"] > t]

        for x in sells:
            j = x["j"]
            if j not in pos: continue
            if LC[t, j] == 1:
                lc_d += 1; x["t"] = t + 1; x["pan"] = x.get("pan", 0.0) + 75.0; rem.append(x); continue
            p, age = _px(t, j, True)
            if p <= 0: del pos[j]; continue
            fp = p * (1.0 - side_cost - min(x.get("pan", 0.0), 150.0) / 10000.0)
            frac = x.get("frac", 1.0); sh_s = pos[j]["sh"] * frac
            proc = sh_s * fp; c_s = pos[j]["cost"] * frac; cash += proc
            if frac >= 0.999:
                trades.append({"sym": syms[j], "en": str(cal[pos[j]["entry_t"]])[:10], "ex": str(cal[t])[:10],
                               "hold_d": t - pos[j]["entry_t"], "en_px": round(pos[j]["avg_px"], 2), "ex_px": round(fp, 2),
                               "ret_pct": round((fp / pos[j]["avg_px"] - 1.0) * 100.0, 1), "pnl_k": round((proc - c_s) / 1e3, 1)})
                del pos[j]
            else:
                pos[j]["sh"] -= sh_s; pos[j]["cost"] -= c_s

        if buys and gold_sh > 0:
            need = sum(x["val"] for x in buys)
            if need > cash and np.isfinite(gold_open[t]) and gold_open[t] > 0:
                sv = min(gold_sh * gold_open[t], (need - cash) * 1.02)
                gs = sv / gold_open[t]; cash += gs * gold_open[t] * (1.0 - etf_cost); gold_sh = max(0.0, gold_sh - gs)

        for x in buys:
            j = x["j"]
            if UC[t, j] == 1: uc_b += 1; continue
            p, age = _px(t, j, True)
            if p <= 0 or age > 0: continue
            fp = p * (1.0 + side_cost); amt = min(x["val"], max(0.0, cash * 0.995))
            if amt < 15_000.0: continue
            cash -= amt
            if j not in pos: pos[j] = {"sh": amt / fp, "cost": amt, "avg_px": fp, "entry_t": t}

        if g_ord and def_mode == "gold_tbill" and np.isfinite(gold_open[t]) and gold_open[t] > 0:
            g_sh = g_ord[-1]["g_share"]
            eq_o = sum(v["sh"] * _px(t, j, True)[0] for j, v in pos.items())
            cur_g = gold_sh * gold_open[t]; nav_o = cash + eq_o + cur_g; tgt_g = (cash + cur_g) * g_sh
            if abs(tgt_g - cur_g) >= 0.05 * nav_o:
                if tgt_g > cur_g:
                    sp = min(tgt_g - cur_g, cash * 0.98)
                    if sp > 15_000.0: gold_sh += (sp * (1.0 - etf_cost)) / gold_open[t]; cash -= sp
                else:
                    shs = min(gold_sh, (cur_g - tgt_g) / gold_open[t])
                    cash += shs * gold_open[t] * (1.0 - etf_cost); gold_sh = max(0.0, gold_sh - shs)

        pending = fut + rem
        eq_v = sum(v["sh"] * _px(t, j, False)[0] for j, v in pos.items())
        g_v = gold_sh * (float(gold_close[t]) if np.isfinite(gold_close[t]) else 0.0)
        nav = cash + eq_v + g_v
        navs.append(nav); eq_ws.append(eq_v / max(nav, 1.0)); g_ws.append(g_v / max(nav, 1.0))

        if t + 1 > t_end: continue
        is_crisis = (float(reg["P_stress"][t]) > 0.60) and (t - last_crisis_t >= 15)
        if is_crisis: last_crisis_t = t

        # Rebalance gate: tranche k starts deploying on t_start + offset!
        if (t >= t_start + offset and ((t - (t_start + offset)) % rebal_every == 0)) or (t >= t_start + offset and is_crisis):
            ex_s = ex_sc[t].astype(float); ex_ok = np.isfinite(ex_s) & np.isfinite(C[t])
            ex_c = np.flatnonzero(ex_ok)
            ex_rk = {int(j): rk for rk, j in enumerate(ex_c[np.argsort(ex_s[ex_c])[::-1]], 1)} if len(ex_c) else {}
            en_s = en_sc[t].astype(float)
            en_ok = U_2cr[t] & np.isfinite(en_s) & np.isfinite(C[t]) & np.isfinite(dma100[t]) & (C[t] > dma100[t])
            en_c = np.flatnonzero(en_ok)
            en_ord = en_c[np.argsort(en_s[en_c])[::-1]] if len(en_c) else np.array([], dtype=np.int32)

            E_entry = float(np.clip(1.15 * float(E_cont[t]), 0.0, 1.0))
            p_s = float(reg["P_stress"][t])
            E_forced = max(0.0, 1.0 - 1.8 * (p_s - 0.45)) if p_s > 0.55 else 1.0

            max_keep_slots = max(0, int(round(n_hold * E_forced)))
            max_new_slots = max(0, int(round(n_hold * E_entry)))
            max_keep_rk = int(round(n_hold * rank_exit_mult))
            pend_s = {x["j"] for x in pending if x["k"] == "SELL"}
            pend_b = {x["j"] for x in pending if x["k"] == "BUY"}

            keep = set()
            for j in sorted(pos.keys(), key=lambda jj: ex_rk.get(jj, 999999)):
                if j in pend_s: continue
                if ex_rk.get(j, 999999) <= max_keep_rk and len(keep) < max_keep_slots: keep.add(j)
                else: pending.append({"t": t + 1, "k": "SELL", "j": j, "frac": 1.0})
            for j in keep:
                w = (pos[j]["sh"] * _px(t, j, False)[0]) / max(nav, 1.0)
                if w > 0.25: pending.append({"t": t + 1, "k": "TRIM", "j": j, "frac": (w - 0.21) / w})

            proj_eq = sum(pos[j]["sh"] * _px(t, j, False)[0] for j in keep)
            buy_b = max(0.0, E_entry * nav - proj_eq)
            need = max(0, max_new_slots - len(keep))
            if need > 0 and buy_b > 20_000.0 and len(en_ord) > 0:
                picks = [int(j) for j in en_ord if int(j) not in pos and int(j) not in keep and int(j) not in pend_b][:need]
                if picks:
                    if inv_vol_entry:
                        iv = np.array([1.0 / max(vol_63[t, j] if np.isfinite(vol_63[t, j]) else 0.35, 0.18) for j in picks])
                        iv = np.clip(iv / np.mean(iv), 0.60, 1.50); weights = iv / np.sum(iv)
                    else:
                        weights = np.ones(len(picks)) / len(picks)
                    deploy = min(buy_b, (len(picks) / max(n_hold, 1)) * nav * 1.10)
                    for j, wi in zip(picks, weights):
                        if deploy * wi >= 15_000.0: pending.append({"t": t + 1, "k": "BUY", "j": j, "val": deploy * wi})
            if def_mode == "gold_tbill":
                pending.append({"t": t + 1, "k": "GOLD_REBAL", "g_share": float(reg["gold_share_of_def"][t])})

    s = pd.Series(navs, index=cal[t_start:t_end + 1])
    open_pos = []
    for j, v in pos.items():
        cp = _px(t_end, j, False)[0]
        mv = v["sh"] * cp
        open_pos.append({"sym": syms[j], "en": str(cal[v["entry_t"]])[:10], "en_px": round(v["avg_px"], 2),
                         "cur_px": round(cp, 2), "ret_pct": round((cp / v["avg_px"] - 1.0) * 100.0, 1),
                         "wt_pct": round(mv / max(navs[-1], 1.0) * 100.0, 2), "pnl_k": round((mv - v["cost"]) / 1e3, 1)})
    return {"nav": s, "eq_pct": float(np.mean(eq_ws)) * 100.0, "g_pct": float(np.mean(g_ws)) * 100.0,
            "trades": trades, "open_pos": sorted(open_pos, key=lambda x: -x["wt_pct"]), "uc": uc_b, "lc": lc_d}

def metrics_window(s: pd.Series):
    tot = (s.iloc[-1] / s.iloc[0] - 1.0) * 100.0
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = ((s.iloc[-1] / s.iloc[0]) ** (1.0 / max(yrs, 0.05)) - 1.0) * 100.0
    r = s.pct_change().dropna()
    vol = float(r.std() * np.sqrt(252.0)) * 100.0
    sr = float(((r.mean() - 0.06 / 252.0) / max(r.std(), 1e-9)) * np.sqrt(252.0))
    dd = float((s / s.cummax() - 1.0).min()) * 100.0
    return {"tot_ret": round(tot, 2), "cagr": round(cagr, 2), "max_dd": round(dd, 2), "vol": round(vol, 1),
            "sharpe": round(sr, 2), "calmar": round(cagr / max(abs(dd), 0.1), 2)}

def run_live_dual(sa, sce, scx, stagger=4, **kw):
    offs = [k * 5 for k in range(stagger)]
    ct = [sim_live_tranche(sa, sa, offset=o, rank_exit_mult=4.5, inv_vol_entry=False, **kw) for o in offs]
    ft = [sim_live_tranche(sce, scx, offset=o, rank_exit_mult=5.0, inv_vol_entry=True, **kw) for o in offs]
    sc = pd.concat([x["nav"] for x in ct], axis=1).mean(axis=1)
    sf = pd.concat([x["nav"] for x in ft], axis=1).mean(axis=1)
    sd = 0.5 * sc + 0.5 * sf
    return {"dual": metrics_window(sd), "core": metrics_window(sc), "funnel": metrics_window(sf),
            "nav": sd, "eq_pct": round(float(np.mean([x["eq_pct"] for x in ct + ft])), 1),
            "g_pct": round(float(np.mean([x["g_pct"] for x in ct + ft])), 1),
            "t0_core": ct[0], "t0_fun": ft[0], "all_tr": ct + ft}

# Benchmarks on exact 2026-02-27 -> 2026-11-30 window
idx_w = cal[t_feb27:t_end + 1]
bm_n50 = metrics_window(pd.Series(n50[t_feb27:t_end + 1], index=idx_w))
bm_n500 = metrics_window(pd.Series(n500[t_feb27:t_end + 1], index=idx_w))
bm_gold = metrics_window(pd.Series(gold_close[t_feb27:t_end + 1], index=idx_w))
# EW Liquid >= Rs 2 Cr/d daily rebalanced index
ew_r = [float(np.nanmean(np.clip(R[t, U_2cr[t - 1] & np.isfinite(R[t])], -0.5, 0.5))) for t in range(t_feb27 + 1, t_end + 1)]
ew_nav = pd.Series(np.r_[1.0, np.cumprod(1.0 + np.array(ew_r))], index=idx_w)
bm_ew = metrics_window(ew_nav)

r_v2_4t_100 = run_live_dual(SA_v2, SCe_v2, SCx_v2, stagger=4, rt_bps=100.0)
r_v2_4t_40  = run_live_dual(SA_v2, SCe_v2, SCx_v2, stagger=4, rt_bps=40.0)
r_v2_4t_tb  = run_live_dual(SA_v2, SCe_v2, SCx_v2, stagger=4, rt_bps=100.0, def_mode="tbill")
r_v2_1t_100 = run_live_dual(SA_v2, SCe_v2, SCx_v2, stagger=1, rt_bps=100.0)
r_f25_4t_100 = run_live_dual(SA_f25, SCe_f25, SCx_v2, stagger=4, rt_bps=100.0)
r_f25_4t_40  = run_live_dual(SA_f25, SCe_f25, SCx_v2, stagger=4, rt_bps=40.0)
r_f25_1t_100 = run_live_dual(SA_f25, SCe_f25, SCx_v2, stagger=1, rt_bps=100.0)

print("\n=== STUDY #3: LIVE-WINDOW RESULTS (2026-02-27 -> 2026-11-30, 9.08 Months) ===")
print(f"{'Strategy / Benchmark':44s} | {'9M TotRet':>9s} {'Ann CAGR':>9s} {'MaxDD':>7s} {'Vol':>5s} {'Sharpe':>6s} {'Calmar':>6s} | {'Eq%':>5s} {'Gld%':>5s}")
print("-" * 110)
def _pr(lab, m, eq="-", gd="-"):
    print(f"{lab:44s} | {m['tot_ret']:+8.2f}% {m['cagr']:+8.2f}% {m['max_dd']:6.2f}% {m['vol']:4.1f}% {m['sharpe']:6.2f} {m['calmar']:6.2f} | {str(eq):>5s} {str(gd):>5s}")

_pr("Benchmark: Nifty 50", bm_n50)
_pr("Benchmark: Nifty 500", bm_n500)
_pr("Benchmark: EW Liquid >= Rs 2 Cr/d", bm_ew)
_pr("Benchmark: GOLDBEES", bm_gold)
print("-" * 110)
_pr("Audited v2 Dual50_50 (4-Tr, 100bps, Gold+TB)", r_v2_4t_100["dual"], f"{r_v2_4t_100['eq_pct']}%", f"{r_v2_4t_100['g_pct']}%")
_pr("  -> v2 Core Sleeve (4-Tr, 100bps)", r_v2_4t_100["core"])
_pr("  -> v2 Funnel Sleeve (4-Tr, 100bps)", r_v2_4t_100["funnel"])
_pr("Audited v2 Dual50_50 (4-Tr, 100bps, TBill)", r_v2_4t_tb["dual"], f"{r_v2_4t_tb['eq_pct']}%", f"{r_v2_4t_tb['g_pct']}%")
_pr("Audited v2 Dual50_50 (4-Tr, 40bps, Gold+TB)", r_v2_4t_40["dual"], f"{r_v2_4t_40['eq_pct']}%", f"{r_v2_4t_40['g_pct']}%")
_pr("Audited v2 Dual50_50 (1-Tr Day1, 100bps)", r_v2_1t_100["dual"], f"{r_v2_1t_100['eq_pct']}%", f"{r_v2_1t_100['g_pct']}%")
_pr("v2 + 25% PIT Fund Blend (4-Tr, 100bps)", r_f25_4t_100["dual"], f"{r_f25_4t_100['eq_pct']}%", f"{r_f25_4t_100['g_pct']}%")
_pr("v2 + 25% PIT Fund Blend (4-Tr, 40bps)", r_f25_4t_40["dual"], f"{r_f25_4t_40['eq_pct']}%", f"{r_f25_4t_40['g_pct']}%")
_pr("v2 + 25% PIT Fund Blend (1-Tr Day1, 100bps)", r_f25_1t_100["dual"], f"{r_f25_1t_100['eq_pct']}%", f"{r_f25_1t_100['g_pct']}%")

# Monthly return breakdown (Mar..Nov 2026) + Regime Telemetry!
print("\n=== MONTHLY RETURN BREAKDOWN & REGIME TELEMETRY (MAR -> NOV 2026) ===")
nav_v2 = r_v2_4t_100["nav"]; nav_f25 = r_f25_4t_100["nav"]
s_n50 = pd.Series(n50[t_feb27:t_end + 1], index=idx_w)
s_n500 = pd.Series(n500[t_feb27:t_end + 1], index=idx_w)
E_raw = np.maximum(reg["H_macro"], 0.85 * reg["R_narrow"])
E_cont = np.clip(np.maximum(E_raw, reg["E_floor"]), 0.0, 1.0)
s_ec = pd.Series(E_cont[t_feb27:t_end + 1], index=idx_w)
s_ps = pd.Series(reg["P_stress"][t_feb27:t_end + 1], index=idx_w)

monthly_rows = []
for m in range(3, 12):
    sub_idx = idx_w[idx_w.month == m]
    if len(sub_idx) == 0: continue
    prev_pos = max(0, idx_w.get_loc(sub_idx[0]) - 1)
    d_prev, d_last = idx_w[prev_pos], sub_idx[-1]
    rv2 = (nav_v2.loc[d_last] / nav_v2.loc[d_prev] - 1.0) * 100.0
    rf25 = (nav_f25.loc[d_last] / nav_f25.loc[d_prev] - 1.0) * 100.0
    rn50 = (s_n50.loc[d_last] / s_n50.loc[d_prev] - 1.0) * 100.0
    rn500 = (s_n500.loc[d_last] / s_n500.loc[d_prev] - 1.0) * 100.0
    ec_m = float(s_ec.loc[sub_idx].mean()) * 100.0
    ps_m = float(s_ps.loc[sub_idx].max())
    print(f"  2026-{m:02d}: v2={rv2:+6.2f}% | v2+PIT25={rf25:+6.2f}% | Nifty50={rn50:+6.2f}% | Nifty500={rn500:+6.2f}% | Avg E_cont={ec_m:5.1f}% | Max P_stress={ps_m:.2f}")
    monthly_rows.append({"month": f"2026-{m:02d}", "v2": round(rv2, 2), "v2_pit25": round(rf25, 2), "n50": round(rn50, 2), "n500": round(rn500, 2), "avg_econt": round(ec_m, 1), "max_pstress": round(ps_m, 2)})

# Aggregate Closed & Open Stock Winners across all 8 tranches of v2 + PIT25
pnl_agg = {}
for tr_obj in r_f25_4t_100["all_tr"]:
    for tr in tr_obj["trades"]:
        pnl_agg[tr["sym"]] = pnl_agg.get(tr["sym"], 0.0) + tr["pnl_k"] / 8.0
    for op in tr_obj["open_pos"]:
        pnl_agg[op["sym"]] = pnl_agg.get(op["sym"], 0.0) + op["pnl_k"] / 8.0
top_w = sorted(pnl_agg.items(), key=lambda kv: -kv[1])[:10]
bot_l = sorted(pnl_agg.items(), key=lambda kv: kv[1])[:8]
print("\n=== TOP WINNERS & WORST LOSERS (v2 + PIT25, 4-Tranche Avg PnL in Rs '000 on Rs 10L) ===")
print("  Top 10 Winners:", [(s, round(v, 1)) for s, v in top_w])
print("  Worst 8 Losers:", [(s, round(v, 1)) for s, v in bot_l])

# Current Live Portfolio Holdings as of 2026-11-30 (Consolidated across all 8 tranches of v2 + PIT25!)
hold_wt = {}
hold_meta = {}
for tr_obj in r_f25_4t_100["all_tr"]:
    for op in tr_obj["open_pos"]:
        hold_wt[op["sym"]] = hold_wt.get(op["sym"], 0.0) + op["wt_pct"] / 8.0
        hold_meta[op["sym"]] = (op["cur_px"], op["ret_pct"], op["en"])
print("\n=== LIVE PORTFOLIO SNAPSHOT AS OF 2026-11-30 (v2 + PIT25 Consolidated Weights) ===")
for sym, wt in sorted(hold_wt.items(), key=lambda kv: -kv[1])[:18]:
    px, rp, en = hold_meta[sym]
    print(f"  {sym:14s}: Wt={wt:5.2f}% | Close=Rs {px:8.2f} | Sample Ret={rp:+6.1f}% (since {en})")

# Save full JSON
out_obj = {
    "window": {"start": str(cal[t_feb27])[:10], "end": str(cal[t_end])[:10], "sessions": int(t_end - t_feb27)},
    "benchmarks": {"NIFTY_50": bm_n50, "NIFTY_500": bm_n500, "EW_2CR": bm_ew, "GOLDBEES": bm_gold},
    "strategies": {
        "v2_4t_100bps_GoldTB": {k: v for k, v in r_v2_4t_100.items() if k in ("dual", "core", "funnel", "eq_pct", "g_pct")},
        "v2_4t_100bps_TBill":  {k: v for k, v in r_v2_4t_tb.items() if k in ("dual", "core", "funnel", "eq_pct", "g_pct")},
        "v2_4t_40bps_GoldTB":  {k: v for k, v in r_v2_4t_40.items() if k in ("dual", "core", "funnel", "eq_pct", "g_pct")},
        "v2_1t_100bps_GoldTB": {k: v for k, v in r_v2_1t_100.items() if k in ("dual", "core", "funnel", "eq_pct", "g_pct")},
        "v2_PIT25_4t_100bps":  {k: v for k, v in r_f25_4t_100.items() if k in ("dual", "core", "funnel", "eq_pct", "g_pct")},
        "v2_PIT25_4t_40bps":   {k: v for k, v in r_f25_4t_40.items() if k in ("dual", "core", "funnel", "eq_pct", "g_pct")},
        "v2_PIT25_1t_100bps":  {k: v for k, v in r_f25_1t_100.items() if k in ("dual", "core", "funnel", "eq_pct", "g_pct")},
    },
    "monthly": monthly_rows,
    "top_winners_k": [(s, round(v, 1)) for s, v in top_w],
    "worst_losers_k": [(s, round(v, 1)) for s, v in bot_l],
    "live_holdings_nov30": [{"sym": sym, "wt_pct": round(wt, 2), "close": hold_meta[sym][0], "sample_ret": hold_meta[sym][1]} for sym, wt in sorted(hold_wt.items(), key=lambda kv: -kv[1])[:20]],
}
with open(os.path.join(OUT_DIR, "live_feb27_nov30_2026.json"), "w") as fh:
    json.dump(out_obj, fh, indent=2)
print(f"\n[DONE] Live Feb-27 -> Nov-30 2026 study completed in {time.time()-t0:.1f}s")
