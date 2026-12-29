"""
Read-Only Model A v2 Hybrid Business-Path Benchmark (`utils/model_a_benchmark.py`)
==================================================================================
Pure-Python module (zero Streamlit, zero imports of `utils.valuation`) providing
the Full-Universe 12-DOF Hybrid L2 Ridge EBIT-growth benchmark alongside
Valuation v6.2 — WITHOUT modifying `utils/valuation.py`.

Pre-registered OOS results (`research/model_a_v2_study/MODEL_A_V2_STUDY_REPORT.md`,
FY2017–FY2026, Full NSE ex-BFSI, 1,173 unique tickers, 6,509 2Y stock-years):
  - 1Y Purged Walk-Forward IC: +0.271 (vs v1 +0.121)
  - 2Y Purged Walk-Forward IC: +0.316 on FY22–24 price-trained WF (+0.284 full FY20–24, 5/5 dates+)
  - 2Y Purged Walk-Forward OOS R²: +0.103 (vs v1 +0.030) · 5-Fold Group-CV PBO: 0.00
  - Large-Cap 2Y WF IC: +0.360 (vs v1 +0.150) · Compounder 2Y WF IC: +0.195 (vs v1 +0.046)

Features (12-DOF Hybrid: 9 Pure-Fundamental + 3 Market-Implied Leading Signals):
  1. g_firm        : trailing 3Y EBIT CAGR (clipped [-0.40, +0.60])
  2. g_sales_3y    : trailing 3Y Sales CAGR (clipped [-0.30, +0.50])
  3. opm_gap_all   : universal OPM minus 5Y median (all stocks, clipped [-0.25, +0.25])
  4. cwip_ratio    : CWIP / (Fixed Assets + CWIP) (clipped [0.0, 0.60])
  5. cap_3y_log    : ln((FA+CWIP)_t / (FA+CWIP)_{t-3}) (clipped [-0.50, +1.50])
  6. roic_level    : operating ROIC EBIT*(1-0.25)/(Book+Borr) (clipped [-0.10, +0.60])
  7. accrual_rat   : Sloan accrual ratio (NP - CFO)/(Book+Borr) (clipped [-0.25, +0.25])
  8. de_ratio      : Borrowings / Book (clipped [0.0, 3.0])
  9. log_size      : ln(max(Sales, 10 Cr)) scale drag
 10. sec_ret_12m   : leave-one-out sub-industry median 12M price return
 11. stock_ret_12m : stock 12M log price return (clipped [-1.0, +1.5])
 12. log_pe_pit    : ln(clip(Price / EPS, 3, 150)) market-implied forward bar

Caching:
  - Pure-Python dict inner loop (no per-ticker-year pandas slicing).
  - Atomic JSON disk cache at `data/cache/model_a_bundle.json`, keyed by
    SHA-256 fingerprint of source files so Windows & Linux match.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CACHE_VERSION = "ma_v2_hybrid"
CACHE_RELPATH = "data/cache/model_a_bundle.json"

FEATS = (
    "g_firm", "g_sales_3y", "opm_gap_all", "cwip_ratio",
    "cap_3y_log", "roic_level", "accrual_rat", "de_ratio", "log_size",
    "sec_ret_12m", "stock_ret_12m", "log_pe_pit",
)
BFSI_GRAN = {"Banks", "Finance", "Insurance"}
COMMODITY_GRAN = {
    "Ferrous Metals", "Non - Ferrous Metals", "Diversified Metals", "Minerals & Mining",
    "Consumable Fuels", "Oil", "Metals & Minerals Trading", "Petroleum Products",
    "Chemicals", "Sugar", "Paper, Forest & Jute Products", "Fertilizers & Agrochemicals",
    "Cement & Cement Products", "Textiles & Apparels",
}
OOS_META = "Model A v2 Hybrid (12-DOF) · 1Y WF IC +0.271 · 2Y WF IC +0.316 (R² +0.103, PBO 0.00) · 1,173 NSE Stocks"

_FEAT_LABELS = {
    "g_firm": "Trailing 3Y EBIT CAGR",
    "g_sales_3y": "Trailing 3Y Sales CAGR",
    "opm_gap_all": "OPM vs 5Y Median",
    "cwip_ratio": "CWIP / Gross Block",
    "cap_3y_log": "3Y Capacity Buildout",
    "roic_level": "Operating ROIC Level",
    "accrual_rat": "Sloan Accrual Ratio",
    "de_ratio": "Debt / Equity (D/E)",
    "log_size": "Revenue Scale (Sales)",
    "sec_ret_12m": "Sector 12M Price Trend",
    "stock_ret_12m": "Stock 12M Price Trend",
    "log_pe_pit": "Market-Implied P/E Bar",
    # Legacy v1 labels retained for backward-compatible explain_model_a_driver calls
    "g_ind": "Sub-Industry EBIT Pace",
    "z_cyc": "Cyclical OPM Position (5Y z)",
    "cfo_pat": "Cash Conversion (3Y CFO/PAT)",
    "capg_spr": "Capex / Asset Growth vs Peers",
}

_MODEL_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}


def _ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 200.0) -> Tuple[np.ndarray, float, np.ndarray]:
    """Closed-form standardized L2 Ridge (intercept unpenalized)."""
    y_mu = float(np.mean(y))
    x_mu = np.mean(X, axis=0)
    x_sd = np.std(X, axis=0)
    x_sd = np.where(x_sd < 1e-8, 1.0, x_sd)
    Xs = (X - x_mu) / x_sd
    ys = y - y_mu
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
    b = Xs.T @ ys
    w_s = np.linalg.solve(A, b)
    w = w_s / x_sd
    intercept = y_mu - float(x_mu @ w)
    return w, intercept, x_mu


def _norm_ticker(ticker: str) -> Tuple[str, str]:
    sym = str(ticker or "").upper().strip()
    if sym.endswith(".NS") or sym.endswith(".BO"):
        sym = sym[:-3]
    return sym, f"{sym}.NS"


def _source_fingerprint(paths: Tuple[str, ...]) -> str:
    """SHA-256 fingerprint across source files (CRLF-normalized for text CSVs, raw bytes for binary)."""
    h = hashlib.sha256()
    h.update(CACHE_VERSION.encode("utf-8"))
    for p in paths:
        h.update(os.path.basename(p).encode("utf-8"))
        if p and os.path.exists(p):
            is_bin = p.endswith((".gz", ".parquet"))
            carry = b""
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    if is_bin:
                        h.update(chunk)
                    else:
                        data = (carry + chunk).replace(b"\r\n", b"\n")
                        if data.endswith(b"\r"):
                            carry, data = b"\r", data[:-1]
                        else:
                            carry = b""
                        h.update(data)
            if carry:
                h.update(carry)
        else:
            h.update(b"MISSING")
    return h.hexdigest()


def _load_stitched_monthly_prices(p_mp: str, p_pa: str) -> Dict[str, pd.Series]:
    """Load monthly closes (dict of ticker -> sorted pd.Series), stitching 2018-2020 peer archive if present."""
    if not os.path.exists(p_mp):
        return {}
    mp = pd.read_csv(p_mp, parse_dates=["date"])
    mp["ym"] = mp["date"].dt.to_period("M").dt.to_timestamp()
    mp_piv = mp.sort_values("date").groupby(["ym", "ticker"], as_index=False)["close"].last()
    mp_piv = mp_piv.pivot(index="ym", columns="ticker", values="close").sort_index()

    if p_pa and os.path.exists(p_pa):
        try:
            pa = pd.read_parquet(p_pa, columns=["symbol", "date", "close"])
            pa["date"] = pd.to_datetime(pa["date"])
            pa["ym"] = pa["date"].dt.to_period("M").dt.to_timestamp()
            pa_m = pa.sort_values("date").groupby(["ym", "symbol"], as_index=False, observed=True)["close"].last()
            pa_piv = pa_m.pivot(index="ym", columns="symbol", values="close").sort_index()
            pa_piv.columns = [f"{c}.NS" for c in pa_piv.columns]

            pre_idx = pa_piv.index[pa_piv.index < pd.Timestamp("2021-01-01")]
            ov_idx = pd.date_range("2021-01-01", "2021-06-01", freq="MS")
            add_cols = {}
            for tk in pa_piv.columns:
                if tk not in mp_piv.columns:
                    continue
                ov_pa = pa_piv[tk].reindex(ov_idx).dropna()
                ov_mp = mp_piv[tk].reindex(ov_idx).dropna()
                cm = ov_pa.index.intersection(ov_mp.index)
                if len(cm) >= 2:
                    rat = float(np.median((ov_mp.loc[cm] / ov_pa.loc[cm]).dropna()))
                    if np.isfinite(rat) and 0.05 < rat < 20.0:
                        add_cols[tk] = pa_piv[tk].reindex(pre_idx) * rat
            if add_cols:
                mp_piv = pd.concat([pd.DataFrame(add_cols, index=pre_idx), mp_piv]).sort_index()
                mp_piv = mp_piv[~mp_piv.index.duplicated(keep="last")]
        except Exception:
            pass

    return {str(col).upper(): mp_piv[col].dropna() for col in mp_piv.columns}


def _extract_row_dict(
    tk: str,
    yr_map: Dict[int, Dict[str, float]],
    sorted_fys: List[int],
    fy: int,
    sector: str,
    px_series: Optional[pd.Series] = None,
    is_live: bool = False,
) -> Optional[Dict[str, Any]]:
    """Pure-Python fast 12-DOF Hybrid feature extraction for one ticker at FY <= `fy`."""
    hist_fys = [y for y in sorted_fys if y <= fy]
    if len(hist_fys) < 3:
        return None
    op_fys = [y for y in hist_fys if "op" in yr_map[y]]
    if not op_fys:
        return None
    last_fy = op_fys[-1]
    if fy - last_fy > 1:
        return None

    r0 = yr_map[last_fy]
    ebit_0 = r0["op"] - r0.get("dep", 0.0)
    if ebit_0 <= 0.0:
        return None

    # 1. g_firm (3Y or 2Y EBIT CAGR)
    g_firm = None
    for lag in (3, 2):
        py = last_fy - lag
        rp = yr_map.get(py)
        if rp is not None and "op" in rp:
            ebit_p = rp["op"] - rp.get("dep", 0.0)
            if ebit_p > 0.0:
                g_firm = float(np.clip((ebit_0 / ebit_p) ** (1.0 / lag) - 1.0, -0.40, 0.60))
                break
    if g_firm is None:
        return None

    # 2. g_sales_3y
    g_sales_3y = 0.10
    s0 = r0.get("sales", np.nan)
    for lag in (3, 2):
        rp = yr_map.get(last_fy - lag)
        if rp is not None and "sales" in rp and rp["sales"] > 0.0 and np.isfinite(s0) and s0 > 0.0:
            g_sales_3y = float(np.clip((s0 / rp["sales"]) ** (1.0 / lag) - 1.0, -0.30, 0.50))
            break

    # 3. opm_gap_all (universal across ALL stocks) + is_cyc flag
    opms = [yr_map[y]["opm"] / 100.0 for y in hist_fys if "opm" in yr_map[y]][-5:]
    if len(opms) >= 3:
        arr = np.asarray(opms, dtype=float)
        opm_now = float(arr[-1])
        opm_med = float(np.median(arr))
        opm_cv = float(np.std(arr, ddof=1) / max(abs(float(np.mean(arr))), 0.02))
        opm_rng = float(np.max(arr) - np.min(arr))
        is_cyc = bool((sector in COMMODITY_GRAN) or (opm_rng >= 0.10) or (opm_cv > 0.22))
        opm_gap_all = float(np.clip(opm_now - opm_med, -0.25, 0.25))
    else:
        is_cyc = sector in COMMODITY_GRAN
        opm_gap_all = 0.0

    # 4 & 5. cwip_ratio & cap_3y_log
    fa0 = r0.get("fixed_assets", np.nan)
    cw0 = r0.get("cwip", 0.0)
    gb0 = (fa0 + cw0) if np.isfinite(fa0) else np.nan
    cwip_ratio = float(np.clip(cw0 / gb0, 0.0, 0.60)) if (np.isfinite(gb0) and gb0 > 0.0) else 0.05
    rp3 = yr_map.get(last_fy - 3)
    gb3 = (rp3["fixed_assets"] + rp3.get("cwip", 0.0)) if (rp3 is not None and "fixed_assets" in rp3) else np.nan
    cap_3y_log = (
        float(np.clip(np.log(gb0 / gb3), -0.50, 1.50))
        if (np.isfinite(gb0) and np.isfinite(gb3) and gb3 > 0.0 and gb0 > 0.0) else 0.25
    )

    # 6, 7, 8, 9. roic_level, accrual_rat, de_ratio, log_size
    book0 = (r0.get("eq_cap", 0.0) + r0.get("reserves", np.nan)) if "reserves" in r0 else np.nan
    borr0 = r0.get("borrowings", 0.0)
    ic0 = (book0 + borr0) if np.isfinite(book0) else np.nan
    roic_level = float(np.clip(ebit_0 * 0.75 / ic0, -0.10, 0.60)) if (np.isfinite(ic0) and ic0 > 0.0) else 0.14
    de_ratio = float(np.clip(borr0 / book0, 0.0, 3.0)) if (np.isfinite(book0) and book0 > 0.0) else 0.35
    accrual_rat = (
        float(np.clip((r0["np"] - r0["cfo"]) / ic0, -0.25, 0.25))
        if ("np" in r0 and "cfo" in r0 and np.isfinite(ic0) and ic0 > 0.0) else 0.0
    )
    log_size = float(np.log(max(s0, 10.0))) if (np.isfinite(s0) and s0 > 0.0) else 6.0

    # 11 & 12. stock_ret_12m & log_pe_pit (strictly PIT at Sep 30 for history; latest close for live)
    stock_ret_12m = np.nan
    log_pe_pit = np.nan
    if px_series is not None and len(px_series):
        if is_live:
            dt_now = px_series.index[-1]
            p_now = float(px_series.iloc[-1])
            dt_prev = dt_now - pd.DateOffset(months=12)
            s_prv = px_series[px_series.index <= dt_prev]
            if len(s_prv) and (dt_prev - s_prv.index[-1]).days <= 45 and p_now > 0.0 and float(s_prv.iloc[-1]) > 0.0:
                stock_ret_12m = float(np.clip(np.log(p_now / float(s_prv.iloc[-1])), -1.0, 1.5))
            eps0 = r0.get("eps", np.nan)
            if np.isfinite(eps0) and eps0 > 0.0 and p_now > 0.0:
                log_pe_pit = float(np.log(np.clip(p_now / eps0, 3.0, 150.0)))
        else:
            dt_sep = pd.Timestamp(f"{last_fy}-09-30")
            dt_prev = pd.Timestamp(f"{last_fy - 1}-09-30")
            s_now = px_series[px_series.index <= dt_sep]
            if len(s_now) and (dt_sep - s_now.index[-1]).days <= 45:
                p_now = float(s_now.iloc[-1])
                s_prv = px_series[px_series.index <= dt_prev]
                if len(s_prv) and (dt_prev - s_prv.index[-1]).days <= 45 and p_now > 0.0 and float(s_prv.iloc[-1]) > 0.0:
                    stock_ret_12m = float(np.clip(np.log(p_now / float(s_prv.iloc[-1])), -1.0, 1.5))
                eps0 = r0.get("eps", np.nan)
                if np.isfinite(eps0) and eps0 > 0.0 and p_now > 0.0:
                    log_pe_pit = float(np.log(np.clip(p_now / eps0, 3.0, 150.0)))

    y1 = np.nan
    rn1 = yr_map.get(last_fy + 1)
    if rn1 is not None and "op" in rn1:
        eb1 = rn1["op"] - rn1.get("dep", 0.0)
        if eb1 > 0.0:
            y1 = float(np.clip(np.log(eb1 / ebit_0), -1.2, 1.2))

    y2 = np.nan
    rn2 = yr_map.get(last_fy + 2)
    if rn2 is not None and "op" in rn2:
        eb2 = rn2["op"] - rn2.get("dep", 0.0)
        if eb2 > 0.0:
            y2 = float(np.clip(np.log(eb2 / ebit_0), -1.6, 1.6))

    return {
        "ticker": tk,
        "fy": last_fy,
        "sector": sector,
        "is_cyc": is_cyc,
        "g_firm": g_firm,
        "g_sales_3y": g_sales_3y,
        "opm_gap_all": opm_gap_all,
        "cwip_ratio": cwip_ratio,
        "cap_3y_log": cap_3y_log,
        "roic_level": roic_level,
        "accrual_rat": accrual_rat,
        "de_ratio": de_ratio,
        "log_size": log_size,
        "stock_ret_12m": stock_ret_12m,
        "log_pe_pit": log_pe_pit,
        "y1": y1,
        "y2": y2,
    }


def _attach_sector_price_peers_fast(rows: List[Dict[str, Any]], fallback_ret: float = 0.0) -> None:
    """Fast in-place leave-one-out sub-industry median 12M price return assignment."""
    if not rows:
        return
    valid_rets = [r["stock_ret_12m"] for r in rows if np.isfinite(r["stock_ret_12m"])]
    glob_ret = float(np.median(valid_rets)) if valid_rets else fallback_ret
    sec_idx: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        sec_idx.setdefault(r["sector"], []).append(i)

    for sec, idxs in sec_idx.items():
        s_vals = np.array([rows[i]["stock_ret_12m"] for i in idxs], dtype=float)
        m = len(idxs)
        for pos, i in enumerate(idxs):
            if m >= 4:
                others = np.delete(s_vals, pos)
                others = others[np.isfinite(others)]
                rows[i]["sec_ret_12m"] = float(np.median(others)) if len(others) >= 3 else glob_ret
            else:
                rows[i]["sec_ret_12m"] = glob_ret


def _hydrate_bundle(raw: Dict[str, Any]) -> Dict[str, Any]:
    live_rows = raw.get("live_rows") or []
    live_df = pd.DataFrame(live_rows)
    live_idx = live_df.set_index("ticker", drop=False) if not live_df.empty else pd.DataFrame()
    return {
        "ok": True,
        "fingerprint": raw["fingerprint"],
        "latest_fy": int(raw["latest_fy"]),
        "n500_tickers": set(raw["n500_tickers"]),
        "sec_map": raw["sec_map"],
        "w1": np.asarray(raw["w1"], dtype=float),
        "b1": float(raw["b1"]),
        "mu1": np.asarray(raw["mu1"], dtype=float),
        "med1": float(raw["med1"]),
        "w2": np.asarray(raw["w2"], dtype=float),
        "b2": float(raw["b2"]),
        "mu2": np.asarray(raw["mu2"], dtype=float),
        "med2": float(raw["med2"]),
        "live_df": live_df,
        "live_idx": live_idx,
    }


def _get_bundle(root: str = ".", *, force_rebuild: bool = False, write_cache: bool = True) -> Dict[str, Any]:
    """Load cached Model A v2 Hybrid 12-DOF Ridge bundle (memory -> JSON disk -> fast dict rebuild)."""
    from utils import fund_paths

    abs_root = os.path.abspath(root)
    p_fa = fund_paths.resolve("data/fundamentals_annual.csv", root=root)
    p_fc = fund_paths.resolve("data/fundamentals_cache.csv", root=root)
    p_n5 = fund_paths.resolve("data/nifty500_list.csv", root=root)
    p_mp = fund_paths.resolve("data/monthly_prices.csv", root=root)
    p_pa = os.path.join(abs_root, "data", "nse", "peer_archive_2018_2024.parquet")
    if not (os.path.exists(p_fa) and os.path.exists(p_fc) and os.path.exists(p_n5)):
        return {"ok": False, "reason": "Required fundamentals or Nifty 500 files missing"}

    fp = _source_fingerprint((p_fa, p_fc, p_n5, p_mp, p_pa))
    mem_key = (abs_root, fp)
    if not force_rebuild and mem_key in _MODEL_CACHE:
        return _MODEL_CACHE[mem_key]

    cache_path = os.path.join(abs_root, CACHE_RELPATH)
    if not force_rebuild and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if raw.get("fingerprint") == fp and raw.get("version") == CACHE_VERSION:
                bundle = _hydrate_bundle(raw)
                if len(_MODEL_CACHE) >= 4:
                    _MODEL_CACHE.clear()
                _MODEL_CACHE[mem_key] = bundle
                return bundle
        except Exception:
            pass

    n5 = pd.read_csv(p_n5)
    n5_col = next((c for c in ("Ticker", "Symbol", "ticker", "symbol") if c in n5.columns), n5.columns[0])
    n5_tks = set(n5[n5_col].astype(str).str.strip().str.upper().str.replace(".NS", "", regex=False) + ".NS")

    fc = pd.read_csv(p_fc, usecols=["ticker", "name", "sector_granular"])
    fc["ticker"] = fc["ticker"].astype(str).str.strip().str.upper()
    fc = fc.drop_duplicates("ticker", keep="last").set_index("ticker")
    sec_map = fc["sector_granular"].fillna("Unknown").to_dict()
    name_map = fc["name"].fillna("").to_dict()

    needed = {"op", "dep", "opm", "cfo", "np", "fixed_assets", "cwip", "sales", "eq_cap", "reserves", "borrowings", "eps"}
    fa = pd.read_csv(p_fa, usecols=["ticker", "field", "period", "value"])
    fa = fa[fa["field"].isin(needed)].copy()
    fa["ticker"] = fa["ticker"].astype(str).str.strip().str.upper()
    fa["period"] = pd.to_datetime(fa["period"], errors="coerce")
    fa["value"] = pd.to_numeric(fa["value"], errors="coerce")
    fa = fa.dropna(subset=["period", "value"])
    fa = fa[fa["period"].dt.month == 3].copy()
    fa["fy"] = fa["period"].dt.year
    fa = fa.sort_values("period").drop_duplicates(["ticker", "fy", "field"], keep="last")

    px_map = _load_stitched_monthly_prices(p_mp, p_pa)

    by_tk: Dict[str, Dict[int, Dict[str, float]]] = {}
    latest_fy = 2025
    for tk, fy, fld, val in zip(fa["ticker"].values, fa["fy"].values, fa["field"].values, fa["value"].values):
        fy_i = int(fy)
        if fy_i > latest_fy:
            latest_fy = fy_i
        ym = by_tk.setdefault(str(tk), {})
        ym.setdefault(fy_i, {})[str(fld)] = float(val)
    sorted_fys_by_tk = {tk: sorted(ym.keys()) for tk, ym in by_tk.items()}

    # Build FULL-UNIVERSE Non-BFSI historical training panel (FY2017..latest_fy-1)
    tr_rows: List[Dict[str, Any]] = []
    for fy in range(2017, latest_fy):
        yr_rows: List[Dict[str, Any]] = []
        for tk, ym in by_tk.items():
            sec = sec_map.get(tk, "Unknown")
            if sec in BFSI_GRAN:
                continue
            r = _extract_row_dict(tk, ym, sorted_fys_by_tk[tk], fy, sec, px_series=px_map.get(tk), is_live=False)
            if r is not None and r["fy"] == fy:
                yr_rows.append(r)
        if yr_rows:
            _attach_sector_price_peers_fast(yr_rows)
            tr_rows.extend(yr_rows)

    tr_df = pd.DataFrame(tr_rows)
    if tr_df.empty:
        return {"ok": False, "reason": "Insufficient historical training rows"}

    # Median-impute market-implied price features where pre-2019 prices are absent
    price_medians: Dict[str, float] = {}
    for col_p in ("sec_ret_12m", "stock_ret_12m", "log_pe_pit"):
        med_v = float(tr_df[col_p].dropna().median()) if tr_df[col_p].notna().any() else (3.1 if col_p == "log_pe_pit" else 0.08)
        price_medians[col_p] = med_v
        tr_df[col_p] = tr_df[col_p].fillna(med_v)

    feat_cols = list(FEATS)
    sub1 = tr_df.dropna(subset=["y1"] + feat_cols).copy()
    sub1["y1_xs"] = sub1["y1"] - sub1.groupby("fy")["y1"].transform("mean")
    w1, b1, mu1 = _ridge_fit(sub1[feat_cols].values, sub1["y1_xs"].values, lam=200.0)
    med1 = float(sub1["y1"].mean())

    sub2 = tr_df.dropna(subset=["y2"] + feat_cols).copy()
    sub2["y2_xs"] = sub2["y2"] - sub2.groupby("fy")["y2"].transform("mean")
    w2, b2, mu2 = _ridge_fit(sub2[feat_cols].values, sub2["y2_xs"].values, lam=200.0)
    med2 = float(sub2["y2"].mean())

    # Build latest live cross-section for ALL non-BFSI stocks in fundamentals_annual.csv
    live_rows: List[Dict[str, Any]] = []
    for tk, ym in by_tk.items():
        sec = sec_map.get(tk, "Unknown")
        if sec in BFSI_GRAN:
            continue
        r = _extract_row_dict(tk, ym, sorted_fys_by_tk[tk], latest_fy, sec, px_series=px_map.get(tk), is_live=True)
        if r is not None:
            r.pop("y1", None)
            r.pop("y2", None)
            r["in_nifty500"] = tk in n5_tks
            r["name"] = str(name_map.get(tk) or tk.replace(".NS", ""))
            live_rows.append(r)
    _attach_sector_price_peers_fast(live_rows, fallback_ret=price_medians["sec_ret_12m"])
    for r in live_rows:
        for col_p, med_v in price_medians.items():
            if not np.isfinite(r.get(col_p, np.nan)):
                r[col_p] = med_v

    if live_rows:
        X = np.array([[r[f] for f in feat_cols] for r in live_rows], dtype=float)
        pred1_log = med1 + (X @ w1 + b1)
        pred2_log = med2 + (X @ w2 + b2)
        for i, r in enumerate(live_rows):
            g_log = float(np.log1p(max(float(r["g_firm"]), -0.95)))
            n1_l = g_log * 1.0
            n2_l = g_log * 2.0
            m1 = round(float((np.exp(np.clip(pred1_log[i], -0.9, 1.2)) - 1.0) * 100.0), 1)
            m2 = round(float((np.exp(np.clip(pred2_log[i], -1.2, 1.6)) - 1.0) * 100.0), 1)
            n1 = round(float((np.exp(np.clip(n1_l, -0.9, 1.2)) - 1.0) * 100.0), 1)
            n2 = round(float((np.exp(np.clip(n2_l, -1.2, 1.6)) - 1.0) * 100.0), 1)
            gap1 = round(m1 - n1, 1)
            gap2 = round(m2 - n2, 1)
            if gap2 <= -15.0 or (r["opm_gap_all"] >= 0.05 and r["g_firm"] >= 0.20):
                lbl = "🟠 Peak-Cycle Fade Risk"
            elif gap2 >= 15.0:
                lbl = "🟢 Mean-Reversion / Capex Uplift"
            else:
                lbl = "🟡 Aligned with Trailing Pace"
            for f_c in feat_cols:
                r[f_c] = round(float(r[f_c]), 4)
            r.update(
                model_a_1y_pct=m1,
                model_a_2y_pct=m2,
                naive_1y_pct=n1,
                naive_2y_pct=n2,
                shrinkage_gap_1y_pp=gap1,
                shrinkage_gap_2y_pp=gap2,
                signal_label=lbl,
            )

    raw_out = {
        "version": CACHE_VERSION,
        "fingerprint": fp,
        "latest_fy": latest_fy,
        "n500_tickers": sorted(n5_tks),
        "sec_map": {k: v for k, v in sec_map.items() if v in BFSI_GRAN},
        "w1": [round(float(x), 8) for x in w1],
        "b1": round(float(b1), 8),
        "mu1": [round(float(x), 8) for x in mu1],
        "med1": round(float(med1), 8),
        "w2": [round(float(x), 8) for x in w2],
        "b2": round(float(b2), 8),
        "mu2": [round(float(x), 8) for x in mu2],
        "med2": round(float(med2), 8),
        "live_rows": live_rows,
    }
    if write_cache and os.environ.get("DASHBOARD_READONLY") != "1":
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            tmp_path = cache_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(raw_out, fh, separators=(",", ":"))
            os.replace(tmp_path, cache_path)
        except Exception:
            pass

    bundle = _hydrate_bundle(raw_out)
    if len(_MODEL_CACHE) >= 4:
        _MODEL_CACHE.clear()
    _MODEL_CACHE[mem_key] = bundle
    return bundle


def _format_val(feat: str, v: float) -> str:
    if feat in ("sec_ret_12m", "stock_ret_12m"):
        return f"{(np.exp(v) - 1.0) * 100:+.1f}%"
    if feat in ("g_firm", "g_sales_3y", "g_ind", "capg_spr"):
        return f"{v * 100:+.1f}%"
    if feat in ("cwip_ratio", "roic_level", "accrual_rat"):
        return f"{v * 100:.1f}%"
    if feat == "opm_gap_all":
        return f"{v * 100:+.1f}pp"
    if feat == "cap_3y_log":
        return f"{np.exp(v):.2f}×"
    if feat == "log_pe_pit":
        return f"{np.exp(v):.1f}×"
    if feat == "log_size":
        return f"₹{np.exp(v):,.0f}Cr"
    if feat == "z_cyc":
        return f"{v:+.2f}σ"
    if feat in ("cfo_pat", "de_ratio"):
        return f"{v:.2f}×"
    return f"{v:.2f}"


def explain_model_a_driver(d: Dict[str, Any], is_cyc: bool) -> Dict[str, str]:
    """Return plain-English headline, 1-line detail, and tone ('pos'|'neg'|'neutral') for a Model A driver."""
    feat = str(d.get("feature", ""))
    val = float(d.get("value", 0.0))
    imp = float(d.get("impact_2y_pp", 0.0))
    tone = "pos" if imp >= 0.5 else ("neg" if imp <= -0.5 else "neutral")

    if feat == "g_firm":
        pct = val * 100.0
        if val >= 0.35:
            return {
                "headline": "Extreme base-effect & mean-reversion risk",
                "detail": f"+{pct:.0f}%/yr EBIT spikes rarely sustain for 5 straight years; starting from a huge base creates a {imp:+.1f} pp downward pull.",
                "tone": tone,
            }
        if val >= 0.15:
            return {
                "headline": "Strong trailing pace (modest mean-reversion)",
                "detail": f"3Y EBIT growth of {pct:+.1f}%/yr sits above the NSE average, so Model A trims extrapolation ({imp:+.1f} pp).",
                "tone": tone,
            }
        if val >= 0.0:
            return {
                "headline": "Measured / below-average trailing base",
                "detail": f"Modest {pct:+.1f}%/yr trailing EBIT pace leaves room for steady compounding ({imp:+.1f} pp vs peers).",
                "tone": tone,
            }
        return {
            "headline": "Depressed trailing EBIT base (rebound tailwind)",
            "detail": f"Shrinking 3Y EBIT ({pct:+.1f}%/yr) lowers the hurdle and creates statistical mean-reversion uplift ({imp:+.1f} pp).",
            "tone": tone,
        }

    if feat == "g_sales_3y":
        pct = val * 100.0
        if val >= 0.20:
            return {
                "headline": "Strong top-line volume engine",
                "detail": f"3Y sales CAGR of {pct:+.1f}%/yr confirms real demand growth rather than a pure margin windfall ({imp:+.1f} pp).",
                "tone": tone,
            }
        if val < 0.05:
            return {
                "headline": "Sluggish top-line growth",
                "detail": f"3Y sales pace ({pct:+.1f}%/yr) is weak — hard to compound EBIT without revenue expansion ({imp:+.1f} pp).",
                "tone": tone,
            }
        return {
            "headline": "Steady revenue compounding",
            "detail": f"3Y sales CAGR ({pct:+.1f}%/yr) supports durable operating growth ({imp:+.1f} pp).",
            "tone": tone,
        }

    if feat == "opm_gap_all":
        pp = val * 100.0
        if val >= 0.03:
            return {
                "headline": "Margins elevated above 5Y norm",
                "detail": f"Operating margin sits {pp:+.1f} pp above its 5Y median — peak-margin normalization risk ({imp:+.1f} pp).",
                "tone": tone,
            }
        if val <= -0.02:
            return {
                "headline": "Depressed margins (recovery room)",
                "detail": f"Operating margin sits {pp:+.1f} pp below its 5Y median — normalization back toward mid-cycle adds upside ({imp:+.1f} pp).",
                "tone": tone,
            }
        return {
            "headline": "Mid-cycle operating margin",
            "detail": f"Operating margin ({pp:+.1f} pp vs 5Y median) is near historical normal ({imp:+.1f} pp).",
            "tone": tone,
        }

    if feat == "roic_level":
        pct = val * 100.0
        if val >= 0.25:
            return {
                "headline": "High-ROIC maturity / base-effect drag",
                "detail": f"Starting at {pct:.1f}% operating ROIC leaves less percentage operating-leverage jump than turnaround bases ({imp:+.1f} pp).",
                "tone": tone,
            }
        if val <= 0.12:
            return {
                "headline": "Depressed ROIC (operating-leverage room)",
                "detail": f"Starting at {pct:.1f}% ROIC leaves substantial room for utilization & margin rebound ({imp:+.1f} pp).",
                "tone": tone,
            }
        return {
            "headline": "Healthy mid-range ROIC",
            "detail": f"Operating ROIC of {pct:.1f}% sits near the NSE compounder norm ({imp:+.1f} pp).",
            "tone": tone,
        }

    if feat == "log_size":
        rev_cr = np.exp(val)
        if rev_cr >= 15000:
            return {
                "headline": "Large-cap scale drag",
                "detail": f"At ₹{rev_cr:,.0f} Cr annual sales, law-of-large-numbers caps percentage 2Y EBIT compounding ({imp:+.1f} pp).",
                "tone": tone,
            }
        if rev_cr <= 1500:
            return {
                "headline": "Small-cap runway advantage",
                "detail": f"Smaller revenue base (₹{rev_cr:,.0f} Cr) allows faster percentage EBIT expansion when execution clicks ({imp:+.1f} pp).",
                "tone": tone,
            }
        return {
            "headline": "Mid-size revenue base",
            "detail": f"Revenue scale (₹{rev_cr:,.0f} Cr) sits near the cross-sectional middle ({imp:+.1f} pp).",
            "tone": tone,
        }

    if feat == "stock_ret_12m":
        pct = (np.exp(val) - 1.0) * 100.0
        if val >= 0.20:
            return {
                "headline": "Market price leading earnings UP",
                "detail": f"Strong 12M price trend ({pct:+.0f}%) historically anticipates forward EBIT beats ({imp:+.1f} pp).",
                "tone": tone,
            }
        if val <= -0.15:
            return {
                "headline": "Market price warning of earnings slowdown",
                "detail": f"Weak 12M price trend ({pct:+.0f}%) often front-runs deteriorating operating profits ({imp:+.1f} pp).",
                "tone": tone,
            }
        return {
            "headline": "Neutral 12M stock price signal",
            "detail": f"12M stock price move ({pct:+.0f}%) is in line with peers ({imp:+.1f} pp).",
            "tone": tone,
        }

    if feat == "log_pe_pit":
        pe_v = np.exp(val)
        if pe_v >= 45.0:
            return {
                "headline": "Market pricing in strong forward EBIT",
                "detail": f"Elevated {pe_v:.1f}× P/E reflects high institutional growth expectations (strongest forward-EBIT predictor, {imp:+.1f} pp).",
                "tone": tone,
            }
        if pe_v <= 14.0:
            return {
                "headline": "Market pricing in sluggish EBIT ahead",
                "detail": f"Low {pe_v:.1f}× P/E signals market skepticism about near-term operating profit growth ({imp:+.1f} pp).",
                "tone": tone,
            }
        return {
            "headline": "Moderate market-implied P/E bar",
            "detail": f"Trading at {pe_v:.1f}× P/E implies steady peer-like operating growth ({imp:+.1f} pp).",
            "tone": tone,
        }

    if feat == "sec_ret_12m":
        pct = (np.exp(val) - 1.0) * 100.0
        return {
            "headline": "Sub-industry 12M price backdrop",
            "detail": f"Sector peers moved {pct:+.0f}% over 12M (sector price leads sector earnings by 1–3Q; {imp:+.1f} pp).",
            "tone": tone,
        }

    if feat == "cwip_ratio":
        pct = val * 100.0
        return {
            "headline": "CWIP commissioning pipeline" if val >= 0.12 else "Modest CWIP pipeline",
            "detail": f"{pct:.1f}% of gross block is in CWIP ({'active expansion / digestion phase' if val >= 0.12 else 'mature asset base'}; {imp:+.1f} pp).",
            "tone": tone,
        }

    if feat == "cap_3y_log":
        mult = np.exp(val)
        return {
            "headline": "Active 3Y capacity buildout" if mult >= 1.40 else "Steady asset base",
            "detail": f"Fixed assets + CWIP grew {mult:.2f}× over 3 years ({imp:+.1f} pp).",
            "tone": tone,
        }

    if feat == "accrual_rat":
        pct = val * 100.0
        if val > 0.05:
            return {
                "headline": "Elevated Sloan accruals (cash lag)",
                "detail": f"Non-cash accruals ({pct:+.1f}% of capital) signal working-capital drag on future EBIT ({imp:+.1f} pp).",
                "tone": "neg",
            }
        return {
            "headline": "Clean cash-backed accruals",
            "detail": f"Sloan accrual ratio ({pct:+.1f}%) indicates healthy operating cash backing ({imp:+.1f} pp).",
            "tone": tone,
        }

    if feat == "de_ratio":
        return {
            "headline": "Financial leverage effect" if val >= 0.8 else "Low-debt balance sheet",
            "detail": f"Debt/Equity of {val:.2f}× ({imp:+.1f} pp vs NSE peer mean).",
            "tone": tone,
        }

    # Legacy v1 driver branches retained for backward compatibility
    if feat == "z_cyc":
        if not is_cyc:
            return {
                "headline": "Steady-margin business",
                "detail": "Non-cyclical OPM history — zero peak/trough margin fade penalty applied.",
                "tone": "neutral",
            }
        if val >= 0.8:
            return {
                "headline": "Peak-margin territory",
                "detail": f"Operating margins sit {val:+.2f}σ above their 5Y median in a cyclical-OPM business — elevated reversion risk ({imp:+.1f} pp).",
                "tone": tone,
            }
        if val <= -0.8:
            return {
                "headline": "Trough-margin recovery setup",
                "detail": f"Operating margins sit {val:+.2f}σ below their 5Y median — cyclical normalization provides an upside tailwind ({imp:+.1f} pp).",
                "tone": tone,
            }
        return {
            "headline": "Mid-cycle margin zone",
            "detail": f"Operating margins ({val:+.2f}σ) sit close to their 5Y norm ({imp:+.1f} pp impact).",
            "tone": tone,
        }

    if feat == "capg_spr":
        pp = val * 100.0
        if val <= -0.10:
            return {
                "headline": "Under-investing vs. peers",
                "detail": f"Fixed assets + CWIP grew {abs(pp):.1f} pp slower than peers — profit strength is pricing/utilization-led rather than backed by fresh capacity ({imp:+.1f} pp).",
                "tone": tone,
            }
        if val >= 0.10:
            return {
                "headline": "Expanding capacity faster than peers",
                "detail": f"Fixed assets + CWIP outpaced peers by {pp:+.1f} pp — fresh capacity buildout supports the next leg of volume/EBIT ({imp:+.1f} pp).",
                "tone": tone,
            }
        return {
            "headline": "Capex in line with peers",
            "detail": f"Asset growth ({pp:+.1f} pp vs peers) tracks the sub-industry median ({imp:+.1f} pp impact).",
            "tone": tone,
        }

    if feat == "cfo_pat":
        if val < 0.65:
            pct_cash = max(val * 100.0, 0.0)
            return {
                "headline": "Earnings-quality red flag",
                "detail": f"Only {pct_cash:.0f}% of 3Y reported profit converted to operating cash flow (rest tied up in receivables/inventory/WC; aligns with F3_Cliff +4.8 pp 1Y crash lift).",
                "tone": "neg",
            }
        if val >= 1.00:
            return {
                "headline": "Strong cash-backed earnings",
                "detail": f"{val:.2f}× 3Y CFO/PAT confirms profits are backed by real cash, supporting durability ({imp:+.1f} pp).",
                "tone": tone,
            }
        return {
            "headline": "Healthy cash conversion",
            "detail": f"{val * 100.0:.0f}% of 3Y reported profit is converting into operating cash flow ({imp:+.1f} pp).",
            "tone": tone,
        }

    if feat == "g_ind":
        pct = val * 100.0
        if val < 0.08:
            return {
                "headline": "Sluggish sub-industry backdrop",
                "detail": f"Sub-industry peers are barely growing ({pct:+.1f}%/yr), so there is no broad sector wave lifting all boats ({imp:+.1f} pp).",
                "tone": tone,
            }
        if val >= 0.18:
            return {
                "headline": "Strong sector tailwind",
                "detail": f"Sub-industry EBIT compounding at {pct:+.1f}%/yr provides broad demand support ({imp:+.1f} pp).",
                "tone": tone,
            }
        return {
            "headline": "Steady sector pace",
            "detail": f"Sub-industry peers are growing near normal nominal pace ({pct:+.1f}%/yr; {imp:+.1f} pp impact).",
            "tone": tone,
        }

    return {"headline": d.get("label", feat), "detail": f"2Y EBIT impact: {imp:+.1f} pp vs NSE peer mean.", "tone": tone}


def score_stock_model_a(ticker: str, root: str = ".", *, write_cache: bool = True) -> Dict[str, Any]:
    """Score a single NSE ticker with the read-only Model A v2 Hybrid 12-DOF Ridge benchmark."""
    sym, tk = _norm_ticker(ticker)
    bundle = _get_bundle(root=root, write_cache=write_cache)
    if not bundle.get("ok"):
        return {"status": "UNAVAILABLE", "reason": bundle.get("reason", "model unavailable")}

    sec = bundle["sec_map"].get(tk, "")
    if sec in BFSI_GRAN:
        return {"status": "NOT_APPLICABLE", "sym": sym, "reason": "BFSI uses Excess-Return P/B track"}

    live_idx: pd.DataFrame = bundle["live_idx"]
    if live_idx.empty or tk not in live_idx.index:
        return {"status": "NO_DATA", "sym": sym, "reason": "Insufficient FY March EBIT history (need >=3y, positive latest EBIT)"}

    r = live_idx.loc[tk]
    if isinstance(r, pd.DataFrame):
        r = r.iloc[-1]

    w2, mu2 = bundle["w2"], bundle["mu2"]
    is_cyc_flag = bool(r["is_cyc"])
    drivers = []
    for j, f in enumerate(FEATS):
        xv = float(r[f])
        impact_pp = float(w2[j] * (xv - mu2[j]) * 100.0)
        d_item = {
            "feature": f,
            "label": _FEAT_LABELS[f],
            "value": round(xv, 4),
            "value_str": _format_val(f, xv),
            "peer_mean_str": _format_val(f, float(mu2[j])),
            "impact_2y_pp": round(impact_pp, 1),
        }
        d_item.update(explain_model_a_driver(d_item, is_cyc=is_cyc_flag))
        drivers.append(d_item)

    return {
        "status": "OK",
        "sym": sym,
        "ticker": tk,
        "fy": int(r["fy"]),
        "sector": str(r["sector"]),
        "is_cyc": bool(r["is_cyc"]),
        "in_nifty500": bool(r["in_nifty500"]),
        "model_a_1y_pct": float(r["model_a_1y_pct"]),
        "model_a_2y_pct": float(r["model_a_2y_pct"]),
        "naive_1y_pct": float(r["naive_1y_pct"]),
        "naive_2y_pct": float(r["naive_2y_pct"]),
        "shrinkage_gap_1y_pp": float(r["shrinkage_gap_1y_pp"]),
        "shrinkage_gap_2y_pp": float(r["shrinkage_gap_2y_pp"]),
        "signal_label": str(r["signal_label"]),
        "drivers": drivers,
        "oos_meta": OOS_META,
    }


def predict_from_features(
    *,
    g_firm: float,
    g_sales_3y: Optional[float] = None,
    opm_gap_all: Optional[float] = None,
    cwip_ratio: Optional[float] = None,
    cap_3y_log: Optional[float] = None,
    roic_level: Optional[float] = None,
    accrual_rat: Optional[float] = None,
    de_ratio: Optional[float] = None,
    log_size: Optional[float] = None,
    sec_ret_12m: Optional[float] = None,
    stock_ret_12m: Optional[float] = None,
    log_pe_pit: Optional[float] = None,
    # Legacy v1 keyword arguments (mapped cleanly for backward compatibility)
    g_ind: Optional[float] = None,
    z_cyc: Optional[float] = None,
    cfo_pat: Optional[float] = None,
    capg_spr: Optional[float] = None,
    root: str = ".",
) -> Dict[str, float]:
    """Helper for economic sign checks / scenario what-if testing."""
    bundle = _get_bundle(root=root)
    if not bundle.get("ok"):
        raise RuntimeError(bundle.get("reason", "model unavailable"))
    mu2 = bundle["mu2"]
    vals = {
        "g_firm": g_firm,
        "g_sales_3y": g_sales_3y,
        "opm_gap_all": opm_gap_all if opm_gap_all is not None else (float(np.clip(z_cyc * 0.03, -0.25, 0.25)) if z_cyc is not None else None),
        "cwip_ratio": cwip_ratio,
        "cap_3y_log": cap_3y_log if cap_3y_log is not None else (float(np.clip(0.25 + capg_spr, -0.50, 1.50)) if capg_spr is not None else None),
        "roic_level": roic_level,
        "accrual_rat": accrual_rat if accrual_rat is not None else (float(np.clip((1.0 - cfo_pat) * 0.08, -0.25, 0.25)) if cfo_pat is not None else None),
        "de_ratio": de_ratio,
        "log_size": log_size,
        "sec_ret_12m": sec_ret_12m,
        "stock_ret_12m": stock_ret_12m,
        "log_pe_pit": log_pe_pit,
    }
    mu1 = bundle["mu1"]
    x1 = np.array([float(vals[f]) if vals[f] is not None else float(mu1[j]) for j, f in enumerate(FEATS)], dtype=float)
    x2 = np.array([float(vals[f]) if vals[f] is not None else float(mu2[j]) for j, f in enumerate(FEATS)], dtype=float)
    p1 = float(bundle["med1"] + (x1 @ bundle["w1"] + bundle["b1"]))
    p2 = float(bundle["med2"] + (x2 @ bundle["w2"] + bundle["b2"]))
    n2 = float(np.log1p(max(float(g_firm), -0.95)) * 2.0)
    m2_pct = (np.exp(np.clip(p2, -1.2, 1.6)) - 1.0) * 100.0
    n2_pct = (np.exp(np.clip(n2, -1.2, 1.6)) - 1.0) * 100.0
    return {
        "model_a_1y_pct": round((np.exp(np.clip(p1, -0.9, 1.2)) - 1.0) * 100.0, 1),
        "model_a_2y_pct": round(m2_pct, 1),
        "naive_2y_pct": round(n2_pct, 1),
        "shrinkage_gap_2y_pp": round(m2_pct - n2_pct, 1),
    }


def rank_nifty500_model_a(root: str = ".") -> pd.DataFrame:
    """Return all scored live Nifty 500 ex-BFSI tickers sorted by model_a_2y_pct descending."""
    bundle = _get_bundle(root=root)
    if not bundle.get("ok") or bundle["live_df"].empty:
        return pd.DataFrame()
    df = bundle["live_df"]
    df = df[df["in_nifty500"]].copy()
    df["sym"] = df["ticker"].str.replace(".NS", "", regex=False)
    cols = [
        "sym", "name", "sector", "fy", "is_cyc", "model_a_1y_pct", "model_a_2y_pct",
        "naive_1y_pct", "naive_2y_pct", "shrinkage_gap_1y_pp", "shrinkage_gap_2y_pp",
        "signal_label", *FEATS,
    ]
    return df[[c for c in cols if c in df.columns]].sort_values("model_a_2y_pct", ascending=False).reset_index(drop=True)
