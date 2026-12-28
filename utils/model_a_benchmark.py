"""
Read-Only Model A Business-Path Benchmark (`utils/model_a_benchmark.py`)
========================================================================
Pure-Python module (zero Streamlit) providing the pre-registered Nifty 500
5-DOF cross-sectionally demeaned L2 Ridge EBIT-growth benchmark alongside
Valuation v6.0 — WITHOUT modifying `utils/valuation.py`.

Pre-registered OOS results (`research/nifty500_model_a_results.md`, FY2016-FY2025,
Nifty 500 ex-BFSI, 384 unique tickers, 2,585 stock-years):
  - 1Y Purged Walk-Forward IC: +0.111 (5/6 dates+, R2 +0.008) vs Raw Firm -0.106 (2/6)
  - 2Y Purged Walk-Forward IC: +0.151 (4/4 dates+, R2 +0.022) vs Raw Firm -0.148 (1/4)

Features (strictly 5 DOF):
  1. g_firm   : trailing 3Y EBIT CAGR (clipped [-0.40, +0.60])
  2. g_ind    : leave-one-out sub-industry median g_firm
  3. z_cyc    : cyclical 5Y OPM z-position * I(is_cyc)
  4. cfo_pat  : 3Y sum(CFO)/sum(PAT) clipped [-0.5, 2.5]
  5. capg_spr : 1Y Fixed Assets + CWIP growth minus sub-industry median

Caching:
  - Pure-Python dict inner loop (no per-ticker-year pandas slicing).
  - Atomic JSON disk cache at `data/cache/model_a_bundle.json`, keyed by
    CRLF-normalized SHA-256 fingerprint of source files so Windows & Linux match.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CACHE_VERSION = "ma_v1"
CACHE_RELPATH = "data/cache/model_a_bundle.json"

FEATS = ("g_firm", "g_ind", "z_cyc", "cfo_pat", "capg_spr")
BFSI_GRAN = {"Banks", "Finance", "Insurance"}
COMMODITY_GRAN = {
    "Ferrous Metals", "Non - Ferrous Metals", "Diversified Metals", "Minerals & Mining",
    "Consumable Fuels", "Oil", "Metals & Minerals Trading", "Petroleum Products",
    "Chemicals", "Sugar", "Paper, Forest & Jute Products",
}
OOS_META = "1Y WF IC +0.111 (5/6) · 2Y WF IC +0.151 (4/4) · Nifty 500 ex-BFSI (n=384)"

_FEAT_LABELS = {
    "g_firm": "Trailing 3Y EBIT CAGR",
    "g_ind": "Sub-Industry EBIT Pace",
    "z_cyc": "Cyclical OPM Position (5Y z)",
    "cfo_pat": "Cash Conversion (3Y CFO/PAT)",
    "capg_spr": "Capex / Asset Growth vs Peers",
}

_MODEL_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}


def _ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 50.0) -> Tuple[np.ndarray, float, np.ndarray]:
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


def _source_fingerprint(p_fa: str, p_fc: str, p_n5: str) -> str:
    """CRLF-normalized SHA-256 fingerprint across the 3 source CSVs."""
    h = hashlib.sha256()
    h.update(CACHE_VERSION.encode("utf-8"))
    for p in (p_fa, p_fc, p_n5):
        h.update(os.path.basename(p).encode("utf-8"))
        if os.path.exists(p):
            is_gz = p.endswith(".gz")
            carry = b""
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    if is_gz:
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


def _extract_row_dict(
    tk: str,
    yr_map: Dict[int, Dict[str, float]],
    sorted_fys: List[int],
    fy: int,
    sector: str,
    glob_cg: float = 0.10,
) -> Optional[Dict[str, Any]]:
    """Pure-Python fast feature extraction for one ticker at FY <= `fy`."""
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

    opms = [yr_map[y]["opm"] / 100.0 for y in hist_fys if "opm" in yr_map[y]][-5:]
    if len(opms) >= 3:
        arr = np.asarray(opms, dtype=float)
        opm_now = float(arr[-1])
        opm_med = float(np.median(arr))
        q75, q25 = np.percentile(arr, [75, 25])
        opm_iqr = max(float(q75 - q25), 0.02)
        opm_cv = float(np.std(arr, ddof=1) / max(abs(float(np.mean(arr))), 0.02))
        opm_rng = float(np.max(arr) - np.min(arr))
        is_cyc = bool((sector in COMMODITY_GRAN) or (opm_rng >= 0.10) or (opm_cv > 0.22))
        z_cyc = float(np.clip((opm_now - opm_med) / opm_iqr, -3.0, 3.0)) if is_cyc else 0.0
    else:
        is_cyc = sector in COMMODITY_GRAN
        z_cyc = 0.0

    cfo_pat = 0.85
    cf_pairs = [(yr_map[y]["cfo"], yr_map[y]["np"]) for y in hist_fys if "cfo" in yr_map[y] and "np" in yr_map[y]][-3:]
    if len(cf_pairs) >= 2:
        np_sum = sum(p[1] for p in cf_pairs)
        if np_sum > 0.0:
            cfo_pat = float(np.clip(sum(p[0] for p in cf_pairs) / np_sum, -0.5, 2.5))

    cap_g = glob_cg
    rp1 = yr_map.get(last_fy - 1)
    if rp1 is not None and "fixed_assets" in r0 and "fixed_assets" in rp1:
        gb0 = r0["fixed_assets"] + r0.get("cwip", 0.0)
        gb1 = rp1["fixed_assets"] + rp1.get("cwip", 0.0)
        if gb1 > 0.0 and gb0 > 0.0:
            cap_g = float(np.clip(gb0 / gb1 - 1.0, -0.30, 1.00))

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
        "z_cyc": z_cyc,
        "cfo_pat": cfo_pat,
        "cap_g": cap_g,
        "y1": y1,
        "y2": y2,
    }


def _attach_industry_peers_fast(rows: List[Dict[str, Any]]) -> None:
    """Fast in-place leave-one-out sub-industry median assignment using numpy arrays."""
    if not rows:
        return
    glob_g = float(np.median([r["g_firm"] for r in rows]))
    glob_cg = float(np.median([r["cap_g"] for r in rows]))
    sec_idx: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        sec_idx.setdefault(r["sector"], []).append(i)

    for sec, idxs in sec_idx.items():
        m = len(idxs)
        if m >= 4:
            gs = np.array([rows[i]["g_firm"] for i in idxs], dtype=float)
            cgs = np.array([rows[i]["cap_g"] for i in idxs], dtype=float)
            for pos, i in enumerate(idxs):
                mask = np.ones(m, dtype=bool)
                mask[pos] = False
                g_ind = float(np.median(gs[mask]))
                cg_ind = float(np.median(cgs[mask]))
                rows[i]["g_ind"] = g_ind
                rows[i]["capg_spr"] = float(rows[i]["cap_g"] - cg_ind)
        else:
            for i in idxs:
                rows[i]["g_ind"] = glob_g
                rows[i]["capg_spr"] = float(rows[i]["cap_g"] - glob_cg)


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


def _get_bundle(root: str = ".", *, force_rebuild: bool = False) -> Dict[str, Any]:
    """Load cached Nifty 500 5-DOF Ridge bundle (memory -> JSON disk -> fast dict rebuild)."""
    from utils import fund_paths

    abs_root = os.path.abspath(root)
    p_fa = fund_paths.resolve("data/fundamentals_annual.csv", root=root)
    p_fc = fund_paths.resolve("data/fundamentals_cache.csv", root=root)
    p_n5 = fund_paths.resolve("data/nifty500_list.csv", root=root)
    if not (os.path.exists(p_fa) and os.path.exists(p_fc) and os.path.exists(p_n5)):
        return {"ok": False, "reason": "Required fundamentals or Nifty 500 files missing"}

    fp = _source_fingerprint(p_fa, p_fc, p_n5)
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
    n5_tks = set(n5["Ticker"].astype(str).str.strip().str.upper() + ".NS")

    fc = pd.read_csv(p_fc, usecols=["ticker", "name", "sector_granular"])
    fc["ticker"] = fc["ticker"].astype(str).str.strip().str.upper()
    fc = fc.drop_duplicates("ticker", keep="last").set_index("ticker")
    sec_map = fc["sector_granular"].fillna("Unknown").to_dict()
    name_map = fc["name"].fillna("").to_dict()

    needed = {"op", "dep", "opm", "cfo", "np", "fixed_assets", "cwip"}
    fa = pd.read_csv(p_fa, usecols=["ticker", "field", "period", "value"])
    fa = fa[fa["field"].isin(needed)].copy()
    fa["ticker"] = fa["ticker"].astype(str).str.strip().str.upper()
    fa["period"] = pd.to_datetime(fa["period"], errors="coerce")
    fa["value"] = pd.to_numeric(fa["value"], errors="coerce")
    fa = fa.dropna(subset=["period", "value"])
    fa = fa[fa["period"].dt.month == 3].copy()
    fa["fy"] = fa["period"].dt.year
    fa = fa.sort_values("period").drop_duplicates(["ticker", "fy", "field"], keep="last")

    # Build pure-Python dict: ticker -> fy -> field -> float
    by_tk: Dict[str, Dict[int, Dict[str, float]]] = {}
    latest_fy = 2025
    for tk, fy, fld, val in zip(fa["ticker"].values, fa["fy"].values, fa["field"].values, fa["value"].values):
        fy_i = int(fy)
        if fy_i > latest_fy:
            latest_fy = fy_i
        ym = by_tk.setdefault(str(tk), {})
        ym.setdefault(fy_i, {})[str(fld)] = float(val)
    sorted_fys_by_tk = {tk: sorted(ym.keys()) for tk, ym in by_tk.items()}

    # Build Nifty 500 historical training panel (FY2016..latest_fy-1)
    tr_rows: List[Dict[str, Any]] = []
    for fy in range(2016, latest_fy):
        yr_rows: List[Dict[str, Any]] = []
        for tk in n5_tks:
            sec = sec_map.get(tk, "Unknown")
            if sec in BFSI_GRAN or tk not in by_tk:
                continue
            r = _extract_row_dict(tk, by_tk[tk], sorted_fys_by_tk[tk], fy, sec)
            if r is not None and r["fy"] == fy:
                yr_rows.append(r)
        if yr_rows:
            _attach_industry_peers_fast(yr_rows)
            tr_rows.extend(yr_rows)

    tr_df = pd.DataFrame(tr_rows)
    if tr_df.empty:
        return {"ok": False, "reason": "Insufficient Nifty 500 training rows"}

    feat_cols = list(FEATS)
    sub1 = tr_df.dropna(subset=["y1"] + feat_cols).copy()
    sub1["y1_xs"] = sub1["y1"] - sub1.groupby("fy")["y1"].transform("median")
    w1, b1, mu1 = _ridge_fit(sub1[feat_cols].values, sub1["y1_xs"].values, lam=50.0)
    med1 = float(sub1.groupby("fy")["y1"].median().median())

    sub2 = tr_df.dropna(subset=["y2"] + feat_cols).copy()
    sub2["y2_xs"] = sub2["y2"] - sub2.groupby("fy")["y2"].transform("median")
    w2, b2, mu2 = _ridge_fit(sub2[feat_cols].values, sub2["y2_xs"].values, lam=50.0)
    med2 = float(sub2.groupby("fy")["y2"].median().median())

    # Build latest live cross-section for ALL non-BFSI stocks in fundamentals_annual.csv
    live_rows: List[Dict[str, Any]] = []
    for tk, ym in by_tk.items():
        sec = sec_map.get(tk, "Unknown")
        if sec in BFSI_GRAN:
            continue
        r = _extract_row_dict(tk, ym, sorted_fys_by_tk[tk], latest_fy, sec)
        if r is not None:
            r.pop("y1", None)
            r.pop("y2", None)
            r["in_nifty500"] = tk in n5_tks
            r["name"] = str(name_map.get(tk) or tk.replace(".NS", ""))
            live_rows.append(r)
    _attach_industry_peers_fast(live_rows)

    if live_rows:
        X = np.array([[r[f] for f in feat_cols] for r in live_rows], dtype=float)
        pred1_log = med1 + (X @ w1 + b1)
        pred2_log = med2 + (X @ w2 + b2)
        for i, r in enumerate(live_rows):
            n1_l = r["g_firm"] * 1.0
            n2_l = r["g_firm"] * 2.0
            m1 = round(float((np.exp(np.clip(pred1_log[i], -0.9, 1.2)) - 1.0) * 100.0), 1)
            m2 = round(float((np.exp(np.clip(pred2_log[i], -1.2, 1.6)) - 1.0) * 100.0), 1)
            n1 = round(float((np.exp(np.clip(n1_l, -0.9, 1.2)) - 1.0) * 100.0), 1)
            n2 = round(float((np.exp(np.clip(n2_l, -1.2, 1.6)) - 1.0) * 100.0), 1)
            gap1 = round(m1 - n1, 1)
            gap2 = round(m2 - n2, 1)
            if gap2 <= -15.0 or (r["is_cyc"] and r["z_cyc"] >= 1.0 and r["g_firm"] >= 0.20):
                lbl = "🟠 Peak-Cycle Fade Risk"
            elif gap2 >= 15.0:
                lbl = "🟢 Mean-Reversion / Capex Uplift"
            else:
                lbl = "🟡 Aligned with Trailing Pace"
            r["g_firm"] = round(float(r["g_firm"]), 4)
            r["g_ind"] = round(float(r["g_ind"]), 4)
            r["z_cyc"] = round(float(r["z_cyc"]), 4)
            r["cfo_pat"] = round(float(r["cfo_pat"]), 4)
            r["capg_spr"] = round(float(r["capg_spr"]), 4)
            r.pop("cap_g", None)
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
    if feat in ("g_firm", "g_ind", "capg_spr"):
        return f"{v * 100:+.1f}%"
    if feat == "z_cyc":
        return f"{v:+.2f}σ"
    if feat == "cfo_pat":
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
                "detail": f"3Y EBIT growth of {pct:+.1f}%/yr sits above the Nifty 500 average, so Model A trims extrapolation ({imp:+.1f} pp).",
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

    return {"headline": d.get("label", feat), "detail": f"2Y EBIT impact: {imp:+.1f} pp vs Nifty 500 peer mean.", "tone": tone}


def score_stock_model_a(ticker: str, root: str = ".") -> Dict[str, Any]:
    """Score a single NSE ticker with the read-only Nifty 500 5-DOF Ridge benchmark."""
    sym, tk = _norm_ticker(ticker)
    bundle = _get_bundle(root=root)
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
    g_ind: float,
    z_cyc: float,
    cfo_pat: float,
    capg_spr: float,
    root: str = ".",
) -> Dict[str, float]:
    """Helper for economic sign checks / scenario what-if testing."""
    bundle = _get_bundle(root=root)
    if not bundle.get("ok"):
        raise RuntimeError(bundle.get("reason", "model unavailable"))
    x = np.array([g_firm, g_ind, z_cyc, cfo_pat, capg_spr], dtype=float)
    p1 = float(bundle["med1"] + (x @ bundle["w1"] + bundle["b1"]))
    p2 = float(bundle["med2"] + (x @ bundle["w2"] + bundle["b2"]))
    n2 = float(g_firm * 2.0)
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
        "signal_label", "g_firm", "g_ind", "z_cyc", "cfo_pat", "capg_spr",
    ]
    return df[[c for c in cols if c in df.columns]].sort_values("model_a_2y_pct", ascending=False).reset_index(drop=True)
